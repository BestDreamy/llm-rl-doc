# 多机多卡反向传播、MoE EP 与 Long-Context 通信重叠

{% hint style="info" %}
**本课目标**

  - 彻底厘清多机多卡 RL 训练在 5D 并行拓扑（TP / CP / EP / PP / FSDP）下反向传播与局部梯度聚合的精确执行流；

  - 从物理公式出发，彻底排查并推演“多 All-Reduce 几次 Loss”这一隐蔽分布式 Bug 在 SGD、AdamW、梯度裁剪与多目标损失下的真实灾难后果；

  - 深度分析 MoE 专家并行（EP）对 RL 吞吐的正反两面影响，以及超长上下文（$$64\text{k}\sim 1\text{M}$$）场景下 CP（Ring / Ulysses）与 FSDP2 的计算—通信重叠机制。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基石 · 2019–2021]</strong> <strong>ZeRO / DDP</strong>（DeepSpeed 2019）与 <strong>Megatron-LM 3D 并行</strong>（TP/PP/DP, 2019–2021）建立千卡反向同步模型；

  - <strong>[长序列与打包突破 · 2022–2024]</strong> <strong>FlashAttention Varlen Sequence Packing</strong>（2022–2023）、<strong>DeepSpeed Ulysses</strong>（2023）与 <strong>Ring Attention</strong>（ICLR 2024）攻克变长与长程激活爆炸；

  - <strong>[前沿 RL Infra · 2024–2026]</strong> <strong>PyTorch FSDP2（DTensor）</strong>、<strong>Hybrid USP</strong>、<strong>Chunked FP32 Cross-Entropy</strong> 以及 DeepSeek <strong>DeepEP 双微批乒乓（TBO）</strong>（2025）全面落地大规模 MoE RL。

{% endhint %}

在完成 Rollout 轨迹采样与环境打分后，大规模 RL 训练进入最沉重的计算引擎阶段：<strong>多机多卡策略更新（Actor Forward / Loss / Backward / Optimizer Step）</strong>。与单纯自回归语言模型预训练不同，RL 训练面对极度动态变长的生成轨迹、复杂的 Token 掩码、稀疏专家路由以及长达数十万 token 的推理链，其多卡反向传播与并行通信呈现出独特的工程挑战。

## 千卡反传交响乐：5D 并行拓扑下的 RL 反向传播怎么跑？

多机多卡 RL 训练的反向传播核心遵循“<strong>序列紧凑打包 $$\to$$ 分块高精度对数概率重算 $$\to$$ 多维并行通信反向归约</strong>”三段式流水（图 11.1）。

{% hint style="warning" %}
**直觉解码：5 秒记清 5D 并行各自在切“哪一刀”**

刚接触分布式训练的人常被 TP/CP/EP/PP/FSDP 五个英文缩写绕晕，其实把“一批长考卷 + 一本厚教科书”想象成车间任务就一秒分清：

  - <strong>DP / FSDP（数据并行与分片）</strong>：按<strong>考卷份数</strong>切（8 张卡每人分一叠不同题目的考卷；FSDP 还会把厚教科书撕开每人只背 $$1/8$$，念到那一页时才向同屋卡现借凑整）；

  - <strong>TP（张量并行）</strong>：把<strong>单个大模型乘法矩阵</strong>按列/行横劈几刀，同屋几张卡合作算完同一道大乘法的不同切片再汇总；

  - <strong>CP（长上下文并行）</strong>：把一份 $$128\text{k}$$ 字的<strong>超长考卷</strong>按段落剪成前、中、后截分给多张卡，大家轮流传看历史段落笔记（KV）；

  - <strong>EP（MoE 专家并行）</strong>：全校 $$256$$ 位专科医生（专家）分别坐在不同诊室（GPU）里，每个 Token 按挂号结果走通道转诊去对应诊室看病再走回来；

  - <strong>PP（流水线并行）</strong>：按<strong>楼层高低</strong>接力（1 号卡只算第 $$1\sim 10$$ 层，算完把中间草稿递给 2 号卡算第 $$11\sim 20$$ 层）。

{% endhint %}

![](assets/s5-01-dist-backprop-moe-lc-1.svg)

*图 11.1　多机多卡 RL 策略更新中的 Sequence Packing 与 5D 并行反向传播全链路*

具体工程实现有四个 RL 独有的核心细节：

1.  <strong>变长轨迹无浪费打包与 Loss Masking</strong>：同一个 Global Batch 里的推理轨迹长度参差不齐（有的 400 tokens，有的 18,000 tokens）。如果简单用 Padding 补齐到最长 18,000 再做矩阵乘，80% 算力会被无效 Pad 吞噬。工程框架（VeRL/slime/Megatron）利用 <strong>FlashAttention Variable-Length（`cu_seqlens`）Sequence Packing</strong> 将多条样本头尾拼接成接近均匀负载的超长条带，同时保留与序列一一对应的浮点掩码 $$m_t \in \{0, 1\}$$（将 Prompt 部分、Padding 部分以及 Agentic 环境返回的 Observation 工具输出部分全部置为 $$0$$，仅模型自身预测词元置为 $$1$$）；

2.  <strong>分块对数概率与交叉熵（Chunked Logprob / CE）避免词表 OOM</strong>：在长序列下，如果直接完整前向产出形状为 $$(B\cdot T, V=151936)$$ 的 FP32 Logits 张量再求损失和反向求导，仅这一张临时表就会暴食数十 GB 显存！实战普遍在最后隐藏层 $$h \in \mathbb{R}^{(B\cdot T)\times d}$$ 上沿序列维按块（如每 1024 或 2048 tokens 一块）循环执行投影矩阵乘 $$h_{\text{chunk}} W_{\text{lm\_head}}^\top \to$$ FP32 算完 PPO/GRPO/KL 局部损失并<strong>立刻局部反传释放该块 Logits 显存</strong>，然后汇总 $$\nabla h$$ 回传给主干 Transformer；

3.  <strong>全局有效 Token 归一化（Global Valid Token Normalization）</strong>：使用 DAPO Token-Mean 或标准分布式损失聚合时，必须先统计<strong>整个分布式训练组所有 Rank 累计的有效掩码总数 $$N_{\text{valid}}^{\text{global}} = \sum_{\text{dp\_ranks}} \sum m_t$$</strong>，然后按各节点局部贡献权重严格缩放本地梯度，防止长轨迹所在的 Rank 与短轨迹 Rank 梯度权重畸变；

4.  <strong>Gradient Accumulation 期间关闭冗余梯度通信（`no_sync`）</strong>：通常一次全局 Policy Step 需要拆成多个 Micro-batch 累加，只有最后一个 Micro-batch 才触发跨机 DP/FSDP 梯度 `ReduceScatter`/`AllReduce`，此前所有步都在本地显存默默累加梯度。

{% hint style="info" %}
**同行评审文献原文摘录：Narayanan et al. (<em>SC</em>, 2021, Megatron-LM 3D 并行)**

<strong>原文摘录：</strong>

> “Different forms of parallelism interact in non-trivial ways... sub-optimal combinations of tensor and pipeline model parallelism can lead to up to $$2\times$$ lower throughput, even with high-bandwidth network links between servers; tensor model parallelism is effective within a node (DGX A100 server) due to its expensive all-reduce communication.”

<strong>核心中文意译：</strong>在千卡并行中，张量并行（TP）每层都要做高昂的 `AllReduce`，因此必须锁死在拥有 NVLink 的单机内部（$$\le 8$$ 卡），跨机则改用流水（PP）、专家（EP）与数据分片（FSDP）——并行形态配错一眼直接腰斩 $$2\times$$ 集群吞吐。

{% endhint %}

## 手滑酿大祸：多 All-Reduce 几次 Loss 为何能把 AdamW 也送进急诊室？

这道题看似是分布式框架代码手滑引发的低级 Bug，实则串联了<strong>计算图微分链、SGD vs AdamW 优化动力学、梯度裁剪、混精度缩放以及 RL 多项损失耦合</strong>五大核心底层原理！我们先用一张图（图 11.2）把“看似无害的一行多余归约”如何在裁剪墙与 $$\epsilon$$ 陷阱里把 AdamW 弄崩溃拍清楚，再给出精确数学账。

![](assets/s5-01-dist-backprop-moe-lc-2.svg)

*图 11.2　“多 All-Reduce 几次 Loss”在 $$W=64$$ 卡集群上绕过 AdamW 伪尺度不变性并酿成灾难的三条路径*

回答时首先必须做出极其关键的场景甄别：<strong>“多 All-Reduce 了几次 Loss”在工程上通常表现为两种不同代码误操作，但本质结果都是给优化器送入了严重畸变或尺度错乱的梯度</strong>。下面按最常见、最致命的错误形式逐层推导。

### 错误定位：对带有计算图的张量 / 梯度多次执行归约（World Size = $$W$$）

在标准 DDP / FSDP / Megatron 训练中，正确的执行逻辑是：<strong>第 $$r$$ 张卡独立计算本地局部损失 $$\ell_r(\theta)$$，直接调用 `loss.backward()`；由通信框架自动在梯度层面执行一次 `AVG`（或 `SUM` 后除以 $$W$$）</strong>，从而得到无偏全局平均梯度：

$$
\bar{g} = \frac{1}{W}\sum_{r=1}^W \nabla_\theta \ell_r(\theta)
$$

假设工程师因为不熟悉框架机制，在 `backward()` 之前对<strong>保留计算图的标量张量 `loss`</strong> 手滑额外执行了 $$k$$ 次可微分的 `dist.all_reduce(loss, op=ReduceOp.SUM)`（或者在梯度钩子中重复触发了 $$k$$ 次 `SUM` 梯度归约）。我们来算一下数学账：

  - <strong>情景一（多做了 $$k$$ 次 `SUM` 归约）</strong>：本地损失经过 1 次带梯度的 `SUM` 后，每张卡拿到的损失变成 $$L_{\text{sum}} = \sum_{j=1}^W \ell_j(\theta)$$；注意在自动微分图里，每个 Rank $$r$$ 反向传播只回传流向本地参数的局部导数（或者如果损失和参数本就跨 Rank 共享，在框架最后那层正统的梯度 `AVG`/`SUM` 再汇总一次），整体等效于<strong>所有有效梯度被硬生生放大了 $$W^k$$ 倍</strong>！例如 $$W=64$$ 卡时多调用 1 次相当于梯度突增 $$64\times$$，多调用 2 次就是 $$4096\times$$！

  - <strong>情景二（对标量 `loss` 误执行 `dist.all_reduce(..., op=ReduceOp.AVG)` 再让 DDP 做梯度平均）</strong>：常见另一种极隐蔽误操作——有人想“提前看看全局均值 Loss”而忘了套 `torch.no_grad()` 或 `.detach()`！假设各 Rank 拥有独立样本 $$\ell_r$$，调用了可微的 `loss = avg(loss_1, ..., loss_W)`：因为 $$\ell_j$$ 属于其他进程的计算图、在当前进程只有常量值而无梯度依赖，当前 Rank $$r$$ 求导只能穿过自己那 $$\frac{1}{W}\ell_r$$ 项得到 $$\frac{1}{W}\nabla\ell_r$$；接着 DDP/FSDP 在梯度上又做一次标准全局平均，最终所有卡得到的有效梯度缩水成了真实值的 $$\mathbf{1/W}$$！

### 深度后果拆解：从 SGD 到 AdamW 到底会坏在哪里？

很多人背八股文时只回答“Adam 具有尺度不变性（Scale Invariance），所以乘以 $$W$$ 没关系”——<strong>这是彻底错误的半瓶水结论！</strong> 请按以下五层剖析真实后果：

1.  <strong>如果是 SGD（直接炸裂或瘫痪）</strong>：SGD 更新 $$\theta \leftarrow \theta - \eta \cdot c \cdot \bar{g}$$，梯度放大 $$W^k$$ 倍完全等价于学习率飙升 $$W^k$$ 倍（瞬间 NaN 发散）；缩水 $$1/W$$ 则训练彻底停滞。

2.  <strong>AdamW 的“伪尺度不变性”四大致命破绽</strong>：

      虽然理论上若在训练第一天就永远固定将纯梯度乘上常数 $$c$$、且 $$\epsilon=0$$、且没有其他约束时，Adam 比率 $$\frac{\hat{m}_t}{\sqrt{\hat{v}_t}} = \frac{c\cdot \hat{m}_t}{\sqrt{c^2 \cdot \hat{v}_t}}$$ 似乎能约去 $$c$$；但在真实大模型 RL 工程中这四个假设<strong>全部破碎</strong>：

      - <strong>破绽 A：全局梯度裁剪（`clip_grad_norm_`）直接把方向和幅度全踩平！</strong> 大模型训练标配在 `step()` 前按全局 $$\ell_2$$ 范数上限 $$\tau=1.0$$ 裁剪梯度。假设在 $$W=64$$ 卡集群上，第 1 步本来真实梯度范数是温柔的 $$\|g_1\| = 0.3$$，第 2 步是陡峭的 $$\|g_2\| = 0.9$$（都未触顶 $$1.0$$，保留了 $$3:1$$ 的精细曲率信息）；一旦多调一次 `SUM` All-Reduce 放大 $$64\times$$，两者瞬间暴涨成 $$19.2$$ 和 $$57.6$$，双双撞上 $$\tau=1.0$$ 天花板被强行削成同样大小！步与步之间原本的轻重缓急信号荡然无存，甚至直接触发 AMP GradScaler 误判 `inf` 跳过更新！

      - <strong>破绽 B：FP16 / BF16 数值溢出与 $$\epsilon$$ 掩盖失效</strong>：放大 $$W^k$$ 倍极易在 BF16/FP16 中间反向激活梯度中直接冲穿动态范围产生 `NaN`；反之若因误用可微 `AVG` 导致梯度缩小为 $$1/W$$（例如精细 RL 策略梯度本来只有 $$g = 10^{-6}$$，除以 $$W=64$$ 后瞬间跌到 $$1.56\times 10^{-8}$$），当尺度接近或小于 Adam 超参 $$\epsilon = 10^{-8}$$ 时，分母 $$\sqrt{v_t} + \epsilon$$ 被常数 $$\epsilon$$ 主导，<strong>尺度不变性瞬间失效，有效步长塌缩成几乎不更新</strong>，与此同时解耦权重衰减 $$-\eta\lambda\theta$$ 丝毫没打折、相对权重猛增，活生生把模型权重持续往 $$0$$ 压缩！

      - <strong>破绽 C：动量统计瞬态失配（若发生在训练中途）</strong>：如果在某个分支（例如偶尔触发长尾或混合某一步）比平时多做了 1 次 All-Reduce，该步分子 $$m_t$$ 陡增 $$W$$ 倍而分母平方根 $$\sqrt{v_t}$$ 还记着前几十步的温和历史尺度，造成该步参数猛烈冲出局部最优谷！

      - <strong>破绽 D：跨损失项与序列长度样本不均衡</strong>：在 RL（PPO/GRPO）中我们通常有多项加权损失 $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{pg}} + \beta \mathcal{L}_{\text{KL}} + \gamma \mathcal{L}_{\text{aux}}$$，或者在部分 Rank 触发条件分支（例如只有某些 Rank 分到的样本触发过长惩罚/MoE Aux）。如果仅对其中某一分支多做了 All-Reduce，多目标权重系数 $$\beta, \gamma$$ 直接错位 $$W$$ 倍，算法彻底跑偏！

3.  <strong>若是纯脱离计算图的监控指标被误操作</strong>：就算只是忘了在日志统计里处理而多次对纯统计变量 `loss.detach()` 做了 All-Reduce，虽然不直接毒害模型权重梯度，却会让整个 Loss 监控面板、KL 熔断阈值看门狗、ProRL 报警器和早停逻辑全部失效（看着 Loss 暴涨百倍或归零，引发工程师误判调参）。

{% hint style="danger" %}
**常见误区**

记住分布式统计与日志打印的黄金铁律：<strong>一切仅用于日志上报、监控绘图与动态采样的统计值（如 `logging_loss`、`mean_kl`），在传入 `dist.all_reduce` 前必须强制调用 `.detach()`（或包裹在 `with torch.no_grad():` 中）！</strong> 且在 FSDP / DeepSpeed 环境下，严禁用户自己手写跨进程梯度缩放后又交由框架重复平均。

{% endhint %}

## 从单卡溢出到吞吐瓶颈：MoE 专家并行的双刃剑效应

当 MoE 模型总参数达到 $$671\text{B}\sim 1.6\text{T}$$（包含数百个局部细粒度专家）时，单张显卡显存根本装不下全部专家，于是必须引入<strong>专家并行（Expert Parallelism, EP）</strong>——将不同编号的专家权重分散放置在不同的 GPU Rank 上，Token 经 Router 选中后通过 `All-to-All`（Dispatch 与 Combine）跨卡发送并取回计算结果。先从图 11.3 直观感受为什么只要少数热门专家出现“路由扎堆”，其余 $$7$$ 张显卡就要原地空转等待最慢的那张卡：

![](assets/s5-01-dist-backprop-moe-lc-3.svg)

*图 11.3　MoE 专家并行（EP=8）在 Zipf 偏态路由下的热点木桶效应（All-to-All 同步栅栏等待）*

EP 对 RL 系统总体吞吐（Tokens/s/GPU）是一把鲜明的双刃剑（表 11.1）：

**表 11.1　MoE 专家并行（EP）对 RL 训练与推理吞吐的双重影响机制**

| 影响维度 | 正向吞吐收益（提升吞吐） | 负向吞吐瓶颈（拉低吞吐） |
| :--- | :--- | :--- |
| 显存与批并发规模 | 单卡仅持有 $$N_E / \text{EP}$$ 比例的专家，极大释放 HBM 空间，使 Rollout 与 Training 都能开出<strong>数倍大的 Batch Size</strong>，显著提升矩阵乘 GEMM 算术强度 | 跨机过大 EP（如 EP64）导致每卡驻留专家过少，单卡局部算力碎片化（Group GEMM 每块矩阵过小），GPU 利用率下滑 |
| Attention vs FFN 解耦 | 支持 <strong>Attention DP + MoE EP</strong>：Decode 阶段不必像 TP 那样每张卡重复存一份或多路频繁 Sync KV，极大降低全局显存与通信冗余 | 每一层 MoE 前后需要<strong>两次全局同步性格极强的 `All-to-All`（Dispatch + Combine）</strong>，在跨机 RDMA 网络延迟下极其刺眼 |
| 动态负载与尾延迟 | 引入 Aux-Loss-Free 动态偏置或冗余热点专家复制（EPLB）后可平滑吃满多卡 | <strong>Load Imbalance Straggler（木桶效应）</strong>：若少数热点专家被路由集中，对应那张卡计算暴涨 $$3\times$$，其余 $$\text{EP}-1$$ 张卡全部原地空转干等！ |
| RL 场景独有冲击 | 结合 <strong>DeepEP + 双微批乒乓（Dual-Batch Overlap）</strong> 与训练端计算重叠后，大 EP 能线性加速千亿级 Rollout 与训练 | 训练阶段<strong>变长序列叠加 Token-Drop 风险</strong>：一旦为了保吞吐设置固定 Capacity Factor 丢弃超额 token，RL 策略梯度出现有偏截断；而关闭 Drop（Dropless Megablocks）在极偏分布下又可能瞬间打爆热点卡显存！ |

{% hint style="success" %}
**和系统与工程的联系**

实战调优 EP 的两条经验法则：

1.  <strong>机内优先（NVLink 边界）vs 跨机谨慎拓展</strong>：单机 8 卡 NVLink 带宽高达 $$900\text{ GB/s}$$，EP=8 通信极快；一旦跨出节点走 $$400\text{ Gbps}$$ 网卡，跨机带宽陡降 $$15\times$$ 以上，必须上 <strong>DeepEP IBGDA + 节点分组限制路由（Node-Limited Routing，如 DeepSeek 限制每 Token 最多路由到不超过 $$M$$ 台物理节点）</strong> 与微批异步重叠，否则跨机 `All-to-All` 会直接吃掉超过 $$40\%$$ 的训练/解码时间；

2.  <strong>RL 训练中首选 Dropless MoE（如 GroupedGEMM）+ 周期性负载监控</strong>：不要像部分早期预训练那样粗暴丢弃溢出的 token（Token Dropping），因为 RL 对关键反思节点（`Wait`/`Check`）的梯度敏感度极高，丢失恰好路由撞车的关键 token 会引入严重偏差。

{% endhint %}

{% hint style="info" %}
**同行评审文献原文摘录：Fedus, Zoph & Shazeer (<em>JMLR</em>, 2022, Switch Transformers)**

<strong>原文摘录：</strong>

> “A capacity factor greater than 1.0 creates additional buffer to accommodate for when tokens are not perfectly balanced across experts. If too many tokens are routed to an expert (referred to later as dropped tokens), computation is skipped...”

<strong>核心中文意译：</strong>预训练 MoE 通过容量因子（Capacity Factor）直接“丢弃并跳过计算”溢出热点专家的 token 以保护步长吞吐；但放到 RL 阶段，丢弃恰好卡在推理解题分水岭的词元等价于让策略梯度出现结构性截断，故 RL 训练普遍需切换至全保留的 Dropless GroupedGEMM 或动态复制热点专家。

{% endhint %}

## 百万上下文不停机：Long Context 并行与 FSDP2 异步重叠术

当 Agentic RL 与长思考 CoT 把上下文推向 $$64\text{k}\sim 256\text{k}$$ 甚至 $$1\text{M}$$ tokens 时，单张 GPU 再也放不下单条样本的 Attention 激活值，必须在常规 <strong>FSDP/DP</strong> 之上叠加入 <strong>Context Parallelism（CP / 上下文序列并行）</strong>。二者分别治理“序列激活空间切分”与“模型参数/优化器空间切分”，其计算—通信重叠机理截然不同。

### 维度一：Context Parallelism 三大并行方案与重叠机制

**表 11.2　超长上下文三大序列并行（CP）机制与计算通信重叠对比**

| 方案 | 切分与通信原理 | 计算—通信重叠能力 | 适用边界与短板 |
| :--- | :--- | :--- | :--- |
| <strong>Ring Attention</strong> | 各 Rank 持有一个长度 $$S/\text{CP}$$ 的 $$Q, K, V$$ 切片；计算局部 Attention 的同时，<strong>在环上通过异步 P2P 把本地 $$K,V$$ 块送给下家并接收上家一块</strong> | <strong>极强（完全双缓冲流水）</strong>：当单块注意力计算时长 $$\ge$$ P2P 传输一块 KV 的时间（长序列极其满足！），通信几乎 100% 掩盖 | 要求 $$S/\text{CP}$$ 足够长以保计算大于通信；若启用<strong>因果掩码（Causal Mask）</strong>，上三角全 0 会造成严重负载不均，必须做 <strong>Zig-Zag / Striped 负载均衡切片</strong>！ |
| <strong>DeepSpeed Ulysses</strong> | 利用两次 `All-to-All`，把“按序列维切分（Seq-Parallel）”瞬间转置为“按 Attention Head 维切分（Head-Parallel）”，本地单卡直接跑完整序列长度的 FlashAttention | <strong>较弱（同步阻塞转置）</strong>：FlashAttention 前后必须完整完成 `All-to-All`，需靠分层异步多微批实现微弱重叠；但总通信量极省（$$O(S/N)$$） | 最大并行度<strong>受限于模型 KV Head 数量</strong>！现代模型多用 GQA（如只有 4 或 8 个 KV Head），此时 Ulysses 上限被卡死在 CP=4/8，无法进一步扩展 |
| <strong>Hybrid USP（混合并行）</strong> | <strong>机内低延迟高带宽层跑 Ulysses，跨机高延层外包 Ring Attention</strong>（如总 CP=16 = 机内 Ulysses 4 $$\times$$ 跨机 Ring 4） | <strong>工业界最优解</strong>：兼顾 Ulysses 低传输总量与 Ring 跨节点流式异步隐藏 | 实现与负载均衡调度逻辑最复杂，需精心设计 Zig-Zag 分块对齐 |

### 维度二：FSDP（FSDP2）的参数并行与通信重叠逻辑

与此同时，负责分片参数、梯度与优化器状态的 <strong>FSDP（Fully Sharded Data Parallel，PyTorch 现代主流为 Per-Parameter DTensor 式的 FSDP2）</strong> 按照精确的交错时间轴把参数通讯藏于前向反向算力中（图 11.4）：

![](assets/s5-01-dist-backprop-moe-lc-4.svg)

*图 11.4　Long-Context 场景下 FSDP 参数预取/梯度归约与 Ring CP 多流并发计算通信重叠时序*

1.  <strong>前向异步预取（Backward/Forward Prefetch Overlap）</strong>：在执行第 $$l$$ 层前向算子前，NCCL 通信流已提前预取好第 $$l+1$$ 层完整参数的 `AllGather`；第 $$l$$ 层算完立刻释放其完整参数片，只留 $$1/\text{FSDP}$$ 切块；

2.  <strong>反向梯度非阻塞归约（ReduceScatter Overlap）</strong>：刚算完第 $$l+1$$ 层的局部梯度，立即向后台通信流丢入该层的 `ReduceScatter`，GPU 计算核心毫不等待直接转身推进第 $$l$$ 层的反向重算和激活导数计算；

3.  <strong>Long Context 与 FSDP 耦合时的特殊调优陷阱</strong>：

      - 当序列非常长（比如单卡切片依然有 $$32\text{k}$$ tokens）时，前向和反向每层 Matrix Multiplication 与 Attention 的纯算力消耗呈平方/线性暴涨，<strong>单层计算时长远远大于参数 `AllGather` 耗时</strong>——这听起来是好事（FSDP 参数通信被轻松彻底掩盖），但千万注意：<strong>如果为了省激活显存全面打开了 Activation Checkpointing，反向传播时每一层又需要重新做一次前向参数 `AllGather`！</strong> 若通信和计算带宽争抢，建议开启 FSDP 的 `reshard_after_forward=False`（对于层数或总参数适中、显存允许的节点保留前向聚合权重直至反向用完）或改用 <strong>Megatron-Core FSDP / Offload 指定层的激活值而非全部重算</strong>。

      - 另外，CP 环形通信流与 FSDP 通信流共享底层 NIC 与 NVLink 总线——如两者并发毫无优先级控制可能发生网卡拥塞反拖慢主算流，现代框架普遍通过不同 CUDA Stream 优先级与分桶阈值（`bucket_cap_mb`）协调带宽。

{% hint style="info" %}
**Agentic RL 场景差异**

在 Agentic RL 中，多轮任务会产生极端跨度的长度分布（例如同一全局 Batch 里既混着 2 步快手查完直接交卷的 $$1.5\text{k}$$ 样本，又躺着 30 轮代码仓库排查的 $$96\text{k}$$ 巨兽）。此时若采用纯统一大 CP（比如所有节点强制捆绑 CP=8），短样本强行切成每秒仅百 token 的碎片反而导致 CP 通信严重无法掩盖；而现代分布式框架支持 <strong>Dynamic Batching / Length-Bucketed CP Routing</strong>：将短序列送往 CP=1 的多 DP 副本并行吞吐，仅将真正超长轨迹路由至启用 CP=8/16 的专用组进行梯度累加后合并反传！

{% endhint %}

{% hint style="info" %}
**同行评审文献原文摘录：Liu et al. (<em>ICLR</em>, 2024, Ring Attention) & Zhao et al. (<em>VLDB</em>, 2023, PyTorch FSDP)**

<strong>原文摘录 1（ICLR 2024，Ring Attention 长序列通信完全重叠）：</strong>

> “We present a novel approach, Ring Attention with Blockwise Transformers (Ring Attention), which leverages blockwise computation of self-attention and feedforward to distribute long sequences across multiple devices while fully overlapping the communication of key-value blocks with the computation of blockwise attention.”

<strong>原文摘录 2（VLDB 2023，PyTorch FSDP 预取消除通讯气泡）：</strong>

> “Thirdly, although parameter sharding design inevitably inserts communications, which might block computations and introduces bubbles during execution, FSDP can squeeze out bubbles using an abundant set of tools to aggressively overlap communication with computation through operation reordering and parameter prefetching.”

<strong>核心中文意译：</strong>一纵（CP 长序列切分）与一横（FSDP2 参数状态切分）均依赖同一底层工程哲学：借由独立 NCCL 通信流提前异步预取下一个计算块或下一层参数，把原本阻塞显卡等待网络的“红绿灯气泡”严丝合缝藏入当前计算周期之后。

{% endhint %}

{% hint style="success" %}
**动手试试：实验 A —— 纯 Python 复现 Multi-All-Reduce 失真与 EP=8 热点木桶效应**

无需 GPU，直接用 20 行标准库复现“多 All-Reduce 几次 Loss”如何抹平 `clip_grad_norm_` 曲率并在 AdamW $$\epsilon$$ 下失效，以及 Zipf 热门专家路由如何令 $$8$$ 卡损失 $$73.1\%$$ 算力：

```python
import random

def check_allreduce_bug(g1=0.3, g2=0.9, tiny_g=1e-6, mult=1.0, clip=1.0, eps=1e-8):
    g1c, g2c = min(g1 * mult, clip), min(g2 * mult, clip)
    tg = tiny_g * mult
    adam_eff = tg / (tg + eps)                                   # 分母 eps 相对权重比: 1.0 代表不受损
    return g1c, g2c, g2c / g1c, adam_eff

for tag, m in [("Normal 1x AVG", 1.0), ("Bug +1 SUM (64x)", 64.0), ("Bug diff AVG (1/64)", 1/64)]:
    a, b, r, eff = check_allreduce_bug(mult=m)
    print(f"{tag:20s} -> clipped=({a:.4f},{b:.4f}) ratio={r:.2f}x | tiny_g Adam={eff*100:.1f}%")

rng = random.Random(123)
zipf_w = [1.0 / ((i + 1) ** 1.35) for i in range(8)]
loads = [0] * 8
for _ in range(2048 * 2):
    loads[rng.choices(range(8), weights=zipf_w, k=1)[0]] += 1
idle_pct = (max(loads) - sum(loads)/8) / max(loads) * 100
print(f"EP=8 Zipf loads={loads} | Barrier wasted GPU cycles={idle_pct:.1f}% ({max(loads)/512:.2f}x straggler)")
```

<strong>代码逐行拆解</strong>：第 3–7 行定量对比全局梯度裁剪墙 `clip=1.0` 与 Adam $$\epsilon=10^{-8}$$ 分母在不同缩放倍率 $$64\times$$ 与 $$1/64\times$$ 下的失效情况；第 13–19 行按重尾幂律分配 4096 次专家访问，计算 8 张卡因等待最繁忙热点而损耗的算力占比。

{% endhint %}

{% hint style="success" %}
**动手试试：实验 B —— Chunked Logprob 分块省显存 + 安全监控规约 + `no_sync` 全局归一化模板**

下面给出大词表长序列 RL 训练器里防 OOM 与防“多 All-Reduce Bug”的三大必抄工程模板：

```python
import contextlib, torch, torch.distributed as dist

def chunked_pg_loss_step(hidden, labels, old_logp, adv, loss_mask, lm_head, global_valid_tokens, chunk=1024):
    # hidden: [T_pack, d] 打包序列末层隐藏态; 按 chunk=1024 切块投影，避免一次性实例化 [T_pack, V] 爆显存!
    total_pg = 0.0
    for h_c, y_c, lp_old_c, a_c, m_c in zip(
        hidden.split(chunk), labels.split(chunk), old_logp.split(chunk), adv.split(chunk), loss_mask.split(chunk)
    ):
        logits_c = lm_head(h_c).float()                           # 关键: 切块且转 FP32 算精确 LogSoftmax
        logp_c = torch.log_softmax(logits_c, dim=-1).gather(-1, y_c.unsqueeze(-1)).squeeze(-1)
        rho = torch.exp(logp_c - lp_old_c)
        pg = -torch.minimum(rho * a_c, rho.clamp(0.8, 1.2) * a_c)
        # 严格按全局跨 DP 有效响应 token 数归一化，严禁此处手动对带梯度的 loss_c 再调用 all_reduce!
        loss_c = (pg * m_c).sum() / global_valid_tokens
        loss_c.backward(retain_graph=True)                            # 算完当块立刻释放 logits_c 几十 GB 显存!
        total_pg += float(loss_c.detach())
    return total_pg

def safe_logging_reduce(loss_val: float, device) -> float:
    metric = torch.tensor(loss_val, device=device)                    # 纯统计标量脱离计算图 (.detach())
    dist.all_reduce(metric, op=dist.ReduceOp.AVG)
    return metric.item()

# 正确梯度累加: 前 k-1 微步挂起 FSDP/DDP 梯度通信，仅最后一步执行一次精确同步
for micro_step in range(grad_accum_steps):
    ctx = model.no_sync() if micro_step < grad_accum_steps - 1 else contextlib.nullcontext()
    with ctx:
        mb = micro_batches[micro_step]
        chunked_pg_loss_step(
            mb.hidden, mb.labels, mb.old_logp, mb.adv, mb.mask,
            lm_head=model.lm_head, global_valid_tokens=global_valid_toks,
        )
optimizer.step(); optimizer.zero_grad()
```

<strong>代码逐行拆解</strong>：第 6–15 行展示“Chunked Cross-Entropy / Logprob”的威力：即便整条打包序列长达 $$65{,}536$$ tokens，循环内部每步只在显存里实例化 `1024 x 151936` 的局部 `logits_c`，算完局部 `loss_c.backward()` 就释放；第 14 行按预先跨卡同步好的纯标量常数 `global_valid_tokens` 归一化，第 19–21 行则强制要求任何用于看门狗和日志面板的 `all_reduce` 都必须完全脱离反向计算图。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：Chunked Logits 显存降幅、Multi-All-Reduce 数值崩溃与 EP=8 木桶实测**

针对长度 $$T_{\text{pack}} = 65{,}536$$、Qwen 词表 $$V = 151{,}936$$ 的单步打包训练，结合上面实验 A 的 $$W=64$$ 卡归约误操作与 $$\text{EP}=8$$ 负载木桶脚本，实测结果如下：

  - <strong>实验一（全量 Logits vs `chunk=1024` 分块显存峰值）</strong>：一次性产出 $$(65{,}536 \times 151{,}936)$$ 的 BF16 Logits 张量就高达 <strong>$$\mathbf{18.55\text{ GB}}$$</strong>（若转 FP32 更高达 <strong>$$\mathbf{37.10\text{ GB}}$$</strong>！），还没算反向缓存就把卡打爆；改为 `chunk=1024` 分块后，单块 Logits 峰值锐减至 <strong>$$\mathbf{0.29\text{ GB}}$$</strong>（BF16）——<strong>整整降低 $$\mathbf{64.0\times}$$ 峰值显存</strong>，且计算精度一丝不减！

  - <strong>实验二（$$W=64$$ 卡集群下“多 All-Reduce Loss”有效梯度与 Adam 失真实测）</strong>：

    1.  <strong>标准基线（框架自动做 1 次梯度 AVG）</strong>：两步梯度范数稳居 `(0.3000, 0.9000)`，精确维持 <strong>$$\mathbf{3.00\times}$$</strong> 相对步幅比；即便遇到 $$10^{-6}$$ 微弱 RL 策略梯度，Adam 有效更新效率仍保持 <strong>$$\mathbf{99.0\%}$$</strong>；

    2.  <strong>手滑多做 1 次带梯度 `SUM`（放大 $$64\times$$）</strong>：梯度突增为 $$19.2$$ 与 $$57.6$$，双双被 `clip_grad_norm_=1.0` 裁剪成 `(1.0000, 1.0000)`，两步曲率比彻底压平为 <strong>$$\mathbf{1.00\times}$$</strong>！（若连错两次则是 $$4096\times$$ 直接击穿 BF16 上界引发 `NaN`）；

    3.  <strong>误对带计算图 `loss` 调用 `ReduceOp.AVG` 再叠 DDP 平均（缩水 $$1/64$$）</strong>：虽然方向比例仍在，但 $$10^{-6}$$ 的精细策略梯度瞬间跌成 $$1.56\times 10^{-8}$$，在 $$\epsilon=10^{-8}$$ 分母主导下 Adam 有效更新倍率骤降至 <strong>$$\mathbf{61.0\%}$$</strong>，与此同时解耦 Weight Decay 丝毫未降，模型权重被悄无声息拖向零点。

  - <strong>实验三（EP=8 均匀路由 vs Zipf 热点木桶阻滞实测）</strong>：均载 512 tokens 下，均匀路由最慢卡仅 530 tokens（同步等待浪费 <strong>$$\mathbf{3.4\%}$$</strong>）；而在偏态 Zipf 分布（`[1905, 759, 450, 317, 214, 177, 155, 119]`）下，热点 Rank 0 积压高达 <strong>1,905 tokens（$$\mathbf{3.72\times}$$ 满载）</strong>，拖累整机群在每个 All-to-All 栅栏上白白空转损失 <strong>$$\mathbf{73.1\%}$$</strong> 有效 GPU 算力！这也印证了工程中启用 DeepEP 双微批乒乓与 Aux-Loss-Free 均衡偏置的必要性。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 11 章 $$\to$$ 项目二 `stage3`）**

本章点亮 `projects/infra_async_engine/stage3_parallel_determinism.py` 的前半段核心逻辑：用 <strong>8-Rank LPT 启发式均衡打包</strong>将分布式反向障碍空转率从 `41.9%` 压降至 `1.7%`，并用可微分 `Multi-All-Reduce (+SUM / +AVG)` 故障注入函数定量验证梯度缩放错配如何令全局梯度裁剪失效。可立即执行或待第 12 章补完固定二叉树核后一并运行。

{% endhint %}

{% hint style="info" %}
**本章小结**

  - I7：多机多卡 RL 反向依赖 <strong>Sequence Packing（变长紧凑无填充）+ Token Loss Mask + Chunked CE（防大词表显存炸裂）</strong>，并在 TP/CP/EP/PP/FSDP 五维网络拓扑上按最后 Micro-step 触发高精度梯度聚合。

  - A9：不小心对带计算图的 Loss 多 All-Reduce 几次会导致梯度按集群卡数 $$W^k$$ 暴涨（`SUM`）或被误缩放为 $$1/W$$（可微 `AVG`）。在真实工程中，因为存在全局 `clip_grad_norm_` 方向裁平、混合精度上溢、$$\epsilon$$ 掩盖、解耦 Weight Decay 比例失真以及多目标权重错位，<strong>AdamW 同样会严重崩溃，绝不能指望“Adam 尺度不变性”兜底</strong>！

  - I10：MoE EP 通过分摊巨量专家显著撑大 Batch Size 并支持 Attention DP 解耦，但也引入高频同步 `All-to-All` 通信与专家热点木桶效应；需依靠机内 NVLink、DeepEP 乒乓重叠与 Dropless 路由平稳吞吐。

  - I11：Long Context 通过 CP（Ring 异步藏通信、Ulysses 少通信量、混合 USP 取长补短）拆解长序列激活压力，同时与 FSDP2 的分层预取 `AllGather` 与反向 `ReduceScatter` 协同交错掩盖通信代价。

{% endhint %}

## 思考题与追问

1.  <strong>【I7 原题】</strong> 多机多卡 RL 训练时是如何实现反向传播的？与普通预训练相比多了哪些必须处理的细节？

2.  <strong>【A9 原题】</strong> 在 LLM 训练时，如果不小心多 All-Reduce 了几次 Loss，会发生什么？为什么说“Adam 有自适应方差归一化所以不影响”是极其危险的误解？

3.  <strong>【I10 原题】</strong> MoE 的 EP 对系统吞吐量（Throughput）有什么正反两方面影响？在 RL 场景中如何调优？

4.  <strong>【I11 原题】</strong> Long Context 场景下的 compute-communication overlap 和 FSDP 各自的 parallelism 是如何配合工作的？

## 参考答案、Agentic 对比与追问延伸

1.  <strong>I7 解答</strong>：通过变长 `Sequence Packing` 拼接高离散长度序列、绑定精确 $$0/1$$ `loss_mask`、在末层以 Chunked Cross-Entropy 分块算完 FP32 对数概率并局部反传避免 $$BT\times V$$ OOM，再沿着 TP/CP/EP/PP/FSDP 逆序传播与归约梯度（且仅在最后 Micro-step 解除 `no_sync` 执行全局平均梯度归约）。相比预训练，RL 额外要求全局有效响应 token 归一化、严格剔除 Prompt/Obs 梯度，以及支持 MoE Keep Routing 前向钩子的反向传递。

      <strong>Agentic 差异</strong>：Agentic 多轮序列中必须按 Turn 交错掩码（User/Tool 环境返回置 $$0$$，仅 Assistant 思考与工具调用生成段置 $$1$$），且多采用长度分桶（Length-Bucket）调度动态选择 CP 大小避免短轨迹空转。

2.  <strong>A9 解答</strong>：多执行 $$k$$ 次可微 `SUM` 会令梯度陡增 $$W^k$$ 倍，而误用可微 `AVG` 则导致梯度缩水 $$1/W$$。即便优化器是 AdamW，也会通过五条渠道产生剧烈破坏：（1）触发 `clip_grad_norm_` 后梯度矢量被高频截死、破坏步间真实相对强度并极易令 BF16/FP16 中间张量溢出；（2）缩小时梯度跌落到 $$\epsilon$$ 量级导致自适应步长退化失真，Weight Decay 与有效更新比例严重失衡；（3）若非全步骤恒定发生（如分支漏调）会引发一阶/二阶矩瞬态失配冲出优化谷；（4）如果多目标损失（如 Policy vs KL vs Aux Loss）并非等比例同时多归约，各子目标的正则化权重关系直接崩溃；（5）RL 中序列长度不均时进一步扭曲加权分母。

      <strong>追问延伸</strong>：如果多 All-Reduce 的只是一个用于 `wandb` 打点的 `.detach()` 后标量变量，模型参数会受影响吗？——模型梯度不会错，但会误导工程师和基于 Loss/KL 的自动监控熔断脚本（如触发错误的 ProRL Reset 或早停）。

3.  <strong>I10 解答</strong>：EP 正向大幅降低了单卡专家参数与优化器占用，腾出显存让 Batch Size 翻倍并允许 Attention 采用不复制 KV 的纯 DP；负向则引入逐层双次全局 `All-to-All` 通信、对网络跨机带宽极为敏感，且极易因少数热点专家过载引发全集群 $$\text{EP}-1$$ 卡等待单卡的负载均衡长尾（以及开启 Token Drop 时破坏 RL 关键反思分叉梯度）。工程调优首选机内高带宽优先配置、DeepEP 异步双微批乒乓掩盖以及 Dropless GroupedGEMM。

4.  <strong>I11 解答</strong>：CP 沿<strong>序列长度维</strong>并行（Ring Attention 借助异步 P2P 环将 KV/梯度通信完全藏在 FlashAttention 分块计算之下，配以 Zig-Zag 解决因果上三角不均；Ulysses 通过双 `All-to-All` 转置成 Head 并行、受限于 KV Head 数量；Hybrid USP 二者兼取），FSDP2 沿<strong>模型参数与状态维</strong>并行（在前向流算第 $$l$$ 层时异步预取第 $$l+1$$ 层参数 `AllGather`，反向算完梯度立刻非阻塞发出 `ReduceScatter`）。两者正交协作，但在超长上下文与激活重算并存时要注意合理管理显存以防重算期间两次 `AllGather` 争抢网卡带宽。

## 延伸阅读

  - <strong>[Peer-Reviewed · 大规模 3D 并行基石]</strong> Narayanan, D., Shoeybi, M., Casper, J., et al. <em>Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM</em>. SC, 2021.

  - <strong>[Peer-Reviewed · 专家并行与 Drop 风险]</strong> Fedus, W., Zoph, B., & Shazeer, N. <em>Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</em>. JMLR, 2022.

  - <strong>[Peer-Reviewed · Varlen 打包基础]</strong> Dao, T., et al. <em>FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</em>. NeurIPS, 2022.

  - <strong>[Peer-Reviewed · FSDP 通信重叠]</strong> Zhao, Y., Gu, A., Varma, R., et al. <em>PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel</em>. VLDB, 2023.

  - <strong>[序列并转置先驱]</strong> Jacobs, S. A., et al. <em>DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models</em>. arXiv:2309.14509, 2023.

  - <strong>[Peer-Reviewed · 环形长序列]</strong> Liu, H., Zaharia, M., & Abbeel, P. <em>Ring Attention with Blockwise Transformers for Near-Infinite Context</em>. ICLR, 2024.

  - <strong>[开源工程 · PyTorch DTensor FSDP2]</strong> PyTorch Team. <em>PyTorch FSDP2: Per-Parameter DTensor Sharding and Prefetch Overlap</em>. 2024–2025.

  - <strong>[开源工程 · 异步宽 EP]</strong> DeepSeek-AI. <em>DeepEP: High-Throughput All-to-All Communication Library for MoE</em>. 2025.
