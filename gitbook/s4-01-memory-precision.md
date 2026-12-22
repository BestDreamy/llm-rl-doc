# 显存建模、Offload 与低精度训推（INT8 / FP8）

{% hint style="info" %}
**本课目标**

  - 建立 GRPO 与 PPO 在训练阶段显存构成的精确字节级核算模型，彻底理清不同部署模式下显存里到底有“几个模型”；

  - 定量计算启用 CPU Offload（ZeRO-Offload / Parameter Sleep / KV Swap）后可节省的显存比例，并权衡 PCIe 带宽与异步隐藏开销；

  - 从位宽与数值动态范围出发深度对比 INT8 与 FP8（E4M3 / E5M2），明确训练与推理各环节的最优精度选型及量化引起的 RL 分布漂移。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基石 · 2019–2021]</strong> 混精度 AdamW 与 <strong>ZeRO-Offload</strong>（Rajbhandari et al., 2021）确立 $$16\Psi$$ 静态显存公式及“优化器卸载至 Host DRAM”范式；

  - <strong>[早期推理量化 · 2022–2023]</strong> <strong>INT8 SmoothQuant / GPTQ</strong>（2022）借助离线平滑校准集应对线性网格离群值问题；

  - <strong>[FP8 工业里程碑 · 2022–2024.12]</strong> NVIDIA FP8 E4M3/E5M2 规范（2022）与 <strong>DeepSeek-V3 Fine-Grained Tile FP8</strong>（2024.12）落地零校准在线块级低精度训推；

  - <strong>[前沿共卡系统 · 2025–2026]</strong> <strong>VeRL 3D HybridEngine / SGLang `sleep(level=1/2)` + CUDA IPC</strong> 实现物理显存分时零冗余共享，以及 Agentic <strong>HiCache</strong> 多级 KV 卸载。

{% endhint %}

很多初学者第一次在单台 8$$\times$$80GB GPU（总计 640GB 显存）机器上启动 72B 大模型的 PPO 或 GRPO 脚本时，都会怀疑自己是不是数学算错了：“模型文件在硬盘上明明只占 144GB，为什么 640GB 显存刚开跑就当场 OOM 爆掉？”答案藏在大模型混精度训练的“16 倍显存黑洞”与 RL 独有的多角色共存账本里。

站在 Infra 视角，决定 RL 训练成本与可训模型规模的两块硬骨头正是 <strong>高带宽显存（HBM）容量</strong> 与 <strong>低精度（INT8 vs FP8）算力效率</strong>。本章手把手教你用一页纸算清每一 GB 显存的去向。

## 显存精算：70B 大模型做 GRPO 到底塞进了几套参数？Offload 能省多少？

回答“GRPO 训练时显存里有几个模型”，必须先明确系统部署拓扑（<strong>分离式 Disaggregated</strong> vs <strong>共卡分时复用 Colocated</strong>）以及算法配置（<strong>是否开启 KL 惩罚 $$\beta > 0$$</strong>）。下面以参数量为 $$\Psi$$（例如 Dense 70B 对应 $$\Psi = 70\times 10^9$$，MoE 模型按总参数量计静态权重）为基准进行严格核算。

### 常规混精度训练单个模型需要多少显存？

采用标准的 BF16 + FP32 混精度 AdamW 优化器训练一个参数量为 $$\Psi$$ 的完整模型，其<strong>静态显存</strong>由四部分构成：

  - <strong>BF16 模型权重（Parameters）</strong>：$$2\Psi$$ 字节；

  - <strong>BF16 梯度（Gradients）</strong>：$$2\Psi$$ 字节；

  - <strong>FP32 主权重备份（Master Weights）</strong>：$$4\Psi$$ 字节；

  - <strong>FP32 Adam 优化器状态（Momentum $$m$$ + Variance $$v$$）</strong>：$$4\Psi + 4\Psi = 8\Psi$$ 字节。

四者相加恰好是经典的 <strong>$$16\Psi$$ 字节</strong>（若使用 FP32 梯度累加缓冲区则达到 $$18\Psi$$ 字节）。如果模型仅仅用于纯前向推理（如 Reference 模型或 Rollout 推理引擎），不需要梯度和优化器状态，仅占用 <strong>$$2\Psi$$（BF16）或 $$1\Psi$$（FP8）</strong>。

{% hint style="warning" %}
**直觉解码：为什么训 1 个 70B 模型要准备 16 份字节？（速算口诀：`1B * 1 byte` $$\approx$$ `1 GB`）**

先把单位换成口算神技：<strong>1B（十亿）参数每占 1 个字节，就是约 1 GB 显存</strong>。那 72B 模型明明只要 $$2\times 72 = 144\text{ GB}$$（BF16），为啥训练要乘以 $$16$$？

  - <strong>为什么非要留一份 4 字节 FP32 主权重（$$4\Psi$$），不能只用 BF16 权重直接加减吗？</strong> 带一个数字进来看就秒懂：BF16 虽然数值范围大，但小数有效精度只有 7 个 bit，在 $$1.000$$ 附近相邻两个可表示数字之间隔着约 $$\mathbf{0.008}$$ 的“台阶”！而 RL 学习率极低（$$10^{-6}$$），某步算出来的权重更新量可能只有 $$\Delta w = -0.000003$$。如果直接在 BF16 上算 `1.0 - 0.000003`，结果会被直接四舍五入截断回 `1.0`——<strong>参数原地冻死，训一万年都纹丝不动！</strong> 必须拿 4 字节 FP32 主账本一分一厘地把微小进步攒起来，攒够了再刷回 BF16；

  - <strong>Adam 凭啥吞掉 $$8\Psi$$？</strong> 它不仅要给每一个参数记一本 4 字节的“历史平均冲锋方向账”（一阶矩 $$m$$），还要再记一本 4 字节的“历史剧烈抖动幅度账”（二阶矩 $$v$$），好让每颗参数拥有独立稳健的步长。加在一起 $$2+2+4+4+4 = \mathbf{16\Psi}$$ 字节，72B 单份训练瞬间变成恐怖的 $$1152\text{ GB}$$！

{% endhint %}

{% hint style="info" %}
**同行评审文献原文摘录：Micikevicius et al. (<em>ICLR</em>, 2018), Rajbhandari et al. (<em>SC</em>, 2020) & Ren et al. (<em>USENIX ATC</em>, 2021)**

<strong>原文摘录 1（ICLR 2018，混合精度 FP32 主权重必要性）：</strong>

> “In order to match the accuracy of the FP32 networks, an FP32 master copy of weights is maintained and updated with the weight gradient during the optimizer step... updating FP16 weights results in 80% relative accuracy loss.”

<strong>原文摘录 2（SC 2020，ZeRO $$16\Psi$$ 静态显存定式与 ATC 2021 ZeRO-Offload 卸载范式）：</strong>

> “Mixed precision training of a model with $$\Psi$$ parameters using Adam requires enough memory to hold an fp16 copy of the parameters and the gradients... In total, this results in $$2\Psi + 2\Psi + K\Psi = 16\Psi$$ bytes of memory requirement.”
>
> “ZeRO-Offload changes the large model training landscape by making large model training accessible to nearly everyone. It can train models with over 13 billion parameters on a single GPU, a 10x increase in size... by offloading data and compute to CPU.”

<strong>核心中文意译：</strong>三篇经系统与机器学习顶会同行评审的基石工作先后确立了现代大模型训练的物理底座：不留 FP32 主权重拷贝直接在低精度上更新会导致多达 $$80\%$$ 的相对精度崩塌；标准混合精度 Adam 需要 $$2\Psi+2\Psi+12\Psi=16\Psi$$ 字节；而将暂不参算的优化器数据与更新迁往 CPU 内存，即可将单卡可训规模骤然拓宽 $$10\times$$。

{% endhint %}

### 不考虑 CPU Offload 时，GRPO 显存里有几个模型？

对比早期的 PPO，GRPO 首先彻底砍掉了 $$\mathbf{16\Psi}$$ 的独立可训练 Critic（Value）模型，又在 RLVR 场景中以确定性规则验证器替代了 $$\mathbf{2\Psi}$$ 的独立 Reward Model。此时，围绕 GRPO 生命周期的核心角色只剩下三个：<strong>Actor（策略训练模型）</strong>、<strong>Reference（参考模型）</strong> 与 <strong>Rollout（推理采样引擎）</strong>。根据工程架构成熟度不同，显存中实际同时驻留的模型副本数分为三种典型情形（图 9.1）：

![](assets/s4-01-memory-precision-1.svg)

*图 9.1　PPO 与四种工程配置下的 GRPO 静态模型显存倍率对比（不含激活值与 KV Cache）*

1.  <strong>情景 A：朴素共卡、开启 KL、未做显存共享</strong>：显存里同时驻留 <strong>3 个模型</strong>（$$20\Psi$$ 静态显存）：

    $$
M_{\text{static}}^{(A)} = \underbrace{16\Psi}_{\text{Actor (含状态)}} + \underbrace{2\Psi}_{\text{Reference}} + \underbrace{2\Psi}_{\text{Rollout 独立推理实例}} = 20\Psi\text{ Bytes}
$$

      （若用梯度 FP32 累加缓冲则为 $$22\Psi$$；如果训练侧自己兼做推理而不起单独进程，也可视为 2 个完整模型但须额外承担生成期 KV Cache）。

2.  <strong>情景 B：现代共卡复用引擎（如 VeRL HybridEngine / SGLang Memory Saver + CUDA IPC）</strong>：利用推理引擎与 FSDP/Megatron <strong>分时共享同一份物理显存指针</strong>（Rollout 结束后通过 `sleep(level=1/2)` 或释放推理分片缓冲），此时 Rollout 与 Actor <strong>逻辑上是 2 个不同并行形态的模型、物理显存只占 1 份</strong>；若开启 KL，显存常驻本质为 <strong>2 份权重 + 1 份训练状态（$$18\Psi$$）</strong>。

3.  <strong>情景 C：去 KL 优化（如 DAPO / GSPO）+ 共享显存共卡 / 训推分离训练节点</strong>：彻底移除 Reference 模型后，训练阶段物理显存里严格只有 <strong>1 个模型（Actor，$$16\Psi$$）</strong>！而若是 <strong>LoRA GRPO</strong>，优化器与梯度仅针对可训练低秩矩阵 $$\Psi_{\text{lora}} \ll \Psi$$，静态权重总开销更可压低至 $$2\Psi + 16\Psi_{\text{lora}} \approx 2.2\Psi$$。

{% hint style="warning" %}
**关键点**

千万别漏算<strong>动态显存</strong>！即使把静态模型缩减到 1 个 Actor（$$16\Psi$$），RL 还有两项极易爆显存的动态项：

  - <strong>Rollout 阶段</strong>：批量 $$B_{\text{rollout}}$$ 条长达 $$16\text{k}\sim 64\text{k}$$ 序列的 <strong>KV Cache</strong>；

  - <strong>Training 阶段</strong>：计算序列 Logprob 与反向传播时全序列的 <strong>Activations（中间激活）以及输出层巨大的 $$(B\cdot T)\times V$$ Logits 缓冲</strong>（词汇表 $$V=151\text{k}$$ 时单个单步 Logits 若不分块即高达数 GB！）。

{% endhint %}

### 考虑 CPU Offload 时，到底能省多少显存？

先通过图 9.2 直观俯瞰单张 80 GB H100 在共卡（Colocated）部署下的“分时借显存”时间轴：把暂时不干活的 AdamW 优化器状态和休眠 KV 暂存进高达 1.5 TB 的主机内存，才能把珍贵的 HBM 腾给当下真正急需的模块。

![](assets/s4-01-memory-precision-2.svg)

*图 9.2　Colocated 共享指针与 CPU Offload 协同压榨单卡 80GB HBM 的分时显存调度流水*

<strong>CPU Offload（包括 ZeRO-Offload / FSDP2 CPU Offload / 推理引擎 Sleep-to-CPU）</strong> 利用训练前向、反向与推理之间的时间错位，将当下不参与计算的张量动态迁移至主机大内存（Host DRAM）：

1.  <strong>优化器状态 + 梯度 Offload（ZeRO-Offload 形态）</strong>：把占据大头的 <strong>$$12\Psi\sim 14\Psi$$</strong>（FP32 Master Weights + Adam $$m, v$$，外加可选部分梯度）搬去 CPU RAM，GPU 上只在必要时留下当前活跃层的参数；

2.  <strong>Reference 模型 Offload / 按需逐层流式加载</strong>：Ref 仅需在前向算一次 `logp_ref` 时用到，且与 Actor 反向完全错开，故可平时 100% 沉睡于 CPU（省下 GPU 上完整的 $$2\Psi$$）；

3.  <strong>Rollout/Actor 分时参数与 KV Offload（Colocated Sleep/Wake）</strong>：进入训练期前，将 vLLM/SGLang 权重与 KV Cache 卸载或释放；进入采样期前，将训练激活及优化器稳居 CPU，为长序列大并发生成腾出海量纯净 KV 空间。

<strong>定量算一笔账（以 Qwen2.5-72B Dense 模型 $$\Psi = 72\text{B}$$、单机 8 卡 H100-80GB、开启 KL 惩罚为例）</strong>：

  - <strong>无 Offload（朴素 $$20\Psi$$）</strong>：总静态显存 $$= 20 \times 72\text{ GB} = \mathbf{1440\text{ GB}}$$，均摊到 8 张卡上为 <strong>$$\mathbf{180\text{ GB/卡}}$$</strong> —— 远超 80 GB 红线，<strong>根本无法单机启动！</strong>（即便启用最紧致的参重复用也要 $$18\times 72 / 8 = 162\text{ GB/卡}$$）。

  - <strong>全量 CPU Offload 静态降幅</strong>：若将 Actor 的 $$14\Psi$$（Master + Adam + Grad，或至少 $$12\Psi$$ Optimizer/Master）与 Reference 的 $$2\Psi$$ 全量卸载至主机 1.5 TB 内存，GPU 常驻模型静态占用锐减为<strong>仅正在计算的 Actor BF16 权重 $$2\Psi$$（甚至按 FSDP 分层预取仅保留少数活跃层！）</strong>。此时单卡静态模型权重下降到 $$2 \times 72 / 8 = \mathbf{18\text{ GB/卡}}$$（相比 $$180\text{ GB/卡}$$ 骤降 <strong>90% 静态模型显存</strong>；即便在单卡训练需同时留存 BF16 参数与瞬时梯度 $$4\Psi$$ 的保守配置下，也足足节省了 <strong>$$75\%\sim 85\%$$ 静态显存</strong>！），余下 $$60\text{ GB/卡}$$ 全部留给长文本激活值与大并发 KV Cache，完美实现单机 8 卡跑通 72B GRPO！

{% hint style="success" %}
**和系统与工程的联系**

CPU Offload 并非免费的午餐，它的物理上限卡在 <strong>PCIe 双向带宽</strong>与 <strong>CPU 端 Adam 更新吞吐</strong>上：PCIe 5.0 x16 单卡理论单向带宽约 $$64\text{ GB/s}$$（PCIe 4.0 仅 $$32\text{ GB/s}$$）。卸载与回传一次 72B 模型状态若全靠单向拷贝耗时达数十秒。因此工业级框架（VeRL、DeepSpeed）通常采取 <strong>Grad-Accumulation 周期内隐藏拷贝（只在多个 micro-step 累计完毕做 optimizer step 时触发一次 CPU 更新）</strong> 与 <strong>Pinned Memory + 双流异步 DMA 预取</strong>；而一旦拥有多机富余 GPU 节点，往往宁可选择少做甚至不做 Offload 来换取最高 MFU。

{% endhint %}

{% hint style="info" %}
**Agentic RL 场景差异**

在 Agentic RL 的长程多轮对话场景中，单条样本长度动辄 $$32\text{k}\sim 128\text{k}$$ tokens，<strong>Rollout KV Cache 与训练阶段 Activation 的显存占比常常反超模型权重本身</strong>！一方面，当某个沙盒工具（如浏览器交互或大型容器构建）阻塞 15 秒时，如果把该请求对应的数 GB KV Cache 继续锁死在 HBM 中会直接饿死同机并发，此时 SGLang <strong>HiCache / CPU KV Offloading</strong> 将空闲轮次的 KV 暂存到 Host DRAM 能省下惊人的动态 HBM；另一方面，训练长序列时必须开启 <strong>Chunked Cross-Entropy（分块计算 Logprobs）</strong>、<strong>Sequence Parallelism（Ulysses/CP）</strong> 与 <strong>Activation Offload</strong>，否则仅 $$(B\cdot T)\times V$$ 的 logits 矩阵就能瞬间 OOM。

{% endhint %}

## 位宽的艺术：为什么训推都在放弃 INT8 拥抱 FP8？

在大规模 LLM RL 中，计算精度既关乎吞吐（Tensor Core 算力翻倍、KV 与通信减半），也直接决定我们在第 7 章（第 7.1节）讨论过的“训推数值一致性”边界。

{% hint style="warning" %}
**直觉解码：“等距木尺” INT8 vs “自带显微镜的科学记数法” FP8**

同为 8 个二进制位（体积都只有 BF16 的一半），两者面对大模型数据时脾气天差地别：

  - <strong>INT8 是“全长死等分木尺”</strong>：把整把尺子均匀刻成 $$[-127, +127]$$ 共 $$255$$ 格。偏偏大模型某些激活通道喜欢出现个别人立鸡群的“离群巨兽”（平时数字都在 $$0.3$$ 以内精细摆动，突然冒出一个 $$+100$$）。为了把 $$+100$$ 量进木尺，刻度只能放大成每格 $$0.79$$——结果所有 $$<0.4$$ 的正常细节全部一刀砍成 $$0$$！

  - <strong>FP8 是“靠近 0 点自带显微镜的科学记数法”</strong>：抽出 4–5 个比特专管“小数点左右挪几位（指数 Exponent）”。数很小的时候自动切高倍放大镜贴在 $$0$$ 附近精细划分，数很大时自动缩远镜头保住全貌——恰好严丝合缝贴合神经网络“绝大多数权重挤在 $$0$$ 附近、少数大值散在两侧”的钟形分布！其中 `E4M3` 最大涵盖 $$\pm 448$$、细节精度高，专职前向推理；`E5M2` 把指数放宽到 5 bit（最大涵盖 $$\pm 57344$$），专门兜住反向传播时可能跨 8 个数量级剧烈起伏的梯度！

{% endhint %}

### 数值表达能力本质：INT8 vs FP8（E4M3 / E5M2）

两者同为 <strong>8 bit 存储（显存带宽减半为 BF16 的 50%）</strong>，但内部比特分配与表示网格截然不同（图 9.3 与表 9.1）：

![](assets/s4-01-memory-precision-3.svg)

*图 9.3　INT8 与 FP8（E4M3 / E5M2）编码位宽及数值动态范围特性对比*

**表 9.1　INT8 与 FP8 量化特性及 RL 场景适用性全景对比**

| 对比维度 | INT8（W8A8 / W8A16） | FP8（E4M3 / E5M2） |
| :--- | :--- | :--- |
| 量化网格形态 | 均匀整数线性网格（步长固定） | 浮点对数非均匀网格（靠近 $$0$$ 极其稠密，大数区间变疏） |
| 对 LLM 离群值耐受度 | 差。少数 $$100\times$$ 通道级 Outlier 会撑爆全局 Scale，必须先做 SmoothQuant 等离线平滑迁移 | 极佳。4 bit 指数提供广阔动态范围，配合细粒度分块缩放（$$1\times 128$$ 激活 / $$128\times 128$$ 权重）几乎无损 |
| 纯推理离线/在线成本 | <strong>W8A8</strong> 往往需要校准集统计 SmoothQuant/GPTQ，不适合在线快速热更新 | 天然支持<strong>纯在线（Online / Dynamic）分块缩放</strong>，RL 权重刚一更新即可毫秒级直接 FP8 量化上线！ |
| 反向训练适用性 | 极差（无法适应反向梯度跨越 $$10^{-7}\sim 10^{2}$$ 的剧烈跨尺度分布） | 成熟（前向 E4M3 + 反向梯度 E5M2，已被 DeepSeek-V3/V4 与 H100/B200 广泛验证） |
| 硬件架构代际依赖 | Turing/Ampere（A100）至 Hopper 均原生加速 INT8 Tensor Core | <strong>需 Ada/Hopper（H100/H800/H200）及 Blackwell</strong> 才具备硬件原生 FP8 Tensor Core |
| 对 RL 训推一致性冲击 | 较严重（尤其 W4A16/INT8 易引发 MoE 路由大量翻转，KL 漂移大） | <strong>显著温和</strong>（尤其与训练同启用块级 FP8 时，两引擎精度落差极小） |

{% hint style="info" %}
**同行评审文献原文摘录：Dettmers et al. (<em>NeurIPS</em>, 2022) & Xiao et al. (<em>ICML</em>, 2023)**

<strong>原文摘录 1（NeurIPS 2022，LLM.int8() 离群值爆发尺度定律）：</strong>

> “...mixed-precision decomposition scheme, which isolates the outlier feature dimensions into a 16-bit matrix multiplication while still more than 99.9% of values are multiplied in 8-bit... once systematic outliers occur at a scale of 6.7B parameters, regular quantization methods fail, while LLM.int8() maintains 16-bit accuracy.”

<strong>原文摘录 2（ICML 2023，SmoothQuant 离线平滑校准动机）：</strong>

> “The scale of outliers in activations is $$\sim$$100$$\times$$ larger than most activation values... SmoothQuant smooths the activation outliers by offline migrating the quantization difficulty from activations to weights with a mathematically equivalent transformation.”

<strong>核心中文意译：</strong>一旦语言模型参数跨过 $$6.7\text{B}$$ 门槛，少量激活特征通道会系统性浮现高达正常信号 $$\sim 100\times$$ 的尖峰离群值（Outlier），令传统均匀整数量化（INT8）全面瘫痪；要么借助混精度拆解或离线校准集迁移难度（难以适应 RL 权重步步刷新），要么转向拥有指数浮点的分块 `FP8` 在线量化彻底化解动态范围瓶颈。

{% endhint %}

### 工业界实战：训推各自到底用什么精度？

结合硬件平台与 RL 特殊性，当前（2025–2026）大模型 RL 的标准精度栈高度清晰：

1.  <strong>训练阶段（Actor Forward / Backward）</strong>：

      - <strong>A100 / 通用稳健基准（Dense 7B–72B 及多数中小规模集群）</strong>：<strong>BF16 混合精度</strong>（线性层 GEMM 在 BF16，累加在 FP32，Master Weights 与 AdamW 状态保持 FP32）；

      - <strong>H100 / H200 / B200 超大规模或千亿 MoE（如 DeepSeek 路线）</strong>：<strong>Fine-grained FP8 混合精度训练</strong>（激活与权重执行 $$1\times 128$$ / $$128\times 128$$ tile 级 E4M3 量化，前向 GEMM 使用 FP8 Tensor Core、FP32 内部高精度累加；<strong>必须保留高精度白名单</strong>——Embedding、LM Head、LayerNorm/RMSNorm、Attention Softmax、<strong>MoE Router Gate</strong> 以及最终 LogSoftmax/KL 损失统一锁死 <strong>BF16 或 FP32</strong>，防止路由翻转与数值下溢）。

2.  <strong>Rollout 推理采样阶段</strong>：

      - <strong>Hopper/Blackwell 集群首选</strong>：<strong>在线块级 FP8（Online Blockwise FP8 W8A8 + 可选 FP8 KV Cache）</strong>。最大优势是<strong>无须校准集</strong>——Trainer 每更新完一版 BF16 权重通过 CUDA IPC/RDMA 推过来，SGLang/vLLM 立刻在 GPU 内核现场转为 FP8 推理，不仅 TTFT/TPOT 与显存翻倍利好，且与训练分布最接近；

      - <strong>A100 / 低端卡或显存极度受限的小 batch 场景</strong>：在解码（Memory-Bandwidth Bound）占主导且无硬件 FP8 Tensor Core 时，可退一步采用 <strong>W8A16（INT8 权重量化 + BF16 激活反量化）</strong> 或慎重启用 <strong>W4A16</strong>；但务必牢记：在 RL 中使用 INT8/W4A16 必须开启 TIS / IcePop / GSPO 或 R3，否则静态量化带来的额外分布偏差极易拖垮训练。

{% hint style="danger" %}
**常见误区**

<strong>“为了省显存，能不能直接把 LogSoftmax / Reference 模型对数概率也用 FP8 算，甚至用 FP16/BF16 不做转换？”</strong> —— 绝对危险！在 $$15\text{万}+$$ 词表上计算 $$\log \pi_\theta(y_t \mid s_t)$$ 与 $$\frac{\pi_\theta}{\pi_{\text{old}}}$$ 比率时，微小的 $$10^{-3}$$ 舍入误差经 $$\exp(\cdot)$$ 放大并在数千个 token 上连乘会制造巨大梯度噪点。因此几乎所有工业框架（VeRL、slime、Megatron）都明确规定：<strong>哪怕前向 Backbone 跑在 FP8，最终 LM Head 输出的 Logits 必须转回 FP32 后再算 Cross-Entropy / LogSoftmax 与 KL 散度！</strong>

{% endhint %}

{% hint style="success" %}
**动手试试：实验 A —— GRPO 显存精算与 BF16“参数原地冻死”比特级对照**

第一段核对不同部署与 Offload 配置下的单卡显存，随后用 IEEE-754 BF16 舍入函数跑完 2000 步微弱 RL 梯度（$$\Delta w = -3\times 10^{-6}/\text{步}$$），亲眼验证为什么训练必须保留 $$4\Psi$$ FP32 主权重：

```python
import struct

def estimate_grpo_vram_gb(
    params_b: float, num_gpus: int, batch_tokens: int,
    hidden_dim: int = 8192, num_layers: int = 80,
    with_kl_ref: bool = True, shared_rollout: bool = True, cpu_offload_adam: bool = False,
):
    psi_gb = params_b * 1.0  # 1B 个 1-byte 元素 = 1 GB
    actor_weights = 2 * psi_gb
    actor_states = 0.0 if cpu_offload_adam else 14 * psi_gb  # grad(2)+master(4)+adam(8)
    ref_mem = 0.0 if (not with_kl_ref or cpu_offload_adam) else 2 * psi_gb
    rollout_mem = 0.0 if shared_rollout else 2 * psi_gb
    static_gpu = (actor_weights + actor_states + ref_mem + rollout_mem) / num_gpus
    act_gpu = (batch_tokens * hidden_dim * num_layers * 2) / (1024**3) * 0.25
    return static_gpu, act_gpu, static_gpu + act_gpu

def to_bf16(x: float) -> float:
    b = struct.unpack(">I", struct.pack(">f", x))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", b))[0]

for cfg in [(False, True, False), (True, True, False), (True, False, False), (True, True, True)]:
    s, a, tot = estimate_grpo_vram_gb(72, 8, 16384, shared_rollout=cfg[0], with_kl_ref=cfg[1], cpu_offload_adam=cfg[2])
    print(f"shared={cfg[0]}, ref={cfg[1]}, offload={cfg[2]} -> static={s:.1f}GB, total={tot:.1f}GB/GPU")

w_pure_bf16, w_master_fp32 = 1.0, 1.0
for _ in range(2000):
    w_pure_bf16 = to_bf16(w_pure_bf16 - 3e-6)  # 每次微小更新皆不足 BF16 ULP 一半，被直接吞零!
    w_master_fp32 -= 3e-6
print(f"2000步后: 纯BF16={w_pure_bf16:.6f} | FP32主账本->BF16={to_bf16(w_master_fp32):.6f}")
```

<strong>代码逐行拆解</strong>：第 7–13 行把 $$16\Psi$$ 静态公式写成清晰开关——打开 `shared_rollout` 消除 $$2\Psi$$ 独立推理副本，打开 `cpu_offload_adam` 把 $$14\Psi$$ 状态迁往主机内存；第 16–28 行精确按 7-bit 尾数截断模拟 2000 步微弱 RL 策略更新。

{% endhint %}

{% hint style="success" %}
**动手试试：实验 B —— 通道离群巨兽（`+100.0`）下 INT8 vs FP8 E4M3 量化对比**

紧接着用纯 Python 复现第 2 节直觉框中仅混入 1 个 `+100.0` 离群值时，INT8 线性缩放尺如何将全部正常信号归零，而 FP8 对数尾数如何保全小数细节：

```python
import math

vals = [0.05, -0.08, 0.12, -0.15, 0.23, 0.03, -0.04, 100.0]
s_int8 = max(abs(v) for v in vals) / 127.0
q_int8 = [round(v / s_int8) * s_int8 for v in vals]

def q_fp8_e4m3(v):
    e = max(-6, min(8, math.floor(math.log2(abs(v)))))
    step = (2.0 ** e) / 8.0                                  # E4M3 3-bit 尾数: 每倍频程切 8 格
    return math.copysign(round(abs(v) / step) * step, v)

q_fp8 = [q_fp8_e4m3(v) for v in vals]
err_int8 = sum(abs(v - q) / abs(v) for v, q in zip(vals[:-1], q_int8[:-1])) / 7
err_fp8 = sum(abs(v - q) / abs(v) for v, q in zip(vals[:-1], q_fp8[:-1])) / 7
print(f"INT8 scale={s_int8:.4f}, normal_zeros={sum(q==0 for q in q_int8[:-1])}/7, rel_err={err_int8*100:.2f}%")
print(f"FP8  zeros={sum(q==0 for q in q_fp8[:-1])}/7, rel_err={err_fp8*100:.2f}%")
```

<strong>代码逐行拆解</strong>：第 4 行 `s_int8 = max/127` 被尾部 `100.0` 强撑至 `0.7874`；而第 7–10 行 `q_fp8_e4m3` 为每个元素自动按 `log2` 选择匹配倍频程的局部步长 `step`，从而无需离线平滑即可同时高保真表示 `0.03` 与 `100.0`。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：真实显存账本、BF16 冻结与离群量化三重实测对照**

本地实际运行上面两段代码，并与 DeepSeek-V3 工业基准对照：

  - <strong>实验一（72B GRPO 8$$\times$$GPU 静态与总显存实算）</strong>：

    1.  朴素 3 模型（无共享、有 Ref、无 Offload）：<strong>`180.0 GB/卡`</strong>（加激活 `185.0 GB`，直接击穿 80 GB H100 红线）；

    2.  现代共卡复用 + Ref（$$18\Psi$$）：<strong>`162.0 GB/卡`</strong>；共卡无 KL DAPO（$$16\Psi$$）：<strong>`144.0 GB/卡`</strong>；

    3.  共卡 + 全量 CPU Offload：<strong>`18.0 GB/卡`</strong>（总含激活仅 `23.0 GB`，<strong>静态模型显存整整削减 $$90.0\%$$！</strong>），单机 8 卡瞬间留出 $$>55\text{ GB/卡}$$ 给超长上下文 KV 池。

  - <strong>实验二（纯 BF16 更新 vs $$4\Psi$$ FP32 主账本实测）</strong>：连续 2,000 步 $$\Delta w = -3\times 10^{-6}$$ 微弱 RL 更新后（理想值 $$0.994000$$），无主账本直接修改 BF16 权重的结果竟<strong>原地冻死在 $$\mathbf{1.000000}$$（零进度！）</strong>，而由 FP32 主账本累计再刷回的结果平滑降为 <strong>$$\mathbf{0.992188}$$</strong>。

  - <strong>实验三（`+100.0` 离群通道下的 INT8 vs FP8 E4M3 实测）</strong>：当张量中仅混入 1 个 `+100.0` 离群值时，INT8 缩放步长被迫撑大到 `0.7874`（截断下限 `0.3937`），导致 <strong>7 个正常小激活（$$<0.25$$）中有 $$\mathbf{7/7}$$ 全部下溢归零（平均相对误差 $$\mathbf{100.00\%}$$！）</strong>；而 FP8 E4M3 仍有 <strong>$$\mathbf{0/7}$$ 归零，小信号平均相对误差仅 $$\mathbf{2.43\%}$$</strong>（如 `0.120 -> 0.117`，`0.030 -> 0.029`）。

  - <strong>工业大模型参考</strong>：DeepSeek-V3（arXiv:2412.19437, 2024）在 $$1\times 128$$ / $$128\times 128$$ 分块 E4M3 FP8 训练下与全 BF16 基线的相对 Loss 差异始终控制在 <strong>$$<0.25\%$$</strong> 以内，同时在 RL 推理端配合在线分块更新彻底免除了 SmoothQuant 离线校准负担。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 9 章 $$\to$$ 项目二 `stage1`）**

从本章起开启 <strong>项目二（Infra 主线 Capstone：`infra_async_engine`，对应第 9–15 章）</strong>！在 `projects/infra_async_engine/stage1_precision_memory.py` 中组装四大底层资源引擎积木：72B GRPO 静态显存规划器（`1440 GB -> 288 GB`）、`fp32_to_bf16` 冻死与 FP32 主权重对照、`INT8` vs `FP8 E4M3` 离群误差（`84.0% -> 3.23%`）以及 `Chunked CE`（`32x` 显存降幅且数学零误差）。立即运行第 1 站基准压测：

```bash
python projects/infra_async_engine/stage1_precision_memory.py
```

{% endhint %}

{% hint style="info" %}
**本章小结**

  - I1 核心结论：无 CPU Offload 时，GRPO 逻辑上有 Actor、Reference、Rollout 三个角色；通过去 Critic/RM（GRPO 天生优势）、共卡参重指针共享（$$18\Psi$$）与去 KL（DAPO/GSPO 降至仅 <strong>1 个 Actor，$$16\Psi$$</strong>）可逐步瘦身；启用全面 CPU Offload（ZeRO-Offload + Ref/KV 卸载）后常驻 GPU 模型静态开销可压缩至 $$2\Psi$$ 级别，<strong>节省 $$75\%\sim 90\%$$ 静态显存</strong>。

  - I3 核心结论：FP8 E4M3/E5M2 凭借对数指数动态范围远胜线性均匀的 INT8，尤其适配 RL 权重高频刷新后的<strong>纯在线分块量化</strong>；当前黄金配置是<strong>训练用 BF16 或细粒度 FP8（Router/Norm/Logits 保持 FP32），推理用在线块级 FP8</strong>。

{% endhint %}

## 思考题与追问

1.  <strong>【I1 原题】</strong> 不考虑 CPU offload，GRPO 训练时显存里有几个模型？考虑了 CPU offload 能省多少显存，代价是什么？

2.  <strong>【I3 原题】</strong> INT8 与 FP8 有哪些核心优劣对比？在 LLM RL 中训练和推理各自应该用什么精度？

3.  <strong>【追问延伸】</strong> 如果训练端为了保稳用 BF16，而 Rollout 推理端为了翻倍加速用 FP8（甚至 W4A16），除了第 7 章的算法层面补救外，工程上“参数权重更新导出链路”需要注意什么才能避免精度雪崩？

## 参考答案、Agentic 对比与追问延伸

1.  <strong>I1 解答</strong>：不考虑 Offload 时，按系统工程复用度不同分为三档：（1）朴素独立显存部署且保留 KL 时为 <strong>3 个模型</strong>（Actor $$16\Psi$$ + Reference $$2\Psi$$ + Rollout $$2\Psi$$ = $$20\Psi$$）；（2）现代共卡共享权重指针（VeRL/SGLang sleep-wake）且保留 KL 为 <strong>2 份权重 + 1 份训练状态（$$18\Psi$$）</strong>；（3）采用 DAPO/GSPO 去掉 KL 且共享显存（或训推分离的纯训练节点）时物理显存只有 <strong>1 个模型（Actor $$16\Psi$$）</strong>，全面超越 PPO 的 $$36\Psi+$$。启用 CPU Offload 后，可将 Actor 的 FP32 优化器状态与主权重（$$12\Psi\sim 14\Psi$$）及 Reference 权重（$$2\Psi$$）全部卸到主机内存，仅保留活跃计算所需的 BF16 参数（$$2\Psi$$，FSDP 分片下甚至只有单层切片），<strong>节省高达 $$75\%\sim 90\%$$ 的静态模型显存</strong>；代价则是受限于 PCIe 带宽带来的参数/优化器回传延迟以及 CPU 端 Adam 计算瓶颈。

      <strong>Agentic 差异</strong>：多轮长序列 Agentic RL 中 KV Cache 与长上下文中间激活往往超越模型静态权重本身，因此 Agentic Offload 不仅卸载优化器，更核心的是利用 <strong>HiCache 等框架做长尾休眠轮次的 KV Cache Offload</strong> 与训练期 Activation Offload。

2.  <strong>I3 解答</strong>：INT8 属于均匀定点数，抗 Channel Outlier 能力差且 W8A8 高度依赖 SmoothQuant 等离线校准；FP8（前向与权重用 E4M3 保障分辨率，反向梯度用 E5M2 保障极端跨尺度范围）提供指数级非均匀动态范围，在细粒度 $$1\times 128$$ / $$128\times 128$$ 分块缩放下几乎无损，且天生支持权重刚一更新即在线零校准动态量化。实战上，<strong>训练用 BF16（通用首选）或 H100+/B200 细粒度 FP8（MoE Router、Norm 与 Loss LogSoftmax 严格锁定 FP32）；Rollout 推理首选在线块级 FP8（如无 FP8 Tensor Core 可退用 W8A16）</strong>，严禁因为推算降精度而直接将 Loss 计算层转为低精度。

      <strong>Agentic 差异</strong>：多轮长序列下量化误差会随上下文跨轮不断累乘偏离，且大量 tool schema JSON 格式 token 对尾数精度极为敏感，因此 Agentic 场景尤其推荐保留 FP32 Router 并慎用激进 W4A16 权重量化。

3.  <strong>追问：BF16 训练 $$\to$$ FP8 推理权重更新链路注意要点</strong>：第一，<strong>绝对不能从上一版已经量化成 FP8 的副本直接做增量微调或二次量化</strong>，永远应该由 Trainer 内部最高精度的 FP32 Master Weights 先规整更新完 $$\theta_{t+1}$$，导出平滑后的 BF16（或直接采用与训练同规格的 Online Blockwise FP8 Quantizer Kernel），再通过 CUDA IPC 广播给 SGLang/vLLM；第二，所有高精度敏感模块（LayerNorm、Embedding、LM Head、MoE Gate）在跨引擎传输后应当<strong>保留 BF16 原样直传，切勿连带强压为 FP8</strong>；第三，在异步训练或离线检验时，必须持续打印 `kl(pi_train || pi_infer)` 与 `mismatch_rho` 分位数，若发现某次权重同步后 FP8 推理与 BF16 重算偏差突然跃升 $$>5\%$$，应立即排查两端的缩放粒度（Per-Tensor vs Tile-Wise）或 RMSNorm 融合核对齐是否出错。

## 延伸阅读

  - <strong>[Peer-Reviewed · 混合精度基石]</strong> Micikevicius, P., et al. <em>Mixed Precision Training</em>. ICLR, 2018.

  - <strong>[Peer-Reviewed · 显存分片公式]</strong> Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. <em>ZeRO: Memory Optimizations Toward Training Trillion Parameter Models</em>. SC, 2020.

  - <strong>[Peer-Reviewed · Host 卸载]</strong> Ren, J., Rajbhandari, S., et al. <em>ZeRO-Offload: Democratizing Billion-Scale Model Training</em>. USENIX ATC, 2021.

  - <strong>[Peer-Reviewed · 离群特征发现]</strong> Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. <em>LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale</em>. NeurIPS, 2022.

  - <strong>[Peer-Reviewed · 平滑量化]</strong> Xiao, G., et al. <em>SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models</em>. ICML, 2023.

  - <strong>[FP8 格式规范]</strong> Micikevicius, P., et al. <em>FP8 Formats for Deep Learning</em>. arXiv:2209.05433, 2022.

  - <strong>[Landmark Tech Report · 块级 FP8 训推]</strong> DeepSeek-AI. <em>DeepSeek-V3 Technical Report (Fine-Grained FP8 Mixed-Precision Training)</em>. arXiv:2412.19437, 2024.
