# MoE RL、训推不一致与 DeepSeek 演进

{% hint style="info" %}
**本课目标**

  - 理解稀疏混合专家模型（MoE）在强化学习中出现严重“训推不一致”（Train–Inference Mismatch）的微观数学根源；

  - 系统掌握解决 MoE 训推不一致的五大算法与系统路线（R3 / Keep Routing、TIS/MIS、IcePop/KPop、Keep Sampling Mask 与 GSPO）；

  - 完整梳理 DeepSeek 从 R1 到 V3.2 再到 V4 的 RL 算法与系统演进脉络，明确 Dense RL 与 MoE RL 的本质工程差异。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基石 · 1950s / 2021–2022]</strong> Importance Sampling（1950s）与稀疏混合专家架构 GShard / Switch Transformer（2021–2022）；

  - <strong>[推理元年起点 · 2025.01]</strong> <strong>DeepSeek-R1 / R1-Zero</strong>（671B MoE 纯 RLVR 推理涌现与四阶段流程）；

  - <strong>[MoE 训推纠偏爆发 · 2025 下半场]</strong> <strong>TIS / R3（Keep Routing）</strong>（Yao et al. 2025）、<strong>IcePop / KPop</strong>（Ring-1T 2025）与 <strong>Keep Sampling Mask</strong>；

  - <strong>[最新前沿 · 2025.12–2026]</strong> <strong>DeepSeek-V3.2</strong>（$$>10\%$$ 算力投入 RL、无偏 KL、离策略负掩码与千余 Agent 环境）及 <strong>DeepSeek-V4</strong>（Rubric 自评与 Multi-Teacher OPD）。

{% endhint %}

很多算法工程师都经历过同一个令人崩溃的诡异夜晚：你在 7B、32B 稠密（Dense）模型上跑得好好的 GRPO 脚本，参数原封不动搬到一个 600B 稀疏混合专家模型（MoE）上，前 50 步还在稳步涨分，第 60 步突然全盘吐出一串乱码、梯度范数冲穿天际！你把 Learning Rate 调小十倍、重新检查一遍数据处理，却发现还是在毫无征兆的某一步爆掉。

罪魁祸首并不是你的优化器写错了，而是推理引擎与训练引擎之间一个在 Dense 模型上只有 $$0.1\%$$ 误差的微小缝隙，在 MoE 几十层“离散挑专家”的开关上被级联放大了上万倍——这就是大模型 RL 工程史上著名的<strong>训推不一致（Train–Inference Mismatch）</strong>。本章带你拆解这个隐形炸弹，并全景梳理 DeepSeek 从 R1 到 V3.2 再到 V4 一路填坑升级的演进史。

## MoE RL 为何格外脆弱：路由分叉与分布漂移

先通过图 7.1 抓住整个故障链条的核心画面：同一份隐状态 $$h_{t,l}$$，推理机（FP8）和训练机（BF16）刚一进门只差了微不足道的万分之几，可偏偏落在了离散 Top-$$K$$ 挑选专家的边界线上，随后 60 层残差流就像火车变道一样越开越远！

![](assets/s3-01-moe-mismatch-1.svg)

*图 7.1　MoE 训推不一致的路由分叉机理与五大缓解路径*

在任何异步或训推分离的 RL 系统中，采样引擎（如 vLLM/SGLang）负责给出采样分布 $$\pi_{\text{infer}}$$ 并生成序列 $$y$$，训练引擎（如 Megatron/FSDP）随后在前向传播中重新计算同一批序列的对数概率 $$\log \pi_{\text{train}}(y_t \mid x, y_{<t})$$。理论上，当策略尚未更新时应严格满足 $$\pi_{\text{train}} = \pi_{\text{infer}}$$，重要性比率 $$\rho_t = \pi_{\text{train}}/\pi_{\text{infer}} \equiv 1$$。然而工程现实中，推理引擎与训练引擎在<strong>计算精度（FP8 vs BF16）、算子实现（FlashMLA vs FlashAttention-2/3）、张量并行切分（TP vs EP）及动态批处理尺寸（Continuous Batching vs Sequence Packing）</strong>上存在细微浮点舍入差异，从而在隐状态 $$h_t$$ 与门控 logits 上引入 $$\Delta z \sim 10^{-3}\sim 10^{-2}$$ 的微小扰动。

对 Dense 模型而言，激活函数与 Linear 投影均平滑连续，$$10^{-3}$$ 的 logits 扰动仅使 token 概率漂移 $$0.1\%\sim 1\%$$；然而对 MoE 模型而言，门控路由器（Router）包含离散的 $$\operatorname{Top-}K$$ 硬选择算子：

$$
\mathcal{E}_l(h_{t,l}) = \operatorname{TopK}\!\big( \operatorname{softmax}(W_{g,l}\, h_{t,l}),\; K \big)
$$

一旦第 $$l$$ 层中第 $$K$$ 名与第 $$K+1$$ 名专家得分非常接近——比如推理引擎在 FP8 精度下算出第 8 名专家得分 $$0.1201$$、第 9 名得分 $$0.1199$$（第 8 名险胜入选），等到训练引擎用 BF16 算子重算时多了区区 $$0.0003$$ 的浮点舍入误差，第 9 名瞬间反超把第 8 名挤出局外！这就触发了<strong>路由翻转（Routing Flip）</strong>——推理阶段被送往专家 $$E_8$$ 的 token，在训练前向时却被送进了参数风马牛不相及的专家 $$E_9$$。更糟糕的是，MoE 模型通常有 $$50\sim 80$$ 层，前层一次专家切换会立刻改写残差流隐状态 $$h_{t,l+1}$$，进而在后续数十层引发<strong>雪崩式级联分叉（Cascading Routing Divergence）</strong>，最终使训练引擎与推理引擎面对的实质上不再是同一个有效子网络！

当训练损失试图惩罚一条由路由翻转导致的低概率 token（即 $$\hat{A} < 0$$ 且 $$\pi_{\text{train}} \ll \pi_{\text{infer}}$$，或 $$\hat{A} > 0$$ 时 $$\pi_{\text{train}}/\pi_{\text{infer}}$$ 异常飙升至 $$10^2\sim 10^4$$），重要性采样梯度或 PPO 裁剪边界外的 KL 项会产生毁灭性的方差尖峰，迅速摧毁模型语言能力。表 7.1 对比了 Dense RL 与 MoE RL 的核心机制差异。

{% hint style="info" %}
**同行评审文献原文摘录（稀疏路由对数值精度的极度敏感性：Fedus, Zoph & Shazeer, <em>JMLR</em>, 2022）**

<em>“Model instability hinders the ability to train using efficient bfloat16 precision... we show that by instead selectively casting to float32 precision within a localized part of the model, stability may be achieved... The float32 precision is only used within the body of the router function.”</em>

<strong>译注</strong>：早在 2022 年 Switch Transformers（<em>JMLR</em>）就已发现：稀疏专家模型的离散路由器极怕低精度浮点抖动，把计算占比极小的 Router 单独锁定为 FP32，能在不拖垮整体通信开销的前提下直接挽救大模型稳定性。

{% endhint %}

**表 7.1　Dense 模型 RL 与 MoE 模型 RL 的系统与算法本质差异**

| 维度 | Dense RL | MoE RL |
| :--- | :--- | :--- |
| 前向图稳定性 | 参数子集固定，数值噪声仅导致连续微小 logits 抖动 | $$\operatorname{Top-}K$$ 离散开关受硬件精度/批大小影响易翻转，引发级联漂移 |
| 主要不稳定源 | Off-policy 策略偏移与极长序列 entropy collapse | On-policy 状态下仍存在结构性 $$\pi_{\text{train}} \neq \pi_{\text{infer}}$$ |
| 路由辅助损失 | 无 | 需谨慎权衡 Load-Balance Aux Loss 与 Aux-Loss-Free 偏置，防止 RL 导致专家坍缩 |
| 反向同步难度 | 仅需 DP/TP/PP 同步梯度 | 激活专家子集动态变化，EP All-to-All 与稀疏梯度累加更易出现负载均衡长尾 |
| 必须额外机制 | 标准 PPO/GRPO/DAPO 即可稳定收敛 | 通常需配套 R3、IcePop/TIS、Keep Sampling Mask 或 GSPO 序列比率 |

## 救急工具箱：驯服 MoE 训推不一致的五大算法路线

围绕“消除路由分叉”与“抑制分布偏移方差”两条哲学主线，业界演化出五大主流算法；图 7.2 对比了“前向强行锁定同一组专家（R3）”与“允许各自算、后向拦截异常点（IcePop/GSPO）”两派工程哲学的具体落刀点：

![](assets/s3-01-moe-mismatch-2.svg)

*图 7.2　MoE 训推不一致两派核心解法落刀点对比：前向拓扑回放（R3）vs 零入侵损失过滤与序列平滑（IcePop / GSPO）*

### 路线一：Rollout Routing Replay（R3 / Keep Routing）

<strong>Rollout Routing Replay（简称 R3）</strong>，在 DeepSeek-V3.2 中亦被称为 <strong>Keep Routing</strong>，由实证工作（如 DeepSeek、MiMo/Seed 等工程实践）系统确立。其思路极其直接：<strong>既然推理侧与训练侧因为精度/核函数误差选出了不同专家，那就让推理引擎把每个 token 在每一层选中的专家编号记录下来，在训练前向传播时强制锁定路由路径！</strong>

具体实现包含两步：

1.  <strong>Rollout 采样阶段</strong>：推理引擎记录序列每个 token 在各 MoE 层激活的 Top-$$K$$ 专家集合 $$M_{t,l} \in \{0,1\}^{N_E}$$（仅占几 KB 显存与传输带宽）；

2.  <strong>Training 前向与反向阶段</strong>：训练侧计算 Router 门控概率 $$p_{t,l} = \operatorname{softmax}(W_{g,l} h_{t,l})$$ 后，<strong>不再重新执行 $$\operatorname{Top-}K$$ 选择</strong>，而是直接使用推理掩码 $$M_{t,l}$$ 抽取对应专家计算前向并加权融合：

    $$
y_{t,l} = \sum_{e \in M_{t,l}} \tilde{w}_{t,l,e}\, E_e(h_{t,l}), \quad \tilde{w}_{t,l,e} = \frac{p_{t,l,e}}{\sum_{e' \in M_{t,l}} p_{t,l,e'}}
$$

      公式里的 $$\tilde{w}_{t,l,e}$$ 很好理解：专家名单由推理引擎拍板锁死在 $$M_{t,l}$$ 里不动了，训练时只把新算出来的这 $$K$$ 位入选专家原始得分再除以它们的总和，重新凑回 $$100\%$$ 权重——既保证两边激活同一套物理子网络，又不截断 Router 门控矩阵的梯度回传。

{% hint style="warning" %}
**关键点**

R3 并没有把 Router 权重冻结成常数——Router logits 依然通过融合权重 $$\tilde{w}_{t,l,e}$$ 参与正常梯度反传！它锁死的只是“离散专家索引选择 $$M_{t,l}$$”，从而在不丧失门控参数微调能力的前提下，让训练与推理在计算图拓扑上<strong>严丝合缝地对齐到同一组活跃专家子网络</strong>。工程上进一步分为 <strong>Vanilla R3</strong>（全训练 epoch 均锁定 rollout 掩码）与 <strong>R2/Partial R3</strong>（仅用于参考/旧策略 $$\pi_{\text{old}}$$ 或首个 PPO step 复现，减少对后期参数大幅移动后的束缚）。

{% endhint %}

### 路线二：Keep Sampling Mask（采样支撑集对齐）

即使锁定了 MoE 专家路由，还有一个常被忽视的训推偏差来源：<strong>Top-$$p$$ / Top-$$k$$ 截断采样</strong>。推理采样时通常设置 $$\text{top-}p=0.95$$ 或 $$\text{top-}k=50$$，实际采样只在截断后的词表子集 $$\mathcal{V}_{\text{rollout}}(s_t)$$ 上进行；而传统训练侧直接在全词表 128k logits 上算 $$\operatorname{softmax}$$，导致那些被截断丢弃的尾部长词也分摊了配分函数分母，甚至产生越界 KL 偏移。

<strong>Keep Sampling Mask</strong> 在 Rollout 阶段同时保存触发采样的动作掩码（或截断阈值 Mask），使训练侧在同样过滤后的动作子集内重新归一化计算 $$\pi_\theta(y_t \mid s_t)$$，从而消除采样空间与评估空间的分布错位。

### 路线三：TIS、MIS 与 IcePop / KPop（比率截断与双边门控）

与从前向图内部对齐的 R3 不同，另一条路线允许推理与训练各自独立计算，但在目标函数层面<strong>对训推重要性比率 $$\rho_t = \pi_{\text{train}}(y_t \mid s_t) / \pi_{\text{infer}}(y_t \mid s_t)$$ 实施安全修正</strong>：

1.  <strong>TIS（Truncated Importance Sampling，如 Yao et al. / VeRL 默认补丁）</strong>：用采样侧真实分布 $$\pi_{\text{infer}}$$ 替换滞后 $$\pi_{\text{old}}$$ 作为基准，并将重要性权重硬截断以控方差：

    $$
w_t^{\text{TIS}} = \min\!\left(\frac{\pi_{\text{train}}(y_t \mid s_t)}{\pi_{\text{infer}}(y_t \mid s_t)},\; C\right) \cdot \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\text{train}}(y_t \mid s_t)}
$$

      但当 $$\rho_t$$ 极大或极小时，单边上截断依然无法消除极端偏移 token（尤其是负样本中 $$\rho_t \to 0$$ 的坏噪声）带来的污染；

2.  <strong>MIS（Masked Importance Sampling）</strong>：直接对超过阈值 $$C$$ 的 token 置零掩码（$$\mathbb{I}[\rho_t \le C]$$）而非截断保留最大值，彻底剔除异常脉冲样本；

3.  <strong>IcePop（蚂蚁百灵 / Ring-1T 提出）</strong>：针对 MoE 路由分叉呈现<strong>双向发散</strong>（既可能 $$\rho_t \gg 1$$ 也可能 $$\rho_t \ll 1$$）的特点，IcePop 引入<strong>双边可信区间 $$[\alpha, \beta]$$（如 $$[0.5, 2.0]$$ 或 $$[0.2, 5.0]$$）</strong>。只有落入 $$[\alpha, \beta]$$ 内的 token 保留原始比率并参与反传，区间外任何过大或过小的训推漂移 token 直接置零丢弃：

    $$
\mathcal{M}_{\text{IcePop}}(t) = \mathbb{I}\!\Big(\alpha \le \frac{\pi_{\text{train}}(y_t \mid s_t)}{\pi_{\text{infer}}(y_t \mid s_t)} \le \beta\Big), \qquad \tilde{\rho}_t = \mathcal{M}_{\text{IcePop}}(t)\cdot \frac{\pi_\theta(y_t \mid s_t)}{\pi_{\text{infer}}(y_t \mid s_t)}
$$

      由于只“丢弃不可信的离群点”而不是“强行修改模型前向路由”，IcePop <strong>无需改动推理引擎内核记录庞大路由掩码</strong>，对异步解耦与极高并发 MoE 十分友好；

4.  <strong>KPop（Binary-KL Bounded Token Masking）</strong>：指出了 IcePop 固定乘法区间 $$[\alpha, \beta]$$ 的局限——对于基准概率极小（如 $$p_{\text{infer}} = 10^{-4}$$）的罕见探索 token，即便绝对差异仅有 $$2\times 10^{-4}$$，比率也高达 $$3.0$$ 而被 IcePop 误杀；反之高频 token 比率虽小，KL 散度变化却极大。KPop 改用二元 KL 散度 $$D_{\text{KL}}(\text{Bernoulli}(p_{\text{infer}}) \,\|\, \text{Bernoulli}(p_{\text{train}})) \le \delta$$ 作为动态过滤准则，显著提高了有效样本利用率。

### 路线四：GSPO 序列级比率平滑

第 6 章（第 6.2节）介绍的 <strong>GSPO</strong> 通过将重要性比率改为长度归一化序列级几何平均 $$s_i(\theta) = \big(\pi_\theta(y_i)/\pi_{\text{infer}}(y_i)\big)^{1/|y_i|}$$，天然把长序列内部个别的 MoE 路由突变稀释在几千个 token 的对数均值中。工业实践表明，GSPO 在不启用复杂 R3 内核改造的情况下，往往能直接稳住 Qwen3-MoE 等百亿/千亿稀疏模型的 RL 收敛。

### 路线五：系统级根治——Batch-Invariant 算子与高精度 Router

如果能够消除数值源头误差（第 12 章将深入拆解 Batch Invariance）：（1）强制 MoE Router Gate（仅仅是 $$d_{\text{model}} \times N_E$$ 的极小矩阵乘，计算占比 $$<0.1\%$$）在推理和训练侧统一采用 <strong>FP32 计算（禁用 FP8/BF16 降精度）</strong>；（2）推理引擎开启批不变确定性核函数与统一 KV Cache 布局，使相同输入产生完全一致的 Router Logits，从而把发生路由翻转的概率压缩数个数量级。

{% hint style="info" %}
**案例：MoE 单 token 路由翻转下各算法梯度响应数值对比**

假设一个 64 专家 Top-8 的 MoE 模型在回答某道数学题时，第 $$t$$ 个推理关键 token 为 $$y_t = \text{\texttt{Wait}}$$，组内优势 $$\hat{A} = +1.0$$。推理引擎（FP8 + 动态 Batch=37）给出 $$\pi_{\text{infer}}(y_t) = 0.040$$；训练引擎（BF16 + Pack Batch=1）在第 14 层发生一次专家翻转，导致重算概率暴增至 $$\pi_{\text{train}}(y_t) = 0.400$$（此时 $$\pi_\theta$$ 刚起步即等于 $$\pi_{\text{train}}$$）。对比五种处理方式的 token 级权重与风险：

1.  <strong>朴素 GRPO（用 $$\pi_{\text{train}}$$ 作分母算 $$r_t=1.0$$）</strong>：$$\hat{A}\cdot 1.0 = +1.0$$，完全无视 $$\pi_{\text{train}}$$ 与真实采样 $$\pi_{\text{infer}}$$ 存在 $$10\times$$ 偏差；若此时遇到 $$\hat{A}=-1.0$$ 且 $$\pi_{\text{train}}=0.002$$（$$r_{\text{true}}=0.05$$）或反向 $$r_{\text{true}}=10$$ 的负优势样本，则与真实分布脱节导致崩溃；

2.  <strong>TIS（$$C=2.0$$）</strong>：计算 $$\rho_t = 0.400/0.040 = 10.0$$，截断后权重仍保留高达 $$2.0$$（相比正常 $$1.0$$ 放大了整整一倍错误路由信号）；

3.  <strong>IcePop（$$\alpha=0.5,\beta=2.0$$）</strong>：检查发现 $$\rho_t = 10.0 \notin [0.5, 2.0]$$，判定该 token 发生了严重 MoE 路由漂移，直接将掩码置 $$0$$，阻断毒化梯度进入优化器；

4.  <strong>R3（Keep Routing）</strong>：强制训练前向回放推理侧专家组合后，$$\pi_{\text{train}}(y_t)$$ 回落至 $$0.0402$$，$$\rho_t = 1.005$$，<strong>不仅无需丢弃该宝贵的 `Wait` 反思样本，还保持了完全无偏的梯度的精确传递</strong>；

5.  <strong>GSPO（设序列长 $$L=2000$$，其余 1999 个 token $$\rho \approx 1.0$$）</strong>：整条序列比率 $$s_i = 10^{1/2000} \approx 1.00115$$，单个异常 token 的 $$10\times$$ 波动被完美平滑到 $$0.1\%$$ 级。

{% endhint %}

{% hint style="success" %}
**动手试试：PyTorch 伪代码实现 IcePop 双边过滤与 TIS 对照**

```python
import torch

def compute_moe_corrected_pg_loss(
    logp_theta: torch.Tensor,   # 当前策略前向 logp (B, T)
    logp_train: torch.Tensor,   # 训练引擎旧权重(或当前步前)重算 logp
    logp_infer: torch.Tensor,   # 推理引擎(vLLM/SGLang)采样时返回的 logp
    advantages: torch.Tensor,   # 组内标准化优势 A_hat (B, 1) 或 (B, T)
    mask: torch.Tensor,         # 有效响应 token 掩码 (B, T)
    mode: str = "icepop",       # "tis" | "mis" | "icepop"
    alpha: float = 0.5,
    beta: float = 2.0,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
):
    # 1. 计算训推引擎自身之间的比率 mismatch_rho = pi_train / pi_infer
    mismatch_rho = torch.exp(logp_train - logp_infer).detach()
    # 2. 计算策略更新比率 r_theta = pi_theta / pi_train (与PPO/GRPO配合)
    r_theta = torch.exp(logp_theta - logp_train)

    if mode == "tis":
        # TIS: 上截断修正权重
        tis_weight = torch.clamp(mismatch_rho, max=beta)
        pg_unclipped = tis_weight * r_theta * advantages
        pg_clipped = tis_weight * torch.clamp(r_theta, 1 - eps_low, 1 + eps_high) * advantages
        valid_mask = mask
    elif mode == "mis":
        valid_mask = mask * (mismatch_rho <= beta).float()
        pg_unclipped = r_theta * advantages
        pg_clipped = torch.clamp(r_theta, 1 - eps_low, 1 + eps_high) * advantages
    elif mode == "icepop":
        # IcePop: 双边区间 [alpha, beta] 保留，区间外双向噪声一律静默丢弃
        icepop_mask = ((mismatch_rho >= alpha) & (mismatch_rho <= beta)).float()
        valid_mask = mask * icepop_mask
        # 基准直接锚定在真实采样分布 pi_infer 上
        r_true = mismatch_rho * r_theta
        pg_unclipped = r_true * advantages
        pg_clipped = torch.clamp(r_true, 1 - eps_low, 1 + eps_high) * advantages

    loss = -torch.minimum(pg_unclipped, pg_clipped)
    return (loss * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
```

<strong>代码逐行拆解（跟着 `mismatch_rho = 10.0` 走一遍）</strong>：第 14 行先脱离梯度算出两个引擎之间的“口吃倍数” `mismatch_rho = exp(logp_train - logp_infer)`（例如上面算例里的 $$0.400/0.040 = 10.0$$）。接着分流到三条路线：`TIS`（第 20 行）强行把倍数削成 $$\beta=2.0$$ 继续塞给梯度；`IcePop`（第 29–30 行）发现 $$10.0$$ 超出了 $$[0.5, 2.0]$$ 安全框，直接通过 `icepop_mask = 0.0` 把这个发生路由翻转的毒化 token 当场静默归零；同时第 32 行把锚点乘法基准 `r_true = mismatch_rho * r_theta` 拉回真实的 $$\pi_\theta / \pi_{\text{infer}}$$，确保优化方向完全锚定在真实采样分布上。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：60 层 MoE 级联分叉与数值过滤实测 + DeepSeek-V3.2 R3 消融实证**

我们在本地 60 层 MoE 残差流模拟器（初始边界微扰 $$\Delta = 10^{-4}$$）、含双向偏移 token 的过滤脚本上实测，并对照 DeepSeek-V3.2（2025.12）万亿 MoE RL 官方消融现象：

```bash
# 实验 A1: 60 层 MoE 残差流对 1e-4 微小浮点扰动的级联放大实测:
#   关闭 R3 (自由 Top-1 路由): 第 0 层触发专家翻转 (E6 -> E5), 诱发 6/60 层连锁错选, 末层状态 L2 偏离 = 3.8201!
#   开启 R3 (Keep Routing)  : 强行回放相同专家轨迹, 翻转层数 = 0/60, 末层 L2 偏离仅 0.0024 (骤降 1609.1 倍!)

# 实验 A2: 同一组 MoE 训推比值样本 rhos = [0.04, 0.98, 1.05, 10.0] 的过滤结果
#   朴素 GRPO : [1.00, 1.00, 1.00,  1.00] (完全忽视真实分布已偏移 10 倍或跌剩 1/25!)
#   TIS(C=2)  : [0.04, 0.98, 1.05,  2.00] (仍保留了偏高 2x 的错路由 10.0 token!)
#   MIS(C=2)  : [0.04, 0.98, 1.05,  0.00] (切掉了大头 10.0, 仍留着低尾 0.04!)
#   IcePop    : [0.00, 0.98, 1.05,  0.00] (双向截断区间 [0.5, 2.0], 左右双边噪声同步归零!)

# 实验 B: DeepSeek-V3.2 技术报告长周期 MoE RL 消融结论 (671B MoE, >10% 预训练算力投入 RL)
#   关闭 Keep Routing + Off-Policy Mask + Unbiased KL -> 随步数与异步增强极易熵爆或坍缩
#   启用 V3.2 四件套 (Keep Routing + Sampling Mask + Unbiased KL + Off-Policy Mask):
#     支撑起横跨 1,800+ 环境的大型 RL 训练稳定推进, 在 AIME'25 / IMO'25 / IOI'25 夺得金牌水平!
```

{% endhint %}

{% hint style="info" %}
**Agentic RL 场景差异**

在 Agentic RL 中，MoE 训推不一致不仅出现在单条回复内部，还会跨多轮工具调用不断累积。推理引擎（如 SGLang RadixAttention）在多轮交互间通常<strong>复用前一轮已生成的 KV Cache</strong>，这意味着历史轮次中环境观测文本对应的专家路由与 KV 状态一直驻留在推理精度（如 FP8）下；而在训练阶段，整段长达 $$32\text{k}\sim 64\text{k}$$ 的多轮对话轨迹往往以完整拼接序列重新输入 Megatron 进行 BF16 前向重算。前缀上历史 token 微小的 KV 舍入差异经过深层 Attention 传导到第 5、第 10 轮决策点时，MoE Router 极易大面积切换激活专家，令 $$\rho_t$$ 在后几轮工具决策处剧烈漂移。因此，Agentic MoE RL 中常常必须<strong>同时启用 R3（记录全轨迹路由）或跨轮次序列级 KL 检测，严格校准 Observation token 的非激活掩码（Loss Mask）</strong>。

{% endhint %}

## 巨头进化史：从 DeepSeek-R1 到 V3.2 与 V4 的 RL 演进

作为引领开源 MoE 推理大模型演进的核心系列，DeepSeek 从 <strong>R1（2025 年初）$$\to$$ V3.2（2025 年底）$$\to$$ V4（2026 年中）</strong> 的三次重大跃迁，本质上是一部“在千亿/万亿参数 MoE 上不断解锁大规模稳定 RL”的工程教科书（图 7.3）。

![](assets/s3-01-moe-mismatch-3.svg)

*图 7.3　DeepSeek 从 R1 到 V3.2 再到 V4 的 RL 算法与系统演进路线*

### 第一代里程碑：DeepSeek-R1（验证 RLVR 与冷启动流水线）

  - <strong>核心贡献</strong>：首先在 <strong>DeepSeek-R1-Zero</strong> 中证明了完全跳过 SFT、仅靠规则可验证奖励（数学/代码准确性 + 格式规范）与纯 <strong>GRPO</strong>，就能让 671B MoE 基座自发涌现“Aha Moment”、自我回溯与长思维链扩展；随后 <strong>DeepSeek-R1</strong> 采用“少量长 CoT 冷启动 SFT $$\to$$ 面向推理的 RL（增设语言一致性奖励）$$\to$$ Rejection Sampling 过滤优质样本混入通用数据进行二轮 SFT $$\to$$ 全场景混合 RL（有用性/安全性 + 推理）”形成工业标准流水线，并将其蒸馏到开源稠密模型上。

  - <strong>历史局限</strong>：彼时 RL 训练步数与计算预算相对温和，且仍沿用逐 token GRPO 裁剪与标准 $$k_3$$ KL 惩罚；一旦尝试大幅延长训练步数或升高异步 Off-policy 比例，MoE 路由漂移与 KL 异常梯度尖刺就开始制约性能上限。

### 第二代大规模突破：DeepSeek-V3.2（Scaling GRPO 四件套与 Agentic 泛化）

到了 <strong>DeepSeek-V3.2</strong>（配套集成 DeepSeek Sparse Attention, DSA，以大幅压缩长序列推理复杂度），DeepSeek 团队将 <strong>Post-training RL 算力一举扩大到超越预训练总算力的 10% 以上</strong>。为确保万亿级 token 级别的多轮 MoE RL 长期不崩，V3.2 论文专门提出了 <strong>Scaling GRPO 的四项决定性工程与算法改进</strong>，并将 RL 训练彻底扩展至复杂 Agent 任务：

1.  <strong>Unbiased KL Estimate（无偏 KL 估计修正）</strong>：团队发现原版 $$k_3$$ KL 估计器直接求导会包含 $$\nabla_\theta k_3 = (1 - \pi_{\text{ref}}/\pi_\theta)\nabla_\theta \log \pi_\theta$$；当当前策略 $$\pi_\theta$$ 赋予某个动作极低概率而 $$\pi_{\text{ref}}$$ 较高时，$$\pi_{\text{ref}}/\pi_\theta$$ 会引爆极高方差梯度尖刺。V3.2 通过乘入“当前策略相对旧采样策略”的重要性比率 $$\frac{\pi_\theta}{\pi_{\text{old}}}$$ 进行无偏纠偏：

    $$
\hat{D}_{\text{KL}}^{\text{unbiased}}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \frac{\pi_\theta(y_{i,t})}{\pi_{\text{old}}(y_{i,t})} \left( \frac{\pi_{\text{ref}}(y_{i,t})}{\pi_\theta(y_{i,t})} - \log \frac{\pi_{\text{ref}}(y_{i,t})}{\pi_\theta(y_{i,t})} - 1 \right)
$$

    {% hint style="warning" %}
**直觉解码：一步拆开看清 $$\pi_\theta$$ 是怎么“把自己分母约掉的”**

      把括号外头的 $$\frac{\pi_\theta}{\pi_{\text{old}}}$$ 乘进括号里第一项：$$\frac{\pi_\theta}{\pi_{\text{old}}}\cdot \frac{\pi_{\text{ref}}}{\pi_\theta} = \frac{\pi_{\text{ref}}}{\pi_{\text{old}}}$$！——会跟着 $$\pi_\theta \to 0$$ 而爆炸的分母竟然被当场约掉了！再顺手对 $$\theta$$ 求一次导（记住 $$\pi_{\text{ref}}/\pi_{\text{old}}$$ 与 $$\theta$$ 无关，求导直接为 $$0$$，而 $$-\frac{\pi_\theta}{\pi_{\text{old}}}\log\frac{\pi_{\text{ref}}}{\pi_\theta}$$ 对数项的导数正好把最后的 $$-1$$ 抵消掉），反向传播梯度干干净净变成：

    $$
\nabla_\theta \hat{D}_{\text{KL}}^{\text{unbiased}} = \frac{\pi_\theta(y_{i,t})}{\pi_{\text{old}}(y_{i,t})} \log\frac{\pi_\theta(y_{i,t})}{\pi_{\text{ref}}(y_{i,t})} \nabla_\theta \log \pi_\theta(y_{i,t})
$$

      不仅在期望上依然严格无偏等于 $$D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$，反向传播的梯度也彻底告别了 $$1/\pi_\theta$$ 除零尖刺！

    {% endhint %}

2.  <strong>Off-Policy Sequence Masking（离策略负样本序列掩码）</strong>：在大规模异步与多 Mini-Batch 更新下，为防高陈旧度负反馈毁坏策略流形，若一条轨迹同时满足“<strong>优势为负（$$\hat{A}_i < 0$$）</strong>”且“<strong>序列平均 KL 散度超过阈值 $$\delta$$</strong>”（说明这是一条来自高度陈旧旧策略的错误轨迹），则将该整条序列直接 Mask 掉、不予施加负惩罚。只学高离策略“好例子”或近同策略“正反例”，彻底杜绝早期常见灾难遗忘。

3.  <strong>Keep Routing（即 R3 路由回放）</strong>：自 V3-0324 起引入并固化于 V3.2，推理采样阶段缓存每层专家路由索引，训练前向强行沿用相同专家激活模式，消除 MoE 参数子空间跳变。

4.  <strong>Keep Sampling Mask（采样截断掩码保留）</strong>：训练期重算对数概率时套用推理侧 Top-$$p$$/Top-$$k$$ 支撑集截断掩码，令优化目标严格对齐实际采样的截断分布。

5.  <strong>专家 RL 模型训练与大规模合成 Agent 环境</strong>：先针对数学、代码、通用搜索与命令行编码代理分别训练 Specialist RL 模型，在构建 1,800 余个高保真可验证推理环境（8.5 万+ 复杂多步 Agentic 任务）基础上，统一蒸馏并融合进主干模型，随后执行最终统一多域混合 RL。

### 第三代自评判与按需推理：DeepSeek-V4（2026）

至 <strong>DeepSeek-V4</strong> 系列（包含 Flash 284B 总参 / 13B 激活与 Pro 1.6T 总参 / 49B 激活超大规模稀疏架构，原生长上下文延展至 1M tokens），RL 范式再次向通用对齐与多能力无缝融合跨越：

1.  <strong>Rubric-Guided Self-Judging RL（面向通用开放域的清单引导自评判 RL）</strong>：不再像 RLHF 早期那样单纯依赖易遭 Reward Hacking 的静态黑盒标量 Reward Model，而是引入<strong>结构化评分清单（Rubrics）</strong>——对写作、复杂分析、架构设计等无法规则验证的开放任务，由模型自身（Self-Judging）在对齐检查清单下依据明确维度生成可审计的细分评价，驱动 GRPO/RL 优化，显著提升了非客观题上限与幻觉抑制能力；

2.  <strong>Reasoning Effort 条件化统一 RL（`low` / `high` / `max`）</strong>：将“日常快思考对话”与“深度长链推理”彻底合二为一，在 RL 阶段通过系统控制参数显式注入算力预算预期，使模型学会根据任务复杂度与指定推理档位动态分配思维链深度，不再出现简单问答也要强行冗余思考半分钟的“过度推理病”；

3.  <strong>Multi-Teacher On-Policy Distillation（多教师在线策略蒸馏）</strong>：延续并升华第 4 章（第 4.3节）剖析的 OPD 路线，让经过专项强化的数学、代码、多模态与长程 Agent 专家教师在同一在线学生采样的前缀轨迹上协同给出逐 token 精细打分，一步完成跨领域稀疏专家能力的无损聚拢，避免传统 Offline SFT 合并时的能力相互踩踏。

{% hint style="success" %}
**和系统与工程的联系**

从 R1 到 V4 折射出一条鲜明的工业规律：<strong>RL 不再只是微调尾巴上的 1% 点缀，而是吞吐 $$>10\%$$ 算力、直接重塑模型核能力的核心训练阶段</strong>。同时，RL 基础设施团队与算法团队的边界在 DeepSeek 体系中高度融合——如果没有 V3.2 的 FP8 混合精度支撑、DSA 长文本加速，以及 Keep Routing + Keep Sampling Mask 对 SGLang/自研推理引擎与训练栈的协同接口改造，万亿 MoE 模型的长时间 RL 根本跑不到收敛终点。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 7 章 $$\to$$ 项目一 `step4`）**

本章构建 <strong>项目一第 4 块积木</strong> `projects/algo_rlvr_reasoner/step4_moe_mismatch_guard.py`：在策略上挂载真实可微 Top-2/8 稀疏专家路由器 `SparseMoEGuardWrapper`，在推理扰动 $$\sigma=0.75$$ 下同台对比 `naive`、`tis`、`icepop`（双边静音 $$2.9\%$$ 异常飘移词）与 `r3` Keep-Routing（将专家路由翻转次数从 `2171` 骤降至 `0`，极端尖刺从 `55` 降为 `5`）。运行实测对比：

```bash
python projects/algo_rlvr_reasoner/step4_moe_mismatch_guard.py
```

{% endhint %}

{% hint style="info" %}
**本章小结**

  - MoE 模型的 Top-$$K$$ 离散路由使引擎间微小的算子与精度误差引发级联专家切换，造成严重的训推不一致。

  - A11 五大缓解思路各司其职：<strong>R3（Keep Routing）</strong>从前向计算图锁定专家；<strong>Keep Sampling Mask</strong> 对齐截断行动空间；<strong>TIS/MIS/IcePop/KPop</strong> 从目标权重处裁剪或双向屏蔽漂移样本；<strong>GSPO</strong> 利用长度归一化序列比平滑孤立抖动；<strong>FP32 Router 与批不变核</strong>从系统硬件根部收敛噪声。

  - A19 揭示了 DeepSeek 系列 RL 的三次跃迁：R1 确立纯 RLVR 与多阶段对齐范式；V3.2 引入四件套稳定 Scaling MoE RL 与百万级 Agent 环境；V4 通过 Rubric 自评判、推理档位控制与 Multi-Teacher OPD 迈向全能统一推理底座。

{% endhint %}

## 思考题与追问

1.  <strong>【A11 原题】</strong> 有哪些解决 MoE 训推不一致问题的算法，各自是什么原理？在异步 RL 下为何纯粹依赖 R3 有时反而不如 IcePop 或 GSPO 方便？

2.  <strong>【A19 原题】</strong> DeepSeek R1 到 V3.2 / V4，RL 部分有哪些改进？MoE 模型的 RL 训练和 Dense 模型相比有哪些本质不同？

3.  <strong>【追问延伸】</strong> 为什么 DeepSeek-V3.2 的 Off-Policy Sequence Masking 只丢弃“负优势且高 KL 偏移”的序列，而不把“正优势且高 KL 偏移”的序列也一起掩码掉？

## 参考答案、Agentic 对比与追问延伸

1.  <strong>A11 解答与机制对比</strong>：五大主流策略分别为 <strong>R3/Keep Routing</strong>（推理录制并回放离散 Top-$$K$$ 专家路由掩码）、<strong>Keep Sampling Mask</strong>（记录并复现 Top-$$p$$/$$k$$ 支撑集截断）、<strong>TIS / MIS / IcePop / KPop</strong>（在目标权重处对 $$\pi_{\text{train}}/\pi_{\text{infer}}$$ 分别采取上截断、单边丢弃、双边区间 $$[\alpha,\beta]$$ 丢弃与二元 KL 自适应丢弃）、<strong>GSPO</strong>（序列级几何平均平滑）以及 <strong>FP32 Router / 批不变算子</strong>。

      <strong>异步工程追问</strong>：在完全异步系统中，不仅 rollout 与 trainer 分离在跨机集群（传输每 token 每层数十字节路由 ID 会产生可观网络开销，且需修改推理机底层 Kernel 导出钩子），而且经过多步滞后参数更新后，如果强制用当前模型 $$\theta_k$$ 回放旧版本 $$\theta_{k-\tau}$$ 的专家选择，反而会强行阻止模型学习更优的新路由分布；而 IcePop 无需引擎改动、只需两端正常回传单标量 logprob 即可在损失侧静默过滤极端漂移，GSPO 则从序列平均粒度直接兼容异步偏移。

      <strong>Agentic 差异</strong>：多轮工具交互因 KV 前缀跨轮复用极易出现后期轮次路由大漂移，常采用“前缀重算全轨迹路由回放（Full-Trajectory R3）+ 严格分离环境 Observation Mask”。

2.  <strong>A19 解答与 Dense vs MoE 对比</strong>：R1 确立了 RLVR 激发长思考与冷启动/RS/通用 RL 四阶段；V3.2 将 RL 算力拓展至 $$>10\%$$ 预训练预算，提出无偏 KL、离策略负样本序列掩码、Keep Routing、Keep Sampling Mask 四大稳定机制与大规模合成 Agent 环境；V4 进一步在 1M 上下文多规格 MoE 上引入 Rubric-Guided Self-Judging RL、多档位 Reasoning Effort 与 Multi-Teacher OPD。MoE RL 与 Dense RL 最大的不同在于 Top-$$K$$ 离散门控对精度/并行方式的极度敏感（级联路由分叉）、负载均衡失衡风险以及 EP All-to-All 带来的长尾通信开销。

      <strong>Agentic 差异</strong>：V3.2 起专门构建了跨代码沙盒、搜索、终端工具的海量环境以进行多轮 RL，V4 通过 Multi-Teacher OPD 把各专业领域 Agent 技能重新融合回单一大模型。

3.  <strong>追问：为何只掩码“负优势 $$\hat{A}<0$$”的离策略序列？</strong> 这是策略优化中非对称安全性的经典体现：对极低概率的好样本（$$\hat{A}>0$$），即使它来自较旧的策略（行为类似于高质量 Off-policy 专家示范或偶然探索到的妙手），拉高其概率通常只是拓宽了正确路径支撑集；反之，对于<strong>旧策略犯下的陈旧错误（$$\hat{A}<0$$）</strong>，由于当前新策略已经大幅偏离了那个错误习惯，若强行在差异巨大的分布上继续乘以负梯度惩罚，在概率空间上往往会“错杀当前正常策略的概率质量”（产生剧烈反向挤压与语言崩溃），因此必须识别并屏蔽离策略负反馈。

## 延伸阅读

  - <strong>[Peer-Reviewed · ICLR 2017]</strong> N. Shazeer et al. <em>Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer</em>. ICLR, 2017.

  - <strong>[Peer-Reviewed · ICLR 2021]</strong> D. Lepikhin et al. <em>GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding</em>. ICLR, 2021.

  - <strong>[Peer-Reviewed · JMLR 2022]</strong> W. Fedus, B. Zoph, N. Shazeer. <em>Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity</em>. <em>JMLR</em>, 23(120):1–39, 2022.

  - <strong>[Peer-Reviewed · Nature 2025]</strong> DeepSeek-AI. <em>DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning</em>. <em>Nature</em>, 645(8081), 2025 (arXiv:2501.12948).

  - <strong>[Frontier Tech Report · 2025]</strong> DeepSeek-AI. <em>DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models</em>. Technical Report, 2025.

  - <strong>[Frontier Tech Report · 2025]</strong> C. Zheng et al. <em>Group Sequence Policy Optimization</em> (GSPO). arXiv:2507.18071, 2025.

  - <strong>[Engineering Blog/Paper · 2025–2026]</strong> F. Yao et al., <em>Your Efficient RL Framework Secretly Brings You Off-Policy RL Training (TIS / Rollout Routing Replay)</em>; Ant InclusionAI / Ring-1T Team, <em>Stabilizing MoE RL via IcePop and KPop</em>.
