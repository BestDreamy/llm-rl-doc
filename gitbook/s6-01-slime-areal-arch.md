# `slime` 与 `AReaL` 架构深度剖析

{% hint style="info" %}
**本课目标**

  - 从系统瓶颈诊断哲学切入，深度剖析两大明星开源框架 <strong>AReaL</strong> 与 <strong>slime</strong> 对 RL Rollout 瓶颈截然不同却殊途同归的洞察；

  - 沿着完整一条轨迹从 Prompt 池出发到权重回流的全路径，彻查 <strong>slime 内部数据流、Megatron-LM 原生深度集成机制以及 Loss 精确实现细节</strong>；

  - 理解二者各自在长程思维链、千亿 MoE 与 Multi-Turn Agentic RL（TITO）场景下的架构优劣势。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[胶水作坊期 · 2023]</strong> TRL / DeepSpeed-Chat（2023）以串行 HuggingFace `generate()` + PyTorch Trainer 开启 LLM RLHF 开源实践；

  - <strong>[共卡重分片基准 · 2024.09]</strong> <strong>VeRL HybridFlow</strong>（2024.09）以 3D HybridEngine 实现训练与推理并行形态切换零冗余拷贝；

  - <strong>[流式全异步与垂直硬核时代 · 2025–2026]</strong> <strong>AReaL</strong>（2025.05）确立纯异步生产—消费双池与 Decoupled PPO；<strong>slime / Miles</strong>（THUDM, 2025–2026）深度整合 SGLang + `sgl-router` + Megatron-LM CUDA IPC 分桶同步 + APRIL + TITO，专精千亿 MoE 与 Agentic RL。

{% endhint %}

如果说早期的 RL 框架（如早版 TRL、朴素 DeepSpeed-Chat）还停留在把 HuggingFace `generate()` 与 PyTorch Trainer 用胶水脚本粘在一起的“手工作坊阶段”，那么 <strong>AReaL</strong> 与 <strong>slime</strong> 则代表了 2025–2026 年大模型 RL 架构演进的最高工程水准——它们不约而同把重点锚定在了最消耗算力的 <strong>Rollout 系统吞吐与训推一体化闭环</strong>上，却基于不同的核心判断走出了两套极具代表性的架构体系。

## 同病不同方：AReaL 与 slime 对 Rollout 瓶颈的相反诊断

面对“70%$$\sim$$90% 训练时间耗在 Rollout 上”这一同一个现象，AReaL 与 slime 团队给出的<strong>根因归属（Bottleneck Diagnosis）与首要发力点截然不同</strong>（表 14.1 与图 14.1）：

![](assets/s6-01-slime-areal-arch-1.svg)

*图 14.1　AReaL 与 slime 对 RL Rollout 瓶颈的诊断视角与架构演进对比*

**表 14.1　AReaL 与 slime 的核心系统哲学、瓶颈认知与技术栈对照**

| 剖析维度 | AReaL（Ant / InclusionAI） | slime（THUDM / 智谱及社区） |
| :--- | :--- | :--- |
| 对 Rollout 瓶颈的第一性诊断 | <strong>调度同步阻塞（Sync Barrier）与尾延迟长尾木桶效应</strong>——只要还要等整批最慢样本全部生成完才能进训练，集群利用率必崩 | <strong>单卡/多卡引擎效率、权重同步滞后与多轮 Agent 胶水瓶颈</strong>——推理速度本身不够快、长前缀重复算、千亿 MoE 与 Megatron 训推对接难 |
| 解决长尾的招牌武器 | <strong>全异步流式无阻塞 + Interruptible Partial Rollout</strong>（允许任何一条长链跨越多次权重版本接力跑完） | 同步/异构兼备，异步下核心亮牌是 <strong>APRIL（Active Partial Rollouts）</strong>（多发少收、主动 `/abort_request` 长尾）+ 灵活水平弹性扩缩 |
| 算法层如何配合 | 发明 <strong>Decoupled PPO</strong> 目标函数 + 队列 Staleness 上限控制，让 Trainer 稳吃陈旧度 $$2\sim 4$$ 步的纯异步样本 | 强调<strong>高度可插拔的近 On-Policy 鲜度控制</strong>与算法精度保护（原生集成 TIS / IcePop / GSPO / R3 Keep Routing） |
| 对 Megatron / 推理引擎耦合度 | 高度抽象与标准化：支持接 SGLang/vLLM 与 Megatron/FSDP2，通过抽象 Controller 解耦调度器与底层引擎 | <strong>极度垂直深度共生 SGLang + Megatron-LM</strong>：将 `sgl-router`、CUDA IPC Bucketed Sync、DeepEP、FP8 与自定义 TITO Generate 一体打通 |
| 最擅长典型场景 | 长思考 CoT 方差极大、极度追求单集群最高样本吞吐、且团队能够接受有界 Off-policy 异步演进的 RLVR 训练 | 千亿级稀疏 <strong>MoE RL</strong>、需要高并发 Radix 前缀复用的 <strong>Multi-Turn Agentic RL</strong>，以及必须高度对齐 Megatron 工业训推精度的场景 |

简言之，<strong>AReaL 像一位宏观流式分布式系统架构师</strong>——用完全打破同步边界、结合算法创新（Decoupled PPO）强行消化多步异步误差的方式彻底抹平一切等待气泡；而 <strong>slime 则像一位深耕 SGLang 与 Megatron 底层指令集的硬核性能极客</strong>——围绕 SGLang RadixAttention、Tensor-Bucket CUDA IPC、`sgl-router` 和 APRIL 过采样把单卡极限、千亿 MoE 训推对齐以及 Agentic TITO 多轮管道擦亮到极致！

{% hint style="info" %}
**同行评审文献原文摘录：Sheng et al. (<em>EuroSys</em>, 2025, HybridFlow) & Fu et al. (<em>NeurIPS</em>, 2025, AReaL)**

<strong>原文摘录 1（EuroSys 2025，混合控制器范式）：</strong>

> “Traditional RL frameworks execute the dataflow using a single controller to instruct both intra-node computation and inter-node communication... We propose HybridFlow, which combines single-controller and multi-controller paradigms in a hybrid manner to enable flexible representation and efficient execution of the RLHF dataflow.”

<strong>原文摘录 2（NeurIPS 2025，AReaL 全异步解耦与 Chen 氏陈旧度控制）：</strong>

> “We present AReaL, a fully asynchronous RL system that completely decouples generation from training... balances the workload of rollout and training workers to control data staleness, and adopts a staleness-aware PPO variant to better handle outdated training samples.”

<strong>核心中文意译：</strong>现代开源 RL 系统沿着控制流进化出清晰脉络：HybridFlow（VeRL）以单/多控制器混合打破旧单控瓶颈，slime 围绕 Ray 控制面把 SGLang 与 Megatron 工业算子焊成毫秒级分桶闭环，而 AReaL 进一步拆掉同步时间栅栏以流水双池把长尾消除到底。

{% endhint %}

## 全链路显微镜：slime 数据流、Megatron 深度耦合与 Loss 实现

下面沿数据从无到有、再反哺权重的一整圈生命周期，完整拆解 <strong>`slime` 框架</strong>（图 14.2）的三大核心内核模块。

![](assets/s6-01-slime-areal-arch-2.svg)

*图 14.2　`slime` 框架端到端全闭环数据流与权重同步架构*

### 一、slime 内部的数据流（Data Flow）

`slime` 通过 Ray 将系统干净地划分为三个独立协作平面：<strong>Rollout Plane（SGLang + Router）</strong>、<strong>Data Buffer Plane（中央数据缓冲区）</strong> 与 <strong>Training Plane（Megatron / FSDP）</strong>：

1.  <strong>Prompt 采样与分发</strong>：`Rollout Manager` 从数据集中拉取一批原始 Prompt（或 Agent 任务初始环境配置），支持开启 <strong>Over-Provisioning（如 APRIL 目标收集 32 组但并发投递 48 组请求）</strong>，经由负载均衡、支持前缀粘性路由的 <strong>`sgl-router`</strong> 分发给背后多个独立的 SGLang 引擎实例；

2.  <strong>SGLang 原生生成与 TITO 轨迹录制</strong>：对于单轮推理，SGLang 一次性生成响应并同时回传真实采样概率 `rollout_logprobs`（以及可选的 R3 专家路由编号）；对于多轮 Agentic RL，用户注册一个极其轻量独立的异步 Python `custom_generate_fn`，通过 <strong>TITO（Token-In Token-Out）</strong> 接口直接向 `sgl-router` 递送精确 Token ID 数组而非反复经过不可靠的 `apply_chat_template` 编解码，彻底杜绝多轮拼接出现“Retokenization Drift（Token 边界漂移错位）”；

3.  <strong>异步环境打分与长尾主动中止（APRIL）</strong>：每生成一条或一轮便立即进入非阻塞异步 Verifier（规则校验 / 远程沙盒 / ORM 模型）。在 APRIL 模式下，一旦达标数量集齐，Controller 立刻调用 SGLang `/abort_request` 中止拖后腿请求、释放 KV 显存并回收前缀封装进完整或未完的 `Sample` 结构；

4.  <strong>Data Buffer 统一汇总、动态过滤与 Advantage 计算</strong>：所有带有 `[tokens, loss_mask, rollout_logp, reward, version]` 的 `Sample` 对象流入集中式 `Data Buffer`（由中心控制面或自定义筛选插件接管）。在这里就地完成：组内全对/全错样本剔除（DAPO Dynamic Sampling）、GRPO / Reinforce++ 优势计算 $$\hat{A}_i$$，随后按 Megatron 各数据并行组（DP）需要切分并排序打包下发。

### 二、slime 是如何与 Megatron-LM 深度结合的？

区别于很多早期框架仅仅把 HuggingFace FSDP 当成主力、对 Megatron 仅作粗糙外包，`slime` <strong>从设计之初就将 Megatron-LM 作为头等公民训练后端</strong>，重点攻克了三大耦合硬骨头：

1.  <strong>5D 并行变长 Sequence Packing 与 DP/PP 负载均衡（Load-Balanced Data Dispatch）</strong>：在把不同长度轨迹喂进 Megatron 前，`slime` 利用启发式负载均衡算法（如 <strong>Karmarkar-Karp 算法</strong>）将各种长短不一的 `Sample` 动态组合拼装为总 token 数几乎严格相等的多个 Micro-Batch。这不仅通过 FlashAttention `cu_seqlens` 实现了接近 100% 有效算力 Packing，还防止在开启 <strong>PP（流水并行）与 CP（上下文并行）</strong> 时因为某个 DP Rank 分到过长样本而导致全机同步等待；

2.  <strong>原生打通 DeepEP、FP8 与 R3（Keep Routing）</strong>：依托 Megatron-Core 算子栈，无缝支持千亿稀疏 MoE 的 EP 专家并行与训练/推理高精度控制，并能接收来自 SGLang 的推理期路由索引钩子进行强一致性训练重算；

3.  <strong>核心黑科技：Flattened Tensor-Bucketed Weight Sync（扁平化分桶权重极速回流）</strong>！

      这是最容易卡脖子之处——Megatron 里模型权重按 5D 并行高度切碎（TP+PP+EP），而 SGLang 侧可能跑着一套完全不同的并行拓扑（比如 Attention DP + Wide-EP + 不同 TP 度），直接逐个张量 RPC 传输成千上万个参数片会拖垮系统！`slime` 的工程解法极其优雅：

      - Trainer 更新完优化器后，先把本地属于相同并行形态的小张量碎片<strong>按统一配置拼装并合并打包进若干个连续大内存块（Flattened Contiguous Buckets，例如每桶 512 MB）</strong>，再按需在局部做轻量化 Gather 转换布局（如恢复完整 Attention/FFN）；

      - <strong>共卡模式（Colocated）</strong>：Trainer 将权重切片通过 <strong>CUDA IPC 句柄（`cudaIpcGetMemHandle`）零拷贝内存直接分享给同卡上的 SGLang 实例</strong>——就像同屋合租的两个人直接把自家冰箱门钥匙号递给室友开吃，不用先寄快递回家再拆箱（无需经过 Host 内存也不走网络），使几十 GB 参数刷新在 <strong>数百毫秒到 1 秒内完成</strong>；随后立刻销毁临时 Bucket、让训练侧 `offload` 或释放显存把 HBM 还给推理；

      - <strong>分离模式（Disaggregated）</strong>：则使用预先建好的一条专用 <strong>NCCL 广播组（Flattened Bucket NCCL Broadcast / RDMA）</strong> 从 Megatron Rank 0/Source Bucket 直接高速刷向远程 SGLang GPU 池！

### 三、slime 里面的 Loss 到底是怎么计算的？

拿到来自 Data Buffer 的 packed batch 后，Megatron 训练引擎先做一轮全局前向（带必要时的参考模型 $$\pi_{\text{ref}}$$ 对数概率重算，以及旧训练侧策略 $$\pi_{\text{old\_train}}$$ 或直接沿用 `rollout_logp`），然后在一个高度可定制的 `loss_function` 中精确完成以下五步运算：

1.  <strong>Token-Level 严格掩码提取（精确过滤 Prompt 与 Tool Return）</strong>：

      仅对 `loss_mask == 1` 的所有模型自回归生成位展开损失（如果是多轮 Agentic TITO 对话，中间每一段 `<tool_response>...</tool_response>` 环境反馈的 `loss_mask` 均为 `0`，彻底隔离环境噪声）：

    $$
\ell_t = -\min\!\Big( r_t \hat{A}_t,\; \operatorname{clip}(r_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}})\hat{A}_t \Big) + \beta \hat{D}_{\text{KL}}^{(k_3 / \text{unbiased})}(t)
$$

      公式左边是带负号的 PPO/GRPO 安全剪裁回报（PyTorch 最小化负回报等价于最大化正回报），右边加上系数为 $$\beta$$ 的 KL 安全绳正则（若选用无 KL 算法如 DAPO/GSPO 则 $$\beta=0$$）。

2.  <strong>Chunked FP32 LogSoftmax 计算对数概率</strong>：绝不将完整的 $$(T_{\text{pack}} \times V)$$ FP32 Logits 一次性摊开在显存上，而是分段投影（支持多维度 TP 词表切分下分布式 `VocabParallelCrossEntropy` 并行计算 $$\log \pi_\theta(y_t \mid s_t)$$），在节省数十 GB 显存的同时保持最高 FP32 损失计算精度；

3.  <strong>训推不一致联合修正与多种算法一键切换</strong>：结合 `Sample` 中随车传来的推理真值概率 <strong>`rollout_logprobs`（$$\pi_{\text{infer}}$$）</strong> 与当前/旧训练引擎算出的 $$\pi_{\text{train}}$$，直接在损失算子内部无缝挂载 <strong>TIS（Truncated IS）/ MIS / IcePop / KPop 掩码</strong>，并支持一行配置切换 <strong>GRPO / DAPO / GSPO（序列几何平均）/ CISPO / Reinforce++</strong> 等各流派目标；

4.  <strong>CP（Context Parallel）与 DP 跨卡无偏归一化</strong>：由于单个 Sequence Pack 可能被 CP 横切、又跨了多个 DP Micro-Batch，最后归约时先在单条序列内部或全局 Batch 内按 `sum(loss * loss_mask)` 累加，再除以经过跨 DP/CP 全局同步统计出的精确有效 Token 总数（`global_valid_tokens`）或序列数（GRPO Sequence Mean vs DAPO Token Mean 可配），<strong>彻底规避第 11 章（第 11.2节）警示的长度不均偏差与多 Reduce 坑</strong>。

{% hint style="info" %}
**Agentic RL 场景差异**

`slime` 的架构设计天然针对 <strong>Multi-Turn Agentic RL</strong> 踩平了两大最深坑：

1.  <strong>TITO（Token-In Token-Out）彻底根治对话模板漂移</strong>：看一个真实踩坑案例——假设第 1 轮模型生成的最后两个 Token 是 `"foo"`（Token 312）和换行符 `"\n"`（Token 198）；传统做法先把全对话还原成大字符串、拼上工具返回值再整段调用 `encode()`，结果 BPE 分词器看到 `"\n"` 紧挨着工具段开头一个空格，顺手就把它俩合并成了一个全新 Token 8842（`"\n "`）！仅仅多合出了这 1 个 Token ID，SGLang 前面攒下的上万词 Radix KV 树瞬间废掉，训练端收到的 `rollout_logprobs` 长度还比新序列短了一拍，对不上号的错位梯度直接把训练炸毁！`slime` 允许 `custom_generate_fn` 全程把整数 Token ID 数组当“传家宝”直通 SGLang 与 Megatron；

2.  <strong>`sgl-router` 前缀粘性路由 + RadixAttention</strong> 让几十轮沙盒反馈回流推理节点时天然命中既有 KV 前缀缓存，使原本重算开销呈 $$O(T^2)$$ 暴增的 Agent 推理加速数倍以上。

{% endhint %}

{% hint style="success" %}
**动手试试：实验 A —— TITO 防边界漂移脚本 + `slime` 分离式异步启动模板**

下面纯 Python 最小演示把 Agent 工具踩坑现场搬进代码（看“字符串往返编码”如何把 `[312, 198]` 合并歪成 `[312, 8842]`），随后附上完整的 `slime` 分离异步 MoE 启动命令：

```python
import re

# 1. TITO vs 传统字符串拼装导致的 BPE Retokenization Drift 最小可运行复现:
ID_TO_TXT = {312: "foo", 198: "\n", 220: " "}
PAT = re.compile(r"foo|\n |\n| ")
TXT_TO_ID = {"foo": 312, "\n ": 8842, "\n": 198, " ": 220}

def toy_bpe_encode(text: str):
    return [TXT_TO_ID[m] for m in PAT.findall(text)]  # BPE 看到 "\n " 贪心合并成 8842!

gen_ids = [312, 198]                                  # 第 1 轮生成 "foo\n"，对应 2 条 rollout_logprobs
tool_prefix = " "                                     # 工具输出起始前导空格

naive_ids = toy_bpe_encode("".join(ID_TO_TXT[i] for i in gen_ids) + tool_prefix) # 错误: 文本拼完重编码!
tito_ids  = gen_ids + toy_bpe_encode(tool_prefix)     # TITO: 整数 ID 列表直通 SGLang，仅对新增段编码后拼接!
print(f"Naive重编码={naive_ids} (len={len(naive_ids)} 长度错位!) vs TITO={tito_ids} (len={len(tito_ids)} 严格对齐)")

# 2. slime 将 Megatron Trainer 与 SGLang Rollout 分池解耦的典型配置片段:
# python train_async.py \
#   --actor-num-nodes 2 --actor-num-gpus-per-node 8 \
#   --rollout-num-gpus 32 --colocate false \          # 独立 32 卡 SGLang 推理池水平扩容
#   --tensor-model-parallel-size 4 --expert-model-parallel-size 8 \
#   --pipeline-model-parallel-size 2 --context-parallel-size 2 \
#   --advantage-estimator grpo --use-tis --tis-clip 2.0 \
#   --over-sampling-batch-size 64 --rollout-batch-size 32 \ # APRIL 过采样主动中止长尾
#   --custom-generate-function-path agent_tito_loop.generate_with_sandbox
```

<strong>代码逐行拆解</strong>：第 14 行还原了多轮 Agent 最致命的 Bug——原本第 1 轮占 2 个 Token 的 `[312, 198]`，一经“`decode()` 回文本拼后缀再 `encode()`”就会把末尾换行与工具前导空格吞并成新词 `8842`；第 15 行 `tito_ids` 原样封存第 1 轮整数 ID 及其 `loss_mask=1`、`rollout_logprobs` 索引；第 19–26 行以 `--colocate false` 打开物理分离池并启用 APRIL 与 TIS。

{% endhint %}

{% hint style="success" %}
**动手试试：实验 B —— Megatron 8-Rank DP 变长轨迹负载均衡（朴素切分 vs 启发式均衡打包）**

在 Data Buffer 把 64 条长短悬殊（25% 长推理 8k–16k vs 75% 短响应 400–2200 tokens）的序列派发给 Megatron 8 个 DP Rank 时，下面 15 行脚本验证均衡分桶（LPT/Karmarkar-Karp 思想）如何一举抹平反向同步等待：

```python
import random

rng = random.Random(2026)
samples = [rng.randint(8000, 16000) if rng.random() < 0.25 else rng.randint(400, 2200) for _ in range(64)]
dp = 8
naive_bins = [sum(samples[i*8:(i+1)*8]) for i in range(dp)]      # 朴素顺序每卡分 8 条

bal_bins = [0] * dp
for s in sorted(samples, reverse=True):                          # LPT/KK 负载均衡分配到最轻 Rank!
    bal_bins[min(range(dp), key=lambda k: bal_bins[k])] += s

mean_tok = sum(samples) / dp
print(f"Naive max={max(naive_bins)} min={min(naive_bins)} -> barrier_idle={(max(naive_bins)-mean_tok)/max(naive_bins)*100:.1f}%")
print(f"Balanced max={max(bal_bins)} min={min(bal_bins)} -> barrier_idle={(max(bal_bins)-mean_tok)/max(bal_bins)*100:.1f}%")
```

<strong>代码逐行拆解</strong>：第 6 行按生成抵达顺序直接平均分给 8 张卡；第 8–10 行按从长到短优先把最长样本塞给当前负载最轻的 Rank（与 `slime` Data Buffer 在 Megatron 分派前的 Karmarkar-Karp / 均衡打包同源）。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：TITO 零错位、DP 均衡打包降气泡与 AReaL / slime 系统实效对比**

运行实验 A、B 脚本，并与 `slime` / `AReaL` 开源生产实测表现对比：

  - <strong>实验一（BPE 往返重分词边界撕裂实测）</strong>：输入第 1 轮真实采样序列 `gen_ids = [312, 198]`（2 个概率记录）拼接工具前导空格 `" "`：传统字符串重编码产出 <strong>`naive_ids = [312, 8842]`（总长仅 $$\mathbf{2 \neq 3}$$！）</strong>，直接导致后续全部 Token 索引前移错位、无法匹配 `rollout_logprobs` 且使 SGLang Radix 前缀失效重算；而 <strong>`TITO` 严格产出 `[312, 198, 220]`（总长 3）</strong>，前 2 位与推理 KV 树和行为概率实现 <strong>100% 比特级对齐</strong>。

  - <strong>实验二（8-Rank DP Sequence Packing 负载均衡实测，$$64$$ 条混合序列均载 `23,603 toks`）</strong>：朴素按到达顺序切块导致最重 Rank 暴食 <strong>45,540 tokens</strong> 而最轻卡仅 <strong>9,176 tokens</strong>（极差 $$\mathbf{1.93\times}$$），拖累全组反向同步栅栏损失 <strong>$$\mathbf{48.2\%}$$</strong> 有效算力；换用均衡分桶后，8 张卡全部紧锁在 <strong>`[23,380, 23,933]`</strong> 之间（极差仅 $$\mathbf{1.01\times}$$），DP 反向空转浪费从 $$48.2\%$$ 断崖跌至 <strong>$$\mathbf{1.4\%}$$！</strong>

  - <strong>实验三（系统形态工程实效对照）</strong>：`slime` 借助扁平张量桶 + CUDA IPC 将几十 GB Megatron 参数向共卡 SGLang 的同步开销压缩进 <strong>百毫秒至 1 秒量级</strong>，并在 15–30 轮代码 Agent 任务下借助 `sgl-router` 粘性路由与 RadixAttention 保留 $$85\%+$$ 历史前缀 KV 复用；`AReaL` 则在无固定栅栏的纯长思考 CoT 任务中借助 Interruptible Partial Rollout 实现接近 $$\mathbf{2.77\times}$$ 的异步集群加速比。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 14 章 $$\to$$ 项目二 `stage4` 完备）**

本章在 `projects/infra_async_engine/stage4_async_tito_scheduler.py` 中装配工业 Agentic 基础设施的两把核心卡尺：<strong>`MiniBPETokenizer`</strong>（精确还原字符串拼接重编码如何把旧 `[10]` 合并错位成 `[99, 31]` 并撕裂 `rollout_logprobs`）与 <strong>TITO 整数 ID 直拼保护</strong>（锁定 `[10, 11, 31]` 与 `loss_mask=0`）。立即运行第 4 站完整异步调度与 TITO 压测：

```bash
python projects/infra_async_engine/stage4_async_tito_scheduler.py
```

{% endhint %}

{% hint style="info" %}
**本章小结**

  - I13：<strong>AReaL</strong> 认为 RL 最大瓶颈在<strong>同步阻塞栅栏与极端时间长尾</strong>，于是选择“100% 流式异步 + Interruptible Partial Rollout + Decoupled PPO”从系统调度和算法双重彻底打破同步障碍；<strong>slime</strong> 认为瓶颈在<strong>推理引擎前沿吞吐、长前缀复用、APRIL 近同策略保鲜以及 Megatron MoE 权重高速协同</strong>，于是构建“SGLang + `sgl-router` + Data Buffer + Megatron CUDA IPC”的垂直工业闭环。

  - I15：`slime` 数据经 `Rollout Manager -> sgl-router/SGLang (TITO + APRIL) -> Verifier -> Data Buffer -> Karmarkar-Karp 均衡打包 -> Megatron 5D Actor -> 分桶 CUDA IPC/NCCL 权重回推` 闭环流动；Loss 层采用精确 Token 掩码 $$m_t$$、Chunked FP32 Vocab Parallel LogSoftmax，原生集成 `rollout_logprobs` 纠偏（TIS/IcePop）与全局无偏归一化。

{% endhint %}

## 思考题与追问

1.  <strong>【I13 原题】</strong> AReaL 和 slime 对 RL Rollout Bottleneck 的理解有什么根本不同？这些不同理解各自如何直接塑形了它们的系统与算法架构？

2.  <strong>【I15 原题】</strong> 在 slime 框架里，训练数据是怎么完整流转的？它是如何与 Megatron-LM 深度结合的？最终策略 Loss 又是怎么精确算出来的？

3.  <strong>【追问延伸】</strong> 为什么在多轮 Agentic RL 中，`slime` 和 `AReaL` 等前沿系统越来越强调必须支持 <strong>TITO（Token-In Token-Out）</strong>，而不是沿用简单易写的“字符串对话历史 + `tokenizer.apply_chat_template`”？

## 参考答案、Agentic 对比与追问延伸

1.  <strong>I13 解答</strong>：

      - <strong>AReaL 视角</strong>：把 RL 视为被“同步批处理栅栏”与“长尾木桶效应”锁死的异步流式生产者—消费者问题。为了彻底消滅任何一方停顿空转，它不仅打造了全异步无等待架构和可中断 Partial Rollout，还进一步用 <strong>Decoupled PPO</strong> 从数学公式层面允许训练端安全吃下陈旧度较高的离线滞后轨迹。

      - <strong>slime 视角</strong>：聚焦如何围绕 <strong>SGLang</strong> 与 <strong>Megatron-LM</strong> 榨出最高工业极限吞吐与千亿 MoE 稳定性——以 `sgl-router` Radix 复用解决前缀冗余，以 <strong>APRIL</strong> 过采样截断解决长尾同时维持近 On-Policy 鲜度（减小极端 Staleness），以<strong>扁平化 Tensor Bucket CUDA IPC</strong> 扫清跨 5D 并行权重热更新瓶颈，并与 Megatron DeepEP/FP8/R3 严密对齐。

2.  <strong>I15 解答</strong>：

      - <strong>数据流</strong>：Prompt 经 `Rollout Manager` 调 SGLang（通过 `sgl-router`、支持 APRIL 中止及自定义 TITO 生成）采出轨迹和真实 `rollout_logprobs` $$\to$$ Verifier 打分并打上 $$0/1$$ `loss_mask` 写入中央 `Data Buffer` $$\to$$ 过滤并算好优势 $$\hat{A}_i$$ 后经 Karmarkar-Karp 均衡打包发入 Megatron Actor $$\to$$ 反向更新权重并打成连续大张量桶经 CUDA IPC/NCCL 秒级推回 SGLang。

      - <strong>Megatron 结合</strong>：原生接入 TP/PP/CP/EP/DP 5D 并行与 Sequence Packing，直接打通 DeepEP 与 MoE 路由回放，并克服多维切片向推理异构拓扑转换的高效 Bucketing 同步瓶颈。

      - <strong>Loss 计算</strong>：在有效生成位掩码 $$m_t=1$$ 下通过分块 FP32 `VocabParallelCrossEntropy` 算精准 $$\log\pi_\theta$$，联合缓冲的 `rollout_logprobs` 计算 TIS/IcePop 修正项与 GRPO/GSPO/DAPO 损失，严格按全局跨 DP 有效 token/样本总量归一化。

3.  <strong>追问：为什么 Agentic RL 必须用 TITO（Token-In Token-Out）？</strong> 因为 BPE 分词器具有上下文合并特性（Non-Canonical Tokenization）！假设模型第 1 轮实际生成的最后一个词元片段是 `[tok_A, tok_B]` 对应的文本，当外部工具拼接了后缀文本后再整段用 `tokenizer.encode(full_text)` 重新编码时，边界处极可能重新合并成另一个完全不同的 Token `[tok_C]`！一旦 ID 错位，不仅此前推理侧辛辛苦苦算好的 Radix KV Cache 前缀全部因 1 个 Token 错位瞬间失效重算，更灾难的是：<strong>训练时拿到的旧 `rollout_logprobs` 长度、索引和对应词表项跟新序列完全对不上号</strong>，直接制造严重分布失真与梯度崩溃。TITO 全程保存原始生成 Token ID 数组并仅对新增外部 Tool 观测段单独编码后直接拼接整数 ID，完美彻底杜绝上述边界撕裂。

## 延伸阅读

  - <strong>[Peer-Reviewed · 异步 Actor-Learner 先驱]</strong> Espeholt, L., et al. <em>IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures</em>. ICML, 2018.

  - <strong>[大规模张量与流水并行]</strong> Shoeybi, M., et al. <em>Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism</em>. arXiv:1909.08053, 2019.

  - <strong>[Peer-Reviewed · Radix 前缀引擎]</strong> Zheng, L., et al. <em>SGLang: Efficient Execution of Structured Language Model Programs</em>. NeurIPS, 2024.

  - <strong>[Peer-Reviewed · 混合控制器架构]</strong> Sheng, G., et al. <em>HybridFlow: A Flexible and Efficient RLHF Framework (VeRL)</em>. EuroSys, 2025.

  - <strong>[Partial Rollout 规范]</strong> Kimi Team. <em>Kimi k1.5: Scaling Reinforcement Learning with LLMs (APRIL / Partial Rollouts)</em>. arXiv:2501.12599, 2025.

  - <strong>[Peer-Reviewed · 全异步 RL 架构]</strong> Fu, W., et al. <em>AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning</em>. NeurIPS, 2025 (arXiv:2505.24298).

  - <strong>[垂直 MoE / TITO 开源引擎]</strong> THUDM / Zhipu. <em>slime: An LLM Post-Training Framework for RL Scaling (SGLang + Megatron-LM)</em>. GitHub Documentation, 2025–2026.
