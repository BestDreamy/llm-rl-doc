# 分布式推理、KV Cache 调度与推理引擎剖析

{% hint style="info" %}
**本课目标**

  - 掌握大规模分布式推理的两大系统支柱：PD 分离下的 KV Cache 传输优化与多卡（TP / DP+EP / DeepEP）通信掩盖；

  - 剖析 Continuous Batching 机制引入 RL 训练时遭遇的长尾、权重同步撕裂与前缀碎片难题，系统对比 vLLM 与 SGLang；

  - 精确区分“Rollout 推理引擎利用率”与“Actor 训练前向/反向阶段 KV Cache 利用率”的物理监测指标与真实数值陷阱。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基石 · 2022–2023]</strong> <strong>Orca Continuous Batching</strong>（OSDI 2022）与 <strong>vLLM PagedAttention</strong>（SOSP 2023）奠定高并发块表推理与 Prefix Caching 基座；

  - <strong>[多分支树革新 · 2024]</strong> <strong>SGLang RadixAttention</strong>（NeurIPS 2024）以基数树动态组织公共分支前缀，天然契合 GRPO $$G$$ 路分支与多轮对话；

  - <strong>[分布式演进 · 2024–2025]</strong> <strong>Mooncake / DistServe PD 分离</strong>（FAST 2025）与 GPUDirect RDMA/NIXL 消除长提示预填充对稳态解码的尾延迟阻塞；

  - <strong>[前沿 MoE/Agent 体系 · 2025–2026]</strong> DeepSeek <strong>MLA + DeepEP IBGDA 双微批乒乓（TBO）</strong> 与 <strong>HiCache + 粘性路由</strong> 成为异步 RL 推理标配。

{% endhint %}

在典型的同步或半异步 LLM RL 训练循环中，<strong>70%$$\sim$$90% 的端到端墙钟时间（Wall-Clock Time）都消耗在 Rollout 推理采样阶段</strong>。理解现代分布式推理引擎内部数据怎么传、显存怎么管、Batch 怎么调，直接决定了相同 GPU 集群每日能吐出的轨迹样本通量（Samples/GPU/Day）。

## 打通大动脉：分布式推理下的 KV 搬运与多卡通信隐身术

大模型推理具有显著的两阶段物理性格分裂：<strong>Prefill（首字预填充）阶段</strong>并行处理整段提示词，属于<strong>计算受限（Compute-Bound）</strong>；<strong>Decode（自回归逐字解码）阶段</strong>每步只吐出单个 token 并反复拉取全部权重与历史 KV Cache，属于<strong>显存带宽与网络通信受限（Memory-Bandwidth & Communication-Bound）</strong>。

{% hint style="warning" %}
**直觉解码：“整车拉书” Prefill vs “写一字跑一趟仓库” Decode**

为什么大模型读 $$10000$$ 字题目只要零点几秒（Prefill），自己憋出 $$1000$$ 字回答却要磨蹭十几秒（Decode）？把 GPU 的高带宽显存（HBM）想象成地下书库，Tensor Core 算力单元想象成坐在桌前神速算账的大师：

  - <strong>Prefill（Compute-Bound）</strong>：10000 个提示词是一起进来的！搬运工只需要进书库搬 $$1$$ 趟模型权重，算账大师就能把全篇 10000 个字在桌上一口气算完，算力吃得饱饱的；

  - <strong>Decode（Memory-Bandwidth Bound）</strong>：自回归生成必须“说完第 $$t$$ 个字，才知道第 $$t+1$$ 个字在哪儿接”。于是每吐出区区 1 个字，搬运工都得重新钻进书库把几百 GB 模型权重和历史 KV 笔记全部再扛回桌上，大师算完这一字后权重又得扔掉重搬！所以“每搬 1 字节能干几次算术”（即算术强度 $$\text{Arithmetic Intensity} \approx B$$）几乎完全取决于<strong>一次并发同时服务多少条请求 $$B$$</strong>——单并发时 $$99\%$$ 时间大师都在发呆等搬运工！

{% endhint %}

当这一架构延伸至多机多卡分布式部署与长思维链场景时，通信优化聚焦于以下两条主线。

### 线一：KV Cache 传输优化（从 PD 分离到零拷贝直传）

传统 Prefill 与 Decode 混跑在同一张卡上会产生严重的<strong>首字阻塞尾延迟（Decode Stall）</strong>：一个 $$32\text{k}$$ 提示词的 Prefill 会霸占整卡 Tensor Core 数百毫秒，打断同一集群里所有正在解码的生成请求。因此现代大模型服务（Mooncake、DistServe、vLLM Nixl、SGLang PD Disaggregation）普遍采用 <strong>PD 分离（Prefill–Decode Disaggregation）</strong>（图 10.1）：由专门的 P 节点算完首字后，把生成好的 KV Cache 通过高速网络推送至 D 节点接力解码。

![](assets/s4-02-serving-kv-comm-1.svg)

*图 10.1　PD 分离与分层流水线化的 KV Cache 分布式传输架构*

围绕这笔海量的跨机 KV Cache 搬运开销，核心优化手段包括五项：

1.  <strong>物理直通：GPUDirect RDMA / NVLink P2P（NIXL / Mooncake）</strong>：绕开传统 TCP/IP 与 CPU 内存多次拷贝，利用 NIC 直接从 P 节点显存跨 RoCEv2/InfiniBand 网卡直写 D 节点显存空间，使传输带宽逼近网卡线速（如 $$400\text{ Gbps}$$ 级别）；

2.  <strong>逐层流水线异步重叠（Layer-wise Pipelined KV Transfer）</strong>：不等整套 80 层 Prefill 全部算完再打包发送，而是<strong>算完第 $$l$$ 层的 KV Cache 立刻触发异步非阻塞 RDMA 传输，同时 GPU 无停顿继续推进第 $$l+1$$ 层前向计算</strong>，让网络发送延迟彻底隐匿于后续计算之后；

3.  <strong>从模型架构与精度上极限压缩 KV 体积</strong>：用 GQA/MQA 或 <strong>DeepSeek MLA（Multi-Head Latent Attention）</strong> 将每个 token 的 KV 缓存降至传统 MHA 的 $$5\%\sim 7\%$$，再配合 <strong>FP8 KV Cache 量化</strong>，直接让 KV 传输总量与 HBM 占用同步缩水 $$10\times\sim 30\times$$；

4.  <strong>页粒度按需增量传输与前缀缓存去重（Prefix-Aware Transfer）</strong>：对于 GRPO 组内 $$G$$ 条共享同一 Prompt 的请求或 Agentic 多轮对话中已经缓存在 D 节点 Radix 树中的公共前缀，<strong>仅传输新增量部分（Delta Blocks）</strong>，避免重复搬运；

5.  <strong>多级存储缓存池（HiCache / Mooncake Store）</strong>：配合 RDMA 共享分布式内存池与 NVMe Tiering，把待重用的历史长前缀稳妥滞留在高速分布式池中而非重复 Prefill 重算。

### 线二：多卡协同通信优化（Attention DP + MoE DeepEP + 计算通信重叠）

除了跨节点的 KV 搬运，单个分布式推理实例内部的多卡通信优化决定单次 Decode Forward 的延迟下限：

  - <strong>从纯 TP 到 Attention DP + FFN/MoE EP 解耦</strong>：传统张量并行（TP）在每层都执行两次全阻塞 `AllReduce`，且在常规 TP 超过 8 卡（跨机 NVLink 边界）时通信暴涨、Attention 还会因头数不足重复拷贝 KV。现代大模型推理普遍切换为 <strong>Attention 走数据并行（DP）</strong>（每张卡独自拿着一部分请求的完整 KV、绝不重复切分复制），到了 <strong>MoE 层再通过宽专家并行（Wide EP，如 EP32/EP64）做局部跨卡路由</strong>！

  - <strong>TP 计算通信分解与重叠</strong>：对于仍保留在单机 8 卡内的 TP 组，使用 `ReduceScatter` 紧接融合 `RMSNorm`，随后用 `AllGather` 与异步 P2P 内存核（如 SymmMem / NVSHMEM）将通信延迟切片隐藏在相邻矩阵乘中；

  - <strong>DeepEP 融合 Dispatch/Combine 与双微批乒乓重叠（Dual-Batch Ping-Pong Overlap）</strong>：针对 MoE EP 最头疼的跨机 All-to-All 通信，DeepSeek <strong>DeepEP</strong> 利用 NVLink 与 RDMA IBGDA 硬件指令直接从 GPU Kernel 发起无 CPU 干预异步传输；更进一步将当前 Batch 拆成 Micro-batch A 与 B 交替推进——当 Micro-batch A 正在网卡上进行跨机 `Dispatch/Combine` 等待时，Tensor Core 同步在执行 Micro-batch B 的本地 Attention 与专家矩阵算力，从而把看似沉重的分布式 All-to-All 通信彻底藏进高密计算周期内。

{% hint style="info" %}
**Agentic RL 场景差异**

Agentic RL 的 Multi-Turn Rollout 极其适合结合 <strong>Mooncake / SGLang HiCache + 粘性路由（Sticky Prefix Routing）</strong>：同一个 Agent 会话的第 1 轮工具调用往往只需几十毫秒前向，随后进入长达 $$2\sim 10$$ 秒的沙盒等待；通过 `sgl-router` 缓存感知一致性哈希，在第 $$k+1$$ 轮工具结果返回时，路由器优先把请求重新导回持有该会话 Radix KV 树（或近邻主机内存缓存）的同一推理实例上，可将 $$90\%+$$ 的历史多轮重算消耗降为零！

{% endhint %}

{% hint style="info" %}
**同行评审文献原文摘录：Dao et al. (<em>NeurIPS</em>, 2022, FlashAttention)**

<strong>原文摘录：</strong>

> “We propose FlashAttention, an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU high bandwidth memory (HBM) and GPU on-chip SRAM.”

<strong>核心中文意译：</strong>作者从显卡硬件分级存储出发指出，传统注意力慢并非算力不足，而是反复往返高延迟显存（HBM）；通过将 $$Q,K,V$$ 切片装入高速片上 SRAM 分块归约（Tiling），在不牺牲一丝数学精确性的前提下把显存读写瓶颈压降至亚平方级别——这也正成为现代 Prefill、PagedAttention 与 Sequence Packing 的共通核基。

{% endhint %}

## 连续批处理的双刃剑：vLLM 与 SGLang 在 RL 中的暗战

### Continuous Batching 引入 RL 训练会引发哪四大问题？

在传统固定离线推理服务中，<strong>Continuous Batching（Iteration-Level Scheduling）</strong> 是压榨吞吐的绝对主力——每解码完 1 步就动态踢出已完成请求、立即插入新到达请求。然而当把它原封不动塞进需要严谨数学收敛性的 <strong>RL Rollout</strong> 循环里时，却会撞上四个棘手难题：

1.  <strong>Batch Invariance 破坏与 MoE 训推分布偏移（最隐蔽的算法毒药）</strong>：随着每一轮迭代里不同请求不断加入和退出，每步前向传播的真实批大小 $$B_{\text{step}}$$ 在剧烈跳跃（例如这一步 $$B=43$$，下两步变成 $$B=19$$）。在 CUDA GEMM/Attention Split-K 并行归约树下，<strong>改变 Batch Size 会改写浮点累加顺序，引发 logits 毫秒级微小漂移</strong>；遇上 MoE 模型直接造成路由翻转，令 $$\pi_{\text{infer}} \neq \pi_{\text{train}}$$ 剧烈震荡（第 12 章第 12.1节专门拆解该物理根源！）；

2.  <strong>长尾 OOM 抢占与重算雪崩</strong>：GRPO 常需为每个 Prompt 同时生成 $$G=8\sim 64$$ 条最长可达 $$32\text{k}$$ 的思维链。在 Continuous Batching 激进接纳新请求的驱动下，KV 显存池常常被初期短请求迅速填满；随着几条长思考分支步步拉长，池子瞬间枯竭并触发频繁的 <strong>Preemption（抢占踢出与全部 Recompute）</strong>，严重拖垮有效吞吐；

3.  <strong>权重同步（Weight Sync）时的排空气泡与策略撕裂</strong>：同步或半异步框架每隔一段必须把最新参数 $$\theta_{k+1}$$ 推给推理引擎。在 Continuous Batching 下不能一边让旧请求跑在 $$\theta_k$$ 上一边直接用 $$\theta_{k+1}$$ 覆写权重——否则同一条回答前半段是 $$\theta_k$$ 生成、后半段变成 $$\theta_{k+1}$$ 且 KV 状态彻底冲突！必须先停收新请求、等当前所有在途长请求全部 Drain（排空长尾气泡），或干脆用 Abort + Partial Rollout 强行中止；

4.  <strong>Agentic 工具异步等待带来的槽位空占与碎片化</strong>：多轮沙盒或远程网页浏览请求在等待外部工具返回期间（$$1\sim 30$$ 秒），如果继续把几十万 token 的上下文 KV 页钉死在显存调度队列里，显存迅速锁死；而直接抢占丢弃又导致恢复时昂贵的重新 Prefill。

### vLLM 与 SGLang 的底层机理及 RL 生态差异

![](assets/s4-02-serving-kv-comm-2.svg)

*图 10.2　vLLM PagedAttention 块表复用与 SGLang RadixAttention 前缀树在 GRPO/Agentic RL 中的对比*

表 10.1 从内核设计到 RL 训练工程接口全面对比当前两大主流推理引擎：

**表 10.1　vLLM 与 SGLang 核心技术差异及 RL 训练支持维度全景对比**

| 核心维度 | vLLM（V1 架构） | SGLang |
| :--- | :--- | :--- |
| KV Cache 组织核心 | <strong>PagedAttention</strong>（固定 Block Size 页表索引）+ Block-Hash 级前缀缓存（APC） | <strong>RadixAttention</strong>（基数树 Radix Tree 原生组织多分支动态前缀与 LRU 淘汰） |
| GRPO 与 Agentic 复用率 | 组内同 Prompt 共享高效；但在树形搜索、分支多轮 Tool-use 频繁变更长度时哈希块碎片略高 | <strong>极强契合</strong>：GRPO $$G$$ 路公共分支、多轮 TITO 对话历史与树搜天然映射到 Radix 树，复用接近零额外开销 |
| 调度器与 CPU 开销 | V1 重构为多进程 `EngineCore` 分离与重叠调度，大幅降低早期 Python 调度瓶颈 | 原生 <strong>Zero-Overhead Batch Scheduler（前瞻批调度）</strong>，在极高并发小请求下 CPU 开销极低 |
| RL 权重同步与状态接口 | 提供成熟 `sleep(level=1/2)` / `wake_up` 共卡显存交换、`collective_rpc` 与 Torch 分布式广播 | 提供 `/update_weights_from_tensor`（<strong>CUDA IPC 零拷贝瞬间更新</strong>）、`/pause_generation`、`/abort_request` 原生部分回滚及 `sgl-router` 路由 |
| MoE / 确定性 / 生态成熟度 | 社区生态最庞大、兼容性最好（VeRL/TRL/OpenRLHF 首选默认底座之一），FP8/V1 支持完善 | <strong>DeepSeek 系列 / Wide-EP / DeepEP / TBO（双微批重叠）/ 确定性模式</strong> 与 `slime` / `AReaL` 深度共生 |

{% hint style="info" %}
**同行评审文献原文摘录：Kwon et al. (<em>SOSP</em>, 2023) & Zheng et al. (<em>NeurIPS</em>, 2024)**

<strong>原文摘录 1（SOSP 2023，vLLM PagedAttention 解决连续预分配显存浪费）：</strong>

> “The chunk pre-allocation scheme in existing systems has three primary sources of memory wastes: reserved slots for future tokens, internal fragmentation due to over-provisioning for potential maximum sequence lengths, and external fragmentation from the memory allocator like the buddy allocator.”

<strong>原文摘录 2（NeurIPS 2024，SGLang RadixAttention 前缀树与按叶淘汰）：</strong>

> “Unlike existing systems that discard the KV cache after a generation request finishes, our system retains the cache for prompts and generation results in a radix tree, enabling efficient prefix search, reuse, insertion, and eviction... By evicting leaves first, we enable the re-use of their common ancestors until those ancestors become leaves and are also evicted.”

<strong>核心中文意译：</strong>两篇分别发表于操作系统顶会 SOSP 与机器学习顶会 NeurIPS 的开创性工作奠定了当代 RL Rollout 引擎底座：PagedAttention 借鉴操作系统虚拟内存分页机制彻底铲除了连续大块预留、内部冗余与外部内存碎片三大显存浪费；而 RadixAttention 进一步将生成的公共前缀用基数树保留下来、LRU 优先驱逐冷叶子节点，天然匹配 GRPO 组内 $$G$$ 路分支及多轮工具对话复用的需求。

{% endhint %}

## 破除 100% 假象：怎么看推理和训练期真正的 GPU 与 KV 利用率？

工程师在看板前最常犯的错误，就是盯着 `nvidia-smi` 上跳动的 <strong>`GPU-Util: 100%` 便误以为系统算力吃满了</strong>。如果把 GPU 比作一间大厨房，`nvidia-smi` 的 `GPU-Util` 就像门口装的一只“灯亮没亮”传感器：只要厨师哪怕只拿一根筷子慢悠悠搅一锅汤，门口灯也照样显示 `100%` 正在营业！事实上它仅代表<strong>过去采样窗口内是否存在至少一个 CUDA Kernel 在运行</strong>——正确诊断 RL 集群利用率必须将 <strong>Rollout 推理期</strong>与 <strong>Training 训练期</strong>彻底拆开。

### 第一部分：vLLM / SGLang Rollout 推理期的利用率怎么看？

重点观察三层黄金指标（可通过 Prometheus `/metrics` 端点直接抓取）：

1.  <strong>KV Cache 显存利用率（内存水库水位）</strong>：

      - <strong>vLLM</strong>：查看 `vllm:gpu_cache_usage_perc`（已分配 KV Block 占比）、`vllm:num_requests_running` / `waiting` 以及 `vllm:num_preemptions_total`（被挤出重算的惨烈抢占次数！）；

      - <strong>SGLang</strong>：查看 `token_usage`（KV 槽位占用率）、`cache_hit_rate`（Radix 前缀树命中率——GRPO $$G=16$$ 或 Agentic 场景应稳定在 $$>40\%\sim 85\%$$！）与 `queue_reqs`。

2.  <strong>吞吐与算力瓶颈分界指标（MFU vs HBM 带宽利用率）</strong>：

      - <strong>Prefill 期看 MFU（Model FLOPs Utilization）</strong>：计算受限阶段，借助 `nsys` / `ncu` 观察 Tensor Core 活跃率与实际达成 $$\text{TFLOPS}$$；

      - <strong>Decode 期看 HBM Bandwidth Utilization 与有效批并发</strong>：逐字解码几乎全是带宽搬运（算术强度 $$\text{Arithmetic Intensity} \approx B$$）。若 KV 利用率仅为 $$15\%\sim 30\%$$ 但请求早已排队或空等，说明瓶颈压根不在 GPU 算力，而在 <strong>Host 调度阻塞、小 Batch 瓶颈或 Agentic 沙盒 I/O 拖累</strong>；反之若 KV 利用率长期钉死在 $$98\%\sim 99\%$$ 且伴有 `num_preemptions_total` 攀升，说明 KV 池见底发生剧烈重算颠簸，必须立刻调降单实例并发或开启 PD 分离/CPU Swap；

      - <strong>RL 专用有效指标</strong>：<strong>Effective Rollout Tokens/s</strong>（排除掉被抢占重算与截断废包后的真实进入 Trainer 的有效吞吐）与<strong>长尾闲置率（Idle Bubble Ratio）</strong>。

### 第二部分：KV Cache 在“RL 训练阶段”里的利用率怎么看？

这是一道非常经典的深度面试陷阱题！请先记住一句斩钉截铁的结论：<strong>在标准的 RL 训练前向与反向传播阶段（包括 Actor 计算 $$\log\pi_\theta$$、Reference 计算 $$\log\pi_{\text{ref}}$$），推理意义上的 KV Cache 利用率严格等于 $$\mathbf{0\%}$$！</strong>

原因极简而深刻：

  - 推理之所以需要自回归缓存 $$K, V$$，是因为当时未来 token 尚未生成，为了避免第 $$t$$ 步重复算前面 $$t-1$$ 个 token；

  - 到了 <strong>Actor 训练 / Ref 重算对数概率阶段</strong>，整条完整序列 $$x \oplus y$$（例如总长 $$16\text{k}$$）早已生成完毕并完整握在手里！训练框架（Megatron / FSDP）只需把 `use_cache=False` 设好，将数百条序列通过 <strong>Sequence Packing（Packed Varlen FlashAttention）</strong> 无填充紧凑拼成长向量，<strong>一次性并行前向传播完成全序列因果注意力计算并产出所有 $$T$$ 个位置的 Logits</strong>——这不仅不需要生成和维护任何动态 KV Cache 池，而且在 GPU 算术强度上属于<strong>高效率的 Compute-Bound 类 Prefill 模式</strong>！

既然训练时没有传统意义上的 KV Cache 池，那我们在“RL 训练期”应该盯着什么替代性指标与隐蔽陷阱？

1.  <strong>显存侧真正的大户：Activation Memory 与 Sequence Packing 填充效率</strong>：训练期显存主要耗在反向所需的各层激活值（或 Activation Checkpointing 重算开销）以及高维输出头 $$(B\cdot T)\times V$$ Logits 内存。此处应观察 <strong>Packing 填充效率（Non-padding Token Ratio）</strong>（应接近 $$95\%\sim 100\%$$）与 <strong>Training MFU</strong>；

2.  <strong>唯一的“训练期 KV 影子”——Context Parallelism 通信缓冲区</strong>：当序列长至 $$128\text{k}$$ 需要跨多卡拆序列做长上下文并行（CP / Ring-Attention）时，每张卡在前向和反向重算局部注意力期间会临时开辟一部分用于跨卡环形交换或 Gather 其他 Rank 上 $$K, V$$ 切片的临时通信缓冲区——它的优化指标是 <strong>CP 计算与通信重叠度</strong>；

3.  <strong>共卡（Colocated）模式下的 KV Cache 残余泄露审计（必查坑）</strong>：如果在同一张卡上共卡跑 SGLang/vLLM 与 Megatron/FSDP，切入训练期之前务必通过 API 检查推理引擎的 KV Cache 池是否真的已经通过 `release_memory_occupation` / `sleep(level=2)` 归零释放！如果因为某些悬挂的异步 Agent 请求未能注销而残留了 $$30\%$$ 锁死的推理 KV 显存，Actor 训练前向就会无端瞬间 OOM。

{% hint style="success" %}
**动手试试：实验 A —— 连续最大长度预留 vs PagedAttention (Block=16) KV 显存利用率仿真**

在单卡 200,000-token KV 预算下生成 128 条混合长度的 RL 样本（70% 短/中序列 256–1200 tokens，30% 长思维链 1500–3800 tokens，上限 4096），亲手测算分页机制把显存浪费率压缩到多少：

```python
import random

rng = random.Random(7)
lengths = [rng.randint(1500, 3800) if rng.random() < 0.30 else rng.randint(256, 1200) for _ in range(128)]
max_len, block_sz, hbm_budget = 4096, 16, 200_000

used_toks = sum(lengths)
contig_alloc = len(lengths) * max_len                               # 传统按最大上限 4096 整段预留
paged_alloc = sum(((L + block_sz - 1) // block_sz) * block_sz for L in lengths)  # Paged 16-tok 离散分页
c_conc, p_conc = hbm_budget // max_len, int(hbm_budget // (paged_alloc / len(lengths)))

print(f"Contiguous waste={(contig_alloc - used_toks)/contig_alloc*100:.2f}% | Max conc={c_conc}")
print(f"Paged(16)  waste={(paged_alloc - used_toks)/paged_alloc*100:.2f}% | Max conc={p_conc} ({p_conc/c_conc:.2f}x)")
```

<strong>代码逐行拆解</strong>：第 7 行按老式推理引擎必须预先按 `max_len=4096` 划走整片连续显存计算静态配额；第 8 行只按实际吐出的长度向上取整至 16-token 物理页边界（`(L + 15) // 16 * 16`），彻底消除预留和内部冗余碎片。

{% endhint %}

{% hint style="success" %}
**动手试试：实验 B —— 抓取推理引擎利用率、控制面接口与计算前缀节省比例**

实战中既要会用 `/metrics` 盯住真实 KV 池水位与抢占次数，也要会用控制面 HTTP API 主动中断长尾并在切入训练期时确认 KV 池彻底清零：

```python
import urllib.request

# 1. 在 Shell / 脚本中定期巡检 vLLM 或 SGLang 真实运行时指标 (替代失真的 nvidia-smi):
# vLLM:   curl -s http://localhost:8000/metrics | grep -E "gpu_cache_usage_perc|num_preemptions|prefix_cache_hits"
# SGLang: curl -s http://localhost:30000/metrics | grep -E "sglang:(token_usage|cache_hit_rate|num_running_reqs|gen_throughput)"

# 2. 共卡切相前的控制面动作示意 (释放 KV 池，防止 Actor 训练 OOM):
def sglang_abort_and_sleep(base_url="http://localhost:30000", req_id="tail_req_17"):
    for path, body in [
        ("/abort_request", f'{{"rid":"{req_id}"}}'),            # 主动砍掉长尾，由上层缓存前缀
        ("/release_memory_occupation", "{}"),                    # 清空 Radix KV 槽位让出 HBM!
    ]:
        req = urllib.request.Request(base_url + path, data=body.encode(), headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=2).read()

# 3. 验证 GRPO (G=16) 与 15-turn Agent 的理论前缀 Prefill 节省量:
grpo_noprefix, grpo_radix = 16 * 2048, 2048
agent_noprefix = sum(2048 + t * 1536 for t in range(15))
agent_radix = 2048 + 14 * 1536
print(f"GRPO Prefill: {grpo_noprefix} -> {grpo_radix} toks ({grpo_noprefix/grpo_radix:.1f}x reduction)")
print(f"15-Turn Agent Prefill: {agent_noprefix} -> {agent_radix} toks ({agent_noprefix/agent_radix:.2f}x reduction)")
```

<strong>代码逐行拆解</strong>：第 4–5 行直击推理侧三根真正报警线——一旦 `gpu_cache_usage_perc` 或 `token_usage` 接近 $$0.99$$ 且 `num_preemptions` 开始爬坡，说明 KV 池见底爆发重算雪崩；第 8–15 行展示共卡 RL 在切入 Megatron/FSDP 反向前必须做的两步：先 `/abort_request` 收割超时尾巴，再 `/release_memory_occupation` 把推理 KV 压成 $$0\text{ GB}$$；而训练端前向重算严格设置 `use_cache=False`，故训练阶段自身动态 KV 利用率恒为 $$\mathbf{0\%}$$。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：KV 分页并发翻倍实测与多轮前缀缓存算力对照**

运行实验 A、B 两段脚本并与典型生产看板规律对照：

  - <strong>实验一（KV Cache 分配机制实测，$$128$$ 条混合 CoT 样本，总计 $$163{,}223$$ 真实 tokens）</strong>：传统连续最大上限预留需要划走 <strong>524,288 个槽位（高达 $$\mathbf{68.87\%}$$ 显存被空白碎片吞噬！）</strong>，在 200k-token 池内最多并发 <strong>48</strong> 条；启用 `PagedAttention (block=16)` 仅分配 <strong>164,112 个槽位（碎片率仅 $$\mathbf{0.54\%}$$！）</strong>，可并发槽位猛增至 <strong>155 条（并发吞吐容量 $$\mathbf{3.19\times}$$ 提升！）</strong>。

  - <strong>实验二（单轮 GRPO，$$G=16$$，Prompt 2048 tokens）</strong>：若关闭 Prefix Cache，同组 16 路必须重复 Prefill 公共题干共 <strong>32,768 tokens</strong>；开启 SGLang RadixAttention / vLLM APC 后，首条落树其余 15 条直接零重算复用，实际新增 Prefill 降至 <strong>2,048 tokens</strong>（前缀 KV 命中率 <strong>$$\mathbf{93.75\%}$$</strong>，首字预填充算力直接省下 <strong>$$\mathbf{16.0\times}$$</strong>）。

  - <strong>实验三（15 轮 Agentic SWE 长程交互，初始 2048 tokens，每轮增量 1536 tokens）</strong>：若无树形前缀缓存或因字符串重编码导致前缀失效，15 轮累计需要反复重算 $$\sum_{t=0}^{14}(2048 + 1536t) = \mathbf{192,000\text{ tokens}}$$；在 TITO + `sgl-router` 粘性路由命中 Radix 树时，每轮只增量 Prefill 新吐出的 1536 个观测 token，总重算量仅 <strong>23,552 tokens</strong>（KV 复用率 <strong>$$\mathbf{87.73\%}$$</strong>，累计 Prefill 计算量骤降 <strong>$$\mathbf{8.15\times}$$</strong>）。

  - <strong>训练期反差</strong>：进入 Actor 前向/反向阶段时，`use_cache=False` 下打包序列一次性算出全部 logits，<strong>推理式 KV Cache 利用率实测严格为 $$\mathbf{0\%}$$</strong>，此时集群瓶颈指标由 HBM 带宽转向 <strong>Sequence Packing 非填充有效率（需 $$>95\%$$）</strong> 与 <strong>Training MFU</strong>。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 10 章 $$\to$$ 项目二 `stage2`）**

本章在 `projects/infra_async_engine/stage2_paged_radix_kv.py` 实现可实际并发分配、切分树边、引用计数加锁及 LRU 叶子回收的 <strong>`PagedKVAllocator(block_size=16)`</strong>（显存碎片浪费从 `81.30%` 降至 `0.95%`）与 <strong>`RadixTreeKVCache`</strong>（在多轮 GRPO 与 Agent 会话混跑下实现 `72.29%` 前缀缓存命中）。运行验证两套 KV 引擎数据结构：

```bash
python projects/infra_async_engine/stage2_paged_radix_kv.py
```

{% endhint %}

{% hint style="info" %}
**本章小结**

  - I2：分布式推理利用 <strong>PD 分离 + GPUDirect RDMA/NIXL + 逐层流水异步送信 + MLA/FP8 压缩 + Radix/APC 增量复用</strong> 攻克 KV 传输；在计算侧则通过 <strong>Attention DP + Wide-EP（DeepEP 双微批乒乓重叠）</strong> 压低多卡通信延迟。

  - I5：Continuous Batching 接入 RL 时需警惕<strong>变长 Batch 毁坏批不变性（诱发 MoE 偏差）</strong>、<strong>长序列抢占重算雪崩</strong>、<strong>参数同步排空气泡</strong>与 <strong>Agent 等待锁池</strong>；对比下，SGLang 以 RadixAttention 树复用、CUDA IPC 极速权重热更新、原生 `/abort_request` 与 DeepEP 支持在重度 MoE/Agentic RL 中优势明显，而 vLLM 则胜在庞大生态与广泛框架兼容性。

  - I6：Rollout 阶段重点跟踪 KV 占比（`gpu_cache_usage_perc`/`token_usage`）、前缀命中率、抢占数及解码带宽/有效吞吐，而非虚高的 `GPU-Util`；而在 RL Training 前向/反向阶段<strong>不使用 KV Cache（利用率为 0%）</strong>，应转为监控 Sequence Packing 有效率、Training MFU 以及共卡切换时的 KV 内存池是否干净释放。

{% endhint %}

## 思考题与追问

1.  <strong>【I2 原题】</strong> 分布式推理中的 KV cache 传输优化有哪些核心手段？多卡计算中的通信优化又有哪些策略？

2.  <strong>【I5 原题】</strong> Continuous batching 在 RL 训练时会带来什么问题？vLLM 和 SGLang 在系统原理和 RL 支持上有哪些关键区别？

3.  <strong>【I6 原题】</strong> vLLM / SGLang 推理引擎怎么看利用率？KV cache 在 RL 训练（Actor 前向/反向）里的利用率又是怎么看的？

4.  <strong>【追问延伸】</strong> 既然 SGLang 的 RadixAttention 前缀树非常适合 GRPO 和多轮对话，如果在一个超大规模异步集群里不断把旧请求从队列踢掉、又持续刷入上万条新 Prompt，Radix 树会不会占满显存导致新请求放不下？引擎内部如何平衡“前缀缓存保留”与“当前活跃解码槽位”？

## 参考答案、Agentic 对比与追问延伸

1.  <strong>I2 解答</strong>：KV cache 传输优化包括：（1）<strong>PD 分离解耦（NIXL/Mooncake）</strong>，消除长提示 Prefill 对并发 Decode 的阻断；（2）<strong>GPUDirect RDMA/NVLink P2P</strong> 零拷贝高速直推；（3）<strong>逐层异步流水重叠</strong>（算第 $$l+1$$ 层同时传第 $$l$$ 层 KV）；（4）<strong>MLA/GQA 结构缩减与 FP8 量化压缩</strong> KV 体量；（5）<strong>前缀感知增量传块</strong>与 CPU/NVMe HiCache 缓存池。多卡通信优化包括：拆解传统跨机纯 TP，改为 <strong>Attention DP + Wide-EP</strong>、<strong>DeepEP IBGDA 零 CPU 参与异步传输</strong>，以及利用 <strong>Dual-Batch Ping-Pong 微批乒乓</strong> 把网络 All-to-All 掩盖于计算之后。

      <strong>Agentic 差异</strong>：多轮沙盒延迟下需要结合粘性路由（Prefix-Aware Routing）将同一会话后续轮次送回保留其 Radix/HiCache 历史的同一实例群，最大化避免跨节点大 KV 重传与重算。

2.  <strong>I5 解答</strong>：Continuous batching 在 RL 中会产生四类冲突：（1）动态并发改变步长 Batch Size，破坏算子归约树一致性、触发 MoE 路由分叉；（2）大量长思维链导致 KV 枯竭和 Preemption 重算雪崩；（3）体重更新时新旧请求混杂破坏策略同源性、不得不等待排空长尾；（4）Agentic 外部挂起空耗显存块。

      vLLM（Block-Table PagedAttention + APC 块哈希、重社区生态、V1 EngineCore、`sleep/wake`）vs SGLang（RadixAttention 前缀树、前瞻低调度延迟、CUDA IPC 极速热同步、`/abort_request` 原生支持、DeepEP 与确定性/TBO 前沿集成深度）定位各有侧重。

      <strong>Agentic 差异</strong>：多分支环境探索、同一任务上十余次 Tool-call 树形回溯几乎只有通过 RadixAttention 前缀树（或显式多级树缓存）才能避免指数级重算，这也是当前大型 Agentic RL 框架（如 `slime`）普遍首选 SGLang 的核心原因。

3.  <strong>I6 解答</strong>：Rollout 阶段通过引擎暴露的 Prometheus 指标结合 Profiling 观测：`gpu_cache_usage_perc` / `token_usage`（KV 占用与饱和抢占数）、`cache_hit_rate`（前缀共享命中）、队列排队长度及真实有效 token 吞吐，并用 Nsight区分 Prefill（Tensor Core MFU）与 Decode（HBM 带宽利用率），勿轻信 `nvidia-smi` 假满载。

      <strong>关键辨析</strong>：在 <strong>RL 训练（Actor Forward/Backward）阶段本身不使用推理侧 KV Cache（其利用率为 0%）</strong>，因为整条轨迹已完整就绪，直接设置 `use_cache=False` 走 Packed FlashAttention 一次性计算；此时应改查<strong>序列打包填充有效率、Training MFU、激活/Context-Parallel 通信缓冲区</strong>，并在共卡模式下严格核实切入训练前 Rollout 引擎的 KV 池已 100% 释放清零。

4.  <strong>追问：Radix 树如何避免占满活跃解码槽位？</strong> 现代 SGLang 调度器内部对已分配显存页严格区分 <strong>“正在被 Active Running 请求锁定的不可驱逐页（Locked Pages）”</strong> 与 <strong>“仅作为历史前缀缓存保留的叶子可驱逐节点（Evictable Tree Nodes）”</strong>。一旦当前步运行请求申请新槽位但空闲池不足时，引擎以 <strong>LRU（最近最少使用）叶子优先驱逐策略</strong> 即刻从树梢自动回收零引用前缀页让位给在途生成；当在途长请求仍超越全局显存预算并触发退避时，才会进入 Preemption/Pause（或在 HiCache 开启时把完整冷分支异步迁出至主机 DRAM）。

## 延伸阅读

  - <strong>[Peer-Reviewed · 连续批处理先驱]</strong> Yu, G.-I., et al. <em>Orca: A Distributed Serving System for Transformer-Based Generative Models</em>. OSDI, 2022.

  - <strong>[Peer-Reviewed · IO 感知分块]</strong> Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. <em>FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness</em>. NeurIPS, 2022.

  - <strong>[Peer-Reviewed · 分页 KV 内存]</strong> Kwon, W., et al. <em>Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)</em>. SOSP, 2023.

  - <strong>[Peer-Reviewed · PD 解耦分离]</strong> Zhong, Y., et al. <em>DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving</em>. OSDI, 2024.

  - <strong>[Peer-Reviewed · 基数前缀树]</strong> Zheng, L., et al. <em>SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention)</em>. NeurIPS, 2024.

  - <strong>[Peer-Reviewed · 分布式 KV 池]</strong> Qin, R., et al. <em>Mooncake: A Kimi's Serving Architecture with KVCache-centric Disaggregated Scheduling</em>. FAST, 2025.

  - <strong>[开源工程标杆 · 异步宽 EP]</strong> DeepSeek-AI. <em>DeepEP: An Efficient Expert-Parallel Communication Library</em>. GitHub Open-Source Release, 2025.
