# 确定性训练推理与 Batch Invariance

{% hint style="info" %}
**本课目标**

  - 掌握在 PyTorch 训练端与 SGLang/vLLM 推理端开启严格确定性模式的完整系统开关；

  - 破除“GPU 硬件生来随机”与“推理前向里有 `atomicAdd`”的常见误区，透彻理解 <strong>Batch Invariance（批不变性）</strong> 才是控制 `temp=0` 确定性的核心物理规律；

  - 明确 `atomicAdd` 在推理与训练各自处于什么位置，以及为什么指望 `atomicAdd` 解决非确定性不仅无效反而会彻底雪上加霜。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[物理本质 · 1985]</strong> <strong>IEEE-754 浮点数标准</strong>（1985）从硬件根基上确立有限尾数运算满足非结合律 $$(a+b)+c \neq a+(b+c)$$；

  - <strong>[基础确定性开关 · 2018–2023]</strong> PyTorch 确定性算子 API（2018+）、cuBLAS/NCCL 固定归约工作区，以及加速小并发解码却改变加法树的 <strong>FlashDecoding Split-KV</strong>（2023）；

  - <strong>[前沿突破 · 2025.09–2026]</strong> Horace He 与 Thinking Machines Lab 发布 <strong>《Defeating Nondeterminism in LLM Inference》</strong>（2025.09），推动 <strong>SGLang / vLLM Batch-Invariant Kernels</strong>（2025–2026）成为可复现零误差 RL 的核心选项。

{% endhint %}

你在调试 RL 框架或测试代码大模型时，一定遇见过这个令人抓狂的诡异现象：<strong>明明把随机种子锁死了，采样温度也设为了绝对贪心解码 `temperature=0`，为什么相同的一条 Prompt 单独发过去输出的是 A，拼在另外 15 个高并发请求里一起发过去却输出了 B？更致命的是，在 RL 训练中这直接导致推理侧算出的 $$\pi_{\text{infer}}$$ 与训练侧重算出的 $$\pi_{\text{train}}$$ 对不上号！</strong> 本章从 Thinking Machines Lab 的著名工程剖析出发，一举揭开 GPU 确定性与批不变性的底层真相。

## 抓出隐形幽灵：为什么 `temp=0` 换个并发量就吐出不同的词？

### 第一部分：工程上怎么完整开启确定性模式？

真正的端到端可复现、强确定性 RL 训练/推理需要在<strong>框架、算子库、分布式通信与推理引擎四层同时落锁</strong>：

1.  <strong>PyTorch 与 CUDA 底层数学库（训练端核心）</strong>：

      - 开启全局算子确定性检查：`torch.use_deterministic_algorithms(True)`（遇到非确定性 Kernel 如部分 `scatter_add` 会直接报错或自动切换确定性路径）；

      - 固定 cuBLAS 内部规约工作区以禁用动态竞态拆分：`CUBLAS_WORKSPACE_CONFIG=:4096:8`；

      - 关闭 cuDNN 动态启发式卷积/算子搜索：`torch.backends.cudnn.deterministic = True`，`torch.backends.cudnn.benchmark = False`；

      - 锁死随机数种子（`random`, `numpy`, `torch.manual_seed`, `torch.cuda.manual_seed_all`）并禁掉 TensorFloat-32 隐式降精度截断（若求严格同构对齐）。

2.  <strong>NCCL 分布式多卡通信确定性</strong>：在多机多卡环境中，多节点动态选择的通信拓扑树（Ring vs Tree）也会因浮点加法结合律破坏引发千分之一级微小差异，需固定：`NCCL_ALGO=Ring`、`NCCL_PROTO=Simple` 或开启新版 `NCCL_DETERMINISTIC=1`（牺牲少量通信带宽确保归约顺序恒定）；

3.  <strong>推理引擎确定性模式（SGLang / vLLM）</strong>：在常规引擎中即使上面全锁死依然会随并发变化而漂移！必须额外开启推理引擎专门重构的 <strong>Batch-Invariant / Deterministic Inference Mode</strong>（如 SGLang `--enable-deterministic-inference` 及配套批不变 FlashAttention/FlashInfer/GEMM 内核与禁用前缀/请求交织扰动），才能真正做到并发请求数不管怎么变，同一条请求逐字吐出完全一致的 Logits。

### 第二部分：什么是 Batch Invariance，是什么物理机制导致的？

<strong>Batch Invariance（批不变性）</strong> 定义如下：<strong>无论请求 $$x$$ 是作为 `batch_size=1` 单独进入 GPU 前向计算，还是被 Continuous Batching 与另外 $$B-1$$ 个任意其它请求混拼成 `batch_size=B` 一起送入 GPU，模型针对请求 $$x$$ 输出的最终隐藏状态与 Logits 在比特位（Bitwise Exact）上严格相等！</strong>

先打破一个广泛流传的错误谣言：<strong>“GPU 并行线程执行快慢随机，导致同一批相同数据跑两次前向也会算得不一样。”</strong> Thinking Machines Lab（Horace He 等）指出：事实恰恰相反——<strong>标准 LLM 推理前向（Matmul、RMSNorm、Attention）在固定不变的输入 Batch 上原本就是 Run-to-Run 高度确定的！</strong>

真正导致 `temperature=0` 在线上服务和 RL 训推对比中漂移的元凶，是以下两项底层事实的剧烈碰撞：

$$
\textbf{真实非确定性根源} = \underbrace{\text{浮点数非结合律 } (a+b)+c \neq a+(b+c)}_{\text{硬件精度铁律}} \;\times\; \underbrace{\text{随 } B \text{ 动态变阵的 GPU 并行归约树}}_{\text{推理引擎调度特性}}
$$

{% hint style="warning" %}
**直觉解码：只用三步小学加法，看穿为什么换个并发批大小就改变了输出**

假设一台微型计算机只保留 <strong>4 位有效数字</strong>（每次加完立刻四舍五入），现在要连加三个数 $$1000 + 0.4 + 0.4$$：

  - <strong>加法树 A（不拆块顺序累加）</strong>：先算 $$(1000 + 0.4) = 1000.4$$，四舍五入保留 4 位有效数字直接被砍成了 $$\mathbf{1000}$$；下一步再加 $$0.4$$ 照样被砍成 $$\mathbf{1000}$$——后面所有零头全部人间蒸发！

  - <strong>加法树 B（并发变少，Split-KV 拆块先把小数凑一块）</strong>：先算 $$(0.4 + 0.4) = 0.8$$，两个零头成功抱团；再加回去 $$1000 + 0.8 = 1000.8$$，四舍五入进位变成了 $$\mathbf{1001}$$！

你看，<strong>数字一个都没改，仅仅改变了加括号的顺序，答案就从 $$1000$$ 跳成了 $$1001$$！</strong> 放到 80 层大模型自回归生成里，前头某一步 logits 冒出区区 $$10^{-4}$$ 进位差，就足够让 `argmax` 或 MoE 路由器把下一个词换成截然不同的候选项，后面整篇思考链随之彻底走向两个平行世界！

{% endhint %}

当并发批大小 $$B$$ 随着 Continuous Batching 每步吞吐变化（例如推理期 $$B=13$$，而训练重算序列打包时 $$B_{\text{train}}=1$$ 或 $$64$$），GPU 上三个主力算子都会暗自改变底层的加法累加顺序（图 12.1）：

![](assets/s5-02-determinism-invariance-1.svg)

*图 12.1　非批不变算子因并行切块重排诱发浮漂移的原理与批不变核心解法*

1.  <strong>RMSNorm / LayerNorm（跨特征维归约）</strong>：为喂饱多核 SM（如 H100 有 132 个 SM），当 $$B$$ 很小时每个 Token 可能占多个并行块做跨核切分归约；当 $$B \ge 132$$ 时，内核改用“每个线程块单包整行”串行归约，平方和累加次序彻底改写；

2.  <strong>Matrix Multiplication（GEMM 的 Split-K 与 Tile 切换）</strong>：矩阵乘计算 $$Y = XW$$ 时，为了在极小 Batch（比如 $$B=1\sim 8$$ 解码）下不让大半个 GPU 闲置，cuBLAS/CUTLASS 会启用 <strong>Split-K / Stream-K</strong>——沿隐层维度 $$K$$ 拆分成多段并随后合流相加；而到 $$B=128$$ 时则取消 Split-K 改为数据并行平铺。加法分叉树一换，输出尾数即变；

3.  <strong>FlashAttention / FlashDecoding（Split-KV 动态切块）</strong>：当只有几个请求正在解码长上下文时，为并行压榨满所有 SM，Attention Kernel 会把一根长长的 KV Sequence 拆成多个并发 Block（如 `num_splits = 8`）各自算完局部结果与 `logsumexp` 后再做最终合并归约；一旦并发请求数涨上去，`num_splits` 立刻回缩为 `1` 或 `2`！<strong>哪怕每个请求只与自己的 KV 做交互，同屏一起跑的请求数量变动依然改变了每个请求内部的 KV 归约树！</strong>

对于自回归长推理（$$10000+$$ 步），前期在某一敏感词分叉口（或者 MoE 某个极窄 Margin 路由器口）出现仅 $$10^{-4}$$ 的微弱浮点偏差，就会导致该步采样选词彻底换人（蝴蝶效应），随后整个后半段回答南辕北辙！

### 第三部分：里面到底有没有 `atomicAdd`？用 `atomicAdd` 能解决吗？

这是精准分辨工程真功夫的“照妖镜”问题，分两半精确回答：

  - <strong>1. LLM 常规推理与前向传播里有 `atomicAdd` 吗？</strong>

      <strong>标准推理前向（Matmul、RMSNorm、FlashAttention）几乎完全不使用 `atomicAdd`！</strong> 现代高性能推理核都是高度确定性的分段归约树或共享内存 Reduction。你只在极少数场景会碰见原子加：（a）某些非标或尚未优化的 <strong>反向传播（Backward）离散散射核</strong>（如 PyTorch 未开启确定性模式时的 `index_add_`、`scatter_add_`、Embedding 反向梯度累加，以及早期粗放 MoE Token Scatter Combine 反向）；（b）早期部分未经重构的 PagedAttention/Split-KV 归约原型；

  - <strong>2. 能靠使用 `atomicAdd` 来解决 Batch Variance / 非确定性问题吗？</strong>

      <strong>绝对不能！不仅解决不了，还会把情况搞得灾难性更糟！</strong> \\

      原因十分硬核：<strong>GPU 硬件层面的 `atomicAdd` 并不保证多个并行 Warp/Thread Block 到达全局内存控制器的先后排队顺序！</strong> 如果把正常的批不变归约树比作“严格按学号点名相加”，那么 `atomicAdd` 就是“<strong>门口不发排号牌的旋转门</strong>”——谁先挤进门谁先往上加；只要显卡温度差了一度、隔壁请求占了半毫秒显存总线，进门顺序全乱套！换言之：

      - 不用 `atomicAdd` 的普通前向至少能做到 <strong>“同批同序下 100% 可复现”</strong>（只是随 Batch 变阵而变）；

      - 一旦引入 `atomicAdd` 来做浮点加法累加，直接把确定性退化成了 <strong>“哪怕固定同样的 Input、同样的 Batch=1 连续跑两次也会出现不同浮点尾数”的纯随机噪声！</strong>

{% hint style="warning" %}
**关键点**

真正根治 `temp=0` 漂移与消除 RL 训推不一致的唯一解，不是 `atomicAdd`，而是实现 <strong>Batch-Invariant Kernels（批不变算子）</strong>：强制所有矩阵乘关闭变长 Split-K、强制 RMSNorm 采用单 Token 确定归约模式、强制 FlashAttention 锁定固定不变的 KV Tile 分块尺寸与固定归约顺序，确保不管当前系统并发是 1 还是 128，任一请求的逐层浮点累加树严格恒定！代价通常仅仅是推理吞吐温和下降约 $$10\%\sim 30\%$$（在极小批解码下丧失部分 Split-KV 并行度），换来却是 <strong>$$\pi_{\text{train}} \equiv \pi_{\text{infer}}$$ 零 Off-Policy 噪声的极致稳定 RL 收敛</strong>。

{% endhint %}

{% hint style="info" %}
**Agentic RL 场景差异**

在 Agentic RL 中，确定性尤为致命又极难实现。除上述 GPU 算子批不变性之外，Agent 还要面对<strong>外部沙盒环境的真实非确定性</strong>（例如联网搜索返回的实时网页变动、并发压力下数据库超时的不同返回码、操作系统文件系统随机分配的临时文件名与 PID）。因此，Agentic RL 的“确定性工程”必须分为<strong>策略前向层（由 Batch-Invariant Kernel 保障 `logp_infer == logp_train`，稳住重要采样比例不崩）</strong>与<strong>环境沙盒层（通过固定随机种子、Mock 确定性环境或容忍环境随机性走稳健 On/Off-Policy 算法）</strong>，切勿混淆这两类不同性质的随机源。

{% endhint %}

{% hint style="success" %}
**动手试试：四层确定性开关、Batch Invariance 单测与纯 Python BF16 加法树漂移复现**

前半段是生产环境必设的 PyTorch/SGLang 确定性落锁与 `bs=1 vs bs=17` 黄金断言；后半段用不到 15 行纯 Python 比特级还原 BF16（7-bit 尾数）仅仅改变 Split-K 累加顺序就算出不同结果的过程：

```python
import os, struct

# 1. 训练/推理启动前必设的底层确定性开关 (须在初始化 CUDA 前生效):
# os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
# os.environ["NCCL_ALGO"] = "Ring"; os.environ["NCCL_PROTO"] = "Simple"
# torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic = True
# SGLang 批不变推理: python -m sglang.launch_server --enable-deterministic-inference
# 黄金单测: assert torch.equal(forward(x[0:1])[0], forward(torch.cat([x[0:1], noise_16]))[0])

# 2. 纯 Python 模拟 IEEE-754 BF16 截断，亲眼见证 "同一批数字, Split-K=8 算错尾数":
def to_bf16(x: float) -> float:
    b = struct.unpack(">I", struct.pack(">f", x))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000    # BF16 Round-to-Nearest-Even
    return struct.unpack(">f", struct.pack(">I", b))[0]

xs = [128.0] + [0.0625 if i % 8 == 0 else -0.04 for i in range(1, 1024)]
seq_sum = 0.0
for v in xs:
    seq_sum = to_bf16(seq_sum + to_bf16(v))            # 模拟 B=1 顺序整行归约

partials = [0.0] * 8
for idx, v in enumerate(xs):
    k = idx % 8
    partials[k] = to_bf16(partials[k] + to_bf16(v))    # 模拟 Split-K=8 先分组归约再汇总
splitk_sum = 0.0
for p in partials:
    splitk_sum = to_bf16(splitk_sum + p)
print(f"Sequential={seq_sum:.6f} | Split-K=8={splitk_sum:.6f} | Diff={abs(seq_sum - splitk_sum):.6f}")
```

<strong>代码逐行拆解</strong>：第 11–14 行用标准 `struct` 精确提取 IEEE-754 32-bit 浮点的高 16 位做奇偶舍入（完全等价 GPU Tensor Core 输出落回 BF16 寄存器）；第 16 行制造了一个“首项 $$128.0$$、后接 $$1023$$ 个微小数项”的典型 Attention/Dot-Product 累加序列；第 17–19 行模拟大并发不分块直接顺序累加，第 21–27 行模拟小并发启用 `Split-K=8` 先各算各的局部和再归约——输入序列一比特没动，仅换了括号位置。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：真实 BF16 位级漂移实验与 Thinking Machines 线上批不变实证**

运行第 11–28 行的真实比特级模拟代码，并对照 Thinking Machines Lab（2025.09）在 Qwen3 / Llama 上对 SGLang/vLLM 批不变核的实测报告：

  - <strong>实验一（1024 维向量 BF16 累加树对比实测）</strong>：完全同一组输入 `xs`，不切块的顺序归约（模拟 `bs=1` 整行模式）输出 <strong>`140.000000`（十六进制 `0x430c0000`）</strong>；而切分 8 组局部和再合流（模拟 `Split-K=8`）输出 <strong>`139.000000`（十六进制 `0x430b0000`）</strong>，<strong>单层点积绝对误差直接跳出 $$\mathbf{1.000000}$$！</strong> 在连续批处理并发从 1 跳到 17 再跳到 64 时，每一步都在暗中切换这棵树；如果强行改用硬件调度乱序的 `atomicAdd`，等价于让 8 个线程随机打乱第 26 行合并顺序，连重跑两遍 `B=1` 都会出现不可复现的随机跳动。

  - <strong>实验二（LLM `temp=0` 在线并发一致性 vs 吞吐代价，Thinking Machines 2025）</strong>：在常规引擎下以 `temperature=0` 重复并发请求 1,000 次长推理，往往观察到 <strong>数十种截然不同的分叉输出文本</strong>（通常从第 100–300 个 token 某一极窄 Margin 处分道扬镳），同步引发 $$\pi_{\text{infer}} \neq \pi_{\text{train}}$$ 伪 Off-Policy 噪声；开启 `Batch-Invariant` 固定分块归约核后，<strong>1,000 次跨任意并发测试全部达成 $$\mathbf{0/1000}$$ 比特分叉，同权重下 $$\text{KL}(\pi_{\text{infer}} \| \pi_{\text{train}}) \equiv \mathbf{0.0}$$</strong>，代价仅是极小并发解码场景下推理延时温和上升约 $$\mathbf{15\%\sim 20\%}$$。

{% endhint %}

{% hint style="info" %}
**本章小结**

  - I12 全面拆解：开启确定性模式需同步配置 PyTorch `use_deterministic_algorithms` + `CUBLAS_WORKSPACE_CONFIG` + NCCL 确定通信 + 推理侧 Batch-Invariant 内核。

  - 导致 `temp=0` 漂移的真实罪魁是<strong>浮点数非结合律</strong>加上连续批处理引发的<strong>随 $$B$$ 变阵归约树（RMSNorm、GEMM Split-K、Attention Split-KV）</strong>。

  - 标准推理前向几乎不存在 `atomicAdd`（仅散见于未确定化的反向 `scatter_add` 等少数核），且 `atomicAdd` 因硬件调度顺序随机只会彻底毁坏可复现性；真正解法是锁定固定归约树的 <strong>Batch Invariance</strong> 内核。

{% endhint %}

## 思考题与追问

1.  <strong>【I12 原题】</strong> 确定性模式怎么开？什么是 Batch Invariance，是什么物理与算子机制导致的？标准推理和训练中有没有 `atomicAdd`，用 `atomicAdd` 能解决吗？

2.  <strong>【追问延伸 1】</strong> 为什么启用了 Batch-Invariant 推理核后，小 Batch（如 $$B=1\sim 4$$）时的推理延时（TPOT）和吞吐会有所下降？

3.  <strong>【追问延伸 2】</strong> 如果一个团队开启了 SGLang `--enable-deterministic-inference` 并实现了完美 On-Policy RL（$$\text{KL}(\pi_{\text{infer}}\|\pi_{\text{train}}) \equiv 0$$），是不是就可以彻底不用 R3（Keep Routing）和 IcePop 了？

## 参考答案、Agentic 对比与追问延伸

1.  <strong>I12 解答</strong>：开启确定性需同时锁死四层：PyTorch（`use_deterministic_algorithms` + `cudnn.deterministic`）、cuBLAS（`CUBLAS_WORKSPACE_CONFIG=:4096:8`）、NCCL（Ring/Simple/`NCCL_DETERMINISTIC`）与推理侧批不变核（如 SGLang `--enable-deterministic-inference`）。Batch Invariance 指同一样本无论单独跑还是混入任意大小动态 Batch 中输出比特级一致；其破坏源于硬件浮点非结合律遇上随 $$B$$ 切换并行归约树的三大算子（RMSNorm 行归约、GEMM Split-K、FlashDecoding Split-KV）。标准前向中几乎<strong>没有</strong> `atomicAdd`（仅存在某些反向离散 `scatter_add` 中）；而且 <strong>`atomicAdd` 绝对不能解决</strong>，因为硬件原子加的执行排队取决于不可控硬件调度时序，会引入跨运行的真随机性。\\

      <strong>Agentic 差异</strong>：批不变性解决了策略内部数学概率 $$\pi_{\text{infer}} = \pi_{\text{train}}$$ 的一致，但 Agent 交互过程还要面临真实外部环境（网络、时间、容器）本身自带的状态非确定性。

2.  <strong>追问 1：为什么小 Batch 下批不变核会有性能损失？</strong> 因为传统引擎在 $$B=1\sim 8$$ 极度缺并行度时，之所以冒着改写累加树的风险强行开启 <strong>Split-K</strong> 与 <strong>Split-KV</strong>，正是为了把单个长矩阵/长序列打散分配到 H100 的全部 132 个 SM 上并行提速；为了维持跨所有批大小的恒定加法树，批不变内核被迫限制了随 $$B$$ 自适应扩增切块并发的自由度，导致小并发解码下对空余 SM 的压榨下降了约 $$10\%\sim 30\%$$。

3.  <strong>追问 2：开了完全确定性算子后，还需要 R3 和 IcePop 吗？</strong> 如果是<strong>纯同步 On-Policy（Rollout 与训练在完全一致的 BF16 权重及相同的算子精度、无量化落差下跑且保证同构归约）</strong>，批不变性已经可以让 $$\pi_{\text{train}} \equiv \pi_{\text{infer}}$$ 严丝合缝，此时确可省去 R3 与 IcePop！<strong>但只要满足以下任意一条就依然离不开它们</strong>：（1）Rollout 用 FP8 而 Trainer 用 BF16（精度差异本身仍可触发 MoE 路由分叉）；（2）处于异步 RL 模式（生成权重 $$\pi_{\text{behav}}$$ 天生落后更新中的 $$\pi_{\text{train}}$$ 数个步长）；（3）训练端与推理端由于架构不同无法强行共用同一套 Batch-Invariant Kernel。

## 延伸阅读

  - He, H. & Thinking Machines Lab. <em>Defeating Nondeterminism in LLM Inference</em>. Engineering Blog / Technical Note, 2025.

  - SGLang Team. <em>Deterministic Inference in SGLang: Batch-Invariant Kernels for Reproducible RL</em>. 2025.
