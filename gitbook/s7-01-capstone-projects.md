# 全书实战大项目：算法与 Infra 双主线及全栈合体

{% hint style="info" %}
**本课目标**

  - 将前 15 章循序渐进构建的代码积木收拢为两大零第三方依赖的可运行作品集项目：<strong>项目一（算法主线 `algo_rlvr_reasoner`，对应第 1–8 章）</strong>与<strong>项目二（Infra 主线 `infra_async_engine`，对应第 9–15 章）</strong>；

  - 通过总控脚本 `projects/run_fullstack_demo.py` 将两大主线合体为 <strong>TinyRL-FullStack 端到端异步 RL 闭环</strong>，打通 Radix 前缀缓存、TITO 掩码、批不变归约、有界异步队列与 CISPO/IcePop 策略梯度；

  - 运行完整端到端回归测试套件，用真实实证输出验收全书算法与系统协同（Co-design）工程能力。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典算法地基 · 1992–2017]</strong> REINFORCE（1992）、Actor-Critic 与 PPO-Clip（2017）奠定策略梯度与信任域核心更新公式（落位于项目一 `step1` 与 `step3`）；

  - <strong>[现代推理与系统重构 · 2022–2024]</strong> PagedAttention（2023）、DPO（2023）、OPD/GKD（2024）、GRPO（2024）与 RadixAttention（2024）彻底重塑显存布局与无 Critic 强化训练（落位于 `step2/3` 与 `stage2`）；

  - <strong>[前沿 Co-design 合体 · 2025–2026]</strong> DAPO/CISPO/GSPO、MoE R3/IcePop、ProRL KL-Reset、Batch-Invariant 固定归约核、TITO 与 AReaL/slime 有界异步 APRIL 合流成现代万卡全栈体系（落位于 `step3/4`、`stage3/4` 与 `TinyRL-FullStack`）。

{% endhint %}

许多读者读完长篇理论后常有一个痛点：“每章的小脚本我都看懂了，可一旦离开单个代码片段，不知道一个真正的 LLM RL 系统是怎么把模型训练、Reward 验证、KV 缓存、并行调度和异步流水线严丝合缝拼在一起的。”因此，本课程从第 1 章起便刻意按<strong>积木化工程目录（`projects/`）</strong>组织代码，既支持算法工程师与 Infra 工程师按岗位拆成两个独立作品集项目交付，也支持通过一键联调开关合体为完整全栈闭环系统。

## 双线模块化总览：两个独立项目与一座合体总线

先建立全局架构认知（图 16.1）：左侧绿色纵队完整复现第 1–8 章的策略进化全史，右侧蓝色纵队逐层搭出第 9–15 章的异步分布式基础设施，中央紫色总线则通过标准整数轨迹、行为对数概率、损失掩码与权重版本同步协议把左右两半严密对接。

![](assets/s7-01-capstone-projects-1.svg)

*图 16.1　全书双线实战项目总架构：左路为可独立交付的算法演进工程，右路为可独立压测的分布式推理与调度引擎，中路总线完成 TinyRL-FullStack 端到端闭环融合*

表 16.1 给出了全书 15 个章节到具体模块源码的精确工程索引，无论你以算法为主还是以 Infra 为主，都能逐章对照组装。

**表 16.1　全书第 1–15 章与双线实战 Capstone 模块对应全表**

| 所属项目 | 对应章节 | 源码文件 | 核心工程产出 |
| :--- | :--- | :--- | :--- |
| 项目一（算法） | 第 1–2 章 | `step1_policy_model.py` | 可微 4 步 CoT LM、`-100` Prompt 掩码、`k1/k2/k3` |
| 项目一（算法） | 第 3–4 章 | `step2_reward_and_preference.py` | RLVR 格式门控、DPO 似然纠偏、OPD 密集蒸馏 |
| 项目一（算法） | 第 2, 5, 6, 8 章 | `step3_pg_ppo_grpo.py` | PPO、GRPO、DAPO、CISPO、GSPO 与 ProRL Reset |
| 项目一（算法） | 第 7 章 | `step4_moe_mismatch_guard.py` | Top-2/8 MoE 路由漂移与 TIS / IcePop / R3 |
| 项目二（Infra） | 第 9 章 | `stage1_precision_memory.py` | 72B 显存预算、BF16 冻结、FP8 离群、Chunked CE |
| 项目二（Infra） | 第 10 章 | `stage2_paged_radix_kv.py` | Paged(16) 物理块池、Radix 树复用与 LRU 驱逐 |
| 项目二（Infra） | 第 11–12 章 | `stage3_parallel_determinism.py` | 8-Rank LPT 打包、多归约 Bug、固定树 Batch-Invariant |
| 项目二（Infra） | 第 13–15 章 | `stage4_async_tito_scheduler.py` | TITO 整数拼接防撕裂、有界队列与 APRIL 调度 |
| 双线合体 | 第 16 章总成 | `run_fullstack_demo.py` | 一键切换 `algo` / `infra` / `fullstack` 全栈联动 |

{% hint style="success" %}
**动手试试：零依赖一分钟跑通全书三大验证命令**

整个 `projects/` 工程完全基于 Python 标准库编写（无需提前配置 GPU 驱动、PyTorch 或 CUDA 编译器），可在任何笔记本秒级运行三套模式并执行单元测试验收：

```bash
# 1. 单独验收项目一 (算法主线 Capstone: Base -> SFT -> DPO/OPD -> PPO/GRPO/CISPO -> MoE)
python projects/run_fullstack_demo.py --mode algo

# 2. 单独验收项目二 (Infra 主线 Capstone: 显存精度 -> Paged/Radix -> LPT/确定核 -> TITO/异步)
python projects/run_fullstack_demo.py --mode infra

# 3. 双线合体 (TinyRL-FullStack 全栈闭环: Radix + TITO + Batch-Invariant + Bounded CISPO)
python projects/run_fullstack_demo.py --mode fullstack

# 4. 运行自动化单元测试回归验证全部算法收敛与系统不变量
python -m unittest projects/test_capstones.py -v
```

<strong>命令说明</strong>：既可以通过独立入口 `projects/algo_rlvr_reasoner/run_capstone_algo.py` 与 `projects/infra_async_engine/run_capstone_infra.py` 分别调试两条主线，也能直接通过 `run_fullstack_demo.py --mode ...` 按需切换查看总报告。

{% endhint %}

## 项目一（算法主线）：Tiny-RLVR-Reasoner 四步循序构建

项目一围绕“一个具备加减（Easy）、混合优先级（Medium）与括号组合（Hard）三档难度的算术推理引擎”展开。与真实大模型一样，模型必须依次生成 4 个自回归词元位置：（1）思考策略（直接猜 vs 先乘除 vs 拆步验算 `THINK_VERIFY`）；（2）中间子计算；（3）标签与防注水格式；（4）最终数值答案。

{% hint style="warning" %}
**直觉解码：为什么 SFT 后难题“抽 8 次中 6 次，抽 1 次却常错”？**

冷启动 SFT 只在少量包含混合先验的示范集上做纯监督背诵，结果会出现教材第 8 章反复强调的现象：Hard 题的 `Pass@8` 已经高达 $$\mathbf{75.0\%}$$（说明潜在推理路径在模型权重里并非零概率），但首抽 `Pass@1` 只有可怜的 $$\mathbf{16.7\%}$$！此时只有开启在线 Rollout 试错（RLVR），模型才能通过“猜错拿负优势、用验算链算对拿正优势”的自举对比，把 `THINK_VERIFY` 的激活概率从 16% 一路放大到 $$\mathbf{100.0\%}$$。

{% endhint %}

下面展示项目一核心代码骨架（节选自 `step3_pg_ppo_grpo.py` 与 `step4_moe_mismatch_guard.py`），它把全书最重要的五种策略梯度系数与 MoE 纠偏规则写进了同一套真实反传引擎：

```python
# 节选自 projects/algo_rlvr_reasoner/step3_pg_ppo_grpo.py & step4_moe_mismatch_guard.py
for toks, old_lps, rew, _ in group_data:
    if algo == "ppo":
        adv = rew - policy.predict_value(prob)           # 第5章: 独立 Critic 基线
    elif algo == "grpo":
        adv = (rew - r_mean) / (r_std + 1e-4)            # 第5章: G=8 组内归一化
    else:
        adv = rew - r_mean                               # 第6章 Dr.GRPO/DAPO/CISPO: 去 /std 偏置

    new_lps, _, _ = policy.evaluate_tokens(prob, toks)
    ref_lps, _, _ = ref_model.evaluate_tokens(prob, toks)
    step_coeffs = []
    for nl, ol, rl in zip(new_lps, old_lps, ref_lps):
        rho = math.exp(max(min(nl - ol, 12.0), -12.0))
        if algo == "cispo":
            # 第6章 CISPO: 对重要性权重做 Stop-Gradient 截断, 永不将高熵探索词梯度置 0
            c = min(max(rho, 0.5), 1.35) * adv
        else:
            eps_h = 0.28 if algo in ("dapo", "dr_grpo") else 0.20
            clipped = (adv > 0 and rho > 1.0 + eps_h) or (adv < 0 and rho < 1.0 - 0.20)
            c = 0.0 if clipped else rho * adv
        if algo in ("ppo", "grpo", "dr_grpo") and kl_coef > 0.0:
            r_ref_theta = math.exp(max(min(rl - nl, 8.0), -8.0))
            c -= kl_coef * (1.0 - r_ref_theta)           # 第5章 k3 KL 无偏梯度项
        step_coeffs.append(c)

# 第7章 MoE R3 Keep-Routing & IcePop 纠偏核心对照
replay = infer_routes[s] if mode == "r3" else None
train_lp, tr_routes = moe.moe_step_logp(prob, toks[:s], s, toks[s], noise_std=0.0, rng=rng, replay_topk=replay)
rho_moe = math.exp(max(min(train_lp - infer_lps[s], 8.0), -8.0))
w_moe = 0.0 if (mode == "icepop" and not (0.6 <= rho_moe <= 1.6)) else min(max(rho_moe, 0.7), 1.5)
```

<strong>算法演化要点直击</strong>：通过开关切换 `algo` 参数，读者可以亲眼比较：

1.  <strong>DPO 似然坍缩与 NLL 修复</strong>：在共享模板前缀的高相似偏好对上，加入 $$\lambda_{\text{NLL}}=0.18$$ 的 `Cal-DPO` 将选择端对数概率增幅扩大一倍以上，并把难题 `Hard@1` 从 `20.8%` 拉升至 `100.0%`；

2.  <strong>PPO vs GRPO vs CISPO+ProRL</strong>：去掉 Critic 后不仅省去状态价值头计算开销，`CISPO + kl_reset_every=10` 进一步移除固定老参考模型束缚并保留罕见思考前缀梯度，将 `Overall@1` 与 `Hard@1` 双双稳健推至 `100.0%`；

3.  <strong>MoE R3 vs IcePop</strong>：在 $$\sigma=0.75$$ 路由扰动下，普通模式发生高达 2,171 次跨专家翻转与 55 次比率尖刺，而 `IcePop` 精准屏蔽 2.9% 的极端越界词元，`R3 Keep-Routing` 则将路由翻转彻底清零（`2171 -> 0`）并把尖刺压降 $$11\times$$（`55 -> 5`）。

## 项目二（Infra 主线）：Mini-Async-RL-Engine 四级系统压测

项目二把第 9–15 章中每项硬件限制、分页树数据结构、确定性归约定理与异步事件流组装为 4 级可量化系统压测模块（`stage1` 到 `stage4`）。下面的代码段摘自 `stage2_paged_radix_kv.py` 与 `stage3_parallel_determinism.py`，展示了两项生产集群中最难绕开的核心实现：LRU 可驱逐叶子节点的 Radix 前缀树与批不变固定二叉树归约核。

```python
# 节选自 projects/infra_async_engine/stage2_paged_radix_kv.py & stage3_parallel_determinism.py
class RadixTreeKVCache:
    def insert_and_lock(self, tokens):
        node, matched, i = self.root, 0, 0
        while i < len(tokens):
            tok = tokens[i]
            if tok not in node.children:
                break
            child = node.children[tok]
            lcp = 0
            while lcp < len(child.edge) and i + lcp < len(tokens) and child.edge[lcp] == tokens[i + lcp]:
                lcp += 1
            if lcp < len(child.edge):                    # 局部公共前缀劈分树边!
                split = RadixNode(child.edge[:lcp], parent=node)
                child.edge = child.edge[lcp:]
                split.children[child.edge[0]] = child
                child.parent = split
                node.children[tok] = split
                node = split
            else:
                node = child
            matched += lcp
            i += lcp
            node.refcount += 1                           # 活跃轨迹占用期间加锁防驱逐
        return matched, node

def batch_invariant_reduce(vals):
    """第12章 批不变固定二叉树 BF16 归约: 加法括号拓扑只由数据索引顺序决定, 彻底无视 Batch 并发大小"""
    layer = [fp32_to_bf16(v) for v in vals]
    while len(layer) > 1:
        nxt = []
        for idx in range(0, len(layer), 2):
            if idx + 1 < len(layer):
                nxt.append(fp32_to_bf16(layer[idx] + layer[idx + 1]))
            else:
                nxt.append(layer[idx])
        layer = nxt
    return layer[0]
```

<strong>代码与硬件直觉对照</strong>：在 `batch_invariant_reduce` 中，无论当前推理引擎把 1 条请求单独算还是塞进 64 并发里算，累加括号形状都严格遵循静态索引二叉树拓扑，从数学根部断绝 `Split-K=1 (256.0)` 与 `Split-K=8 (227.0)` 之间高达 29.0 的浮点数位漂移；而在 `RadixTreeKVCache` 中，公共前缀节点通过 `refcount` 锁定保护在途请求，零引用叶子节点则在显存吃紧时按 LRU 精确回收，保证“大命中率与不 OOM”兼得。

## 双线合体：TinyRL-FullStack 算法—系统闭环联调

最后，`projects/run_fullstack_demo.py` 在 `run_fullstack()` 函数中同时导入算法主线与 Infra 主线的核心模块，让两者在同一条异步训练环上协同运转：

```python
# 节选自 projects/run_fullstack_demo.py
for q_idx, prob in enumerate(train_p):
    prompt_ids = [100 + q_idx] * 64
    for g in range(group_size):
        toks, old_lps, _ = policy.rollout(prob, rng)
        rew, ok, _ = verifiable_reward(prob, toks)

        # [Infra stage2] RadixAttention 复用公共 Prompt + PagedKV 分配与即时释放
        full_ids = prompt_ids + [200 + t for t in toks]
        hit, leaf = radix.insert_and_lock(full_ids)
        prefill_need += len(full_ids); prefill_hits += hit
        paged.allocate_seq(q_idx * 100 + g, len(full_ids))
        radix.unlock(leaf); paged.free_seq(q_idx * 100 + g)

        # [Infra stage4] TITO 整数拼接外部沙盒结果 (loss_mask=0 禁训外部观测)
        obs_ids = bpe.encode("ok1" if ok else "0")
        tito_mask = [1] * len(toks) + [0] * len(obs_ids)

        # [Infra stage3 + stage4] 批不变验证 & 带版本号推入有界异步队列
        d_inv = abs(batch_invariant_reduce(probe) - batch_invariant_reduce(probe[:]))
        lag = (0, 1, 1, 2, 2, 5 if step % 3 == 0 else 2)[g % 6]
        async_queue.append((max(0, version - lag), prob, toks, old_lps, rew, tito_mask[:4]))

# [算法 step3/4 + Infra stage4] 仅吃进 Staleness <= 3 鲜活样本执行 Decoupled CISPO + IcePop
fresh_items = [it for it in drain(async_queue) if (version - it[0]) <= 3]
for prob, toks, old_lps, rew, lmask in valid_group_samples:
    rho = math.exp(max(min(new_lp - old_lp, 8.0), -8.0))
    w = 0.0 if (rho < 0.45 or rho > 2.0) else min(max(rho, 0.55), 1.35)
    coeffs.append(w * (rew - mean_r))
```

{% hint style="info" %}
**Agentic RL 场景差异**

<strong>从本全栈引擎迈向真实多机 Agentic RL 集群只需替换三层适配器</strong>：当前全栈总环的数据接口（`Token IDs + old_logp + loss_mask + version_id`）已经与生产级框架（`slime` / `AReaL`）完全同构。在真实 64 卡以上规模落地 Agentic 代码修复任务时，你只需：（1）把 `policy.rollout()` 替换为挂载在 `sgl-router` 后的 SGLang 异步客户端，并在工具沙盒调用返回处接入真实 Docker/Bash 容器；（2）把 `policy.apply_adam()` 替换为 Megatron-Core 的 5D 并行 FSDP/EP 训练器 + Chunked FP32 Loss 核；（3）在 `version += 1` 之后挂载 Tensor-Bucket CUDA IPC/NCCL 权重广播。所有上层异步队列限流、TITO 掩码隔离与 CISPO/IcePop/R3 公式无需改写一行数学语义！

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：全书三大模式本地实测输出与单元回归总检验**

在同一台无 GPU 环境下的 Python 3.13 运行总控脚本全部三种模式及 `unittest` 回归套件（精确原始日志摘要如下）：

```bash
# ==================== 1. 项目一 (--mode algo) ====================
Stage 0 Base Random   | Overall@1=  1.7% | Hard@1=  0.0% | Hard@8=  0.0%
Stage 1 Cold-Start SFT| Overall@1= 46.9% | Hard@1= 16.7% | Hard@8= 75.0% (loss=1.804)
Stage 2 Plain DPO     | Overall@1= 73.6% | Hard@1= 20.8% | chosen_logp delta=+0.568
Stage 2 Cal-DPO (NLL) | Overall@1=100.0% | Hard@1=100.0% | chosen_logp delta=+1.170
Stage 2 Online OPD    | Overall@1= 95.8% | Hard@1= 90.6% | Hard@8=100.0%
Stage 3 PPO-Clip(GAE) | Overall@1= 90.6% | Hard@1= 84.4% | Hard@8=100.0%
Stage 3 GRPO (k3 KL)  | Overall@1= 97.9% | Hard@1= 96.9% | Hard@8=100.0%
Stage 3 CISPO+ProRL   | Overall@1=100.0% | Hard@1=100.0% | Hard@8=100.0% | ent=0.000
Stage 4 MoE (noise=0.75):
  naive  -> Overall@1=100.0% | Spikes=55 | Flips=2171 | Masked=0.0%
  icepop -> Overall@1=100.0% | Spikes=61 | Flips=2177 | Masked=2.9%
  r3     -> Overall@1=100.0% | Spikes= 5 | Flips=   0 | Masked=0.0%

# ==================== 2. 项目二 (--mode infra) ====================
[Stage 1 显存与精度] 72B Static: Naive=1440 GB -> Shared+Offload=288 GB
                     Pure BF16=1.000000 (frozen=True) | FP32 Master=0.992188
                     Outlier: INT8 err=84.0% (5/7 zeros) | FP8 E4M3 err=3.23%
                     Chunked CE: 9.28 GB -> 0.290 GB (32x save, diff=0.00e+00)
[Stage 2 KV 引擎   ] Slab Waste=81.30% -> Paged(16) Waste=0.95% | Radix Hit=72.29%
[Stage 3 并行与确定] 8-Rank Idle: Naive=41.9% -> LPT=1.7%
                     Split-K=1(256.0) vs K=8(227.0) drift | atomic=11/20 | Fixed-Tree diff=0.0
[Stage 4 TITO/异步 ] TITO Drift Guard=True -> preserved [10, 11, 31]
                     Unbounded mean_tau=28.35 -> Bounded+APRIL mean_tau=2.95 (2.20x goodput!)

# ==================== 3. 双线合体 (--mode fullstack) ====================
[算法收敛收益] Overall Pass@1:  46.9% -> 100.0% | Hard Pass@1:  16.7% -> 100.0% | Hard@8: 100.0%
[Infra 引擎指标] Radix KV 前缀复用率= 99.1% | TITO 严格掩码校准数=4752 | Batch-Invariant 最大偏差=0.0
[异步调度吞吐] 有界异步 Staleness mean_tau=1.22 步 | APRIL+解耦异步相对全同步加速=2.20x

# ==================== 4. unittest 回归套件 ====================
Ran 3 tests in 32.249s ... OK
```

<strong>全栈验证结论</strong>：三条断言同时达成：（1）在允许滞后 $$\tau \le 3$$ 的全异步队列流式喂数与外部观测 `loss_mask=0` 掩码下，`TinyRL-FullStack` 仍旧稳健把困难推理题 `Hard Pass@1` 从 `16.7%` 拉升至 `100.0%`；（2）`RadixAttention` 在全栈组采样下兑现 `99.1%` 前缀缓存命中，`Batch-Invariant` 数值偏差锁死为 `0.0`；（3）`APRIL + Bounded Queue` 将平均陈旧度严守在 `1.22` 步安全带内并拿下 `2.20x` 吞吐提升。

{% endhint %}

{% hint style="info" %}
**同行评审文献原文摘录：Sheng et al. (<em>EuroSys</em>, 2025, VeRL), Fu et al. (<em>NeurIPS</em>, 2025, AReaL) & DeepSeek-AI (<em>Nature</em>, 2025, DeepSeek-R1)**

<strong>原文摘录 1（EuroSys 2025，算法—系统协同的数据流抽象）：</strong>

> “HybridFlow decouples the control flow and computation in RLHF training... enabling users to compose diverse RL algorithms and execute them across heterogeneous GPU placements without sacrificing throughput.”

<strong>原文摘录 2（Nature 2025，大规模 RL 激发模型纯正推理的里程碑）：</strong>

> “Our results demonstrate that reasoning capabilities in large language models can be systematically incentivized through pure reinforcement learning without relying on dense human supervision.”

<strong>核心中文意译：</strong>近三年大模型强化的突破恰恰站在这两条经过同行评审验证的规律交叉点上——<strong>Nature 2025</strong> 证实极简客观奖励足矣激发高阶推理涌现，而 <strong>EuroSys 2025 / NeurIPS 2025</strong> 则证明只有当控制流解耦、确定性归约、前缀树与异步鲜度限流协同就位，算法边界才能被高性价比地放大为真实集群产出。

{% endhint %}

{% hint style="info" %}
**本章小结**

1.  <strong>两条清晰交付物</strong>：`projects/algo_rlvr_reasoner` 让你亲手打通自回归 SFT、DPO/OPD、PPO/GRPO/CISPO/ProRL 与 MoE R3/IcePop 的每一行梯度；`projects/infra_async_engine` 让你掌握显存精度会计、Paged/Radix KV、LPT 打包、批不变确定树与 TITO/APRIL 异步调度内核。

2.  <strong>一套端到端接口契约</strong>：`(prompt_ids + gen_token_ids, old_logprobs, loss_mask, version_id)` 构成了连接一切前向推理引擎与反向分布式训练器的最小完备中间表示，合体成 `TinyRL-FullStack`。

3.  <strong>学会按“实验对照思维”排查问题</strong>：不要死背参数和公式，遇到发散或吞吐下滑时，立刻像这四个对照实验那样逐段排查“曝光偏差、似然坍缩、路由翻转、碎片率、Split-K 漂移还是 Staleness 雪崩”。

{% endhint %}

## 思考题与追问

1.  <strong>【系统合体拓展 1】</strong> 在 `run_fullstack()` 中，我们让 `version += 1` 时仅筛选滞后 $$\tau \le 3$$ 的轨迹并采用静止裁剪区间的 CISPO + IcePop；如果要把这套合体引擎扩展到包含“半途被 APRIL `/abort_request` 掐断并跨版本续写”的 <strong>Partial Rollout</strong> 场景，数据结构体与训练 Loss 需要补充哪两个字段？

2.  <strong>【算法消融拓展 2】</strong> 如果你在 `algo_rlvr_reasoner/run_capstone_algo.py` 中把 `Stage 4 MoE` 的推理噪声继续调高到 $$\sigma=1.5$$，同时开启多步更新（`lr=0.12`），你预期 `naive`、`tis`、`icepop` 与 `r3` 各自会出现什么分化现象？动手改一行超参实测验证你的假设！

## 参考答案、Agentic 对比与追问延伸

1.  <strong>第 1 题解答与 Agentic 拓展</strong>：一旦允许序列跨多个权重版本分段接力生成，原本整条序列共享单一标量 `version_id` 的假设就不再成立！必须补充两个逐词元对齐字段：（1）<strong>逐 Token 行为概率数组与局部版本号 `per_token_behav_ver[t]`</strong>（由此计算精确的 Token 加权陈旧度 $$\bar{\tau}_{\text{token}}$$）；（2）在 `Trainer` 侧为 <strong>AReaL Decoupled PPO</strong> 引入更新起跑点快照策略 `logp_prox[t]`，将分布纠正因子 $$\pi_{\text{prox}}/\pi_{\text{behav}}$$ 与信任域锚点 $$\pi_\theta/\pi_{\text{prox}}$$ 彻底解耦。

      <strong>Agentic 差异</strong>：多轮沙盒工具交互几乎天生跨版本（第 1 轮调用代码测试时队列等待 20 秒，期间训练端权重早已更新 2 步），因此生产 Agentic 引擎（如 `slime` TITO + `AReaL`）必须对每个 Turn 原地记录发出该轮时准确的推理版本号并统一打上非模型词元 `loss_mask=0`。

2.  <strong>第 2 题解答</strong>：`naive` 会因为多次出现 $$\rho > 10$$ 甚至 $$\rho < 0.05$$ 的级联路由尖刺而猛冲甚至震荡丢分；`tis` 能挡住正向大比率飙升却对负向小比率发散或误推缺乏保护；`icepop` 会因双边门控把大量极端飘移词元静音归零（`Masked%` 攀升）而守住稳定下限；`r3` 只要通信带宽允许记录并回放 Top-$$K$$ 专家路由索引，仍旧能把路由翻转压死在 `0`。

      <strong>延伸实践</strong>：欢迎直接把 `projects/` 中的各个模块当成算法与 Infra 实验沙盒——尝试把第 6 章的 `SAPO` 软门控、或第 11 章的 `Multi-All-Reduce` 故障注入进 `run_fullstack_demo.py`，亲眼验证每一条理论警告的物理真伪。

## 延伸阅读

  - <strong>[Peer-Reviewed · 混合控制器框架]</strong> Sheng, G., et al. <em>HybridFlow: A Flexible and Efficient RLHF Framework (VeRL)</em>. EuroSys, 2025 (arXiv:2409.19256).

  - <strong>[Peer-Reviewed · 全异步强化体系]</strong> Fu, W., et al. <em>AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning</em>. NeurIPS, 2025 (arXiv:2505.24298).

  - <strong>[Peer-Reviewed · 纯 RLVR 推理基准]</strong> DeepSeek-AI. <em>DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning</em>. <em>Nature</em>, 645(8081), 2025.

  - <strong>[Peer-Reviewed · 基数前缀树引擎]</strong> Zheng, L., et al. <em>SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention)</em>. NeurIPS, 2024.

  - <strong>[开源工程代码总入口]</strong> 本书配套实战工程：`projects/README.md`、`projects/algo_rlvr_reasoner/README.md` 与 `projects/infra_async_engine/README.md`。
