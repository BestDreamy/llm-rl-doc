# 全书循序渐进实战大项目（Algo + Infra 双主线 & FullStack 合体）

学完《LLM 强化学习与工程实践讲义》后，你可以自由选择**按两条独立主线深耕出 2 个作品集项目**，也可以通过总调度入口将它们**合体成 1 个完整闭环全栈项目**（全部基于标准库 Python 零依赖本地秒级运行）：

1. **项目一（算法主线 Capstone · 对应第 1–8 章）**：[`algo_rlvr_reasoner/`](algo_rlvr_reasoner/README.md)
   - `step1`（SFT `-100` 掩码 + 自回归 Rollout + KL）$\to$ `step2`（RLVR 格式门控 + DPO 似然坍缩/NLL 修正 + OPD 在线蒸馏）$\to$ `step3`（REINFORCE $\to$ PPO $\to$ GRPO $\to$ DAPO/CISPO/GSPO + ProRL）$\to$ `step4`（MoE 路由分叉 + TIS/IcePop/R3）。
   - 一键运行：`python projects/algo_rlvr_reasoner/run_capstone_algo.py`

2. **项目二（Infra 主线 Capstone · 对应第 9–15 章）**：[`infra_async_engine/`](infra_async_engine/README.md)
   - `stage1`（FP32 Master/BF16/FP8 E4M3 量化 + 72B 显存预算 + Chunked CE）$\to$ `stage2`（PagedAttention + RadixAttention 前缀树）$\to$ `stage3`（8-Rank LPT Packing + Batch-Invariant Split-K 固定归约树）$\to$ `stage4`（TITO 防漂移沙盒 + 有界异步 APRIL 调度）。
   - 一键运行：`python projects/infra_async_engine/run_capstone_infra.py`

3. **双线合体全栈系统**：[`run_fullstack_demo.py`](run_fullstack_demo.py)
   - 用项目二的 `RadixAttention + TITO + 有界异步队列 + 批不变归约` 承载项目一的 `SFT -> CISPO + IcePop` 真实策略梯度闭环。
   - 一键运行：`python projects/run_fullstack_demo.py --mode fullstack`
