# 项目一（算法主线 Capstone）：`algo_rlvr_reasoner`

对应讲义 **Part 0–Part 3（第 1–8 章）**，用零第三方依赖纯 Python 手写一个端到端可微的自回归多步推理训练器，让你循序渐进亲手搭出完整 RL 算法栈：

| 模块 | 对应章节 | 核心积木 | 可运行命令 |
| :--- | :--- | :--- | :--- |
| `step1_policy_model.py` | 第 1–2 章 | 4 步自回归策略网络、Prompt-Mask SFT (`-100`)、Rollout 与 KL $k_1/k_2/k_3$ | `python projects/algo_rlvr_reasoner/step1_policy_model.py` |
| `step2_reward_and_preference.py` | 第 3–4 章 | RLVR 格式门控、反长度作弊、DPO 似然坍缩与 NLL 正则、OPD 在线蒸馏 | `python projects/algo_rlvr_reasoner/step2_reward_and_preference.py` |
| `step3_pg_ppo_grpo.py` | 第 2, 5, 6, 8 章 | REINFORCE、Baseline、PPO-Clip、GRPO、Dr.GRPO、DAPO、CISPO、GSPO 与 ProRL KL-Reset | `python projects/algo_rlvr_reasoner/step3_pg_ppo_grpo.py` |
| `step4_moe_mismatch_guard.py` | 第 7 章 | Top-2/8 MoE 训推路由分叉模拟、TIS、IcePop 与 R3 Keep-Routing | `python projects/algo_rlvr_reasoner/step4_moe_mismatch_guard.py` |
| `run_capstone_algo.py` | 第 1–8 章串联 | 一键执行全部阶段并打印准确率、Pass@8 与熵演化对比报告 | `python projects/algo_rlvr_reasoner/run_capstone_algo.py` |
