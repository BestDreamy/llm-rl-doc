# LLM 强化学习与工程实践讲义

系统覆盖 LLM RL 与 Agentic RL 的数学基石、策略优化算法演进、MoE 训推一致性与大规模分布式 Infra 的开源中文讲义。

## 学习路线

系统掌握大语言模型强化学习（LLM RL）与 Agentic RL 的数学原理、前沿策略优化算法演进、MoE 训推一致性、推理边界 Scaling 以及大规模分布式训练/推理 Infra。全书穿插 35 道高频深度工程与算法面试问题，并针对每道核心问题给出 Agentic 多轮交互场景下的机制差异与延伸追问。按每周 8–10 小时估算，全书精读与工程实践约需 10–12 周。

| 阶段 | 核心主题 | 建议时长 |
| :--- | :--- | :--- |
| 0. 直观入门与数学基石 | 四阶段全景与手算直觉、KL/MLE、MC/IS、Actor-Critic、Reward | 2–3 周 |
| 1. 偏好对齐与蒸馏 | DPO 隐式奖励与 Reward Hacking、On-Policy Distillation | 1 周 |
| 2. 策略优化算法族 $$\star$$ | PPO/GRPO 核心机制、Dr.GRPO/DAPO/GSPO/CISPO/SAPO/DPPO/MaxRL/SimKO | 2–3 周 |
| 3. MoE RL 与推理边界 | 训推不一致（R3/TIS/IcePop）、DeepSeek R1$$\to$$V3.2/V4、ProRL 边界 Scaling | 2 周 |
| 4. 显存、精度与推理服务 | GRPO 显存模型、Offload、INT8/FP8、KV 传输、vLLM vs SGLang | 2 周 |
| 5. 分布式与异步 Infra $$\star$$ | 多机多卡反向传播、EP/Long-Context 重叠、Batch Invariance、异步/Partial Rollout | 2–3 周 |
| 6. 框架剖析与选型实战 | AReaL vs slime 架构拆解、slime 数据流、五大主流框架选型决策 | 1 周 |

$$\star$$ 第 2 阶段（策略优化算法族）与第 5 阶段（分布式与异步 Infra）构成 LLM RL 算法—系统协同设计（Co-design）的两大支柱：算法中的每一个剪裁、掩码与散度约束，往往直接对应底层推理/训练引擎之间的数值偏差、显存布局与长尾调度瓶颈。
