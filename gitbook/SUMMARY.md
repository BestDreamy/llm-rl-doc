# Summary

* [前言与学习路线](README.md)

## 直观入门、数学基础与强化学习基石

* [从 SFT 到 Agentic RL：大模型训练概念与闭环全景](s0-00-intro-rl-intuition.md)
* [信息论、蒙特卡洛与策略梯度基石](s0-01-math-pg.md)
* [Reward 体系设计与探索机制](s0-02-reward-exploration.md)

## 偏好对齐与在线蒸馏

* [从 DPO 到 On-Policy Distillation（OPD）](s1-01-dpo-opd.md)

## PPO、GRPO 与现代策略优化算法族

* [PPO 与 GRPO 核心机制剖析](s2-01-ppo-grpo.md)
* [后 GRPO 演进谱系：从 Dr.GRPO 到 SimKO 与 Trust Region](s2-02-grpo-variants.md)

## MoE RL、训推一致性与推理边界 Scaling

* [MoE RL、训推不一致与 DeepSeek 演进](s3-01-moe-mismatch.md)
* [推理能力涌现与 RL 能力边界 Scaling](s3-02-reasoning-scaling.md)

## RL 基础设施：显存、精度与推理引擎

* [显存建模、Offload 与低精度训推（INT8 / FP8）](s4-01-memory-precision.md)
* [分布式推理、KV Cache 调度与推理引擎剖析](s4-02-serving-kv-comm.md)

## 大规模分布式训练、确定性与异步架构

* [多机多卡反向传播、MoE EP 与 Long-Context 通信重叠](s5-01-dist-backprop-moe-lc.md)
* [确定性训练推理与 Batch Invariance](s5-02-determinism-invariance.md)
* [长尾问题、Partial Rollout 与异步 RL 系统](s5-03-async-longtail.md)

## 主流 RL 框架剖析与工程选型实战

* [`slime` 与 `AReaL` 架构深度剖析](s6-01-slime-areal-arch.md)
* [主流框架全景对比与选型实战（VeRL / TRL / Unsloth / AReaL / slime）](s6-02-framework-selection.md)

## 全书综合实战：循序渐进大项目与工程落成

* [全书实战大项目：算法与 Infra 双主线及全栈合体](s7-01-capstone-projects.md)

## 附录

* [LLM RL 与 Infra 核心术语表](appendix-glossary.md)
