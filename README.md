# LLM 强化学习与工程实践讲义

从数学基石、策略优化算法演进到 MoE 训推一致性与大规模分布式 Infra（LLM RL & Agentic RL）的开源中文讲义。

[![Docs License: CC BY-SA 4.0](https://img.shields.io/badge/Docs%20License-CC%20BY--SA%204.0-lightgrey.svg)](LICENSE)
[![Built with XeLaTeX](https://img.shields.io/badge/Built%20with-XeLaTeX-008080.svg)](main.tex)
[![GitBook Ready](https://img.shields.io/badge/Format-LaTeX%20%2B%20GitBook-blue.svg)](gitbook/SUMMARY.md)

---

## 项目简介

本讲义在格式、排版体系与工程叙事上对齐开源讲义项目工程模板，面向希望系统构建 **LLM 强化学习（RLVR / RLHF）** 与 **Agentic RL** 算法与系统全栈认知的研发工程师、研究员与面试备考者。

全书共 **7 个阶段、14 章 + 1 篇术语表附录**，并将 **19 道核心算法问题与 16 道核心 Infra 问题**深度穿插于各章理论推导、算例、源码/配置实战与章末「思考与追问」中，特色包括：

- **算法—系统协同视角（Co-design）**：不孤立讲公式，而是阐明每一个算法演进（如 Clip-Higher、GSPO 序列级比率、CISPO 保留高熵探索 token、Keep Routing、DPPO 散度约束、AReaL 解耦锚点）背后对应的显存、MoE 路由漂移、Batch Invariance 与长尾异步调度诱因。
- **LLM RL 与 Agentic RL 显式对照**：全书在关键机制处设置专用 `Agentic RL 场景差异` 方框与延伸追问，系统对比单轮推理（Math/Code RLVR）与多轮长程交互（Tool-use / Sandbox / TITO / 环境反馈）在 Reward 设计、信用分配、KV Cache 前缀复用、Partial Rollout 与 Staleness 控制上的根本区别。
- **双格式免编译同步交付**：完整保留 `XeLaTeX` + `TikZ/PGFPlots` 源码工程（`main.tex`、`chapters/*.tex`），同时提供免 TeX 环境的 [`gitbook/`](gitbook/) Markdown 讲义与矢量 SVG 配图，可直接在线或本地阅读。
- **可延伸追问体系**：每章末尾设置「思考题与追问」及「参考答案、Agentic 对比与追问延伸」，覆盖原题深度剖析与 2–3 层常见面试追问树。

## 获取与阅读

- **免编译直接阅读**：进入 [`gitbook/README.md`](gitbook/README.md) 与 [`gitbook/SUMMARY.md`](gitbook/SUMMARY.md) 逐章阅读（支持 GitBook Git Sync 与 `mdBook` + `KaTeX` 静态站点构建）。
- **源码编译 PDF**：在安装了 TeX Live（2023+）与 `Noto CJK` 字体的 Linux / 容器环境下运行 `make`，或通过 [`.github/workflows/pdf.yml`](.github/workflows/pdf.yml) 一键构建 `llm-rl-notes.pdf`。

## 学习路线与目录

| 阶段 | 主题 | 核心内容 | 建议时长 |
| :--- | :--- | :--- | :--- |
| 0. 数学与 RL 基石 | 概率、采样与奖励探索 | KL/CE/MLE、IS/RS/MC、Actor-Critic、Reward 设计、训练期与测试期探索 | 2 周 |
| 1. 偏好对齐与蒸馏 | DPO 与 OPD | DPO 隐式奖励与 Reward Hacking、On-Policy Distillation 原理与应用 | 1 周 |
| 2. 策略优化算法族 ★ | PPO、GRPO 与后继演进 | PPO Clip/GAE、GRPO/Dr.GRPO/DAPO/GSPO/CISPO/SAPO/DPPO/MaxRL/SimKO、Trust Region | 2–3 周 |
| 3. MoE RL 与推理边界 | 训推一致与能力 Scaling | R3/TIS/MIS/IcePop、DeepSeek R1$\to$V3.2/V4、推理涌现阶段、ProRL 边界拓展 | 2 周 |
| 4. 显存、精度与推理引擎 | 资源建模与 Serving | GRPO 显存构成与 CPU Offload、INT8/FP8、KV Cache 传输与多卡通信、vLLM vs SGLang | 2 周 |
| 5. 分布式与异步 Infra ★ | 大规模训练与确定性 | 多机反向传播、Loss 多 All-Reduce Bug、EP 吞吐、Long-Context 重叠、Batch Invariance、异步/Partial Rollout | 2–3 周 |
| 6. 框架剖析与选型实战 | 系统对比与落地决策 | AReaL vs slime 瓶颈视角、slime 数据流与 Megatron 整合、VeRL/TRL/Unsloth/AReaL/slime 选型 | 1 周 |

<details>
<summary><strong>展开查看完整章节目录（14 章 + 附录）</strong></summary>

- **Part 0：数学基础与强化学习基石**
  - 第 1 章：[信息论、蒙特卡洛与策略梯度基石](chapters/s0-01-math-pg.tex)（[Markdown](gitbook/s0-01-math-pg.md)）
  - 第 2 章：[Reward 体系设计与探索机制](chapters/s0-02-reward-exploration.tex)（[Markdown](gitbook/s0-02-reward-exploration.md)）
- **Part 1：偏好对齐与在线蒸馏**
  - 第 3 章：[从 DPO 到 On-Policy Distillation（OPD）](chapters/s1-01-dpo-opd.tex)（[Markdown](gitbook/s1-01-dpo-opd.md)）
- **Part 2：PPO、GRPO 与现代策略优化算法族**
  - 第 4 章：[PPO 与 GRPO 核心机制剖析](chapters/s2-01-ppo-grpo.tex)（[Markdown](gitbook/s2-01-ppo-grpo.md)）
  - 第 5 章：[后 GRPO 演进谱系：从 Dr.GRPO 到 SimKO 与 Trust Region](chapters/s2-02-grpo-variants.tex)（[Markdown](gitbook/s2-02-grpo-variants.md)）
- **Part 3：MoE RL、训推一致性与推理边界 Scaling**
  - 第 6 章：[MoE RL、训推不一致与 DeepSeek 演进](chapters/s3-01-moe-mismatch.tex)（[Markdown](gitbook/s3-01-moe-mismatch.md)）
  - 第 7 章：[推理能力涌现与 RL 能力边界 Scaling](chapters/s3-02-reasoning-scaling.tex)（[Markdown](gitbook/s3-02-reasoning-scaling.md)）
- **Part 4：RL 基础设施：显存、精度与推理引擎**
  - 第 8 章：[显存建模、Offload 与低精度训推（INT8 / FP8）](chapters/s4-01-memory-precision.tex)（[Markdown](gitbook/s4-01-memory-precision.md)）
  - 第 9 章：[分布式推理、KV Cache 调度与推理引擎剖析](chapters/s4-02-serving-kv-comm.tex)（[Markdown](gitbook/s4-02-serving-kv-comm.md)）
- **Part 5：大规模分布式训练、确定性与异步架构**
  - 第 10 章：[多机多卡反向传播、MoE EP 与 Long-Context 通信重叠](chapters/s5-01-dist-backprop-moe-lc.tex)（[Markdown](gitbook/s5-01-dist-backprop-moe-lc.md)）
  - 第 11 章：[确定性训练推理与 Batch Invariance](chapters/s5-02-determinism-invariance.tex)（[Markdown](gitbook/s5-02-determinism-invariance.md)）
  - 第 12 章：[长尾问题、Partial Rollout 与异步 RL 系统](chapters/s5-03-async-longtail.tex)（[Markdown](gitbook/s5-03-async-longtail.md)）
- **Part 6：主流 RL 框架剖析与工程选型实战**
  - 第 13 章：[`slime` 与 `AReaL` 架构深度剖析](chapters/s6-01-slime-areal-arch.tex)（[Markdown](gitbook/s6-01-slime-areal-arch.md)）
  - 第 14 章：[主流框架全景对比与选型实战（VeRL / TRL / Unsloth / AReaL / slime）](chapters/s6-02-framework-selection.tex)（[Markdown](gitbook/s6-02-framework-selection.md)）
- **附录**
  - 附录 A：[LLM RL 与 Infra 核心术语表](chapters/appendix-glossary.tex)（[Markdown](gitbook/appendix-glossary.md)）

</details>

## 核心问题索引（35 题全覆盖）

### 算法部分（19 题）

| 题号 | 核心问题 | 所在章节 |
| :--- | :--- | :--- |
| A1 | 为什么要用 Actor-Critic 而不是纯 Critic？ | 第 1 章 [`s0-01-math-pg`](gitbook/s0-01-math-pg.md) |
| A2 | KL 散度和交叉熵、MLE 的关系？ | 第 1 章 [`s0-01-math-pg`](gitbook/s0-01-math-pg.md) |
| A3 | 不同 RL 场景应该如何设计 Reward？ | 第 2 章 [`s0-02-reward-exploration`](gitbook/s0-02-reward-exploration.md) |
| A4 | 如何理解 RL 中的 importance sampling / rejection sampling 等 Monte Carlo 方法？ | 第 1 章 [`s0-01-math-pg`](gitbook/s0-01-math-pg.md) |
| A5 | PPO / GRPO 的 advantage 是怎么算的，为什么要减去 baseline，一定要除以 std 吗？ | 第 4 章 [`s2-01-ppo-grpo`](gitbook/s2-01-ppo-grpo.md) |
| A6 | RL training 和 test-time scaling 各自是如何 explore 的？ | 第 2 章 [`s0-02-reward-exploration`](gitbook/s0-02-reward-exploration.md) |
| A7 | PPO 是如何 clip 的，为什么要取 min，不 clip 会怎么样，CISPO 是怎么做的？ | 第 4 章 [`s2-01`](gitbook/s2-01-ppo-grpo.md) & 第 5 章 [`s2-02`](gitbook/s2-02-grpo-variants.md) |
| A8 | GRPO 为什么加上 KL 散度，怎么计算，为什么 DAPO、GSPO 又去掉了 KL 散度？ | 第 4 章 [`s2-01-ppo-grpo`](gitbook/s2-01-ppo-grpo.md) |
| A9 | 在 LLM 训练时，如果不小心多 All Reduce 了几次 loss，会发生什么？ | 第 10 章 [`s5-01-dist-backprop-moe-lc`](gitbook/s5-01-dist-backprop-moe-lc.md) |
| A10 | DPO 的 reward 是什么，会不会 reward hacking，如何解决？ | 第 3 章 [`s1-01-dpo-opd`](gitbook/s1-01-dpo-opd.md) |
| A11 | 有哪些解决 MoE 训推不一致问题的算法，各自是什么原理？ | 第 6 章 [`s3-01-moe-mismatch`](gitbook/s3-01-moe-mismatch.md) |
| A12 | RL 训练时，group size / learning rate / PPO epoch / generation length 如何设置？ | 第 4 章 [`s2-01-ppo-grpo`](gitbook/s2-01-ppo-grpo.md) |
| A13 | 相比 GRPO，Dr.GRPO / DAPO / GSPO / CISPO / SAPO / DPPO / MaxRL / SimKO 如何改进，各有什么缺点？ | 第 5 章 [`s2-02-grpo-variants`](gitbook/s2-02-grpo-variants.md) |
| A14 | TRPO / DPPO / AReaL 是如何用 trust region 约束 RL objective 的？ | 第 5 章 [`s2-02-grpo-variants`](gitbook/s2-02-grpo-variants.md) |
| A15 | RL 能否拓展 LLM 的能力边界？ | 第 7 章 [`s3-02-reasoning-scaling`](gitbook/s3-02-reasoning-scaling.md) |
| A16 | 结合 ProRL 等工作，谈谈如何 scale RL 训练边界？ | 第 7 章 [`s3-02-reasoning-scaling`](gitbook/s3-02-reasoning-scaling.md) |
| A17 | OPD 相比于传统 RL / SFT 的改进，有哪些 OPD 的应用？ | 第 3 章 [`s1-01-dpo-opd`](gitbook/s1-01-dpo-opd.md) |
| A18 | LLM 推理能力是在哪一个训练阶段产生的？ | 第 7 章 [`s3-02-reasoning-scaling`](gitbook/s3-02-reasoning-scaling.md) |
| A19 | DeepSeek R1 到 V3.2 / V4，RL 部分有哪些改进，MoE RL 有什么不同？ | 第 6 章 [`s3-01-moe-mismatch`](gitbook/s3-01-moe-mismatch.md) |

### Infra 部分（16 题）

| 题号 | 核心问题 | 所在章节 |
| :--- | :--- | :--- |
| I1 | 不考虑 CPU offload，GRPO 训练时显存里有几个模型，考虑了能省多少显存？ | 第 8 章 [`s4-01-memory-precision`](gitbook/s4-01-memory-precision.md) |
| I2 | 分布式推理：KV cache 传输优化、多卡通信优化策略 | 第 9 章 [`s4-02-serving-kv-comm`](gitbook/s4-02-serving-kv-comm.md) |
| I3 | INT8 与 FP8 优劣对比，训推分别用什么精度？ | 第 8 章 [`s4-01-memory-precision`](gitbook/s4-01-memory-precision.md) |
| I4 | RL rollout 中的长尾问题是什么，有哪些解决方案？ | 第 12 章 [`s5-03-async-longtail`](gitbook/s5-03-async-longtail.md) |
| I5 | continuous batching 在 RL 训练时会有什么问题，vLLM 和 SGLang 的区别？ | 第 9 章 [`s4-02-serving-kv-comm`](gitbook/s4-02-serving-kv-comm.md) |
| I6 | vLLM / SGLang 怎么看利用率，KV cache 在训练里的利用率怎么看？ | 第 9 章 [`s4-02-serving-kv-comm`](gitbook/s4-02-serving-kv-comm.md) |
| I7 | 多机多卡 RL 训练时如何实现反向传播？ | 第 10 章 [`s5-01-dist-backprop-moe-lc`](gitbook/s5-01-dist-backprop-moe-lc.md) |
| I8 | RL 训练有哪些异步框架，解决了同步训练的什么问题？ | 第 12 章 [`s5-03-async-longtail`](gitbook/s5-03-async-longtail.md) |
| I9 | AReaL 或者其他 partially rollout 框架，在 rollout 时，会不会保存之前 policy 的 KV cache？ | 第 12 章 [`s5-03-async-longtail`](gitbook/s5-03-async-longtail.md) |
| I10 | MoE 的 EP 对 throughput 的影响 | 第 10 章 [`s5-01-dist-backprop-moe-lc`](gitbook/s5-01-dist-backprop-moe-lc.md) |
| I11 | Long context 场景下的 compute-communication overlap 和 FSDP 各自的 parallelism | 第 10 章 [`s5-01-dist-backprop-moe-lc`](gitbook/s5-01-dist-backprop-moe-lc.md) |
| I12 | 确定性模式怎么开，什么是 batch invariance，是什么导致的，有没有 atomicAdd，能解决吗？ | 第 11 章 [`s5-02-determinism-invariance`](gitbook/s5-02-determinism-invariance.md) |
| I13 | AReaL 和 slime 对 RL rollout bottleneck 的理解有什么不同？ | 第 13 章 [`s6-01-slime-areal-arch`](gitbook/s6-01-slime-areal-arch.md) |
| I14 | full async staleness 怎么看，训练时大概是多少？ | 第 12 章 [`s5-03-async-longtail`](gitbook/s5-03-async-longtail.md) |
| I15 | slime 里 data 怎么流，Megatron 怎么结合，loss 怎么算？ | 第 13 章 [`s6-01-slime-areal-arch`](gitbook/s6-01-slime-areal-arch.md) |
| I16 | VeRL / TRL / Unsloth / AReaL / slime 你会选哪个？ | 第 14 章 [`s6-02-framework-selection`](gitbook/s6-02-framework-selection.md) |

## 编译与同步命令

```bash
# 本地无 TeX 环境：重新同步 GitBook Markdown 与矢量 SVG 配图
make gitbook-local

# 完整 LaTeX + TikZ 环境：并行编译讲义.pdf
make JOBS=16
make fast                  # 增量编译
make ch CH=s2-01-ppo-grpo  # 单章编译
make gitbook               # 通过 pandoc + xelatex 生成 GitBook
```
