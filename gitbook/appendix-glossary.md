# LLM RL 与 Infra 核心术语表

本附录按知识模块汇总本讲义中高频出现的英文专有名词、对应中文译名与精确工程定义；初学者遇到陌生术语时，可随时把它当成随身“黑话翻译表”翻阅核对。

| 英文 | 中文译名 | 工程定义 |
| :--- | :--- | :--- |
| <strong>一、数学基础、采样与策略梯度</strong> |  |  |
| KL Divergence | KL 散度（相对熵） | 衡量两个概率分布差异的非对称散度；前向 KL 倾向覆盖全部分布（Mode-Covering），逆向 KL 倾向锁死局部高概率峰（Mode-Seeking）。 |
| $$k_1 / k_2 / k_3$$ Estimator | 无偏/低方差 KL 估计器 | Schulman 总结的三类单样本蒙特卡洛 KL 近似；GRPO 常用具非负低方差特性的 $$k_3 = r - \log r - 1$$（$$r=\pi_{\text{ref}}/\pi_\theta$$）。 |
| Cross-Entropy / MLE | 交叉熵 / 最大似然估计 | 最小化数据分布与模型分布的前向 KL 等价于最小化交叉熵、等价于 SFT 阶段最大化对数似然。 |
| Importance Sampling (IS) | 重要性采样 | 用易于采样的行为分布 $$q$$ 采得样本乘以比率 $$\rho=p/q$$，从而无偏估计目标分布 $$p$$ 下的期望。 |
| Rejection Sampling / RFT | 拒绝采样微调 | 大量并发采样候选轨迹，仅保留通过校验器/高分的样本做 SFT 或离线更新。 |
| Actor-Critic | 行动者—评论家架构 | 同时维护策略网络 $$\pi_\theta$$ 与价值函数基线 $$V_\phi$$ 以兼顾连续生成与低方差梯度引导，解决纯 Critic 在大模型百万词表动作空间上难以直接寻优的困局。 |
| Baseline / Advantage | 基线与相对优势 | 在回报上减去仅依赖状态的基线 $$b(s)$$（严格无偏且大幅降方差），把绝对分转化为“比同题平均水平好多少”的相对点赞/拉踩力度 $$\hat{A}$$。 |
| GAE | 广义优势估计 | 借助衰减因子 $$\lambda$$ 在单步高偏低方差 TD 残差与多步无偏高方差 MC 回报之间平滑权衡的 $$\hat{A}_t$$ 估计器。 |
| RLVR | 可验证奖励强化学习 | 依靠数学比对、单元测试、编译器或物理模拟器输出客观可验证奖励信号的后训练 RL 范式。 |
| PBRS | 基于势能的奖励塑形 | 在原始稀疏奖励上叠加 $$F(s,a,s') = \gamma\Phi(s') - \Phi(s)$$ 的稠密引导项，从理论上严格保持最优策略集合不变。 |
| Test-Time Scaling | 测试期扩展 | 推理期通过提高采样次数 $$N$$（Best-of-$$N$$ / Self-Consistency）、PRM 树搜或长思维链反思提升单题上限的能力放大模式。 |
| <strong>二、偏好对齐与在线蒸馏（DPO / OPD）</strong> |  |  |
| DPO | 直接偏好优化 | 通过最优策略闭式关系把隐式奖励 $$r_\theta=\beta\log(\pi_\theta/\pi_{\text{ref}})$$ 代入 Bradley-Terry 损失，免去显式 RM 与 PPO 采样。 |
| Reward Hacking | 奖励黑客（钻空子） | 策略通过过拟合长度、迎合格式或表面漏洞刷高代理奖励，却损害真实任务能力。 |
| Likelihood Displacement | 似然坍塌/同步下滑 | 离线 DPO 中正负样本概率被压向同向同步下降的现象，诱发分布外退化。 |
| OPD | 在线策略蒸馏 | 由当前学生策略自己生成在线前缀轨迹（On-Policy Rollout），强教师对学生亲历状态给出逐 token 精细打分与逆向 KL 指导。 |
| <strong>三、PPO、GRPO 与后继演进算法族</strong> |  |  |
| PPO-Clip | 截断近端策略优化 | 用 $$\min(r_t\hat{A}_t, \operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\hat{A}_t)$$ 四象限单边阻断过大策略跨步，维持一阶信赖域稳定。 |
| GRPO | 组相对策略优化 | 取消独立 Critic，对同一 Prompt 组内 $$G$$ 条回答的奖励直接标准化算出优势，极大节省显存。 |
| Dr.GRPO | 无偏修正 GRPO | 去除组内 $$\text{std}(R)$$ 除法和单条长度 $$\lvert y_i\rvert$$ 除法，消除难度偏置与长短答案权重畸变。 |
| DAPO | 解耦剪裁与动态采样 | 提出 Clip-Higher（不对称放宽 $$\epsilon_{\text{high}}$$ 防熵坍缩）、Dynamic Sampling（剔除全对/全错组）、Token-Mean 与软过长塑造。 |
| GSPO | 组序列策略优化 | 将重要性比率上升至长度归一化序列级几何平均 $$s_i(\theta)$$ 统一裁剪，消除粒度失配并天然平稳 MoE 波动。 |
| CISPO | 截断 IS 权重优化 | 改为对重要性权重直接做 Stop-Gradient 裁剪而不清零目标函数本身，彻底挽救低概率高熵探索 token 的梯度。 |
| SAPO | 软自适应门控策略 | 用平滑连续的 Sigmoid 软门控替代硬阶跃截断，兼顾低概率 token 与序列级平稳渐近衰减。 |
| DPPO | 散度近端策略优化 | 放弃依赖间接比率边界的经验性裁剪，直接用绝对散度约束 $$D(\pi_{\text{old}} \,\Vert \, \pi_\theta) \le \delta$$（如 Binary-KL）构造紧致 Trust Region。 |
| MaxRL / SimKO | 最大似然 / 平滑优化 | 从精确极大似然级数（针对高 $$\text{pass@}k$$）与非对称梯度重分配（保多样性并严厉压制高危错选）改进 GRPO 坍缩现象。 |
| Decoupled PPO | 解耦锚点 PPO（AReaL） | 将行为采样分布 $$\pi_{\text{behav}}$$（仅作 IS 修正基准）与近端信任域参考锚点 $$\pi_{\text{prox}}$$ 拆开，以稳定吞吐多步滞后的全异步数据。 |
| <strong>四、MoE RL 与训推一致性</strong> |  |  |
| Train–Inference Mismatch | 训推不一致 | 因推理与训练引擎精度、并行方式与批尺寸差异造成 $$\pi_{\text{infer}} \neq \pi_{\text{train}}$$ 的分布错位；在 MoE 中会触发级联专家路由翻转。 |
| R3 / Keep Routing | Rollout 路由回放 | 推理采样阶段记录每个 token 各层激活的 Top-$$K$$ 专家掩码，训练前向传播直接锁定回放同一专家路由而仅保留门控权重微调梯度。 |
| Keep Sampling Mask | 采样截断掩码保留 | 在训练侧重算对数概率时同步沿用推理时的 Top-$$p$$/Top-$$k$$ 词表截断支撑集，消除支撑集偏移。 |
| TIS / MIS / IcePop / KPop | 截断 / 双向过滤 IS 修正 | 利用训推比率 $$\rho_t = \pi_{\text{train}}/\pi_{\text{infer}}$$ 对梯度权重做单边上截断（TIS）、超界屏蔽（MIS）、双边区间 $$[\alpha,\beta]$$ 静音（IcePop）及二元 KL 自适应过滤（KPop）。 |
| Unbiased KL Estimate | 无偏 KL 修正（V3.2） | DeepSeek-V3.2 引入 $$\pi_\theta/\pi_{\text{old}}$$ 对 $$k_3$$ 进行重要采样校正，消去 $$\pi_\theta \to 0$$ 时的分母反向爆炸。 |
| Off-Policy Seq Masking | 离策略负样本序列屏蔽 | 在同时满足优势为负 $$\hat{A}_i<0$$ 且序列整体 KL 超阈值时直接丢弃整条序列，预防陈旧坏样本破坏策略流形。 |
| Rubric-Guided Self-Judging | 清单引导自评判 RL | DeepSeek-V4 用于替代冻结黑盒标量 RM 的技术，借助结构化多维检查清单由策略在自评判约束下迭代优化开放回答质量。 |
| <strong>五、推理引擎、显存与低精度</strong> |  |  |
| CPU Offload | 主机内存卸载 | 将暂不参与运算的 FP32 优化器状态、主权重、Reference 权重或休眠期 KV Cache 迁移至 CPU DRAM 以省下 $$75\%\sim 90\%$$ GPU 静态模型显存。 |
| FP8 (E4M3 / E5M2) | 8 位浮点混精度 | 相比均匀 INT8 提供指数动态范围抗离群值并原生支持在线分块缩放；通常前向/推理用 E4M3，反向梯度用 E5M2，MoE Router 与 LogSoftmax 锁定 FP32。 |
| PD Disaggregation | 预填充—解码分离 | 将计算受限的 Prefill 节点与显存带宽受限的 Decode 节点隔离部署，经 GPUDirect RDMA/NIXL 逐层异步流水传输 KV Cache。 |
| PagedAttention / RadixAttention | 分页 / 基数树 KV 管理 | vLLM 的固定物理块映射表 vs SGLang 的动态分支前缀复用基数树；后者天然契合 GRPO $$G$$ 路分支与多轮 Agent 对话复用。 |
| Continuous Batching | 连续批处理 | 推理引擎按步级动态插队与退出请求，虽拉高单机吞吐却会破坏批不变性、引发抢占雪崩与权重切换气泡。 |
| MLA | 多头潜在注意力 | DeepSeek 提出的低秩键值联合压缩注意力机制，将单 token KV 缓存压缩至 MHA 的 $$10\%$$ 以下。 |
| Chunked Cross-Entropy | 分块对数概率与交叉熵 | 沿着序列维按块投射末层隐藏状态到 $$15\text{万}+$$ 词表，算完损失立刻局部反传，避免分配巨型 $$(B\cdot T)\times V$$ FP32 Logits 张量炸掉显存。 |
| <strong>六、分布式并行、确定性与异步架构</strong> |  |  |
| Sequence Packing | 无填充紧凑序列打包 | 依靠变长 FlashAttention（`cu_seqlens`）把长短不一的 RL 生成序列无缝拼满微批次，避免 Padding 浪费与负载失衡。 |
| 5D Parallelism | 五维并行拓扑 | 数据/FSDP（DP）、张量（TP）、流水（PP）、专家（EP）与长上下文序列并行（CP: Ring / Ulysses / Hybrid USP）的立体协同。 |
| DeepEP | 深度专家并行通信库 | 支持 NVLink 与网卡 IBGDA 硬件指令的无 CPU 干预异步 All-to-All 通信库，常配合双微批乒乓（TBO）隐藏通信延迟。 |
| Batch Invariance | 批不变性 | 任一请求无论单发（$$B=1$$）还是与其它请求拼批（$$B=N$$）均输出比特级一致 Logits 的内核特性；需要固定 Split-K / Split-KV 累加树，与随机恶化确定性的 `atomicAdd` 本质对立。 |
| Partial Rollout | 部分生成跨版本接力 | 不强迫单轮等待极长请求收尾，中断或中止后保存前缀交由后续轮次继续跑完；AReaL 与 slime APRIL 选择丢弃旧 KV 并 Re-prefill，PipelineRL 流派选择保留复用旧 KV。 |
| APRIL | 主动部分生成（slime） | 过采样（$$M > N$$）后主动对超前队列外的尾部调用 `/abort_request` 清空显存并缓存已产生前缀，同时维持高吞吐与近 On-Policy 鲜度。 |
| Staleness ($$\tau$$) | 策略版本陈旧度 | 产生某轨迹的行为权重版本与训练消费该轨迹时的主策略权重版本代差；全异步有界系统常将均值控制在 $$1.5\sim 4$$ 步并设上限限流。 |
| <strong>七、Agentic RL 与主流框架</strong> |  |  |
| TITO | Token-In Token-Out | Agent 多轮交互全程直传整数 Token ID 数组并独立编码外部环境响应，彻底根治反复字符串编解码引发的 BPE 合并漂移与 `logp` 错位。 |
| CUDA IPC Weight Sync | GPU 进程间零拷贝权重同步 | 训练器将更新后的分片组装进连续大张量桶（Bucketing）后，直接经显存指针句柄或专用 NCCL 组秒级推送到同机/跨机 SGLang 引擎。 |
| VeRL / TRL / Unsloth | 通用 / 原型 / 单卡框架 | 分别对应字节 3D HybridEngine 工业通用基准、HuggingFace 敏捷算法实验脚手架以及 Triton 单卡极限省显存框架。 |
| AReaL / slime | 全异步与 MoE 引擎框架 | 分别代表蚂蚁纯异步流式长尾征服架构（Decoupled PPO）与清华 SGLang+Megatron 深度耦合特种架构（APRIL+TITO+CUDA IPC）。 |

## 全书核心同行评审文献与里程碑索引

为方便研究者溯源每项算法与系统技术最初经受同行评审（Peer-Reviewed）验证的历史坐标，本表按主题汇集全书引用的高置信期刊、顶会论文及少数关键工业开源技术报告：

| 工作 / 简称 | 年份与发表载体 | 核心里程碑贡献 | 对应章节 |
| :--- | :--- | :--- | :--- |
| Kullback & Leibler | 1951 · <em>Ann. Math. Stat.</em> | 奠基 KL 散度信息量与分布非对称度量 | 第 2 章 |
| Williams (REINFORCE) | 1992 · <em>Mach. Learn.</em> | 奠基对数导数策略梯度与无偏基线减方差 | 第 2 章 |
| Sutton et al. | 1999 · <em>NeurIPS</em> | 严格证明策略梯度定理与 Actor-Critic 框架 | 第 2 章 |
| Ng, Harada & Russell | 1999 · <em>ICML</em> | 证明 PBRS 势能塑形不改变最优策略集合 | 第 3 章 |
| Mnih et al. (DQN) | 2015 · <em>Nature</em> | 开创深度价值学习并揭示大模型词表维灾难反差 | 第 2 章 |
| Silver et al. (AlphaGo Zero) | 2017 · <em>Nature</em> | 纯自博弈强化学习脱离人类示教突破上限 | 第 1、8 章 |
| Ouyang et al. (InstructGPT) | 2022 · <em>NeurIPS</em> | 确立 SFT $$\to$$ RM $$\to$$ PPO 三阶段 RLHF 范式 | 第 1、5 章 |
| Gao, Schulman & Hilton | 2023 · <em>ICML</em> | 实证代理奖励过优化（Reward Hacking）与 KL 惩罚标度率 | 第 3、4 章 |
| Rafailov et al. (DPO) | 2023 · <em>NeurIPS</em> | 揭示奖励—策略闭式解析并免去显式 RM 与在线 PPO | 第 4 章 |
| Agarwal et al. (GKD) | 2024 · <em>ICLR</em> | 奠定 On-Policy 学生自生成轨迹在线蒸馏（OPD）基础 | 第 4 章 |
| Lightman et al. (PRM800K) | 2024 · <em>ICLR</em> | 验证过程奖励模型（PRM）在多步数学推理的信用优势 | 第 3、8 章 |
| Snell et al. | 2025 · <em>ICLR</em> | 揭示 Test-Time 算力缩放最优配比规律 | 第 3 章 |
| Schulman et al. (TRPO / GAE) | 2015 <em>ICML</em> / 2016 <em>ICLR</em> | 确立信赖域约束（TRPO）与指数优势估计（GAE） | 第 5、6 章 |
| Yu et al. (DAPO) | 2025 · <em>NeurIPS</em> | Clip-Higher、动态采样过滤与 Token-Mean 无偏化 | 第 6 章 |
| DeepSeek-AI (DeepSeek-R1) | 2025 · <em>Nature</em> | 纯 RLVR 激发长思考推理涌现与可验证奖励缩放 | 第 1、7、8 章 |
| Yue et al. | 2025 · <em>NeurIPS</em> (Oral) | 审视单轮可验证 RL 是否拓展新能力或重塑分布概率 | 第 8 章 |
| Liu et al. (ProRL) | 2025 · <em>NeurIPS</em> | 借助 KL 复位与超长轮次延展推理组合泛化边界 | 第 8 章 |
| Fedus et al. (Switch) | 2022 · <em>JMLR</em> | 揭示 MoE FP32 Router 与 Capacity Drop 机制 | 第 7、11 章 |
| Goldberg | 1991 · <em>ACM Comput. Surv.</em> | IEEE 754 浮点非结合律数值公理奠基综述 | 第 12 章 |
| Micikevicius / Rajbhandari | 2018 <em>ICLR</em> / 2020 <em>SC</em> | 确立 FP32 主权重必要性与 ZeRO $$16\Psi$$ 显存模型 | 第 9 章 |
| Ren et al. (ZeRO-Offload) | 2021 · <em>USENIX ATC</em> | 将优化器数据与更新迁往 CPU 扩增 $$10\times$$ 规模 | 第 9 章 |
| Dettmers / Xiao (INT8) | 2022 <em>NeurIPS</em> / 2023 <em>ICML</em> | 发现 $$6.7\text{B}+$$ 系统离群值与 SmoothQuant 迁移机制 | 第 9 章 |
| Dao et al. (FlashAttention) | 2022 · <em>NeurIPS</em> | HBM–SRAM 分块计算彻底消除注意力访存墙 | 第 10、11 章 |
| Yu et al. (Orca) | 2022 · <em>OSDI</em> | 发明 Iteration-Level 连续批处理调度机制 | 第 10 章 |
| Kwon / Zheng (vLLM / SGLang) | 2023 <em>SOSP</em> / 2024 <em>NeurIPS</em> | PagedAttention 分页机制与 RadixAttention 前缀树 | 第 10、15 章 |
| Zhong / Qin (PD Disagg) | 2024 <em>OSDI</em> / 2025 <em>FAST</em> | DistServe / Mooncake Prefill-Decode 解耦与分布式 KV 池 | 第 10 章 |
| Narayanan et al. (Megatron) | 2021 · <em>SC</em> | 系统量化 TP/PP/DP 跨机交互吞吐规律 | 第 11 章 |
| Zhao / Liu (FSDP / Ring CP) | 2023 <em>VLDB</em> / 2024 <em>ICLR</em> | 异步参数预取与环形 P2P 长上下文通信完全重叠 | 第 11 章 |
| Espeholt et al. (IMPALA) | 2018 · <em>ICML</em> | 确立 Actor-Learner 异步解耦流水与 V-trace 纠偏 | 第 13、14 章 |
| Sheng et al. (HybridFlow/VeRL) | 2025 · <em>EuroSys</em> | 单/多混合控制器架构成为通用 RLHF 系统基准 | 第 14、15 章 |
| Fu et al. (AReaL) | 2025 · <em>NeurIPS</em> | 全异步生产—消费流、Partial Rollout 与陈旧感知 PPO | 第 13–15 章 |
| DeepSeek-V3/V3.2, Kimi, slime | 2024–2026 · Tech Reports | 块级 FP8、R3/IcePop、APRIL、TITO 与 CUDA IPC 分桶落地 | 全书多章 |
