# 后 GRPO 演进谱系：从 Dr.GRPO 到 SimKO 与 Trust Region

{% hint style="info" %}
**本课目标**

  - 构建 GRPO 之后八大主流策略优化算法（Dr.GRPO、DAPO、GSPO、CISPO、SAPO、DPPO、MaxRL、SimKO）的统一数学谱系；

  - 精确掌握每种算法的改进动机、核心公式与各自的工程短板（缺点与失效边界）；

  - 从 Trust Region（信任域）理论视角，统一比较 TRPO、DPPO 与 AReaL（Decoupled PPO）如何约束 RL 目标函数。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典信任域起源 · 2015 / 2017]</strong> TRPO 二阶 KL 信任域（Schulman et al., 2015）与 PPO 一阶比率裁剪（2017）；

  - <strong>[2025 上半场密集爆发]</strong> <strong>Dr.GRPO</strong> 与 <strong>DAPO</strong>（2025.03 并行攻克长度/难度偏置与熵坍缩）、<strong>AReaL</strong> Decoupled PPO（2025.05 解决异步锚点撕裂）、<strong>GSPO</strong>（Qwen 2025.05 序列级稳 MoE）与 <strong>CISPO</strong>（MiniMax-M1 2025.06）；

  - <strong>[2025 下半场–2026 最前沿]</strong> <strong>SAPO</strong>（Qwen3-VL 连续软门控）、<strong>DPPO</strong>（Binary-TV/KL 直接散度约束）、<strong>MaxRL</strong>（高阶 $$\text{pass@}k$$ 探索）与 <strong>SimKO</strong>（分叉词 Top-$$K$$ 非对称平滑）。

{% endhint %}

2025 年初 DeepSeek-R1-Zero 发布后，GRPO 凭借“砍掉 Critic、几行代码即可启动推理 RL”一夜风靡开源界。但工程师们很快发现，把原版 GRPO 直接推到 $$32\text{k}\sim 128\text{k}$$ 超长思考链、千亿级稀疏 MoE 模型以及异步多机框架上时，四个隐藏裂缝同时裂开了：<strong>长短题与难易题算歪了账（归一化偏置）</strong>、<strong>罕见好词被剪裁踢出导致思路单一（熵坍缩）</strong>、<strong>一个专家切走就令整句概率比炸飞（粒度失配）</strong>，以及 <strong>多试几次投票反而不如老模型（$$\text{pass@}k$$ 退化）</strong>。

2025–2026 年如雨后春笋般冒出的八大新算法，名字多到令人眼花缭乱；但只要按这四个病根对号入座（图 6.1），你会发现每一招都是手术刀级的精准修复。

![](assets/s2-02-grpo-variants-1.svg)

*图 6.1　后 GRPO 八大策略优化算法的四大演进方向谱系*

## 偏置修正与探索释放：Dr.GRPO 与 DAPO

### Dr.GRPO（GRPO Done Right）

  - <strong>针对缺陷</strong>：原版 GRPO 存在两重隐蔽偏置——（1）<strong>响应长度偏置</strong>：在每条序列内部除以各自长度 $$|y_i|$$，导致短回答中的单个 token 获得更大梯度权重，当错误回答偏长、正确回答偏短时还好，一旦正确轨迹需要长推理而错解普遍偏短时，长错误/短错误比例不均会诱发“变短或盲目堆砌长度”畸变；（2）<strong>问题难度偏置</strong>：组内除以 $$\sigma_R = \sqrt{p(1-p)}$$ 过度放大极端难易题权重。

  - <strong>改进方式</strong>：取消组内标准差除法（$$\hat{A}_i = R_i - \bar{R}$$），并用全局固定常数（如 `max_tokens`）替代逐序列长度除法，同时去掉 KL 惩罚项。

  - <strong>缺点</strong>：没有针对 $$\text{std}(R)=0$$ 的全对/全错提示词做采样过滤，仍有大量无效计算浪费；在多任务奖励尺度差异极大时，完全去掉局部/全局尺度归一化可能导致不同任务梯度幅值失衡。

### DAPO（Decoupled Clip and Dynamic Sampling Policy Optimization）

字节跳动 Seed 与清华团队提出的 <strong>DAPO</strong> 集成了四项协同工程算法改动：

1.  <strong>Clip-Higher（非对称解耦剪裁）</strong>：将对称范围 $$[1-\epsilon, 1+\epsilon]$$ 拆为 $$\epsilon_{\text{low}}=0.2$$ 与 $$\epsilon_{\text{high}}=0.28$$。因为 $$r_t$$ 上界绝对空间更大，提高 $$\epsilon_{\text{high}}$$ 专门保护原本概率极低的探索 token（比如罕见的正确切入点或反思连接词），防止早期熵坍缩；

2.  <strong>Dynamic Sampling（动态采样过滤）</strong>：在 Rollout 过滤阶段直接丢弃 $$0\%$$ 通过率（全错）和 $$100\%$$ 通过率（全对）的 Prompt 组，持续补采直至凑齐全部具备 $$0 < \text{acc} < 1$$ 有效方差的 Batch；

3.  <strong>Token-Level Policy Gradient Loss</strong>：用全局 Batch 所有有效 token 之和作分母（$$\frac{1}{\sum_{i=1}^G |y_i|} \sum_i \sum_t \dots$$），让长 CoT 中的每个推理 token 与短回答中的 token 享有完全同等的梯度话语权；

4.  <strong>Overlong Reward Shaping</strong>：在超过软阈值 $$L_{\max} - L_{\text{cache}}$$ 时施加平滑线性惩罚而非一刀切 $$-1$$，消除截断悬崖噪声。

<strong>DAPO 的缺点</strong>：（1）<strong>Dynamic Sampling 在训练后期或超难题上计算开销显著膨胀</strong>——如果大量题目全对或全错，为了凑齐一个纯有效 Batch 可能需要过采样 $$2\times\sim 3\times$$ 推理请求，且造成各节点负载波动；（2）仍然停留在<strong>逐 token 比率剪裁</strong>的框架下，遇到超大规模 MoE 训推路由不一致时，单 token $$r_t$$ 的方差问题依然严峻。

{% hint style="info" %}
**同行评审文献原文摘录（熵坍缩发现与 Clip-Higher 解耦剪裁：Yu et al., <em>NeurIPS</em>, 2025）**

<em>“In our initial experiments using naive PPO or GRPO, we observed the entropy collapse phenomenon: the entropy of the policy decreases quickly as training progresses. The sampled responses of certain groups tend to be nearly identical. This indicates limited exploration and early deterministic policy... We propose the Clip-Higher strategy to address this issue.”</em>

<strong>译注</strong>：ByteDance Seed 与清华在 DAPO（<em>NeurIPS</em> 2025）的消融直指 GRPO 的首要病因：对称上界 $$1.2$$ 把低概率新词挤死导致全组回答千篇一律，只需非对称提高上界 $$\epsilon_{\text{high}}=0.28$$ 即可保住探索多样性。

{% endhint %}

## 粒度匹配与平滑门控：GSPO、CISPO 与 SAPO

先看图 6.2——不用硬背公式，只要盯着横轴比率 $$r_t$$ 从 $$0.6$$ 涨到 $$1.8$$ 时三条梯度权重曲线的不同命运，你一辈子也不会混淆 GRPO、CISPO 和 SAPO：GRPO 在边界处一刀砍断（$$0$$ 梯度悬崖），CISPO 把倍数封顶但死保梯度不断，而 SAPO 用平滑钟形衰减“柔顺减速”。

![](assets/s2-02-grpo-variants-2.svg)

*图 6.2　GRPO 硬悬崖归零、CISPO 停止梯度封顶保留、SAPO 软门控平滑衰减的梯度乘数对比曲线*

### GSPO（Group Sequence Policy Optimization）

阿里巴巴 Qwen 团队（支撑 Qwen3 系列）深刻指出：<strong>GRPO 的奖励信号是序列级的，却在 token 级做重要性比率 $$r_{i,t}$$ 剪裁，存在根本的粒度失配</strong>——长序列中少数几个偏离 token 会让序列实际行为分布与样本权重严重脱节，且在 MoE 模型下某个 token 的专家路由漂移会立刻让 $$r_{i,t}$$ 剧烈抖动。

<strong>核心公式</strong>：GSPO 将重要性比率上升到<strong>长度归一化的序列级几何平均</strong>：

$$
s_i(\theta) = \left( \frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\text{old}}}(y_i \mid x)} \right)^{\frac{1}{|y_i|}} = \exp\left( \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})} \right)
$$

并用一个简单数字体会它的“减震威力”：哪怕是一段只有 $$3$$ 个词的小序列，各词比率分别为 $$[0.90, 1.00, 1.80]$$（第 3 个词在 MoE 里偶然跳了专家），整条序列直接连乘是 $$0.90\times 1.00\times 1.80 = 1.62$$（要是放在 3000 词长思考链里连乘直接飙上天！）；而开 $$3$$ 次方算几何平均（即对数平均再取 $$\exp$$）得 $$s_i = 1.62^{1/3} \approx \mathbf{1.174}$$，稳稳落回 $$[0.8, 1.2]$$ 安全区！GSPO 正是以这个 $$s_i(\theta)$$ 统一做整条序列的 PPO 风格裁剪（同时去掉 KL 惩罚）：

$$
\mathcal{L}_{\text{GSPO}}(\theta) = \mathbb{E}\left[ \frac{1}{G}\sum_{i=1}^G \min\big( s_i(\theta)\hat{A}_i,\; \operatorname{clip}(s_i(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i \big) \right]
$$

注意求导时序列内部每个 token 分担均等系数 $$1/|y_i|$$。这种设计使个别 MoE token 的路由波动被整条序列的长度平均平滑消化，<strong>甚至在不依赖复杂 Rollout Routing Replay 的情况下就能极大稳住 MoE RL 训练</strong>。

<strong>GSPO 的缺点</strong>：
（1）<strong>一刀切丢弃整条长序列的样本浪费</strong>：只要整条序列的几何平均 $$s_i(\theta)$$ 触及硬剪裁边界，整条数千上万 token 的梯度瞬间全部清零，哪怕其中 95% 的 token 仍处于极其安全的 On-Policy 区域；
（2）<strong>失去 token 级精确调节能力</strong>：对整条序列施加相同权重意味着序列内正常语法 token 与高风险偏移 token 享受同等缩放。

### CISPO（Clipped IS-Weight Policy Optimization）

MiniMax-M1 团队提出的 <strong>CISPO</strong> 从梯度视角重新审视 PPO Clip：传统 PPO 一旦触发 Clip 就把梯度清零，在长推理任务里等于把高信息量、低先验概率的推理分叉词（`"Wait"`、`"Alternatively"`）一脚踢出训练。

<strong>核心公式</strong>：CISPO 直接对 IS 权重做 Stop-Gradient 裁剪，从而将策略梯度写为“带安全界缩放的 REINFORCE”：

$$
\mathcal{L}_{\text{CISPO}}(\theta) = \mathbb{E}\left[ \frac{1}{\sum_i |y_i|} \sum_{i,t} \operatorname{sg}\Big( \operatorname{clip}\big(r_{i,t}(\theta),\, 1-\epsilon_{\text{low}},\, 1+\epsilon_{\text{high}}\big) \Big) \hat{A}_i \log \pi_\theta(y_{i,t} \mid s_{i,t}) \right]
$$

在常规更新区间 $$[1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}]$$ 内，CISPO 与标准策略梯度完全等价；当 $$r_{i,t}$$ 越界时，权重被封顶但 <strong>$$\nabla_\theta \log \pi_\theta$$ 依然保持反向传播</strong>。

<strong>CISPO 的缺点</strong>：
（1）由于没有像 PPO 那样对越界方向强制梯度归零，如果发生严重的异步离策略滞后（$$r_{i,t} \gg 1$$ 且 $$\hat{A}_i > 0$$）或极端 MoE 训推不一致，持续保留梯度虽然被封顶了乘数，但仍可能把策略持续推向危险区域（需配合合理的 $$\epsilon_{\text{high}}$$ 调优，通常上界收紧或与下界分别调参，在异步极高 staleness 下不如硬截断或散度锚点安全）；
（2）依然属于逐 token 比率机制，对 MoE 底层路由分裂本身的抗噪不如 GSPO 序列平均或路由重放彻底。

### SAPO（Soft Adaptive Policy Optimization）

Qwen 团队随后提出的 <strong>SAPO</strong>（用于 Qwen3-VL 等多模态与推理模型）旨在弥合 GRPO 与 GSPO 之间的断层：既要 GSPO 的序列级连贯性，又要保留序列内部近策略 token 的有效梯度。

<strong>核心机制</strong>：用连续可微、受温度系数 $$\tau$$ 控制的<strong>软门控函数（Soft Temperature Gating）</strong>替代非黑即白的硬截断 $$\operatorname{clip}$$：

$$
f(r_{i,t}) = \sigma\big(\tau \cdot (r_{i,t} - 1)\big) \quad \text{（非对称双侧构造平滑衰减系数，}\tau_{\text{pos}}\neq \tau_{\text{neg}}\text{）}
$$

具体而言，如果说 PPO Clip 像“车速超过 120 公里直接一剪刀切断油门线”的刚性断电开关，SAPO 就把它换成了“越偏离航道阻力越大的柔性减速带”：当某个 token 偏移过远时，其权重按平滑指数/Sigmoid 曲线软衰减而非突变归零；而序列内其余未偏移的 token 依然正常参与梯度更新，在统计几何上同时逼近“序列级一致（Sequence-Coherent）”与“token 级自适应（Token-Adaptive）”。

<strong>SAPO 的缺点</strong>：引入了额外敏感超参数（正负两侧温度 $$\tau_{\text{pos}}, \tau_{\text{neg}}$$）；当极少数 token 发生严重漂移但整条序列整体尚可时，衰减曲线尾部参数调得过平缓容易残留噪声，调得过陡峭又退化为类似硬截断，多模态/异构任务下需重新标定温度。

## 直接散度与多样性优化：DPPO、MaxRL 与 SimKO

看本节公式前，先用图 6.3 抓住三大新算法如何共同打破传统“单点比率 + 均分奖励”的两大盲区：DPPO 治好了比率对高低概率词的双重失明，MaxRL 用 $$1/p$$ 倍放大镜救回奥赛难题的珍贵梯度，SimKO 则在决策分叉路口给次优分支留一条活路。

![](assets/s2-02-grpo-variants-3.svg)

*图 6.3　DPPO、MaxRL 与 SimKO 三条多样性与精准约束路径的核心直觉图解*

### DPPO（Divergence Proximal Policy Optimization）

<strong>核心问题</strong>：在 $$150\text{k}$$ 大词表下，单靠概率比值 $$r_t = \pi_\theta(y_t)/\pi_{\text{old}}(y_t)$$ 度量策略变化存在严重的几何失真：

  - <strong>错杀低概率词</strong>：概率从 $$10^{-5}$$ 升至 $$10^{-3}$$，分布变化微乎其微（质量变动 $$<0.001$$），比值 $$r_t = 100$$ 却直接被 PPO 凶狠剪掉；

  - <strong>纵容高概率词</strong>：概率从 $$0.99$$ 跌至 $$0.80$$，分布发生灾难性崩塌，比值 $$r_t \approx 0.81$$ 却在 $$[0.8, 1.2]$$ 内安然无恙逃过一劫！

<strong>改进方式</strong>：DPPO 放弃比率剪裁，直接对<strong>真实策略散度</strong>实施二值掩码约束 $$\mathcal{L}_{\text{DPPO}} = \mathbb{E}[\sum_t M_t^{\text{DPPO}} \cdot r_t \hat{A}_t]$$，其中 $$M_t^{\text{DPPO}} = \mathbb{I}[D(\pi_{\text{old}} \parallel \pi_\theta) \le \delta]$$。为避免显存里缓存 150k 维完整 logits 计算全词表 KL/TV，DPPO 提出仅凭采样 token 标量概率 $$p = \pi(y_t\mid s_t)$$ 就能算出的两种超轻量近似（物理意义就是把 15 万词表折叠成“<strong>抽中当前词（概率 $$p$$）</strong> vs <strong>其他 149,999 个未中词打包成一类（概率 $$1-p$$）</strong>”的二元分布）：

  - <strong>Binary-TV</strong>：$$D_{\text{Binary-TV}} = |p_\theta - p_{\text{old}}| \in [0, 1]$$——拿上面例子一眼看透：$$10^{-5}\to 10^{-3}$$ 虽然比值是 $$100$$，但 Binary-TV 只有 $$|0.001 - 0.00001| = \mathbf{0.00099}$$（完全正常，不冤杀！）；而 $$0.99 \to 0.80$$ 比值才 $$0.81$$，Binary-TV 却猛跳到 $$|0.80 - 0.99| = \mathbf{0.19}$$（警报拉响，立即拦住！）；

  - <strong>Binary-KL</strong>：$$D_{\text{Binary-KL}} = p_{\text{old}}\log\frac{p_{\text{old}}}{p_\theta} + (1-p_{\text{old}})\log\frac{1-p_{\text{old}}}{1-p_\theta}$$（也可扩展为 Top-$$K$$ 散度）。

<strong>DPPO 的缺点</strong>：（1）二值折叠（Binary-TV/KL）仍忽略了未采样出的其余 $$V\setminus\{y_t\}$$ 词表内部可能发生的概率重排（若需 Top-$$K$$ 精确度则要额外传回并存储 Top-$$K$$ logits）；（2）阈值 $$\delta$$ 的物理量纲与常见 PPO $$\epsilon=0.2$$ 完全不同，且在部分超小概率探索步上 $$|p_\theta - p_{\text{old}}|$$ 可能始终极小、若 $$\delta$$ 设得偏大则对尾部爆发的保护弱于比值裁剪。

### MaxRL（Maximum Likelihood Reinforcement Learning）

<strong>核心问题</strong>：标准 RL（PPO/GRPO/RLOO）优化的是期望正确率 $$J_{\text{RL}}(x) = p_\theta(x)$$，容易靠“把已经会做的简单题概率推到 $$1.0$$”刷高平均分，却放弃了通过率 $$p \ll 1$$ 的难题，造成 $$\text{pass@}k$$ 多样性坍缩。

<strong>核心公式</strong>：Tajwar 等人从最大似然 $$\log p = \log(1 - (1-p))$$ 的麦克劳林级数展开出发，建立了 MLE 与 $$\text{pass@}k$$ 之间的精确恒等式：

$$
\nabla_\theta \log p_\theta(x) = \sum_{k=1}^{\infty} \frac{1}{k} \nabla_\theta \text{pass@}k(x) \;\approx\; \sum_{k=1}^{T} \frac{1}{k} \nabla_\theta \text{pass@}k(x) = \nabla_\theta J_{\text{MaxRL}}^{(T)}(x)
$$

{% hint style="warning" %}
**直觉解码：为什么标准 RL 偏心“水题”，而 MaxRL 救回了奥赛难题？**

假设练习册里有两道题，同组都抽 $$G=20$$ 次：简单题 A 通过率 $$p_A = 0.80$$（对了 16 次），奥赛难题 B 通过率只有 $$p_B = 0.05$$（费尽九牛二虎之力才蒙对 1 次）。在普通策略梯度里，更新目标直接正比于平均通过率 $$\nabla p$$，除以总样本数 $$20$$ 后，那唯一 1 次极度珍贵的难题灵感权重被淹没在 19 个零梯度或负梯度里；而 MaxRL 追求的是最大化 $$\log p$$，利用微积分链式法则 $$\nabla \log p = \frac{\nabla p}{p}$$，天然把稀有成功样本乘上了 $$\frac{1}{p_B} = 20$$ 倍的聚焦增益（相比简单题的 $$\frac{1}{p_A}=1.25$$ 整整突出了 $$16\times$$）！更奇妙的是，把 $$\log p = \log(1-(1-p))$$ 泰勒展开后，它恰好等价于把 $$k=1,2,3,\dots$$ 的 $$\text{pass@}k$$ 按 $$1/k$$ 加权求和——相当于让模型不仅练“一发入魂”，也练“给 $$k$$ 次机会必须攻克难题”！

{% endhint %}

因此可知传统 RL 只对应截断阶数 $$T=1$$ 的一阶近似；而在工程代码落地时，MaxRL 的正样本梯度直接<strong>按组内实际成功次数（等价于乘以 $$1/p$$）归一化</strong>，而不是按总组大小 $$N$$ 归一化，用极简改法就保住了低概率难题的探索梯度。

<strong>MaxRL 的缺点</strong>：（1）当难题通过率极低（如 $$G=32$$ 仅成功 1 次，$$p=1/32$$）时，除以 $$p$$ 会使梯度方差显著增大，对噪声或误判（False Positive 错题混入）极度敏感，<strong>极度依赖高纯度零噪声的验证器</strong>；（2）一旦单步采样 $$G$$ 不够大、某题全错（$$0$$ 成功），依然无法提供更新信号，仍需较大计算预算才能充分兑现高阶 $$\text{pass@}k$$ 红利。

### SimKO（Simple Pass@$$K$$ Policy Optimization）

<strong>核心问题</strong>：直接针对 RLVR 推理分叉节点上“Rank-1 候选项贪婪吸干全部概率质量”导致的模式坍缩。

<strong>改进方式</strong>：在梯度层面实施<strong>非对称词表重分配（Asymmetric Gradient Smoothing）</strong>，且重点作用于高熵语义分叉 token（Forking Tokens）：

  - <strong>正确轨迹（$$A>0$$）</strong>：不再把全部正梯度独孤一掷压在采样出的单一 token 上，而是按 Top-$$K$$ 标签平滑将正反馈分润给最可信的 Top-$$K$$ 候选推理分支；

  - <strong>错误轨迹（$$A<0$$）</strong>：把更强的负向惩罚精确砸向过度自信的 Rank-1 错误候选 token，迫使概率流向其他潜在替代解法。

<strong>SimKO 的缺点</strong>：（1）必须精确定义和校准“高熵语义分叉 token”阈值与 Top-$$K$$ 范围——若平滑施加在普通语法/格式词上，会降低模型确定性输出规范格式或代码语法的能力；（2）要求训练阶段访问 Top-$$K$$ 词表分布与精细梯度定制，与现有仅传标量 logprob 的轻量级分布式 Loss 接口存在一定工程适配工作量。

### 八大后 GRPO 算法全景对比表

**表 6.1　后 GRPO 八大策略优化算法核心改进与缺点横向对比**

| 算法 | 优化粒度 | 核心改进亮点 | 主要缺点 / 工程短板 |
| :--- | :--- | :--- | :--- |
| <strong>Dr.GRPO</strong> | Token | 去掉 `std` 除法与长度偏置，消除难易题权重畸变 | 仍浪费全 0/全 1 组算力；多任务奖励绝对量纲敏感 |
| <strong>DAPO</strong> | Token | Clip-Higher、Dynamic Sampling、Token Mean、过长软塑形 | 后期动态过滤过采样开销大；仍存在单 token 比率与 MoE 漂移敏感 |
| <strong>GSPO</strong> | Sequence | 几何平均序列级比率 + 剪裁，天然稳定 MoE RL | 整条序列一刀切丢弃浪费有效 token；缺乏细粒度 token 调节 |
| <strong>CISPO</strong> | Token | Stop-Grad 截断 IS 权重，保留全量高熵分叉 token 梯度 | 极端离线/高 Staleness 下无硬归零保护，对边界与训推漂移仍敏感 |
| <strong>SAPO</strong> | Seq+Token | 连续温度软门控，兼顾序列连贯与局部 token 自适应 | 引入敏感超参 $$\tau_{\text{pos}}/\tau_{\text{neg}}$$，跨域需重调 |
| <strong>DPPO</strong> | Token | 用 Binary-TV/KL 或 Top-$$K$$ 散度掩码替代畸变概率比 | 二值近似忽略未采词表内部重排；$$\delta$$ 阈值调参不直观 |
| <strong>MaxRL</strong> | Trajectory | $$\text{pass@}k$$ 谐波级数逼近 MLE，保护难题低概率探索 | 除以成功数对 False Positive 验证噪声方差极其敏感 |
| <strong>SimKO</strong> | Token/Vocab | 高熵分叉词 Top-$$K$$ 正平滑 + 重罚错误 Rank-1 | 依赖高熵阈值与 Top-$$K$$ 词表分布梯度定制，易误伤格式语法词 |

{% hint style="success" %}
**动手试试：一份 PyTorch 代码看懂六大主流变体的真实单行差异**

与其死记八组公式，不如把它们的损失计算写进同一个 Python 函数对照对比——你会惊讶地发现，学术论文里看似天差地别的算法，在 PyTorch 里往往只差一两行张量算子：

```python
import torch

def unified_rl_loss(new_logp, old_logp, adv, mask, variant="grpo"):
    log_r = new_logp - old_logp
    ratio = torch.exp(log_r)                              # 逐 token 比率 r_t

    if variant == "dapo":                                 # 1. 非对称放宽上界 + Token 均摊
        surr = torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.28) * adv)
        return -(surr * mask).sum() / mask.sum()
    if variant == "gspo":                                 # 2. 序列级几何平均 (稳 MoE!)
        seq_len = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        s = torch.exp((log_r * mask).sum(dim=-1, keepdim=True) / seq_len)
        surr = torch.minimum(s * adv, torch.clamp(s, 0.996, 1.004) * adv)
        return -(surr * mask).mean()
    if variant == "cispo":                                # 3. 只剪权重不截梯度 (保 Wait!)
        weight = torch.clamp(ratio, 0.8, 1.28).detach()   # Stop-Grad! new_logp 照样传梯度!
        return -(weight * adv * new_logp * mask).sum() / mask.sum()
    if variant == "sapo":                                 # 4. Sigmoid 连续软门控 (减速带)
        tau = torch.where(adv >= 0, 1.0, 2.0)
        gate = torch.sigmoid(tau * (ratio - 1.0)) * 4.0 / tau
        return -(gate * adv * mask).sum() / mask.sum()
    if variant == "dppo":                                 # 5. Binary-TV 散度直接开关
        p_new, p_old = torch.exp(new_logp), torch.exp(old_logp)
        in_region = ((p_new - p_old).abs() <= 0.05).float()
        return -(in_region * ratio * adv * mask).sum() / mask.sum()

    # 默认 GRPO: 按每条轨迹先求均值再整组平均
    surr = torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
    per_seq = (surr * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
    return -per_seq.mean()
```

<strong>代码拆解</strong>：一眼盯住三处神来之笔——第 12 行 `GSPO` 先对 `log_r` 在序列维求平均再取 `exp`（等价于几何平均 $$\big(\prod r_t\big)^{1/T}$$），令长序列彻底绝缘方差爆炸；第 16 行 `CISPO` 给截断系数套上 `.detach()` 后直接乘 `new_logp`，让高熵新词即便概率涨破 `1.28` 仍能持续收到稳定方向的反传梯度；第 24 行 `DPPO` 则直接检查概率绝对差值 $$|p_{\text{new}} - p_{\text{old}}| \le 0.05$$，再也不受“十万分之一变成千分之一就是 100 倍”的比值陷阱误导。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：梯度权重与 DPPO 散度盲区实测 + DAPO / Dr.GRPO 公开消融实证**

首先用数值脚本核对图 6.2 的六点乘数与 DPPO Binary-TV 盲区对比，并附上 DAPO（<em>NeurIPS</em> 2025）在 Qwen2.5-32B AIME'24 上的逐步消融实测数据：

```bash
# 实验 A1: 不同 r_t 下的实际梯度系数对比 (正优势 A>0):
#   r = 0.65 (掉出下界) | GRPO=0.000 | DAPO=0.000 | CISPO=0.800 | SAPO=0.413
#   r = 1.00 (原地起点) | GRPO=1.000 | DAPO=1.000 | CISPO=1.000 | SAPO=1.000
#   r = 1.22 (探索新词) | GRPO=0.000 | DAPO=1.220 | CISPO=1.220 | SAPO=1.011  <- DAPO 救活探索!
#   r = 1.80 (极端大跳) | GRPO=0.000 | DAPO=0.000 | CISPO=1.280 | SAPO=0.271  <- SAPO 柔顺退避!

# 实验 A2: 150k 词表下 PPO 比率盲区 vs DPPO Binary-TV/KL 真实数值对照:
#   罕见探索词 (p: 1e-5 -> 1e-3): ratio = 100.0x (PPO 狠剪!), Binary-TV = 0.00099 | Binary-KL = 0.00094
#   核心塌缩词 (p: 0.99 -> 0.80): ratio = 0.808x (PPO 放过!), Binary-TV = 0.19000 | Binary-KL = 0.18100 (大 192 倍!)

# 实验 B: DAPO 消融实证 (Qwen2.5-32B Base, AIME'24 pass@1 逐项累加效果):
#   Naive GRPO 基线                 : ~30%  (很快遭遇熵坍缩与长短均摊偏置)
#   + Overlong Shaping + Clip-Higher: ~41%  (保住低概率探索词, 熵稳健维持)
#   + Token-Level Loss + Dyn-Sample :  50%  (仅用 DeepSeek-R1-Zero 一半训练步数超越之!)
# Dr.GRPO 对照 (Qwen2.5-Math-7B): 去掉 /std 与序列长度除法后, 正确率持平且响应冗余长度减半!
```

{% endhint %}

## TRPO、DPPO 与 AReaL 的 Trust Region 统一视角

理解强化学习算法演进有一条黄金主线——<strong>如何用低成本近似并落实“信任域（Trust Region）”约束</strong>（图 6.4）。策略梯度之所以在局部成立，前提是新旧策略足够接近，使得旧策略的状态访问分布 $$\rho^{\pi_{\text{old}}}(s)$$ 可以近似代替 $$\rho^{\pi_\theta}(s)$$，否则单调改进保证立即崩溃。

![](assets/s2-02-grpo-variants-4.svg)

*图 6.4　Trust Region 约束在 LLM RL 中的四阶段演进：从二阶解析约束到解耦异步信任域*

1.  <strong>TRPO（Trust Region Policy Optimization）</strong>：最严谨的经典信任域形式化：

    $$
\max_\theta \ \E_{s, a \sim \pi_{\text{old}}}\left[ \frac{\pi_\theta(a\mid s)}{\pi_{\text{old}}(a\mid s)} \hat{A}(s, a) \right] \quad \text{s.t.} \quad \E_{s}\Big[ D_{\mathrm{KL}}\big(\pi_{\text{old}}(\cdot\mid s) \parallel \pi_\theta(\cdot\mid s)\big) \Big] \le \delta
$$

      TRPO 对目标做一阶展开、对 KL 约束做二阶泰勒展开（引入 Fisher 信息矩阵 $$F$$），用共轭梯度法解 $$F^{-1} g$$ 并配合回溯线搜索（Line Search）确保真正满足 KL 约束且目标上升。但在 70B–1T 参数的 LLM 上计算几十轮海森向量积（HVP）与全局全词表 KL 线搜索在计算和显存上完全不可行。

2.  <strong>DPPO（Divergence PPO）</strong>：保留了 PPO 的一阶纯 SGD/Adam 极简计算框架，但纠正了 PPO 用“单样本比值 $$r_t$$”偷换“分布散度”导致的几何失真。它直接在 Loss 掩码中要求 $$D_{\text{Binary-TV}}(\pi_{\text{old}}, \pi_\theta) \le \delta$$ 或 $$D_{\text{Binary-KL}} \le \delta$$，用 $$O(1)$$ 标量概率重建了低成本且几何正确的逐 token 信任域。

3.  <strong>AReaL（Decoupled PPO Objective）</strong>：解决<strong>全异步训练与部分采样（Partial Rollout）下的信任域撕裂</strong>！在异步 RL 中，一条样本可能是由 $$k$$ 步之前很老的行为策略 $$\pi_{\text{behav}}$$ 生成的（甚至同一条轨迹前半截由 $$\pi_{t-3}$$ 生成、被中断后后半截由 $$\pi_{t-1}$$ 续写）。传统 PPO 把“IS 纠偏分母”和“Trust Region 锚点”同时绑死在 $$\pi_{\text{behav}}$$ 上：

      - 如果用旧的 $$\pi_{\text{behav}}$$ 做 Clip 锚点，等于强迫当前更好的 $$\pi_\theta$$ 不许离开过时劣质策略太远；而且更糟的是，在 $$\pi_\theta$$ 刚更新的起跑点 $$\theta = \theta_{\text{prox}}$$ 处，$$r_t = \pi_{\text{prox}} / \pi_{\text{behav}}$$ 就已经越出 $$[1-\epsilon, 1+\epsilon]$$ 了，导致很多样本刚一进场就被 Clip 死！

      <strong>AReaL 引入最新近端策略 $$\pi_{\text{prox}}$$（当前优化步开始时的模型快照）专门负责 Trust Region 锚定</strong>，将两个角色彻底解耦：

    $$
\mathcal{L}_{\text{AReaL}}(\theta) = \mathbb{E}\Bigg[ \underbrace{\frac{\pi_{\text{prox}}(a_t\mid s_t)}{\pi_{\text{behav}}(a_t\mid s_t)}}_{\text{固定 IS 修正分布偏移}} \cdot \min\Big( \underbrace{\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\text{prox}}(a_t\mid s_t)}}_{\text{相对最新 }\pi_{\text{prox}}\text{ 的信任域}}\hat{A}_t,\; \operatorname{clip}\Big(\frac{\pi_\theta}{\pi_{\text{prox}}}, 1-\epsilon, 1+\epsilon\Big)\hat{A}_t \Big) \Bigg]
$$

    {% hint style="warning" %}
**直觉解码：“三天前画的老地图” vs “站在当前营地迈小步”**

      公式里同时出现 $$\pi_{\text{behav}}$$、$$\pi_{\text{prox}}$$、$$\pi_\theta$$ 三个策略，记一个画面就不会混：

      - $$\pi_{\text{behav}}$$ 是<strong>三天前派出去画草图的旧侦察兵</strong>（异步环境下数据在队列里放了好几轮）；

      - $$\pi_{\text{prox}}$$ 是<strong>大部队此时此刻脚下站着的山腰大本营</strong>（本轮 Trainer 刚准备更新前的最新权重）；

      - $$\pi_\theta$$ 是<strong>正准备向前试探迈出的半步</strong>。

      前面那串分数 $$\frac{\pi_{\text{prox}}}{\pi_{\text{behav}}}$$ 只是一次静态折算系数（因为不含待优化的 $$\theta$$），把三天前的侦察草图按今天大本营的眼光称好权重；后面那串 $$\min(\dots)$$ 则以<strong>脚下的山腰大本营 $$\pi_{\text{prox}}$$</strong> 为圆心画 $$[0.8, 1.2]$$ 安全圆圈，保证迈出的每一步都紧贴今天最新的自己——彻底改掉了普通 PPO“死拿三天前山脚营地画圈”的毛病！

    {% endhint %}

    {% hint style="info" %}
**同行评审文献原文摘录（从二阶理论信任域到异步解耦 PPO：Schulman et al., <em>ICML</em>, 2015；Fu et al., <em>NeurIPS</em>, 2025）**

    <em>“In this article, we first prove that minimizing a certain surrogate objective function guarantees policy improvement with non-trivial step sizes. Then we make a series of approximations to the theoretically-justified algorithm, yielding a practical algorithm, which we call trust region policy optimization (TRPO).”</em> —— J. Schulman et al., <em>ICML</em> 2015

    <em>“We present AReaL, a fully asynchronous RL system that completely decouples generation from training... adopts a staleness-aware PPO variant to better handle outdated training samples.”</em> —— W. Fu et al., <em>NeurIPS</em> 2025

    <strong>译注</strong>：十年演进形成一条严密闭环——2015 年 TRPO 在 <em>ICML</em> 奠定了“信任域内单调提升”的理论地基；2025 年 AReaL 在 <em>NeurIPS</em> 通过分离 $$\pi_{\text{behav}}$$ 与 $$\pi_{\text{prox}}$$，把同一信任域原理推广到了高并发异步多机 RL 集群。

    {% endhint %}

{% hint style="info" %}
**Agentic RL 场景差异**

<strong>Agentic RL 中后 GRPO 算法与解耦信任域的真实收益</strong>：多轮 Agent 轨迹由于外部沙箱执行耗时极长，是天然需要<strong>异步 + Partial Rollout</strong> 的主战场，因此 <strong>AReaL 的 Decoupled PPO 锚点</strong>几乎是做高并发 Agentic RL 的刚需；同时，Agent 工具交互常包含大量冗余观测回传后的少数关键决策分叉，<strong>CISPO / SAPO</strong> 能避免整条耗资巨大的沙箱长轨迹因局部小抖动被 GSPO 整条丢弃或被标准 PPO 抹去关键动作梯度。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 6 章 $$\to$$ 项目一 `step3` 完备）**

本章补全 `projects/algo_rlvr_reasoner/step3_pg_ppo_grpo.py` 里的全部后 GRPO 变体分支：<strong>`dr_grpo`</strong>（去掉 `/std` 难度偏置）、<strong>`dapo`</strong>（`eps_high=0.28` Clip-Higher + Dynamic Sampling 踢出零方差组）、<strong>`cispo`</strong>（Stop-Gradient 权重裁剪不抹零梯度）以及 <strong>`gspo`</strong>（序列几何平均比率 $$s_i(\theta)$$）。继续运行 `python projects/algo_rlvr_reasoner/step3_pg_ppo_grpo.py` 即可横向比较各算法的梯度方差与收敛表现。

{% endhint %}

{% hint style="info" %}
**本章小结**

1.  Dr.GRPO 与 DAPO 修复了 GRPO 的长度/难度偏差并引入 Clip-Higher 与 Dynamic Sampling 释放探索，但后者在收敛后期存在过采样损耗。

2.  GSPO 将粒度升至几何平均序列级从而大幅稳住 MoE RL，CISPO 用停止梯度 IS 保留所有探索 token 梯度，SAPO 用软温度门控平衡两者。

3.  DPPO 修复了大词表比值剪裁的几何畸变，MaxRL 用 $$\text{pass@}k$$ 谐波混合逼近 MLE，SimKO 在高熵分叉词做非对称词表平滑。

4.  从 TRPO（二阶解析 KL）$$\to$$ DPPO（$$O(1)$$ 二值散度掩码）$$\to$$ AReaL（IS 修正与 Proximal 信任域锚点解耦），构成了适应超大参数、长思维链与异步调度的完整 Trust Region 理论体系。

{% endhint %}

## 思考题与追问

1.  <strong>【A13 原题】</strong> 相比 GRPO，Dr.GRPO / DAPO / GSPO / CISPO / SAPO / DPPO / MaxRL / SimKO 各自是如何改进的，各自又有什么缺点？

2.  <strong>【A14 原题】</strong> TRPO / DPPO / AReaL 是如何用 Trust Region（信任域）约束 RL Objective 的？三者在计算代价与适用场景上有何演进关系？

## 参考答案、Agentic 对比与追问延伸

### 第 1 题（A13）：相比 GRPO，八大变体如何改进，各自有什么缺点？

<strong>核心回答</strong>：详见表 6.1 的系统拆解。简言之：

  - <strong>Dr.GRPO</strong>：去 `std` 除数与长度偏置 $$\to$$ 缺点：全 0/全 1 组浪费算力、多任务尺度不稳；

  - <strong>DAPO</strong>：非对称 Clip-Higher + 动态采样 + Token Mean + 软超长奖 $$\to$$ 缺点：后期过采样吞吐掉队、逐 token 比率对 MoE 依然脆弱；

  - <strong>GSPO</strong>：几何平均序列级比率裁剪 $$\to$$ 缺点：整条长序列一刀切归零样本浪费、丢失 token 级细调；

  - <strong>CISPO</strong>：对 IS 权重做 Stop-Gradient 裁剪，保住全部探索 token 梯度 $$\to$$ 缺点：高异步离策略或极端 MoE 漂移时缺硬归零保险；

  - <strong>SAPO</strong>：温度可控的软连续门控融合序列连贯与局部保留 $$\to$$ 缺点：正负温度超参对分布敏感；

  - <strong>DPPO</strong>：Binary-TV/KL 散度掩码修正大词表比率几何失真 $$\to$$ 缺点：二值折叠丢弃未采词内部重排信息、$$\delta$$ 阈值调优门槛高；

  - <strong>MaxRL</strong>：借 $$\text{pass@}k$$ 谐波级数逼近成功样本 MLE（按成功数归一化） $$\to$$ 缺点：低通过率下除以 $$p$$ 导致方差剧增，极度依赖零误报验证器；

  - <strong>SimKO</strong>：高熵分叉 token 上做正样本 Top-$$K$$ 平滑、负样本重罚 Rank-1 $$\to$$ 缺点：分叉熵阈值难标定，易误伤规范语法/格式词。

  - <strong>追问 1：为什么在很多实际开源项目里，DAPO 的“Dynamic Sampling”既大受好评，又常在资源吃紧时被关闭或改成异步缓冲？</strong>

      答：因为同步 Batch 模式下，若遇到一组 80% 全对或全错的题目，推理引擎必须反复补充 Rollout 直到填满训练 Batch，导致单步耗时剧烈抖动；在异步框架（如 AReaL/slime）里则自然演变为“不断向缓冲池里投递新 Prompt，过滤无效组后直接凑够有效训练微批就走”，完美消除长尾等待。

  - <strong>追问 2：GSPO 和 CISPO 能不能结合？</strong>

      答：可以结合核心思想——比如保留序列级一致性的同时（类似 SAPO 的动机），或者像 DeepSeek-V3.2 一样在逐 token 比率的基础上加入序列级 Off-Policy 掩码（只屏蔽越界且负优势的序列，而对局部好探索保留 CISPO 式受控梯度），这是目前兼顾 MoE 稳定性与探索保留的工业界高频配方。

  - <strong>Agentic RL 差异</strong>：在 Agentic RL 中，DAPO 的动态过滤因为沙箱重置昂贵而显得尤其奢侈，通常会优先保留全部有过半程有效动作的失败轨迹配合 PBRS/Step 优势；而 MaxRL 非常适合搭配多轮沙箱验证器（单测零误报），把难修的 SWE-bench Bug 的探索保下来。

### 第 2 题（A14）：TRPO / DPPO / AReaL 是如何用 trust region 约束 RL objective 的？

<strong>核心回答</strong>：（1）<strong>TRPO</strong> 用全局期望 KL 上界 $$\mathbb{E}[D_{\mathrm{KL}}(\pi_{\text{old}} \parallel \pi_\theta)] \le \delta$$ 建立严格二阶理论信任域，借助 Fisher 矩阵与共轭梯度、线搜索求解，但在千亿 LLM 上算力不可承受；（2）<strong>DPPO</strong> 指出 PPO 单点比率在 150k 词表下严重失真，改用仅依赖采样词概率的 Binary-TV / Binary-KL（或 Top-$$K$$）直接散度掩码 $$M_t^{\text{DPPO}}$$，以 $$O(1)$$ 代价恢复真正符合概率几何度量的信任域；（3）<strong>AReaL</strong> 针对异步与部分采样场景，把 IS 分布修正（$$\pi_{\text{prox}}/\pi_{\text{behav}}$$）与信任域裁剪锚点（$$\pi_\theta/\pi_{\text{prox}}$$）解耦，避免被多步前的陈旧行为策略 $$\pi_{\text{behav}}$$ 锁死或刚起跑即触发越界裁剪。

  - <strong>追问 1：为什么 PPO 的 $$\operatorname{clip}$$ 在异步多步 staleness 时会失效，而 AReaL 的 $$\pi_{\text{prox}}$$ 能救回来？</strong>

      答：假设在异步第 $$t$$ 步，某样本由 $$t-3$$ 步的 $$\pi_{\text{behav}}$$ 产出，而当前参数已演化到 $$\pi_{\text{prox}}=\pi_{t}$$。对不少 token 来说 $$\pi_t / \pi_{t-3}$$ 早已超出 $$[0.8, 1.2]$$。如果直接以 $$\pi_{t-3}$$ 做 Clip 锚点，优化器在第 0 个微批就会把这些好样本的梯度全 Clip 为 0（或者在允许反方向更新时拉着模型倒退回 3 步前！）。引入 $$\pi_{\text{prox}}$$ 后，裁剪围绕当前起跑点 $$\pi_t$$ 进行，确保每一步始终围绕最新策略迈出安全小步，同时前置乘数 $$\pi_{\text{prox}}/\pi_{\text{behav}}$$（常配上限截断）负责纠偏历史分布差异。

  - <strong>Agentic RL 差异</strong>：在长程 Agentic 训练中，一条轨迹横跨数十轮工具调用，极易在异步训练流中出现“前 5 轮用 $$\pi_{t-2}$$ 生成、中间等待沙箱返回时权重已更新、后 5 轮用 $$\pi_t$$ 续写”的混合策略轨迹。传统的单行为策略假设在此彻底破产，必须依靠 AReaL 这种按 token 记录各自 $$\pi_{\text{behav}}(t)$$ 并统一对齐到当前 $$\pi_{\text{prox}}$$ 的解耦信任域目标才能稳定训练。

## 延伸阅读

  - <strong>[Peer-Reviewed · ICML 2015]</strong> J. Schulman et al. <em>Trust Region Policy Optimization</em> (TRPO). ICML, 2015.

  - <strong>[Peer-Reviewed · NeurIPS 2025]</strong> Q. Yu et al. <em>DAPO: An Open-Source LLM Reinforcement Learning System at Scale</em>. NeurIPS, 2025 (arXiv:2503.14476).

  - <strong>[Peer-Reviewed · NeurIPS 2025]</strong> W. Fu et al. <em>AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning</em>. NeurIPS, 2025 (arXiv:2505.24298).

  - <strong>[Classic Preprint · 2017]</strong> J. Schulman et al. <em>Proximal Policy Optimization Algorithms</em> (PPO). arXiv:1707.06347, 2017.

  - <strong>[Landmark Tech Report · 2024]</strong> Z. Shao et al. <em>DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</em> (GRPO). arXiv:2402.03300, 2024.

  - <strong>[Frontier Tech Report · 2025]</strong> C. Zheng et al. (Qwen Team). <em>Group Sequence Policy Optimization</em> (GSPO, arXiv:2507.18071) & <em>Soft Adaptive Policy Optimization</em> (SAPO), 2025.

  - <strong>[Frontier Tech Report · 2025]</strong> MiniMax. <em>MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention</em> (CISPO). arXiv:2506.13585, 2025.

  - <strong>[Frontier Preprints · 2025–2026]</strong> Z. Liu et al. <em>Understanding R1-Zero-Like Training</em> (Dr.GRPO, 2025); F. Tajwar et al. <em>MaxRL</em> & <em>DPPO / SimKO</em>, 2025–2026.
