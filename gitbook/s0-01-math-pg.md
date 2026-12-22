# 信息论、蒙特卡洛与策略梯度基石

{% hint style="info" %}
**本课目标**

  - 厘清交叉熵（Cross-Entropy）、KL 散度与极大似然估计（MLE）之间的数学等价性与分布覆盖差异（Forward KL vs Reverse KL）；

  - 理解蒙特卡洛（MC）、拒绝采样（Rejection Sampling）与重要性采样（Importance Sampling）在 LLM RL 中的方差—偏差权衡与序列级方差爆炸问题；

  - 推导策略梯度定理与 Baseline 无偏减方差原理；

  - 阐明为什么大语言模型后训练通常采用 Actor-Critic 或 Critic-Free 策略梯度，而非纯 Critic（Value-Based）方法。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基石 · 1949–1951]</strong> 蒙特卡洛 / 重要性采样（Metropolis / Kahn 1950s）与 KL 散度（Kullback-Leibler 1951）；

  - <strong>[经典基石 · 1983–2000]</strong> Actor-Critic（Barto et al. 1983）、REINFORCE 与无偏 Baseline 策略梯度定理（Williams 1992 / Sutton et al. 2000）；

  - <strong>[现代 LLM 演进 · 2020–2024]</strong> Schulman $$k_3$$ 近似散度估计量（2020）与 Critic-Free 组基线 GRPO（2024.02）；

  - <strong>[前沿焦点 · 2025–2026]</strong> 多轮 Agentic 轨迹下对环境观测 Token 精确施加 `loss_mask` 与轻量级过程价值回归（GiGPO / Tree-GRPO）。

{% endhint %}

打开任意一个现代 LLM RL 框架的训练循环代码，初学者的第一反应通常是头皮发麻：Loss 里一会儿塞进交叉熵和 $$D_{\mathrm{KL}}$$ 散度，一会儿冒出奇怪的比值 $$\rho_t$$，一会儿又对分数做减法 $$G_t - b(s_t)$$。其实剥开数学外衣，本章的四个小节分别只回答四个非常生活化的问题：

1.  <strong>怎么衡量“学生和老师说话有多像”？</strong>（交叉熵、$$D_{\mathrm{KL}}$$ 散度与 MLE）

2.  <strong>旧脑子写出来的草稿，换了新脑子还能直接拿来训练吗？</strong>（拒绝采样与重要性采样）

3.  <strong>知道最终总分之后，应该朝哪个方向、按多大力度拧动每个词的概率旋钮？</strong>（策略梯度与 Baseline）

4.  <strong>为什么大模型做 RL 非得用“选手 + 教练”双人组（Actor-Critic），而不用老游戏 AI 的纯打分表（DQN）？</strong>

## 交叉熵、KL 散度与 MLE 的统一视图

### 图解优先：SFT 与 RL 在“拟合分布形状”上到底差在哪里？

推公式之前，先用图 2.1 看一眼直观现象：面对同一个“有两种正确解法的双峰目标分布 $$p$$（比如解题思路一和解题思路二）”，仅仅因为把 KL 散度里 $$p$$ 和 $$q_\theta$$ 的位置左右互换了一下，模型学出来的行为就判若两人！

![](assets/s0-01-math-pg-1.svg)

*图 2.1　Forward KL（Mode-Covering，避免漏掉任何 $$p>0$$ 的区域）与 Reverse KL（Mode-Seeking，锁定高概率主峰、抑制尾部幻觉）的行为对比*

  - <strong>Forward KL（图 2.1(a)，Mode-Covering，怕漏题的老好人）</strong>：$$D_{\mathrm{KL}}(p \parallel q_\theta) = \E_{x \sim p}[\log \frac{p(x)}{q_\theta(x)}]$$。注意最外层的采样主体是<strong>老师 $$p$$</strong>：老师把所有真题考纲里的写法都拎出来考一遍，只要老师认为某写法 $$p(x) > 0$$ 而学生给的概率 $$q_\theta(x) \to 0$$，惩罚 $$\log(p/q)$$ 就会冲向 $$+\infty$$！学生被吓得不敢丢掉任何一个角落，只好“大水漫灌”地把概率摊成一张宽胖的大饼（红虚线）——结果往往在两个正确主峰之间的无效荒漠里也分了不少概率，成了大模型爱胡说（幻觉）的温床。

  - <strong>Reverse KL（图 2.1(b)，Mode-Seeking，专攻稳妥主峰的偏科生）</strong>：$$D_{\mathrm{KL}}(q_\theta \parallel p) = \E_{x \sim q_\theta}[\log \frac{q_\theta(x)}{p(x)}]$$。这次把采样主角换成了<strong>学生 $$q_\theta$$</strong>：只要学生自己不去踩某个写法（$$q_\theta(x) \approx 0$$），即便老师其实还会另一种写法（$$p(x) > 0$$），学生根本采样不到它，惩罚就是 $$0$$；相反，如果学生胆敢在老师认为胡扯的地方（$$p(x) \approx 0$$）给高概率，惩罚当场爆炸！因此 RL 正则与 On-Policy Distillation（OPD）普遍用 Reverse KL，逼着学生主动锁定老师最有把握的精准推理峰（绿虚线）。

{% hint style="info" %}
**同行评审文献原文摘录（信息散度的不对称性溯源：Kullback & Leibler, <em>Ann. Math. Stat.</em>, 1951）**

<em>“We define the mean information for discrimination between $$H_1$$ and $$H_2$$ per observation from $$\mu_1$$ as $$I(1:2) = \int f_1(x) \log \frac{f_1(x)}{f_2(x)} d\lambda(x)$$... $$I(1:2)$$ is not symmetric in $$\mu_1$$ and $$\mu_2$$. In general $$I(1:2) \neq I(2:1)$$.”</em>

<strong>译注</strong>：早在 1951 年 KL 散度诞生之初，Kullback 与 Leibler 就明确定义了它不是对称“距离”（把参考基准和拟合对象互换就会得到完全不同的结果）。正是这一 75 年前的数学性质，造就了今天 LLM 里 SFT“泛而易幻觉”与 RL/OPD“精而重主峰”的行为分野。

{% endhint %}

### 核心恒等式：从交叉熵到 KL 散度与 MLE

搞清图形意义后，三行数学恒等式就顺理成章了。设真实数据分布（或参考/教师分布）为 $$p(x)$$，模型参数化分布为 $$q_\theta(x)$$。信息论中三个基础量分别定义为（下文推导与直觉算例中的 $$\log$$ 均指自然对数 $$\ln$$，单位为 nats）：

  - <strong>信息熵</strong>（Entropy）：$$H(p) = -\sum_x p(x)\log p(x)$$，度量分布 $$p$$ 自身“固有有多难猜”；

  - <strong>交叉熵</strong>（Cross-Entropy）：$$H(p, q_\theta) = -\sum_x p(x)\log q_\theta(x)$$，度量“如果用学生 $$q_\theta$$ 的猜词习惯去应付真实老师 $$p$$”，平均要承受多少惊讶度；

  - <strong>前向 KL 散度</strong>（Forward KL）：$$D_{\mathrm{KL}}(p \parallel q_\theta) = \sum_x p(x)\log \frac{p(x)}{q_\theta(x)}$$，度量“学生和老师之间纯粹因为见解不同而多出来的惩罚差距”。

{% hint style="warning" %}
**直觉解码：两字词表算透 $$H(p)$$、$$H(p, q_\theta)$$ 和 $$D_{\mathrm{KL}}$$ 散度**

假设世界上一共只有两个词 `["猫", "狗"]`，老师心中标准概率是 $$p = [0.8, 0.2]$$，刚起步的学生胡乱平分概率 $$q_\theta = [0.5, 0.5]$$：

  - <strong>老师的固有难度（熵）</strong>：$$H(p) = -(0.8\ln 0.8 + 0.2\ln 0.2) \approx 0.500$$（即便完全照着标准答案猜，因为世界本身有随机性，仍躲不掉这 $$0.500$$ 份不确定性）；

  - <strong>学生的总惊讶度（交叉熵）</strong>：$$H(p, q_\theta) = -(0.8\ln 0.5 + 0.2\ln 0.5) = \ln 2 \approx 0.693$$；

  - <strong>学生多缴的“蠢税”（KL 散度）</strong>：$$D_{\mathrm{KL}}(p \parallel q_\theta) = 0.8\ln\frac{0.8}{0.5} + 0.2\ln\frac{0.2}{0.5} \approx \mathbf{0.193}$$，正好等于 $$0.693 - 0.500$$！

你看：<strong>老师自己的考试题难度 $$H(p)=0.500$$ 是写死的，学生参数 $$\theta$$ 改不了它</strong>；所以不管你想让学生的总惊讶度（交叉熵 $$0.693$$）降下来，还是让“蠢税”（KL 散度 $$0.193$$）归零，还是直接把老师口中样本的似然概率调到最大（MLE：<em>Maximum Likelihood Estimation</em>，直译就是“让真题在学生嘴里说出来的概率尽量大”），三者在调参上做的根本是同一件事！

{% endhint %}

将对数拆开，立刻得到三者之间的核心恒等式：

{% hint style="warning" %}
**关键点**

$$
H(p, q_\theta) = H(p) + D_{\mathrm{KL}}(p \parallel q_\theta)
$$

由于 $$H(p)$$ 与模型参数 $$\theta$$ 无关，<strong>最小化交叉熵 $$H(p, q_\theta)$$、最小化前向 KL 散度 $$D_{\mathrm{KL}}(p \parallel q_\theta)$$、最大化经验对数似然 $$\E_{x \sim p}[\log q_\theta(x)]$$（即 MLE）三者在优化目标上完全等价</strong>：

$$
\min_\theta H(p, q_\theta) \iff \min_\theta D_{\mathrm{KL}}(p \parallel q_\theta) \iff \max_\theta \E_{x \sim p}[\log q_\theta(x)]
$$

{% endhint %}

在 LLM 的预训练和 SFT 阶段，我们只有来自 $$p_{\text{data}}$$ 的离散样本 $$\{x^{(i)}\}_{i=1}^N$$，无法直接计算熵 $$H(p_{\text{data}})$$，但通过最小化负对数似然（NLL）损失 $$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{N}\sum_i \log \pi_\theta(x^{(i)})$$，等价于用经验样本的蒙特卡洛估计去逼近最小化 $$D_{\mathrm{KL}}(p_{\text{data}} \parallel \pi_\theta)$$。

### KL 散度的蒙特卡洛无偏估计（Schulman $$k_1, k_2, k_3$$）

在 LLM RL 中，词表规模 $$|V|$$ 动辄 $$128\text{k}\sim 152\text{k}$$。如果在长思维链每个位置上都把 15 万个词的概率全拉出来算一遍精确 $$D_{\mathrm{KL}}$$，显存与算力开销极大。工程上只在当前真实采样出来的那个 token $$y_t \sim \pi_\theta$$ 上做“单点抽样估计”。设<strong>老模型与新模型对同一个采样词的概率比</strong>为：

$$
r_t = \frac{\pi_{\text{ref}}(y_t \mid s_t)}{\pi_\theta(y_t \mid s_t)}
$$

注意它的直觉含义：如果训练后新模型更偏爱这个词（$$\pi_\theta$$ 翻倍），那么 $$r_t = 0.5 < 1$$；如果新模型疏远了这个词（$$\pi_\theta$$ 减半），那么 $$r_t = 2.0 > 1$$；两模型一模一样时 $$r_t = 1$$。John Schulman 总结了三种最常用的单点估计器：

| 估计量 | 公式（对 $$D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$） | 期望是否无偏 | 方差与非负性特性 |
| :--- | :--- | :--- | :--- |
| $$k_1$$ | $$-\log r_t = \log \frac{\pi_\theta}{\pi_{\text{ref}}}$$ | 无偏 | 可能取负值，单个 token 方差极大 |
| $$k_2$$ | $$\frac{1}{2}(\log r_t)^2$$ | 有偏（二阶近似） | 恒非负，对小偏移方差低，大偏移近似失准 |
| $$k_3$$ | $$(r_t - 1) - \log r_t$$ | <strong>无偏</strong> | 利用恒等式 $$\E_{\pi_\theta}[r_t - 1]=0$$（control variate）减方差，且由 $$\log r \le r-1$$ 知<strong>恒非负</strong> |

{% hint style="warning" %}
**直觉解码：为什么 $$k_3 = (r_t - 1) - \log r_t$$ 多加了个 $$(r_t - 1)$$ 就既不跑偏又永不为负？**

很多初学者第一次在 GRPO 代码里看到 `(ref_prob / prob - 1) - log(ref_prob / prob)` 都觉得一头雾水：明明求 KL 只需要算 $$\mathbb{E}[-\log r_t]$$（即 $$k_1$$），多加一个 $$(r_t - 1)$$ 不会算歪吗？答案是<strong>不仅算不歪，还是神来之笔</strong>：

1.  <strong>它的总期望严格等于 0</strong>：对当前策略采样求期望时，$$\E_{y_t \sim \pi_\theta}[r_t] = \sum_{y_t} \pi_\theta(y_t) \frac{\pi_{\text{ref}}(y_t)}{\pi_\theta(y_t)} = \sum_{y_t} \pi_{\text{ref}}(y_t) = 1$$！所以 $$\mathbb{E}[r_t - 1] = 1 - 1 = 0$$，加进去在平均意义上完全不改变真实 KL；

2.  <strong>它刚好消掉了负值和剧烈抖动（带数字秒懂）</strong>：假设初始参考概率 $$\pi_{\text{ref}} = 0.2$$。如果某一步采样出来的词被新模型改弱成了 $$\pi_\theta = 0.1$$，则 $$r_t = 2.0$$：此时朴素 $$k_1 = -\ln 2 = \mathbf{-0.693}$$（监控里看到“负数 KL”非常反直觉！），而 $$k_3 = (2.0 - 1) - \ln 2 = \mathbf{+0.307} \ge 0$$；如果被加强成 $$\pi_\theta = 0.4$$（$$r_t = 0.5$$），$$k_1 = +0.693$$，而 $$k_3 = -0.5 + 0.693 = \mathbf{+0.193}$$。利用基础不等式 $$r - 1 \ge \ln r$$（仅在 $$r=1$$ 时取等号 0），$$k_3$$ 在<strong>每一个单独的 token 上都严格非负</strong>，就像给 $$k_1$$ 的大幅正负摆动装上了双向减震器！

{% endhint %}

{% hint style="danger" %}
**常见误区**

$$k_3$$ 作为损失项直接对 $$\theta$$ 求梯度时存在一个经典陷阱：如果在 $$r_t = \frac{\pi_{\text{ref}}}{\pi_\theta}$$ 中不慎截断或错误计算梯度流，或者在低概率尾部出现 $$r_t \gg 1$$ 的极端比值，$$k_3$$ 对 $$\theta$$ 的直接反向传播梯度 $$\nabla_\theta k_3 = (1 - r_t)\nabla_\theta \log \pi_\theta$$ 会出现梯度尖峰——这正是 DeepSeek-V3.2 引入 Unbiased KL Estimate 修正的原因（第 5.3节与第 7.3节将详细推导）。

{% endhint %}

{% hint style="success" %}
**动手试试：PyTorch 实测 $$k_1$$ vs $$k_3$$ 估计器精度与方差**

用下面 15 行代码验证 Schulman 结论：`k3` 不仅均值和真实 KL 完全一致，而且单次采样恒 $$\ge 0$$、方差小得多：

```python
import torch
torch.manual_seed(0)
p_theta = torch.tensor([0.70, 0.20, 0.10])       # 当前策略分布 (3 词词表)
p_ref   = torch.tensor([0.40, 0.35, 0.25])       # 参考模型分布
true_kl = (p_theta * (p_theta.log() - p_ref.log())).sum()

samples = torch.multinomial(p_theta, num_samples=10000, replacement=True)
r = p_ref[samples] / p_theta[samples]            # 关键比值 r_t = pi_ref / pi_theta
k1 = -torch.log(r)                               # 无偏但可能取负、方差大
k3 = (r - 1.0) - torch.log(r)                    # 无偏、方差低、且逐点严格 >= 0!

print(f"真实KL={true_kl:.4f} | k1均值={k1.mean():.4f} (std={k1.std():.3f}) | k3均值={k3.mean():.4f} (std={k3.std():.3f})")
print(f"单样本最小估值: k1_min={k1.min():.3f} (会出现负KL!), k3_min={k3.min():.3f}")
```

<strong>代码拆解</strong>：第 7 行按当前策略 $$\pi_\theta$$ 抽 10000 次词；第 8 行只拿采样到的那个词计算概率比 $$r$$（模拟 LLM 里不展开 15 万词表的做法）。运行后会发现 `k1` 和 `k3` 均值都收敛到真实 KL（$$\approx 0.188$$），但 `k1` 标准差约是 `k3` 的 2–3 倍，且单样本 `k1_min` 会出现明显的负数。

{% endhint %}

## 蒙特卡洛方法：Importance Sampling 与 Rejection Sampling

RL 的目标函数本质上是期望回报 $$J(\theta) = \E_{\tau \sim \pi_\theta}[R(\tau)]$$。当无法解析枚举全轨迹空间时，我们依赖蒙特卡洛（Monte Carlo, MC）采样来近似期望及其梯度。但在实际 LLM RL 中，采样策略（行为策略 $$\mu$$，如推理引擎旧权重 $$\pi_{\theta_{\text{old}}}$$ 或专家参考策略）往往与待优化策略 $$\pi_\theta$$ 不完全一致，这就引出了两种核心的 MC 纠偏范式（图 2.2）。

![](assets/s0-01-math-pg-2.svg)

*图 2.2　LLM RL 中的两类核心蒙特卡洛分布纠偏路径：拒绝采样（筛选子集）与重要性采样（重加权）*

### 重要性采样（Importance Sampling, IS）与有效样本量

若目标分布为 $$p(\tau)$$ 而样本来自提议分布（行为策略）$$q(\tau)$$（满足 $$q(\tau) > 0$$ 当 $$p(\tau) > 0$$），则任意函数 $$f(\tau)$$ 的期望可无偏改写为：

$$
\E_{\tau \sim p}[f(\tau)] = \int p(\tau) f(\tau) d\tau = \int q(\tau) \frac{p(\tau)}{q(\tau)} f(\tau) d\tau = \E_{\tau \sim q}\left[ \frac{p(\tau)}{q(\tau)} f(\tau) \right]
$$

{% hint style="warning" %}
**直觉解码：在篮球队门口统计全校平均身高**

假设你想算全校同学（目标分布 $$p$$）的平均身高 $$f(\tau)$$，可惜偷懒只蹲在篮球馆门口抽样调查（行为策略 $$q$$）。可想而知，篮球队员（2 米大高个）在你手里占的比例比全校实际比例高出整整 $$5$$ 倍！直接求平均一定会严重虚高。怎么办？不用重采——你只需要给每个受访者的身高乘一个纠偏权重 $$w = p(\tau)/q(\tau)$$：把篮球队员那条样本的话语权按 $$1/5$$ 打折，把路过的普通同学样本话语权放大，加权平均后就能恢复出跟全校普查一模一样的无偏估计！在 RL 里，旧模型生成的数据就是“篮球馆门口的问卷”，$$\rho(\tau) = \pi_\theta / \mu$$ 就是那张纠偏打折票。

{% endhint %}

<strong>为什么 LLM RL 离不开 IS，却又极度忌惮序列级 IS？</strong>

  - <strong>离线与多轮更新复用</strong>：生成一批长推理样本（Rollout）成本极高（占总耗时 70%–90%），工程上必须对同一批数据做多个 mini-batch 或多个 PPO epoch 更新，或者采用异步框架（如 AReaL、slime）；甚至即便是单步同步更新，推理引擎（vLLM/SGLang）与训练引擎（Megatron/FSDP）的数值/路由差异也会使真实采样分布 $$\mu \neq \pi_\theta$$。

  - <strong>序列级方差爆炸</strong>：整条自回归轨迹的联合概率比是各步 token 比率的连乘：

    $$
\rho(\tau) = \frac{\pi_\theta(y \mid x)}{\mu(y \mid x)} = \prod_{t=1}^{T} \frac{\pi_\theta(y_t \mid x, y_{<t})}{\mu(y_t \mid x, y_{<t})}
$$

      在长思维链（$$T=4096\sim 32768$$）下，即使每个 token 只有 $$0.2\%$$ 的平均偏移（$$1.002^{4096} \approx 3610$$），连乘比率也会呈指数级爆炸或坍缩为 0！

  - <strong>有效样本量（Effective Sample Size, ESS）</strong>：设归一化权重 $$\tilde{w}_i = \frac{w_i}{\sum_j w_j}$$，则 $$\text{ESS} = \frac{1}{\sum_{i=1}^N \tilde{w}_i^2}$$。直观理解：假设一个 batch 共有 $$4$$ 条轨迹，归一化权重严重倾斜成 $$[0.97, 0.01, 0.01, 0.01]$$，代入得 $$\text{ESS} = \frac{1}{0.9409 + 0.0003} \approx \mathbf{1.06}$$——明明烧了 4 份昂贵 GPU 推理算力，实际起作用的几乎只有 1 条样本，梯度被那条幸运/不幸样本彻底垄断！因此 PPO/GRPO 在工程上退而求其次，使用<strong>一阶近似的逐 token 局部 IS 比率</strong> $$\rho_t = \frac{\pi_\theta(y_t\mid s_t)}{\mu(y_t\mid s_t)}$$（当新旧策略相近时状态访问分布近似相等 $$\rho^{\pi_\theta}(s) \approx \rho^\mu(s)$$），或者采用 GSPO 的<strong>长度归一化几何平均</strong> $$\left(\prod_t \rho_t\right)^{1/T}$$ 与 CISPO/TIS 的截断技术来驯服方差。

### 算例 1：序列级 IS 的方差爆炸计算

假设某 CoT 回答长度 $$T = 2000$$，训练与推理策略在每个 token 上存在看似微小的随机对数概率偏差 $$\delta_t \sim \mathcal{N}(0, 0.02^2)$$。则整条序列的对数权重和为 $$\sum_{t=1}^{2000} \delta_t \sim \mathcal{N}(0, 2000 \times 0.0004) = \mathcal{N}(0, 0.8)$$，对应标准差 $$\sigma = \sqrt{0.8} \approx 0.894$$。于是整条序列的重要性比率 $$\rho(\tau) = \exp(\sum \delta_t)$$ 在 $$\pm 2\sigma$$ 区间内即可波动于 $$[\exp(-1.79), \exp(+1.79)] \approx [0.167, 5.99]$$；若偏差扩大至 $$0.05$$，方差达到 $$5.0$$，$$\rho(\tau)$$ 将在 $$[0.011, 88.2]$$ 之间剧烈震荡，直接击穿梯度更新。下面这段纯 Python 实验直观展示 4096 长度下“连乘”与“几何平均”有效样本量（ESS）的天壤之别：

```python
import math, random
random.seed(42)
N, T = 16, 4096  # 一组 16 条 4K 长推理轨迹，每步仅有 sigma=0.04 的微小对数差
deltas = [[random.gauss(0.0, 0.04) for _ in range(T)] for _ in range(N)]

def ess(log_weights):
    m = max(log_weights)
    w = [math.exp(x - m) for x in log_weights]
    wn = [v / sum(w) for v in w]
    return 1.0 / sum(v * v for v in wn), max(wn)

seq_ess, seq_top1 = ess([sum(row) for row in deltas])          # 原始连乘序列 IS
geo_ess, geo_top1 = ess([sum(row) / T for row in deltas])      # GSPO 几何平均 (除以长度 T)
print(f"Seq-IS ESS={seq_ess:.2f}/{N} (top1={seq_top1:.1%}) | GSPO-IS ESS={geo_ess:.2f}/{N} (top1={geo_top1:.1%})")
```

### 拒绝采样（Rejection Sampling）与 RFT

标准蒙特卡洛拒绝采样的做法是从提议分布 $$q(\tau)$$ 中采样，以概率 $$\frac{p(\tau)}{M q(\tau)}$$ 接受样本（要求全局存在上界 $$M \ge \sup_\tau \frac{p(\tau)}{q(\tau)}$$），从而得到来自目标分布 $$p$$ 的精确无偏样本。

在 LLM 后训练中，<strong>拒绝采样微调（RFT / Rejection Sampling Fine-Tuning）</strong>是其工程变体：

  - 从当前策略 $$\pi_{\text{old}}$$ 对每个问题 $$x$$ 采样 $$K$$ 条路径 $$\{y^{(1)}, \dots, y^{(K)}\}$$；

  - 仅保留验证器打分为正（如 $$R(x, y)=1$$）的样本，若有多条正确样本则进一步按奖励/长度/多样性筛选（Best-of-$$K$$），随后直接在保留集合上做标准 SFT（MLE）。

从理论上讲，若令目标最优正则化策略为 $$\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\exp\left(\frac{R(x,y)}{\beta}\right)$$，对二值奖励 $$R\in\{0,1\}$$ 而言，$$\pi^*$$ 本质上等价于在 $$\pi_{\text{ref}}$$ 上提升正确轨迹的接受概率。然而 RFT 存在两个根本局限：<strong>第一，它丢弃了全部负样本（失败轨迹）的梯度信号</strong>，模型无法从“哪一步算错”中获得负向压制；<strong>第二，当某道难题基座通过率极低（如 $$p < 1/K$$）时，接受率为零，计算资源白白浪费</strong>。

## 策略梯度定理与 Baseline 减方差

先用图 2.3 从生活直觉看懂策略梯度在干什么：把大模型当成一辆车，<strong>模型自己选出来的词 $$\nabla_\theta \log \pi_\theta$$ 负责决定“方向盘往哪打”</strong>，而<strong>扣掉平均水平后的优势值 $$(G_t - b)$$ 负责决定“踩前进油门还是挂倒挡”</strong>。

![](assets/s0-01-math-pg-3.svg)

*图 2.3　策略梯度直观图解：对数梯度决定“推哪个词的概率上升”，减掉平均基线后的 $$A_t$$ 决定“该往前推还是往后踩”且保持期望严格无偏*

将语言生成建模为马尔可夫决策过程（MDP）：提示词为初始状态 $$s_0 = x$$，第 $$t$$ 步输出 token $$a_t = y_t \in V$$，状态转移为确定性拼接 $$s_{t+1} = (x, y_{\le t})$$（而在 Agentic 场景中，当模型发起工具调用后，环境返回的观测 $$o_t$$ 使状态转移变为随机环境动力学）。

目标函数为最大化期望累计回报：

$$
J(\theta) = \E_{\tau \sim \pi_\theta}[R(\tau)] = \sum_\tau P_\theta(\tau) R(\tau)
$$

利用对数导数技巧（Log-Derivative Trick）$$\nabla_\theta P_\theta(\tau) = P_\theta(\tau)\nabla_\theta \log P_\theta(\tau)$$，且环境转移概率 $$P(s_{t+1} \mid s_t, a_t)$$ 与 $$\theta$$ 无关（求导时消去），直接推导出<strong>策略梯度定理</strong>（REINFORCE）：

$$
\nabla_\theta J(\theta) = \E_{\tau \sim \pi_\theta}\left[ \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \cdot G_t \right]
$$

其中 $$G_t = \sum_{k=t}^T \gamma^{k-t} r_k$$ 为未来折扣回报（LLM 单轮推理通常取 $$\gamma=1$$ 且仅在 EOS 处给出终局奖励 $$R(\tau)$$，故 $$G_t \equiv R(\tau)$$）。

{% hint style="warning" %}
**直觉解码：把 REINFORCE 拆成“方向盘”和“油门”**

公式右边相乘的两个东西各自有极度直白的分工：

  - $$\nabla_\theta \log \pi_\theta(a_t \mid s_t)$$ 是<strong>方向盘</strong>：它只看第 $$t$$ 步挑出的词 $$a_t$$，告诉权重参数“往哪边微微一拧就能让这个词下次更容易冒出来”；

  - $$G_t$$ 是<strong>带正负号的油门</strong>：如果整题算对了（$$G_t > 0$$），就顺着方向盘用力踩油门提高概率；如果算错了（$$G_t < 0$$），就挂倒挡反方向拧，把错词概率压下去。

{% endhint %}

为了大幅降低蒙特卡洛梯度方差而不引入偏差，可以在 $$G_t$$ 中减去任意仅依赖状态 $$s_t$$（不依赖当前动作 $$a_t$$）的<strong>基线函数 $$b(s_t)$$</strong>：

$$
\E_{a_t \sim \pi_\theta(\cdot \mid s_t)}\big[ b(s_t) \nabla_\theta \log \pi_\theta(a_t \mid s_t) \big] = b(s_t) \sum_{a_t} \pi_\theta(a_t \mid s_t) \frac{\nabla_\theta \pi_\theta(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)} = b(s_t) \nabla_\theta \underbrace{\sum_{a_t} \pi_\theta(a_t \mid s_t)}_{= 1} = 0
$$

别被连等号吓到——最后两步的白话翻译只有一句话：<strong>无论参数怎么调，词表里所有词的概率加起来永远死死等于 $$1$$，常数 $$1$$ 求导一定等于 $$0$$！</strong>在具体效果上，假设同一题的两个回答分别拿了 $$R_A = +1$$（很差）和 $$R_B = +10$$（极好）：如果不减 Baseline，两个回答居然都要被正向鼓励；减去均值 $$b = 5.5$$ 后，二者的权重变成 $$A_A = -4.5$$ 与 $$A_B = +4.5$$，立竿见影变成“狠压 $$A$$、猛抬 $$B$$”！

{% hint style="warning" %}
**关键点**

减去仅与状态 $$s_t$$（或同一组 Prompt $$x$$）相关的 Baseline，在期望上严格无偏，但能把梯度的信号基准从“绝对得分高低”转化为“<strong>比平均水平好多少</strong>”（即 Advantage $$A_t = G_t - b(s_t)$$），从而使奖励全为正时也不会盲目抬高烂回答的概率。

{% endhint %}

{% hint style="info" %}
**同行评审文献原文摘录（无偏 Baseline 与值函数减方差：Williams, <em>Mach. Learn.</em>, 1992；Sutton et al., <em>NeurIPS</em>, 1999）**

<em>“One possibility... is to pick a reinforcement baseline that minimizes the variance of the individual weight changes over time.”</em> —— R. J. Williams, <em>Machine Learning</em> 8 (1992)

<em>“Learning a value function and using it to reduce the variance of the gradient estimate appears to be essential for rapid learning.”</em> —— R. S. Sutton et al., <em>NeurIPS</em> 12 (1999)

<strong>译注</strong>：早在 1992 年 REINFORCE 原论文与 1999 年策略梯度定理证明中就已确立：只要 Baseline 只依赖状态（不偷看当前动作），减去它就严格保持梯度无偏，同时是压低方差、加速收敛的关键杠杆——今天 GRPO 的组均值基线正是这一定理在 30 年后的最简复用。

{% endhint %}

{% hint style="success" %}
**动手试试：18 行代码亲测 Baseline 如何大幅砍掉梯度方差 + IS 纠偏**

假设某题只有两个动作 `A`(奖 +1) 与 `B`(奖 +10)，分别体验用原始分、减均值 Baseline 以及旧策略 IS 重加权后的梯度区别：

```python
import torch, torch.nn.functional as F
torch.manual_seed(7)
logits = torch.tensor([0.0, 0.0], requires_grad=True)
rewards = torch.tensor([1.0, 10.0])

def grad_var(use_baseline: bool):
    grads = []
    for _ in range(200):
        probs = F.softmax(logits, dim=-1)
        a = torch.multinomial(probs, 1).item()
        adv = (rewards[a] - rewards.mean()) if use_baseline else rewards[a]
        loss = -torch.log(probs[a]) * adv
        logits.grad = None; loss.backward()
        grads.append(logits.grad[0].item())
    return torch.tensor(grads).mean().item(), torch.tensor(grads).std().item()

print("无 Baseline (均值, 标准差):", grad_var(False))
print("有 Baseline (均值, 标准差):", grad_var(True))  # 均值期望理论相等，标准差骤降!
```

<strong>代码拆解</strong>：第 11–12 行对比有/无 `rewards.mean()` 时的梯度分布：减掉 Baseline 后，每次随机抽样算出来的梯度方向依然保持无偏均值，但抖动标准差（variance）会肉眼可见地暴降，让学习率可以放心放大而不训练发散。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：真实运行对照——$$k_1$$ vs $$k_3$$ KL 估计精度、Baseline 减方差与序列级 IS ESS 坍缩实测**

我们在标准 3 词表（参考分布 $$p_{\text{ref}}=[0.50, 0.30, 0.20]$$，策略分布 $$q=[0.20, 0.50, 0.30]$$，理论 $$D_{\mathrm{KL}}=0.1938$$）、含正向格式偏置的双动作环境，以及 16 条 4096 长度 CoT 轨迹（$$\sigma=0.04$$）上分别运行蒙特卡洛实验，得到精确数值记录如下：

```bash
# 实验 A: 10,000 次蒙特卡洛单点采样估算 KL (真实解析值 = 0.1938)
#   k1 估计量: mean = 0.1896 | std = 0.5602 | 单次最小估值 = -0.9163 (出现反直觉负 KL!)
#   k3 估计量: mean = 0.1953 | std = 0.1968 | 单次最小估值 = +0.0721 (严格非负, 方差低 8x!)

# 实验 B: 1,000 轮微批策略梯度估计 (奖励集 R in {10.0, 11.0}, 理论期望梯度 = 0.2100)
#   无 Baseline (r 直接反传): Grad Mean = 0.1873 | Grad Variance = 2.9731
#   有 Baseline (r - mean(r)): Grad Mean = 0.1832 | Grad Variance = 0.004661
#   -> 期望保持无偏的同时, 梯度方差骤降 637.9 倍!

# 实验 C: 序列级 IS 有效样本量坍缩 vs GSPO 几何平均 (N=16 条轨迹, T=4096, step sigma=0.04)
#   原始 Sequence-level IS: ESS = 2.38 / 16 (仅 14.9% 有效!), 最大权重样本独霸 50.9% 梯度!
#   GSPO 几何平均 Geo-Mean IS: ESS = 16.00 / 16 (100.0% 有效!), 单样本最大权重仅 6.3%
```

<strong>实验结论</strong>：（1）$$k_3$$ 在不引入任何偏差的前提下把单点 KL 方差缩至 $$1/8$$ 并彻底消灭负数警报；（2）减均值 Baseline 直接消除超过 $$600\times$$ 的梯度噪音；（3）4K 长文本下哪怕每词只有 $$0.04$$ 对数偏移，原始连乘 IS 也会让 $$85\%$$ 以上算力瞬间作废（$$\text{ESS}=2.38/16$$），必须用 token 级 Clip 或 GSPO 几何平均驯服方差。

{% endhint %}

## 为什么用 Actor-Critic 而不是纯 Critic？

这是强化学习落地到 LLM 时最先被问到、也最体现算法与架构直觉的核心问题（图 2.4）。

![](assets/s0-01-math-pg-4.svg)

*图 2.4　纯 Critic（Value-Based）、Actor-Critic（PPO）与 Critic-Free（GRPO）三种 RL 架构范式对比*

纯 Critic 方法（如 DQN、Q-Learning、SARSA）试图仅学习动作价值函数 $$Q_\phi(s_t, a_t)$$，然后通过贪心策略 $$\pi(s_t) = \argmax_{a \in \mathcal{A}} Q_\phi(s_t, a)$$ 导出动作。将其直接套用到 LLM 存在四大根本障碍：

1.  <strong>动作空间与序列空间的组合爆炸</strong>：如果在序列级把整条回答 $$y$$ 视为单个动作，$$\mathcal{A} = V^T$$（例如 $$150000^{4096}$$），根本不可能求 $$\argmax_y Q(x, y)$$；即便拆解到 token 级，每生成一个 token 也需要在自回归分支上结合温度采样或束搜索维护多步前瞻价值，且无法原生给出平滑的概率分布来施加 $$D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$ 约束（防止语言退化成乱码）。

2.  <strong>自举过估计与“致命三元组”（Deadly Triad）</strong>：纯 Critic 依赖时序差分（TD）自举目标 $$r_t + \gamma \max_{a'} Q_{\phi^-}(s_{t+1}, a')$$——用人话说就是<strong>“左脚踩右脚地拿自己尚不靠谱的下一步估值去教自己这一步”</strong>。在函数逼近（千亿参数 Transformer）+ 自举（Bootstrapping）+ 离策略（Off-Policy）这三件事同时凑齐时，估值偏差会像回音室一样循环放大直至发散崩溃；LLM 生成长度高达数万 token，TD 误差逐级回传极难稳定。

3.  <strong>无法显式控制探索—利用与 KL 信任域</strong>：纯 Critic 的 $$\epsilon$$-greedy 探索在自然语言词表上极其低效（随机选一个词直接破坏语法与推理链）；而 Actor 显式参数化连续策略 $$\pi_\theta(y_t \mid s_t)$$，既能通过温度/Softmax 维持语义连贯探索，又能直接施加 PPO Clipping 或 KL 惩罚保证平滑演化。

4.  <strong>Actor-Critic 与 Critic-Free 的分工本质</strong>：Actor-Critic 让 Actor 专职“怎么生成（可控采样与微调概率）”，Critic 专职“当前状态有多好（估计 $$V_\phi(s_t)$$ 计算 GAE 优势减方差）”。而当遇到纯结果奖励（RLVR）场景时，GRPO 发现“直接对同组 Prompt 采样 $$G$$ 次取平均奖励”就能充当无需参数学习的蒙特卡洛 Baseline，从而演进出 Critic-Free 的高效路线。

{% hint style="info" %}
**同行评审文献原文摘录（神经网络 $$Q$$ 函数的不稳定性本源：Mnih et al., <em>Nature</em>, 2015）**

<em>“Reinforcement learning is known to be unstable or even to diverge when a nonlinear function approximator such as a neural network is used to represent the action-value (also known as $$Q$$) function.”</em>

<strong>译注</strong>：即便 2015 年 <em>Nature</em> 封面级 DQN 论文也直言：一旦用深层神经网络去逼近纯 $$Q$$ 值表，训练天然容易剧烈震荡甚至发散（需依赖经验回放和慢更新目标网才勉强压住）。在大模型 $$10^5$$ 词表与上万 token 自回归序列下，直接用策略梯度（Actor）表达平滑概率分布是更天然稳健的选择。

{% endhint %}

{% hint style="info" %}
**Agentic RL 场景差异**

<strong>Agentic RL 中 Critic 价值的回归与采样成本约束</strong>：在单轮数学推理中，Critic-Free（GRPO）表现极佳；但在多轮 Agentic RL（如 SWE-bench 代码修复、浏览器多步操作）中，环境交互成本高昂（每次工具执行耗时数秒至数分钟，很难对同一中间状态采样 $$G=16$$ 个平行沙箱分支），且奖励极度稀疏（往往只有最后第 30 轮才知道测试是否通过）。此时拥有 token/turn 级价值估计能力的 Actor-Critic（或轻量 Critic / Step-level PRM）能够通过 TD($$\lambda$$) 把终局奖惩精准回溯到具体的错误工具调用步骤，降低长程信用分配（Credit Assignment）方差。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 2 章 $$\to$$ 项目一 `step1` & `step3`）**

本章解锁 `projects/algo_rlvr_reasoner/step1_policy_model.py` 中的解析梯度反传函数 `accumulate_policy_grad()`、Critic 价值头 `accumulate_value_grad()` 与 Schulman 估计器 `kl_k1_k2_k3()`，并注入 `step3_pg_ppo_grpo.py` 中的 `reinforce` 与 `reinforce_base` 两种无偏策略梯度模式。阅读源码中“只加减状态基线不改期望却将方差压降数十倍”的逐样本梯度统计逻辑，为第 5 章升级 PPO/GRPO 铺平数学引擎。

{% endhint %}

{% hint style="info" %}
**本章小结**

1.  $$H(p, q) = H(p) + D_{\mathrm{KL}}(p \parallel q)$$，故最小化交叉熵、最小化 Forward KL 与 MLE 等价；SFT 倾向 mode-covering，RL/OPD 倾向 mode-seeking（Reverse KL）。

2.  序列级 Importance Sampling 在长 CoT 下因连乘效应导致方差指数爆炸（ESS 急剧坍缩），工程上通常退化为 token 级局部比率或长度归一化序列比率；RFT 属于拒绝采样 MLE 变体，但丢弃了负样本信息。

3.  策略梯度中减去仅依赖状态的 Baseline 严格无偏且大幅降低方差。

4.  LLM 采用 Actor-Critic（或 GRPO）而非纯 Critic，根源在于超大词表与长序列下 $$\operatorname*{arg\,max} Q$$ 不可解、TD 自举在长程 Transformer 中极易发散，以及 Actor 原生支持连续 KL 约束与语义探索。

{% endhint %}

## 思考题与追问

1.  <strong>【A1 原题】</strong> 为什么 LLM RL 要用 Actor-Critic（或策略梯度），而不是纯 Critic（如 DQN / Q-Learning）？

2.  <strong>【A2 原题】</strong> KL 散度、交叉熵和 MLE 之间是什么数学关系？在 SFT、RL 和蒸馏中分别体现了什么行为差异？

3.  <strong>【A4 原题】</strong> 如何理解 RL 中的 Importance Sampling（重要性采样）、Rejection Sampling（拒绝采样）等 Monte Carlo 方法？它们在 LLM 后训练中各自扮演什么角色、有什么局限？

## 参考答案、Agentic 对比与追问延伸

### 第 1 题（A1）：为什么要用 Actor-Critic 而不是纯 Critic？

<strong>核心回答</strong>：纯 Critic 方法依赖对 $$Q(s,a)$$ 取 $$\argmax_a$$ 生成动作并依赖 TD 自举更新。在 LLM 场景中：（1）动作空间在词表级达 $$10^5$$、在序列级达 $$|V|^T$$，直接最大化 $$Q$$ 无法高效解码，且难以施加平滑的 $$D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$ 约束防止语言崩溃；（2）深层网络 + 自举 + Off-policy 触发 Deadly Triad，在长程 CoT 稀疏奖励下过估计方差极大；（3）$$\epsilon$$-greedy 随机选词极易破坏语义连贯性。Actor-Critic 用 Actor 负责平滑自回归采样与信任域更新，用 Critic $$V(s)$$ 提供低方差状态基线，兼顾稳定性与可扩展性。

  - <strong>追问 1：那为什么现在 GRPO 又把 Critic 去掉了，不怕方差大吗？</strong>

      答：在可验证推理任务（RLVR）中，Critic 需要占用与 Actor 同等量级的显存和计算（且需要 Warmup 才能准确估计超长 CoT 价值，早期不准反而带偏 Actor）。GRPO 利用“单提示词采样 $$G$$ 个结果做组内归一化”替代单步 $$V(s)$$，用 $$G$$ 次推理采样换取一个无偏蒙特卡洛基线，极大节省了训练显存和超参调优难度。

  - <strong>追问 2：学术界有没有成功把 Q-Learning/Value-based 用到 LLM 上的工作（如 ILQL / OREO / Implicit Q）？它们和纯 DQN 有何不同？</strong>

      答：有（如 ILQL、DPO 的隐式奖励视角、OREO 软 Bellman 方程等），但它们几乎都采用<strong>KL 正则化的软价值函数</strong>（Soft Q-Learning / MaxEnt RL），即最优策略解析形式为 $$\pi^*(a\mid s) \propto \pi_{\text{ref}}(a\mid s)\exp(Q^*(s,a)/\beta)$$，从而把 $$\operatorname*{arg\,max}$$ 转化为带参考策略先验的平滑重加权，本质上已经融合了显式策略先验，而非传统无先验硬 $$\operatorname*{arg\,max}$$ DQN。

  - <strong>Agentic RL 差异</strong>：多轮工具交互中，不同步骤之间往往包含外部沙箱状态切换。纯组内末端标量奖励（GRPO）无法分辨“第 1 步写对代码但第 5 步执行超时”与“第 1 步就写错”，因此多轮 Agentic RL 正在重新引入轻量级 Critic（如 Turn-level GAE）或树搜索过程值估计（Tree-based GRPO / GiGPO）。

### 第 2 题（A2）：KL 散度、交叉熵和 MLE 的关系？

<strong>核心回答</strong>：由 $$H(p, q_\theta) = H(p) + D_{\mathrm{KL}}(p \parallel q_\theta)$$，当真实分布 $$p$$ 固定时，$$H(p)$$ 为常数，故最小化交叉熵等价于最小化 Forward KL $$D_{\mathrm{KL}}(p \parallel q_\theta)$$，也等价于最大化样本对数似然 $$\E_{x\sim p}[\log q_\theta(x)]$$（MLE）。

  - <strong>追问 1：为什么 SFT 容易“记不住分布边界”产生幻觉，而 RL / OPD 更擅长收敛到高质量模式？</strong>

      答：SFT 最小化 Forward KL（Mode-covering），只要训练集中存在多风格或边缘写法，模型必须把概率覆盖到所有样本，导致在能力边界处容易分出错误概率质量；而 RL 的 KL 正则与 On-Policy Distillation（OPD）使用 Reverse KL $$D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\text{ref}}/\pi_{\text{teacher}})$$（Mode-seeking），惩罚学生生成教师极低概率 token 的行为，促使模型主动收敛至教师最确信的高精度核心推理路径。

  - <strong>追问 2：如果把 KL 散度当成损失函数做 Monte Carlo 估计，直接写 $$\log \pi_\theta - \log \pi_{\text{ref}}$$ 行不行？</strong>

      答：这就是 $$k_1$$ 估计量。它的期望确实等于真实 KL，但单个 token 上可能为负且方差很大（不能直接当作非负正则监控指标，也不适合作为逐 token 惩罚奖励）。工程上普遍用 Schulman 的 $$k_3 = r - 1 - \log r$$（其中 $$r = \pi_{\text{ref}}/\pi_\theta$$），它既严格非负又无偏、方差显著更低；但在直接对其求梯度时需警惕尾部大比值梯度尖峰（见第 5.3节）。

  - <strong>Agentic RL 差异</strong>：在 Agent 多轮交互轨迹中，轨迹概率分解为 $$\pi_\theta(\tau) \cdot P_{\text{env}}(\tau)$$。环境观测 $$o_t$$ 的概率只属于 $$P_{\text{env}}$$，因此在计算策略间 KL 散度或交叉熵损失时，<strong>必须对所有用户/环境观测 token 施加 Loss Mask（$$m_t = 0$$）</strong>，只对模型自己输出的 Action/Thought token 累计 KL。

### 第 3 题（A4）：如何理解 RL 中的 Importance Sampling / Rejection Sampling 等 Monte Carlo 方法？

<strong>核心回答</strong>：在期望回报估计缺乏解析解时，Monte Carlo 用随机采样均值逼近期望。当采样分布 $$\mu$$ 与目标更新分布 $$\pi_\theta$$ 不一致时：（1）<strong>Rejection Sampling</strong> 通过过滤规则（如 RFT 只留正确样本）直接从 $$\mu$$ 截取目标高奖励子集做 MLE，优点是训练稳定、无需 Off-policy 比率裁剪，缺点是完全浪费负样本且难题采样效率极低；（2）<strong>Importance Sampling</strong> 保留全量正负样本并乘以概率比 $$\pi_\theta/\mu$$ 实现无偏修正，但在自回归长序列中连乘比率会导致方差指数爆炸（ESS 崩溃），因此现代 LLM RL 采用局部 token 级比率截断（PPO/CISPO）或长度归一化序列比率（GSPO）做偏差—方差折中。

  - <strong>追问 1：能不能直接对整条长 CoT 序列做 IS 而不用逐 token 近似？</strong>

      答：直接用 $$\prod_{t=1}^T \rho_t$$ 在 $$T>1000$$ 时方差会令有效样本量瞬间塌缩到 1（几乎整批只有一个样本权重非零），梯度被单个极端长轨迹垄断。GSPO 通过做几何平均 $$(\prod_{t=1}^T \rho_t)^{1/T} = \exp(\frac{1}{T}\sum_t \log \rho_t)$$ 消除长度指数爆炸，才首次让序列级 IS 在长推理场景真正稳定可用。

  - <strong>追问 2：RFT 和 GRPO 的本质差距在哪里？</strong>

      答：RFT 只对正确样本施加正向 MLE（等效于只用 $$A_i > 0$$ 的样本且无负向对比），在简单题上收敛快，但因为缺乏对高频错误路径的显式压制（$$A_i < 0$$），在复杂推理与自纠错能力提升上天花板明显低于 GRPO。

  - <strong>Agentic RL 差异</strong>：在多步工具调用 Agent 中，一条 10 步轨迹只要有 1 步环境超时或语法小错，整条轨迹最终回报就可能是 0，导致 RFT 的接受率按 $$(p_{\text{step}})^{10}$$ 指数级衰减；而带 Step-level 掩码的 IS 允许即使在失败轨迹中，前面做对的探索工具调用依然获得部分梯度保留（配合过程奖励或优势估计），大幅提升沙箱样本利用率。

## 延伸阅读

  - <strong>[Peer-Reviewed · Ann. Math. Stat. 1951]</strong> S. Kullback, R. A. Leibler. <em>On Information and Sufficiency</em>. <em>The Annals of Mathematical Statistics</em>, 22(1):79–86, 1951.

  - <strong>[Peer-Reviewed · IEEE T-SMC 1983]</strong> A. G. Barto, R. S. Sutton, C. W. Anderson. <em>Neuronlike adaptive elements that can solve difficult learning control problems</em> (Actor-Critic). <em>IEEE Trans. Syst. Man Cybern.</em>, 1983.

  - <strong>[Peer-Reviewed · Mach. Learn. 1992]</strong> R. J. Williams. <em>Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning</em> (REINFORCE). <em>Machine Learning</em>, 8:229–256, 1992.

  - <strong>[Peer-Reviewed · NeurIPS 1999]</strong> R. S. Sutton, D. McAllester, S. Singh, Y. Mansour. <em>Policy Gradient Methods for Reinforcement Learning with Function Approximation</em>. NeurIPS, 1999.

  - <strong>[Peer-Reviewed · Nature 2015]</strong> V. Mnih et al. <em>Human-level control through deep reinforcement learning</em>. <em>Nature</em>, 518:529–533, 2015.

  - <strong>[Classic Textbook · 2018]</strong> R. S. Sutton, A. G. Barto. <em>Reinforcement Learning: An Introduction</em> (2nd Edition). MIT Press, 2018.

  - <strong>[Technical Note · 2020]</strong> J. Schulman. <em>Approximating KL Divergence</em>. <http://joschu.net/blog/kl-approx.html>.

  - <strong>[Frontier Tech Report · 2024]</strong> Z. Shao et al. <em>DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</em>. arXiv:2402.03300, 2024.
