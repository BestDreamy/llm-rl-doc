# PPO 与 GRPO 核心机制剖析

{% hint style="info" %}
**本课目标**

  - 精通 PPO 的广义优势估计（GAE）与 GRPO 组相对优势（Group Relative Advantage）计算，理解 Baseline 减法的无偏性及除以标准差 `std` 带来的题目难度偏差；

  - 彻底推导 PPO 截断目标函数中 `min` 算子的四象限分段行为，阐明为何必须取 `min` 及不加 Clip 导致策略崩溃的机理；

  - 理解 GRPO 中 KL 散度的角色、$$k_3$$ 估计量的计算方式，以及 DAPO 与 GSPO 移除 KL 项的深层原因；

  - 掌握 RL 训练核心超参数（Group Size、Learning Rate、PPO Epoch、Generation Length）的设定原则与 Agentic 场景适配。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基石 · 1992–2015]</strong> Baseline 无偏估计（Williams 1992）与广义优势估计 GAE（Schulman et al., ICLR 2016 / arXiv 2015）；

  - <strong>[现代经典 · 2017]</strong> <strong>PPO-Clip</strong>（Schulman et al., 2017）——确立一阶比率安全栏杆与四模型 RLHF 主流；

  - <strong>[LLM 革新 · 2024–2025]</strong> <strong>GRPO</strong>（DeepSeekMath, 2024.02）与 RLOO（Ahmadian et al., 2024）砍掉 Critic 显存减半；<strong>Dr.GRPO / DAPO</strong>（2025.03）修正标准差偏置并探索去 KL 化。

{% endhint %}

想象一个经典工程难题：你想用强化学习提升 72B 大模型的数学解题水平，照着教科书搭好 PPO，一开机显存直接炸穿——因为光是为了给模型当“教练”打基线分，你就得再塞进一个 72B 的 Critic 网络！2024 年底，DeepSeek 团队问了一个极具魄力的问题：<strong>“既然每道数学题我都让模型自己做 $$G$$ 遍草稿，直接拿这 $$G$$ 遍的平均分当基线不就行了？干嘛还要花一倍显存养那个昂贵的 Critic 教练？”</strong>——GRPO 就此诞生，并彻底点燃了推理大模型的开源狂潮。

今天业界几乎所有前沿推理优化器（Dr.GRPO、DAPO、GSPO、CISPO、DPPO、AReaL），追根溯源都是在修改 PPO 与 GRPO 中的四个拧巴零件：<strong>怎么减基线与除标准差、怎么取 `min` 划安全栏杆、还要不要牵着 KL 安全绳、以及四个关键超参数怎么拨</strong>。本章把这两个基准算法的每一颗螺丝拆给你看。

## Advantage 估计：从 PPO 的 GAE 到 GRPO 组相对优势

先用图 5.1 一眼看清 PPO 与 GRPO 在“给每个词论功行赏（信用分配）”上的本质分工：PPO 雇了一个逐字打分的 Critic 教练，而 GRPO 直接按整道题同组草稿的高低统一播报。

![](assets/s2-01-ppo-grpo-1.svg)

*图 5.1　信用分配粒度直观对比：PPO GAE 为每个 Token 算出差异化贡献 $$\hat{A}_t$$，而 GRPO 将组内相对分统一广播到整条回答*

### PPO 中的 GAE（广义优势估计）

在 Actor-Critic 框架下，PPO 同时维护策略 $$\pi_\theta$$ 与状态价值网络 $$V_\phi(s_t)$$。定义第 $$t$$ 步的时序差分（TD）残差：

$$
\delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)
$$

单步 TD（$$\lambda=0$$）方差低但有偏（依赖 $$V_\phi$$ 的准确度），全轨迹蒙特卡洛（$$\lambda=1$$）无偏但方差高。<strong>GAE</strong> 通过指数衰减权重 $$\lambda \in [0, 1]$$ 对多步 TD 残差做平滑折中：

$$
\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-t-1} (\gamma \lambda)^l \delta_{t+l}
$$

在标准单轮 LLM RLHF 中，常取 $$\gamma = 1$$（无时间折扣，避免偏向过短回答）、$$\lambda \in [0.95, 1.0]$$；中间 token 的瞬时奖励 $$r_t$$ 仅为可选的逐 token KL 惩罚 $$-\beta \log\frac{\pi_\theta}{\pi_{\text{ref}}}$$，而主任务奖励 $$R(x, y)$$ 仅在终局 EOS token 处给出。此外，工程上通常会对整个 mini-batch 内的 $$\hat{A}_t$$ 再做一次全局白化（Whiten：减均值除标准差）以稳定梯度尺度。

{% hint style="warning" %}
**直觉解码：看懂 TD 残差 $$\delta_t$$ 和 GAE 滑块 $$\lambda$$**

把 Critic $$V_\phi(s_t)$$ 想象成考场边紧盯草稿纸的阅卷教练：

  - <strong>$$\delta_t$$ 是每写一个词产生的“瞬时惊喜度”</strong>：看到第 $$t$$ 步时教练原本觉得你这题能拿 $$0.60$$ 分（$$V(s_t)=0.60$$）；等你顺手写下一个漂亮的辅助线词 $$y_t$$ 来到第 $$t+1$$ 步，教练眼睛一亮把预期调高到 $$0.75$$ 分（$$V(s_{t+1})=0.75$$），多出来的 $$+0.15$$ 就是 $$\delta_t$$！

  - <strong>$$\lambda$$ 是“信眼前估算还是信最终交卷总分”的调节滑块</strong>：取 $$\lambda=0$$ 时，只信教练刚给的眼前这 $$+0.15$$，稳重但万一教练看走眼就全偏（高偏差）；取 $$\lambda=1$$ 时，把从头到尾每一步的 $$\delta$$ 加起来，前一项的 $$+V(s_{t+1})$$ 和后一项的 $$-V(s_{t+1})$$ 互相消掉，恰好退化成“最终交卷总分 $$R$$ 减起点预期 $$V(s_t)$$”，准但随机性极大（高方差）；工程取 $$\lambda=0.95$$，把后面第 $$l$$ 步的惊喜度按 $$0.95^l$$ 缓缓打折累加，既享用了终局真相又驯服了抖动！

{% endhint %}

{% hint style="info" %}
**同行评审文献原文摘录（GAE 偏差-方差权衡与 GRPO 去 Critic 动机：Schulman et al., <em>ICLR</em>, 2016；Shao et al., 2024）**

<em>“But while high variance necessitates using more samples, bias is more pernicious—even with an unlimited number of samples, bias can cause the algorithm to fail to converge... We propose a family of policy gradient estimators that significantly reduce variance while maintaining a tolerable level of bias.”</em> —— J. Schulman et al., <em>ICLR</em> 2016

<em>“As the value function employed in PPO is typically another model of comparable size as the policy model, it brings a substantial memory and computational burden... we propose GRPO, which obviates the need for additional value function approximation.”</em> —— Z. Shao et al., <em>DeepSeekMath</em> (2024)

<strong>译注</strong>：GAE 用 $$\lambda$$ 折中偏差与方差奠定了 PPO 的根基；8 年后 DeepSeekMath（2024）指出在百亿/千亿 LLM 上另养同体量 Critic 太烧显存，遂以同题组采样均分代替 Critic。

{% endhint %}

### GRPO 中的组相对优势：为什么要减 Baseline，一定要除以 std 吗？

GRPO 彻底移除了庞大的 Critic 网络 $$V_\phi$$。针对同一个提示词 $$x$$，利用旧策略 $$\pi_{\theta_{\text{old}}}$$ 采样一组共 $$G$$ 个回答 $$\{y^{(1)}, \dots, y^{(G)}\}$$，拿到各自的终局奖励 $$\{R_1, \dots, R_G\}$$ 后，标准 GRPO 将第 $$i$$ 条回答内所有 token 的优势统一定义为组内 Z-score：

$$
\hat{A}_{i, t}^{\text{GRPO}} = \frac{R_i - \operatorname{mean}(\{R_1, \dots, R_G\})}{\operatorname{std}(\{R_1, \dots, R_G\}) + \varepsilon}
$$

这里引出两个直击算法本质的核心追问：

1.  <strong>为什么要减去 Baseline（组均值 $$\bar{R}$$）？</strong>

      如第 2.3节所证，减去只依赖于状态/Prompt $$x$$ 的均值在数学期望上<strong>严格无偏</strong>（$$\mathbb{E}[b(x)\nabla \log \pi_\theta] = 0$$），却把梯度方差压低了一个数量级。如果不减均值、直接用绝对奖励（比如格式奖 +0.1、正确奖 +1.0 全为正数），那么组内最差的回答也会获得正梯度，模型会把宝贵的概率质量分给低质输出；减去组均值后，<strong>高于平均分的路径被增强，低于平均分的路径被压制</strong>，形成组内优胜劣汰竞争。

2.  <strong>一定要除以 `std` 吗？——不一定，甚至往往有副作用！</strong>

      <strong>Dr.GRPO（Liu et al., 2025）</strong>从理论上指出了除以组内标准差带来的<strong>题目难度加权偏差（Question-Level Difficulty Bias）</strong>：

      对于二值 $$0/1$$ 奖励且单题通过率为 $$p$$ 的任务，组内奖励方差为 $$\text{Var}(R) = p(1-p)$$，标准差 $$\sigma = \sqrt{p(1-p)}$$。

      - 当一道题中等难度（$$p=0.5$$）时，$$\sigma = 0.5$$，优势尺度放大 $$2\times$$；

      - 当一道题极简单（$$p=0.95$$）或极难（$$p=0.05$$）时，$$\sigma \approx 0.218$$，优势尺度被强行放大 $$4.6\times$$！若组内恰好只有 1 条对（或 1 条错），除完 `std` 后那条罕见样本会携带极其剧烈的梯度冲击参数！

      此外，当组内全对或全错时，$$\text{std}=0$$ 也会引入数值敏感性问题。因此，<strong>RLOO（REINFORCE Leave-One-Out）</strong>采用无偏留一基线 $$\hat{A}_i = R_i - \frac{1}{G-1}\sum_{j\neq i} R_j$$，而 <strong>Dr.GRPO</strong> 直接去掉了 $$\text{std}$$ 分母（改为仅减均值 $$\hat{A}_i = R_i - \bar{R}$$ 或用全局 Batch 级别标准差做统一缩放），在推理任务上反而获得了更低的方差与更高的稳健性。

### 算例 3：GRPO 除以 std 的难度畸变对比

假设有两道二值验证题，组大小 $$G=10$$：

  - 题目 A（核心区分题）：5 对 5 错（$$p=0.5$$），$$\bar{R}=0.5$$，$$\sigma = \sqrt{0.25} = 0.50$$。每条正确回答的 GRPO 优势为 $$(1 - 0.5)/0.50 = +1.0$$，错误回答为 $$-1.0$$。

  - 题目 B（几乎送分题）：9 对 1 错（$$p=0.9$$），$$\bar{R}=0.9$$，$$\sigma = \sqrt{0.09} = 0.30$$。那唯一一条错误回答的 GRPO 优势高达 $$(0 - 0.9)/0.30 = \mathbf{-3.0}$$！相比题目 A 的错题，模型对题目 B 偶然写错的一个笔误施加了 3 倍惩罚。若去掉 `std` 分母，题目 A 错题优势为 $$-0.5$$，题目 B 错题优势为 $$-0.9$$（因为 $$9$$ 条正确样本均值在 $$0.9$$），且不会把低方差边缘组放大到主宰全局梯度。

{% hint style="success" %}
**动手试试：PyTorch 写出 GAE 倒序递推与 GRPO / Dr.GRPO 优势计算**

```python
import torch

def compute_gae(rewards, values, gamma=1.0, lam=0.95):
    # rewards, values 形状 [T]；values_next 末尾补 0.0 (终局之后无未来价值)
    T = rewards.size(0)
    adv = torch.zeros_like(rewards)
    gae = 0.0
    v_next = torch.cat([values[1:], torch.zeros(1)])
    for t in reversed(range(T)):                     # 关键: 必须从最后一个词倒推回来!
        delta = rewards[t] + gamma * v_next[t] - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    return adv

def compute_grpo_advantages(group_rewards, use_std=True):
    # group_rewards 形状 [G]，即同一道题采样 G 个答案各自的终局分
    mean = group_rewards.mean()
    if not use_std:
        return group_rewards - mean                  # Dr.GRPO 做法: 只减均值不除标准差!
    std = group_rewards.std(unbiased=False) + 1e-6
    return (group_rewards - mean) / std
```

<strong>代码拆解</strong>：第 9 行 `reversed(range(T))` 是 GAE 的精髓——因为数学验证分数只写在最后一个词 `rewards[-1]` 里，所以必须从答案末尾一步步按 $$\lambda=0.95$$ 衰减传回开头每个推理词；第 18 行对比了 `GRPO` 与 `Dr.GRPO` 的唯一区别：一行 `use_std=False` 直接取消标准差分母，避免简单题里偶然出现 1 条错例被放大成 $$-3.0$$ 的极端惩罚。

{% endhint %}

## PPO 是如何 Clip 的？为什么取 `min`？

先把目标公式放在一边，直接用图 5.2 看懂 PPO 安全栏杆的行为规律：左图看“好动作（$$\hat{A}_t>0$$）”——概率比 $$r_t$$ 一旦涨破 $$1.2$$ 栏杆立刻变平封顶；右图看“坏动作（$$\hat{A}_t<0$$）”——当它居然逆势偷涨过 $$1.2$$ 时非但没有变平，反而保留完整陡坡猛力把它拉下来！

![](assets/s2-01-ppo-grpo-2.svg)

*图 5.2　PPO 取 $$\min$$ 的四象限分段行为：仅限制“继续朝激励方向越界”，绝不放过“已经越界偏离的错误动作”*

记第 $$t$$ 个 token 的重要性采样比率为 $$r_t(\theta) = \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\theta_{\text{old}}}(y_t \mid x, y_{<t})}$$。PPO（以及标准 GRPO）的截断代理目标函数（Clipped Surrogate Objective）为：

{% hint style="warning" %}
**关键点**

$$
\mathcal{L}_{\text{PPO-Clip}}(\theta) = \mathbb{E}\left[ \min\Big( r_t(\theta)\hat{A}_t,\; \operatorname{clip}\big(r_t(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_t \Big) \right]
$$

注意：优化器最大化该目标（或最小化其负值）。通常 $$\epsilon \approx 0.2$$。

{% endhint %}

{% hint style="info" %}
**同行评审文献原文摘录（PPO 悲观下界原初表述：Schulman et al., 2017）**

<em>“Finally, we take the minimum of the clipped and unclipped objective, so the final objective is a lower bound (i.e., a pessimistic bound) on the unclipped objective. With this scheme, we only ignore the change in probability ratio when it would make the objective improve, and we still include it when it makes the objective worse.”</em>

<strong>译注</strong>：Schulman 在 PPO 原论文用一句话说清了取 $$\min$$ 的精髓——只忽略“继续让目标更好”的越界变化（防贪心猛踩油门），永远保留“让目标变差”时的反向修正梯度！

{% endhint %}

### 四象限拆解：为什么必须取 `min`？

很多初学者会误以为“只要把 $$r_t$$ 直接写进 $$\operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t$$ 就行了，为什么要多此一举套一个 $$\min$$？”<strong>答案的关键在于：只有套上 $$\min$$，才能构成真实回报的悲观下界（Pessimistic Lower Bound），做到“好动作别涨太猛，但若已经涨过头又被发现是坏动作时必须坚决打压回来”！</strong>

表 5.1 按 $$\hat{A}_t$$ 的符号和 $$r_t$$ 所在区间对应图 5.2 做出完整四象限解析：

**表 5.1　PPO 取 $$\min$$ 的四象限完整数学行为对照表**

| 优势符号 | 比率区间 | 未裁剪值 $$r_t \hat{A}$$ | 裁剪项 $$\operatorname{clip}(r_t)\hat{A}$$ | $$\min$$ 选中结果与工程意义 |
| :--- | :--- | :--- | :--- | :--- |
| $$\hat{A}_t > 0$$ | $$r_t < 1-\epsilon$$ | $$r_t \hat{A}$$ | $$(1-\epsilon)\hat{A}$$ | 选中 $$r_t\hat{A}$$（更小）。好动作概率反降了，$$\min$$ <strong>保留梯度</strong>使其涨回 $$1-\epsilon$$ 之内 |
| $$\hat{A}_t > 0$$ | $$r_t > 1+\epsilon$$ | $$r_t \hat{A}$$ | $$(1+\epsilon)\hat{A}$$ | 选中 $$(1+\epsilon)\hat{A}$$。<strong>梯度清零</strong>，防止把单条好轨迹过度拔高破坏分布 |
| $$\hat{A}_t < 0$$ | $$r_t < 1-\epsilon$$ | $$r_t \hat{A}$$（负得少） | $$(1-\epsilon)\hat{A}$$（负得多） | 选中 $$(1-\epsilon)\hat{A}$$。<strong>梯度清零</strong>，坏动作概率已跌够多，防止压到 $$0$$ 引发熵坍缩 |
| $$\hat{A}_t < 0$$ | $$r_t > 1+\epsilon$$ | $$r_t \hat{A}$$（负得多） | $$(1+\epsilon)\hat{A}$$（负得少） | 选中 $$r_t\hat{A}$$！坏动作反而变大，$$\min$$ <strong>绝不裁剪</strong>，强力梯度将其打压回去 |

如果不小心去掉了 $$\min$$、只保留 $$\operatorname{clip}(r_t)\hat{A}_t$$：在 $$\hat{A}_t > 0$$ 且 $$r_t < 1-\epsilon$$（或 $$\hat{A}_t < 0$$ 且 $$r_t > 1+\epsilon$$）时，一旦模型在多步更新中偏离到错误一侧，梯度反而被卡死为 0，模型永远无法自我纠正！

{% hint style="warning" %}
**直觉解码：拿笔带入 $$r_t = 1.5$$，秒懂为什么 $$\min$$ 会“放走坏动作、拦住好动作”**

设定裁剪区间为 $$[0.8, 1.2]$$（即 $$\epsilon = 0.2$$），假设某个词目前的概率已经暴涨到旧模型的 $$1.5$$ 倍（$$r_t = 1.5 > 1.2$$），分别看两种命运：

  - <strong>情景 1（它是好词，$$\hat{A}=+1.0$$）</strong>：未裁剪项 $$r_t \hat{A} = +1.5$$，裁剪项 $$\operatorname{clip}(1.5)\hat{A} = +1.2$$。$$\min(+1.5, +1.2)$$ 挑中常数 $$\mathbf{+1.2}$$——既然好词已经涨过 $$20\%$$ 安全线了，梯度立刻变成 $$0$$，<strong>叫它适可而止，别把所有概率全吸干！</strong>

  - <strong>情景 2（它是坏词，$$\hat{A}=-1.0$$）</strong>：未裁剪项 $$r_t \hat{A} = -1.5$$，裁剪项 $$\operatorname{clip}(1.5)\hat{A} = -1.2$$。注意负数大小比较：$$\mathbf{-1.5 < -1.2}$$！于是 $$\min(-1.5, -1.2)$$ 坚定地选中了<strong>未被裁剪的 $$-1.5$$</strong>——既然你是个坏词还敢逆势偷涨到 $$1.5$$ 倍，门都没有！不仅不截断，还保留完整梯度全力一巴掌拍回来！（反观如果当年傻傻没写 $$\min$$ 只写了 $$\operatorname{clip}$$，就会选中 $$-1.2$$ 把梯度冻死成 $$0$$，彻底放纵坏词赖在 $$1.5$$ 倍位置上！）

{% endhint %}

### 如果不 Clip 会发生什么？以及 CISPO 的做法

<strong>如果不 Clip（纯无约束策略梯度 / REINFORCE with IS）</strong>：
当复用同一批 Rollout 做多轮更新（$$\mu > 1$$）或遭遇异步/训推不一致时，个别低概率探索 token 的 $$r_t(\theta)$$ 可飙升至数十甚至上百。这会引发三连崩溃：（1）状态访问分布近似 $$\rho^{\pi_\theta}(s) \approx \rho^{\pi_{\text{old}}}(s)$$ 失效，一阶梯度方向不再保证性能单调提升；（2）大梯度步长直接打坏主干表示，模型迅速输出乱码或重复循环；（3）在极罕见高回报样本上步子迈得过大，瞬间把熵压到接近 0。

<strong>CISPO（Clipped Importance Sampling Policy Optimization，MiniMax-M1）</strong>则指出了标准 PPO Clip 的另一面缺陷：<strong>当 $$r_t > 1+\epsilon$$ 且 $$\hat{A}>0$$ 时，PPO 直接把该 token 的梯度清零（等价于丢弃样本）</strong>。而在长推理链中，恰恰是 `"Wait"`、`"However"`、`"Therefore"` 这类罕见高熵分叉词最容易瞬间涨过 $$1+\epsilon$$！CISPO 的改进非常精妙：它对 IS 权重套用<strong>停止梯度（Stop-Gradient，$$\operatorname{sg}(\cdot)$$，对应 PyTorch 里的 `.detach()`）后的截断</strong>，把系数变成一颗没有导数的纯常数贴在外面，再乘回 $$\log \pi_\theta$$：

$$
\mathcal{L}_{\text{CISPO}}(\theta) = \mathbb{E}\left[ \operatorname{sg}\Big( \operatorname{clip}\big(r_t(\theta),\, 1-\epsilon_{\text{low}},\, 1+\epsilon_{\text{high}}\big) \Big) \cdot \hat{A}_t \cdot \log \pi_\theta(y_t \mid s_t) \right]
$$

如此一来，<strong>所有 token 即使超出了 $$[1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}]$$ 依然保留非零梯度 $$\nabla_\theta \log \pi_\theta$$</strong>，只是外头那个放大倍数被安全封顶在 $$1+\epsilon_{\text{high}}$$ 不会爆炸（详见第 6.2节）。

## GRPO 中的 KL 散度：作用、计算与 DAPO/GSPO 为何去掉它

先看图 5.3，一秒看懂“KL 安全绳”从早年必备护栏到现代 RLVR 主动松绑的两面性：当裁判是个容易被文字游戏哄骗的神经网络（RLHF）时，必须死死拴住 $$\pi_{\text{ref}}$$；而当裁判变成了零作弊空间的数学/单测沙箱（RLVR）且模型急需从 300 字进化成 16,000 字长思考时，死拴老起点的安全绳反而成了紧箍咒。

![](assets/s2-01-ppo-grpo-3.svg)

*图 5.3　GRPO 中 KL 散度的角色演进：从 RLHF 防 Reward Hacking 的必配安全绳，到可验证推理下为了突破长度上限与省显存的主动移除*

### 为什么加 KL，以及在 GRPO 中怎么算？

与传统 PPO 把 KL 惩罚 $$-\beta \log\frac{\pi_\theta}{\pi_{\text{ref}}}$$ 揉进每步瞬时奖励 $$r_t$$ 不同，GRPO 将其从 Advantage 中抽离，<strong>直接作为显式正则项加在最终损失函数上</strong>：

$$
\mathcal{L}_{\text{GRPO}}(\theta) = \mathcal{L}_{\text{surrogate}}(\theta) - \beta \, D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\text{ref}})
$$

其中 $$D_{\mathrm{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$ 使用第 2.1节的 Schulman 无偏非负 $$k_3$$ 估计量：

$$
\hat{D}_{\text{KL}}^{(k_3)}(y_t) = \frac{\pi_{\text{ref}}(y_t \mid s_t)}{\pi_\theta(y_t \mid s_t)} - \log \frac{\pi_{\text{ref}}(y_t \mid s_t)}{\pi_\theta(y_t \mid s_t)} - 1 \;\ge\; 0
$$

加上 KL 散度主要有三个初衷：（1）在早期 RLHF 中防止策略利用神经 RM 的对抗漏洞（Reward Hacking）；（2）防止模型为了刷分丧失基础语言流利度与通用指令能力（灾难性遗忘）；（3）控制每轮探索不偏离基座太远，充当额外稳定锚。

### 为什么 DAPO、GSPO 等现代 RLVR 算法纷纷去掉了 KL 散度？

在以数学、代码为核心的<strong>可验证长推理（RLVR）</strong>任务中，ByteDance <strong>DAPO</strong>、Qwen <strong>GSPO</strong>、<strong>Dr.GRPO</strong> 以及诸多 R1-Zero 复现实验不约而同地将 $$\beta$$ 设为了 $$0$$（移除 Reference Model 约束），背后有四重决定性原因：

1.  <strong>策略需要大幅度分布迁移</strong>：Base 模型或短 CoT SFT 模型原本几乎没有长思维链、自我反思与回溯能力。要让一个原本平均回答 300 token 的模型学会思考 16 000 token，其 $$\pi_\theta$$ 必须发生远超 SFT 邻域的剧烈演化。以冻结的 $$\pi_{\text{ref}}$$ 死死拽住模型（尤其是随着训练步数推进 $$D_{\mathrm{KL}}$$ 越来越大），反而成为阻碍推理长度与准确率继续攀升的“紧箍咒”（ProRL 同样证实了这一点）。

2.  <strong>确定性验证器抗作弊能力极强</strong>：在严谨的数学等价性与隐藏单测沙箱面前，不像神经 RM 那样存在大量容易被讨好刷分的软漏洞，无需靠强 KL 来护航语言不崩坏。

3.  <strong>PPO/GSPO 自身的 Clipping（或散度掩码）已足以限制单步更新幅度</strong>：只要保证每一步相对于 $$\pi_{\theta_{\text{old}}}$$ 不迈大步（局部信任域），策略就能稳健演化，不需要全局死锚定在几千步前的 $$\pi_{\text{ref}}$$ 上。

4.  <strong>极其可观的系统显存与算力红利</strong>：去掉 $$\pi_{\text{ref}}$$ 意味着训练期<strong>少加载一整个大模型权重、少跑一遍长序列 Prefill/Forward 计算</strong>（显存与单步前向耗时直接显著下降，见第 9.1节）。

{% hint style="danger" %}
**常见误区**

若使用非数学/代码的开放偏好任务（依然依赖有缺陷的神经网络 RM），或模型尚未经过充分热启动（极易在最初几百步直接退化成中英混杂乱码），彻底去掉 KL 仍有语言崩溃风险。折中方案是：使用极小系数（$$\beta \in [10^{-3}, 10^{-2}]$$）、启用 ProRL 的<strong>周期性 Reference 重置</strong>，或者使用 DeepSeek-V3.2 修正梯度的无偏 KL 形式。

{% endhint %}

{% hint style="success" %}
**动手试试：20 行 PyTorch 组装完整的 GRPO 训练损失（Clip + $$k_3$$ KL + Loss Mask）**

把前面学的优势、PPO `min` 截断、$$k_3$$ KL 安全绳和有效词掩码拼在一起，就是开源训练框架里真正跑在 H100 集群上的核心损失函数：

```python
import torch

def grpo_loss(new_logp, old_logp, ref_logp, adv, loss_mask,
              eps_low=0.2, eps_high=0.2, beta_kl=0.01):
    # 输入形状均为 [batch, seq_len]; adv 已从 [batch, 1] 广播到每个 token
    ratio = torch.exp(new_logp - old_logp)                 # r_t = pi_new / pi_old
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
    pg_loss = -torch.minimum(surr1, surr2)                 # 取 min 构造悲观下界!

    # Schulman k3 无偏非负 KL 估计: (pi_ref / pi_new - 1) - log(pi_ref / pi_new)
    log_ref_over_new = ref_logp - new_logp
    kl_k3 = (torch.exp(log_ref_over_new) - 1.0) - log_ref_over_new

    total_per_tok = pg_loss + beta_kl * kl_k3
    return (total_per_tok * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
```

<strong>代码拆解</strong>：第 7 行保留未截断项，第 8 行把 `ratio` 卡在 $$[0.8, 1.2]$$ 栏杆里，第 9 行 `torch.minimum` 只会在“好动作涨超 $$1.2$$”或“坏动作跌破 $$0.8$$”时掐断梯度；第 12–13 行用对数差直接算出非负 $$k_3$$，一旦发现设了 `beta_kl = 0.0`（如 DAPO/GSPO），连 `ref_logp` 的前向显存都能省掉！

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：真实运行对照——去掉 PPO Clip 后 25 步分布崩塌 vs DeepSeekMath GRPO 实测**

我们用双组实测验证 Clip 的必要性以及 GRPO 去掉 Critic 后的真实战绩：

```bash
# 实验 A (单探索动作连续 Off-Policy 更新 25 步, 初始 p_old=0.050, 优势 A=+2.0, lr=0.10):
#   无 Clip (直接 r*A): p_new -> 0.9858 | rho = 19.72x | Binary-KL = 3.8444 (分布彻底失去多样性!)
#   PPO Clip (0.2)   : p_new -> 0.0738 | rho = 1.48x  | Binary-KL = 0.0046 (稳稳停在信任域内!)

# 实验 B (DeepSeekMath-7B, 2024 原始评测对比):
#   PPO (需 7B Critic, 静态模型显存 ~36 Psi): GSM8K = 85%+, 显存吃紧且 Critic 热启动极慢
#   GRPO (砍掉 Critic, 静态显存降至 ~18 Psi): GSM8K = 88.2% (+5.3 vs SFT 82.9%), MATH = 51.7% (+4.9 vs 46.8%)
```

<strong>实验结论</strong>：不加 Clip 时极易发生“一脚踩穿词表”的灾难性坍缩；而 GRPO 用组内均值替代 Critic 后，不仅显存减半，而且免去了“训练不准的 Critic 带偏 Actor”之苦，在可验证数学基准上反超传统 PPO。

{% endhint %}

## RL 核心超参数设置原则

在实际部署 GRPO / PPO 训练时（图 5.4），四个最关键的超参数直接决定收敛速度、稳定性与显存开销：

![](assets/s2-01-ppo-grpo-4.svg)

*图 5.4　PPO（四模型协同 + GAE）与 GRPO（Critic-Free 组内相对对比）训练架构与算力开销对比*

| 超参数 | 典型经验范围 | 设定权衡与诊断信号 |
| :--- | :--- | :--- |
| <strong>Group Size $$G$$</strong> | 数学/代码常用 $$8 \sim 32$$（难题或纯 0/1 奖可增至 $$64$$） | 决定组内 Baseline 方差与“命中至少一个正样本”的概率。太小（$$G\le 4$$）均值噪声大、易全错丢样本；太大则单步 Rollout 延迟暴增，吞吐收益递减。需配合有效 Prompt Batch Size 权衡（总样本数 $$B_{\text{prompt}} \times G$$） |
| <strong>Learning Rate</strong> | Actor 常用 $$10^{-6} \sim 5\times 10^{-6}$$（Critic 可略大 $$5\times 10^{-6} \sim 10^{-5}$$） | 比 SFT（$$10^{-5}\sim 5\times 10^{-5}$$）小约 1 个数量级。RL 每一步仅靠带噪声的策略梯度推动，LR 过大会引发 KL 尖峰、Clip Ratio $$>15\%$$ 与瞬间熵坍缩；MoE 模型尤为敏感（常取 $$5\times 10^{-7}\sim 2\times 10^{-6}$$） |
| <strong>PPO Epoch $$\mu$$</strong> | 通常取 $$1 \sim 2$$（若做 Mini-batch 拆分，常使每批数据更新 $$1\sim 4$$ 个梯度步） | 对同批 Rollout 数据反复优化的轮数。$$\mu$$ 越大样本复用率越高、越省推理时间，但 Off-policy 漂移加剧、Clip 触发率飙升；现代大集群常取 $$\mu=1$$ 但把大 Rollout Batch 切分成 $$2\sim 4$$ 个 Mini-batch 执行轻度 Off-policy 更新 |
| <strong>Generation Length</strong> | 从 $$4\text{k}/8\text{k}$$ 课程渐进拉长至 $$32\text{k}/64\text{k}$$ | 决定模型思考深度上限与 Rollout 长尾耗时。初期设太长会导致模型还没学会推理就生成海量重复废话拖垮 GPU；通常采用渐进扩窗或配合 DAPO Overlong Soft Penalty（超出软阈值线性扣分，防止截断悬崖） |

{% hint style="success" %}
**和系统与工程的联系**

<strong>关于全局 Batch Loss 聚合的一个隐蔽工程 Bug（预览A9）</strong>：在多卡分布式计算 PPO/GRPO 的 token 级平均损失时，由于每张卡上的有效响应 token 数（$$\sum m_t$$）各不相同（变长序列），如果框架把每张卡局部平均后的 Loss 直接交由 DDP/FSDP 做自动全局均值，就会引入“短序列所在卡的每个 token 权重远高于长序列卡”的长度偏差；而如果在手动跨卡 All-Reduce 汇总总 token 数的代码路径外又多调了一次 All-Reduce，就会直接缩放有效学习率并破坏与 Adam Weight Decay / 梯度裁剪的耦合平衡（第 11.2节将给出完整数学推导）。

{% endhint %}

{% hint style="info" %}
**Agentic RL 场景差异**

<strong>Agentic RL 场景下的超参数重标定</strong>：

  - <strong>Group Size $$G$$ 缩小</strong>：由于多轮 Agent 要启动真实沙箱/浏览器，并发与延迟极高，通常 $$G$$ 退居 $$4\sim 8$$（有时结合树状前缀分叉在中间步补充局部对比）；

  - <strong>Generation Length 拆分为双预算</strong>：不仅要限制单轮输出上限（`max_tokens_per_turn` $$\approx 2\text{k}\sim 4\text{k}$$，防止单次思考陷入死循环），更要设定<strong>最大交互轮数（`max_turns` $$\approx 15\sim 50$$）</strong>与总上下文预算（`max_context_len` $$\approx 32\text{k}\sim 128\text{k}$$），并在工具调用失败或达到轮数上限时优雅截断。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 5 章 $$\to$$ 项目一 `step3`）**

本章在 `projects/algo_rlvr_reasoner/step3_pg_ppo_grpo.py` 的 `train_pg_algo()` 中正式点亮 <strong>`algo="ppo"`</strong>（Critic 价值估计 `predict_value` + 双边斜率不对称 `clip`）与 <strong>`algo="grpo"`</strong>（移除 Critic、$$G=8$$ 组内均值/方差归一化 + `k3` KL 惩罚，实测 `Overall@1` 达到 `97.9%`、`Hard@1` 跃升至 `96.9%`）。在继续深入第 6 章后 GRPO 变体前，先跑通第 5 章两种核心算法对比：

```bash
python projects/algo_rlvr_reasoner/step3_pg_ppo_grpo.py
```

{% endhint %}

{% hint style="info" %}
**本章小结**

1.  PPO 用 GAE 折中方差与偏差；GRPO 用同组 $$G$$ 次采样的均值作无偏 Baseline。除以 `std` 并非必须，相反会放大极端难度题（$$p\approx 0$$ 或 $$1$$）的梯度（Dr.GRPO 已证实去掉 `std` 或改用 RLOO 往往更稳）。

2.  PPO 裁剪必须取 `min` 才能在 $$\hat{A}>0$$ 且 $$r<1-\epsilon$$、$$\hat{A}<0$$ 且 $$r>1+\epsilon$$ 时保留纠错梯度；不加 Clip 会引发单步越界与策略坍塌；CISPO 通过截断停止梯度的 IS 权重保留了所有高熵探索 token 的更新。

3.  GRPO 用 $$k_3$$ 估计量在 Loss 上施加 KL 约束，但在 RLVR 长 CoT 场景下，DAPO/GSPO 去除 KL 以释放长程分布探索并省去 Ref 模型开销。

4.  RL 学习率显著小于 SFT（$$10^{-6}$$ 量级），$$\mu$$ 与 Mini-batch 拆分权衡算力复用与 Off-policy 稳定度，生成长度宜采用软惩罚或渐进扩窗。

{% endhint %}

## 思考题与追问

1.  <strong>【A5 原题】</strong> PPO 和 GRPO 的 Advantage 分别是怎么算的？为什么要减去 Baseline？GRPO 这里一定要除以 `std` 吗？

2.  <strong>【A7 原题】</strong> PPO 是如何做 Clip 的？为什么要取 `min`？不 Clip 会怎么样？CISPO 是怎么做的？

3.  <strong>【A8 原题】</strong> GRPO 为什么加上 KL 散度，KL 散度怎么计算，为什么 DAPO、GSPO 又去掉了 KL 散度？

4.  <strong>【A12 原题】</strong> RL 训练时，`group size` / `learning rate` / `ppo epoch` / `generation length` 这些核心超参数应该如何设置？

## 参考答案、Agentic 对比与追问延伸

### 第 1 题（A5）：PPO / GRPO 的 advantage 怎么算，为什么要减去 baseline，一定要除以 std 吗？

<strong>核心回答</strong>：PPO 通过 Critic 网络计算多步 TD 残差的指数加权 GAE（$$\hat{A}_t = \sum_l (\gamma\lambda)^l \delta_{t+l}$$）；GRPO 省去 Critic，在同一 Prompt 的 $$G$$ 个采样结果上用组内归一化 $$\hat{A}_i = (R_i - \bar{R}) / (\sigma_R + \varepsilon)$$。减去 Baseline 是在期望严格无偏的前提下消除绝对奖励偏移带来的方差，让算法能区分“高于平均”与“低于平均”；<strong>不一定非要除以 `std`</strong>，Dr.GRPO 证明除以 `std` 会按 $$1/\sqrt{p(1-p)}$$ 过度放大几乎全对或全错题目的梯度，引发题目难度偏置，且全相等时带来除零风险，改用不除 `std`（或全局 Batch 缩放、RLOO 留一均值基线）在长推理上往往更稳。

  - <strong>追问 1：GRPO 组内减去 $$\bar{R}$$ 后，整批所有回答的 $$\hat{A}$$ 全部是序列级常数，岂不是把一个回答里对的步骤和错的步骤一视同仁了？</strong>

      答：是的，这是 Critic-Free 结果监督的固有局限（所谓 Coarse-Grained Credit Assignment）。但在大样本下，正确的共性推理步骤在正优势样本中出现频率远高于废话，而错误步骤在负优势样本中反复出现，统计期望上依然能精准加强对的子步、削弱错的子步。若要进一步提速，可结合 DAPO 的 Token-Level Loss 或 Agentic 的 Turn-level/Tree-level 优势。

  - <strong>Agentic RL 差异</strong>：在多轮 Agentic RL 中，如果多个分支在前面 $$k$$ 轮完全相同（共享同一个环境前缀），仅在后几轮工具选择出现分叉，直接用根节点的组均基线方差很大。进阶做法（如 GiGPO / Tree-GRPO）会在中间状态节点处按树形结构计算<strong>局部子组相对优势</strong>，实现更细粒度的轮次级信用分配。

### 第 2 题（A7）：PPO 是如何 clip 的，为什么要取 min，不 clip 会怎么样，CISPO 是怎么做的？

<strong>核心回答</strong>：PPO 构造 $$\min(r_t\hat{A}_t, \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t)$$。取 `min` 是为了构造悲观下界：只禁止“沿着优势方向继续越界更新”（$$\hat{A}>0$$ 且 $$r_t>1+\epsilon$$ 时截断，或 $$\hat{A}<0$$ 且 $$r_t<1-\epsilon$$ 时截断），而当策略已经走反时（$$\hat{A}>0$$ 但 $$r_t<1-\epsilon$$，或 $$\hat{A}<0$$ 但 $$r_t>1+\epsilon$$），`min` 选中未截断项以保留强劲的纠偏梯度。若不 Clip，离策略/多轮复用中少数极端比值 token 会令分布剧变、状态近似失效并迅速触发梯度爆炸或语言崩溃。<strong>CISPO</strong> 则改写为 $$\operatorname{sg}(\operatorname{clip}(r_t, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}))\hat{A}_t \log \pi_\theta$$，只对重要性权重截断而不抹除 $$\nabla_\theta \log \pi_\theta$$，从而保住了罕见高熵推理转折词的梯度贡献。

  - <strong>追问 1：为什么有研究者用 `clip_ratio` 监控 PPO 训练健康度？一般健康范围是多少？</strong>

      答：`clip_frac`（被截断 token 占有效 token 的比例）直接反映了当前单步更新相对于旧策略的 Off-policy 偏移强度。健康同步训练通常在 $$1\%\sim 5\%$$ 左右（DAPO 放宽上界后更低）；若长期超过 $$15\%\sim 20\%$$，说明学习率过大、PPO Epoch 过多或训推 Engine 数值不一致严重。

  - <strong>Agentic RL 差异</strong>：Agentic 轨迹长且包含大量模板化工具调用 JSON。在常规 PPO Clip 下，若某次环境返回长文本后模型突然生成了一个高信息量转折决策，该决策 token 极易被 Hard Clip 抹零，导致学不会新工具调用模式；CISPO 保留了所有 Action token 梯度，在长程稀疏 Agentic 任务上往往展现出比传统 PPO Clip 更高的样本利用效率。

### 第 3 题（A8）：GRPO 为什么加上 KL，怎么计算，为什么 DAPO、GSPO 又去掉了 KL？

<strong>核心回答</strong>：GRPO 加 KL 是为了防 RM Hacking 与语言遗忘，采用非负无偏的 Schulman $$k_3$$ 估计量 $$(r - 1 - \log r)$$（其中 $$r=\pi_{\text{ref}}/\pi_\theta$$）直接作为 Loss 正则项。而 DAPO 和 GSPO 等专注于客观 RLVR 任务，去掉 KL 是因为：（1）长思维链和反思能力需要策略大幅偏离初始基座，固定 $$\pi_{\text{ref}}$$ 形成瓶颈阻碍长程演化；（2）可验证规则/沙箱天然不易被表面讨好作弊；（3）局部 Clipping（或序列级剪裁）已能保证平滑单步信任域；（4）省去整个 Ref 模型的前向计算与几十 GB 显存占用。

  - <strong>追问 1：去掉 KL 之后，难道模型不会越训越乱码或者丢失原有的通用对话能力吗？</strong>

      答：在纯数学/代码 RLVR 训到后期时，确实可能出现“过度思维链化（哪怕问一句你好也先思考 500 字）”或领域过窄风险。因此生产级旗舰训练（如 DeepSeek-V3.2 / V4）通常会在混训阶段保留少量通用指令/安全约束，或采用极小 KL 系数配合无偏梯度修正（以及 ProRL 的定期 Ref Reset），在能力拓展与通用保持间取平衡。

  - <strong>Agentic RL 差异</strong>：在 Agentic RL 中通常更倾向<strong>保留极微弱 KL 或使用在线策略锚定</strong>，因为外部工具接口对输出 JSON Schema、参数格式有极度脆弱的语法敏感性，若完全无锚定放飞，模型一旦为了探索偶然产生偏门输出格式破坏了结构化解析器，整条长交互链就会大面积报废。

### 第 4 题（A12）：RL 训练时，group size / learning rate / ppo epoch / generation length 如何设置？

<strong>核心回答</strong>：Group Size $$G$$ 通常取 $$8\sim 32$$（难题增大至 $$64$$）以平衡 Baseline 稳定性与吞吐；Learning Rate 取 $$10^{-6}\sim 5\times 10^{-6}$$（显著低于 SFT，MoE 再降半），防止 KL 尖峰与熵坍缩；PPO Epoch $$\mu$$ 取 $$1\sim 2$$（搭配将 Rollout Batch 拆成多个 Mini-batch），在复用率与 Off-policy 漂移间折中；Generation Length 从 $$4\text{k}/8\text{k}$$ 渐进扩至 $$32\text{k}+$$, 并配 Overlong Soft Shaping 避免硬截断惩罚悬崖。

  - <strong>追问 1：如果显存与总预算受限，是把 `prompt_batch_size` 设大好，还是把 `group_size` 设大好？</strong>

      答：在纯结果奖励 RLVR 中，首先要保证 $$G$$ 足够大（至少 $$G \ge 8$$）使得中等难度题能稳定落入“既有对又有错”的有效梯度区间；在此基础上再扩大 `prompt_batch_size` 提升多题梯度方差收敛与 GPU 利用率。如果总样本数 $$B \times G$$ 固定，对于难度高、初始通过率低的数学/代码题，适当偏向更大 $$G$$（如 $$16\sim 32$$）比盲目堆 Prompt 数更划算；同时可以结合 DAPO Dynamic Sampling 把全 0/全 1 的无效组从训练步中踢出。

  - <strong>Agentic RL 差异</strong>：多轮 Agentic 中核心长度超参拆分为 `max_turns` 和 `max_tokens_per_turn`，并且受制于并发沙箱数，Rollout 往往采用过采样/异步缓冲池（如 APRIL / AReaL）而非刚性同步大 Group。

## 延伸阅读

  - <strong>[Peer-Reviewed · Mach. Learn. 1992]</strong> R. J. Williams. <em>Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning</em>. <em>Machine Learning</em>, 8:229–256, 1992.

  - <strong>[Peer-Reviewed · ICLR 2016]</strong> J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. <em>High-Dimensional Continuous Control Using Generalized Advantage Estimation</em> (GAE). ICLR, 2016 (arXiv:1506.02438).

  - <strong>[Peer-Reviewed · NeurIPS 2020]</strong> N. Stiennon et al. <em>Learning to summarize from human feedback</em>. NeurIPS, 2020.

  - <strong>[Peer-Reviewed · ACL 2024]</strong> A. Ahmadian et al. <em>Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs</em> (RLOO). ACL, 2024.

  - <strong>[Peer-Reviewed · NeurIPS 2025]</strong> Q. Yu et al. <em>DAPO: An Open-Source LLM Reinforcement Learning System at Scale</em>. NeurIPS, 2025 (arXiv:2503.14476).

  - <strong>[Classic Preprint · 2017]</strong> J. Schulman et al. <em>Proximal Policy Optimization Algorithms</em> (PPO). arXiv:1707.06347, 2017.

  - <strong>[Landmark Tech Report · 2024]</strong> Z. Shao et al. <em>DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models</em> (GRPO). arXiv:2402.03300, 2024.

  - <strong>[Frontier Tech Report · 2025]</strong> Z. Liu et al. <em>Understanding R1-Zero-Like Training: A Critical Perspective</em> (Dr.GRPO). arXiv:2503.20783, 2025.
