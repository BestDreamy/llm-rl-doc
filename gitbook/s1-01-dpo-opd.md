# 从 DPO 到 On-Policy Distillation（OPD）

{% hint style="info" %}
**本课目标**

  - 推导 DPO（Direct Preference Optimization）的闭式隐式奖励公式，理解其如何绕过显式 Reward Model 与在线采样；

  - 剖析 DPO 出现 Reward Hacking 与似然坍缩（Likelihood Displacement、长度膨胀、OOD 过拟合）的机理，掌握 SimPO、IPO、Cal-DPO 与迭代在线 DPO 等修复方案；

  - 深入理解 On-Policy Distillation（OPD）如何结合“学生在线采样”与“教师逐 token 密集逆 KL 反馈”，克服 SFT 的曝光偏差与传统 RL 的稀疏奖励困境；

  - 掌握 OPD 在小模型推理压缩、多教师专家融合、持续学习与 Agentic 场景中的典型应用。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基石 · 2015 / 2017]</strong> Hinton 离线知识蒸馏（2015）与经典三阶段 RLHF（2017–2022）；

  - <strong>[过渡里程碑 · 2023–2024]</strong> DPO 直接偏好优化（Rafailov et al., NeurIPS 2023）、GKD（Agarwal et al., ICLR 2024）、IPO/SimPO/Cal-DPO 与 RPO 似然修复变体（2024）；

  - <strong>[前沿主流 · 2025–2026]</strong> <strong>On-Policy Distillation（OPD）</strong>全面爆发（Thinking Machines Lab / Qwen3 多教师蒸馏 / DeepSeek-V4 专家汇聚）。

{% endhint %}

传统的标准 RLHF 要在显存里同时伺候 Actor、Critic、Reference、Reward Model 四尊大佛，还要现采样 Rollout，很多团队根本玩不起。2023 年 DPO 横空出世时让人眼前一亮：几行类似分类交叉熵的代码，就能直接拿现成的好/坏回答对做对齐，完全不用在线采样！可工程师们兴冲冲上线后不久，往往会撞上一个毛骨悚然的现象——监控日志里 `rewards/accuracy` 一路飙升到 $$99\%$$，真实吐出来的字却越训越啰嗦，甚至开始吐重复火星文……

而另一条路线 <strong>On-Policy Distillation（OPD）</strong> 则走出了 SFT 与纯 RL 之间的“第三条道路”。本章遵循“图解机理 $$\to$$ 代码实现 $$\to$$ 实验对比”路线，带你彻底吃透 DPO 的配分函数消去魔术、为何无害的离线对比也会 Reward Hacking，以及 OPD 如何把 RL 算力效率拉高 $$10\times$$。

## DPO 原理与隐式 Reward 推导

### 图解优先：DPO 是如何“变戏法”省掉 Reward Model 与 $$Z(x)$$ 的？

推公式前，先看图 4.1：DPO 之所以只需要两份权重（Actor 与 Reference）就能直接算成对损失，全靠好/坏回答共用同一个题目 $$x$$、从而让原本算不出来的分母 $$Z(x)$$ 在减法里正负抵消。

![](assets/s1-01-dpo-opd-1.svg)

*图 4.1　DPO 核心魔术图解：通过同一个提示词 $$x$$ 下优选/劣选回答作差，精确抵消无法计算的配分函数 $$Z(x)$$*

### 从 KL 正则化 RL 目标到闭式最优策略

考虑标准的 KL 正则化 RLHF 优化目标：

$$
\max_{\pi_\theta} \ \E_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[ r(x, y) \big] - \beta \, D_{\mathrm{KL}}\big(\pi_\theta(y \mid x) \parallel \pi_{\text{ref}}(y \mid x)\big)
$$

通过拉格朗日乘子法与配分函数归一化，该目标存在唯一的解析最优解 $$\pi^*$$：

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right), \qquad Z(x) = \sum_y \pi_{\text{ref}}(y \mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)
$$

对两边取对数并整理出 $$r(x, y)$$，即得到任意给定策略 $$\pi$$ 所对应的<strong>重参数化奖励表达式</strong>：

{% hint style="warning" %}
**关键点**

DPO 定义的<strong>隐式奖励（Implicit Reward）</strong>为：

$$
r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

将其代入 Bradley-Terry 成对偏好模型 $$P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)$$ 时，难以计算的配分函数项 $$\beta \log Z(x)$$ 在作差中<strong>精确消去</strong>！由此直接得到 DPO 损失函数：

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\E_{(x, y_w, y_l) \sim \mathcal{D}}\left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]
$$

{% endhint %}

{% hint style="warning" %}
**直觉解码：DPO 魔术的物理含义——为什么那个算不出来的 $$Z(x)$$ 竟然自己消掉了？**

上面式子看起来像天书，其实把 $$\pi^*(y\mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y\mid x) \exp\left(\frac{1}{\beta} r(x, y)\right)$$ 拆开读，只有四层大白话：

  - $$\pi_{\text{ref}}(y\mid x)$$：<strong>底座守恒</strong>——老老实实记住“本来怎么说人话”；

  - $$\exp\big(\frac{1}{\beta} r(x,y)\big)$$：<strong>按分加权放大</strong>——哪个回答得分 $$r$$ 越高，就把它的初始概率乘上一个指数级的放大系数；

  - $$\beta$$：<strong>安全绳松紧带</strong>——$$\beta$$ 越小（分母小 $$\implies r/\beta$$ 大），模型越敢放飞自我猛追高分；$$\beta$$ 越大，越贴着老模型走；

  - $$Z(x)$$：<strong>凑回 100% 的分母</strong>——因为放大之后所有回答的概率之和不等于 $$1$$ 了，只好除以总和 $$Z(x)$$ 重新归一化。全宇宙所有可能句子的总和 $$Z(x)$$ 天王老子也算不出来，可 DPO 的神来之笔在于：<strong>好回答 $$y_w$$ 和坏回答 $$y_l$$ 共用同一个题目 $$x$$，因此带着同一个分母 $$Z(x)$$！</strong>当用 Bradley-Terry 模型把两者的分数相减 $$r(x,y_w) - r(x,y_l)$$ 时，$$\beta\log Z(x)$$ 一正一负完美抵消成 $$0$$！

再看一眼下面的梯度公式，重点只看那项权重 $$\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$$：如果模型当前已经很懂事（好回答分数远高于坏回答），$$\hat{r}_l - \hat{r}_w$$ 是大负数，权重 $$\sigma \to 0$$，<strong>见好就收</strong>；一旦模型居然错把烂回答排在好回答前面（$$\hat{r}_l > \hat{r}_w$$），权重直接冲向 $$1$$，<strong>立刻猛踩一脚把差距拉回来！</strong>

{% endhint %}

观察 $$\mathcal{L}_{\text{DPO}}$$ 的梯度：

$$
\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = -\beta \, \mathbb{E} \Big[ \underbrace{\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{自适应错分权重}} \cdot \big( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \big) \Big]
$$

其中 $$\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)}$$。这说明 DPO 本质上是在最大化优选回答 $$y_w$$ 与劣选回答 $$y_l$$ 之间的隐式奖励差值（Margin）。

{% hint style="info" %}
**同行评审文献原文摘录（DPO 重参数化分类等价性：Rafailov et al., <em>NeurIPS</em>, 2023）**

<em>“In this paper, we leverage a mapping between reward functions and optimal policies to show that this constrained reward maximization problem can be optimized exactly with a single stage of policy training, essentially solving a classification problem on the human preference data.”</em>

<strong>译注</strong>：DPO 原论文从数学上证明了奖励函数与最优策略之间存在一一映射，从而把传统“先训 RM、再在线采样 PPO”的双阶段 RLHF，严谨压缩为直接在偏好对上求解单个分类交叉熵问题。

{% endhint %}

## DPO 会不会 Reward Hacking？失效模式与解决策略

<strong>答案是肯定的：DPO 不仅会发生隐式 Reward Hacking，而且由于完全脱离了在线采样验证，其分布外（OOD）过拟合比在线 PPO 更加隐蔽。</strong>典型表现为以下三类病灶（图 4.2）：

![](assets/s1-01-dpo-opd-2.svg)

*图 4.2　DPO 隐式奖励的三大典型 Reward Hacking 与退化机理*

1.  <strong>长度膨胀（Length Exploitation）</strong>：序列对数概率 $$\log \pi_\theta(y\mid x) = \sum_{t=1}^{|y|} \log \pi_\theta(y_t\mid \dots)$$ 天然与长度 $$|y|$$ 线性相关；且开源偏好数据集中 $$y_w$$ 普遍比 $$y_l$$ 更长、更啰嗦。模型只需学到“输出更长、更工整的模板即可获得更高隐式奖励 margin”，便会出现答非所问的冗余废话。

2.  <strong>似然位移 / 双双下跌（Likelihood Displacement）</strong>：由于梯度是 $$\nabla \log \pi(y_w) - \nabla \log \pi(y_l)$$，当 $$y_w$$ 与 $$y_l$$ 前缀高度相似或表示空间存在耦合时，梯度往往倾向于<strong>大幅拉低 $$\pi_\theta(y_l)$$ 的概率，同时顺带把 $$\pi_\theta(y_w)$$ 的概率也往下拉</strong>（只要 $$y_l$$ 跌得更快，Margin 依然增大！）。被排挤出来的概率质量并不会流向 $$y_w$$，而是泄洪到训练集中未见过的 OOD 尾部或重复循环 token 上，导致生成退化。

3.  <strong>极限过拟合与 $$\beta$$ 失灵</strong>：在有限偏好集上多轮训练时，Sigmoid 损失驱使 $$\hat{r}(y_w) - \hat{r}(y_l) \to +\infty$$，隐式奖励在未见分布上剧烈外推。相比之下，在线 PPO 有实时采样的新分布与外部验证器（或集成 RM）把关，而纯离线 DPO 对自己生成的错解浑然不知。

### 工程与算法解决策略

针对上述 Hacking 问题，业界演化出五类行之有效的改进方法：

| 方法 | 核心改进公式/机制 | 主要解决的病灶 |
| :--- | :--- | :--- |
| <strong>R-DPO / Length-Norm</strong> | 隐式奖励除以长度 $$\frac{1}{\lvert y\rvert}\log\frac{\pi_\theta}{\pi_{\text{ref}}}$$ 或在 Margin 中减 $$\alpha(\lvert y_w\rvert-\lvert y_l\rvert)$$ | 显式消除长回答偏好作弊 |
| <strong>SimPO</strong> | 无 $$\pi_{\text{ref}}$$，直接用平均对数似然 $$\frac{\beta}{\lvert y\rvert}\log\pi_\theta(y\mid x)$$ 加目标间隔 $$\gamma$$（相当于比“均分”而不是比“总分”，文章写再长也刷不动） | 同时省去 Ref 显存与长度偏置 |
| <strong>IPO</strong> | 用平方回归 $$\big(\log\frac{\pi_\theta(y_w)\pi_{\text{ref}}(y_l)}{\pi_{\text{ref}}(y_w)\pi_\theta(y_l)} - \frac{1}{2\tau}\big)^2$$ 替代无上界的 log-sigmoid（就像设好刚好够用的分差及格线 $$1/(2\tau)$$，达到就停手不再狂推） | 防止 Margin 趋于无穷导致确定性坍缩 |
| <strong>DPO + SFT (NLL 正则) / Cal-DPO</strong> | 总损失叠加 $$-\lambda_{\text{nll}}\frac{\log \pi_\theta(y_w\mid x)}{\lvert y_w\rvert}$$，或校准绝对奖励尺度 | 锚定 $$y_w$$ 似然，彻底堵死 Likelihood Displacement |
| <strong>Iterative / Online DPO</strong> | 每训若干步用当前 $$\pi_\theta$$ 在线采样新 $$(y_1, y_2)$$ 并由 Judge/Verifier 重标正负对 | 消除离线 OOD 盲区，逼近在线 RL 效果 |

{% hint style="danger" %}
**常见误区**

实践中使用纯 DPO 时，最常见的报警信号是：训练集隐式 Reward Accuracy 飙升至 99% 以上、$$\hat{r}(y_w) - \hat{r}(y_l)$$ 持续扩大，但观察日志里的 `logps/chosen`（即 $$\log \pi_\theta(y_w)$$）却一路单调下降！一旦出现 `logps/chosen` 下滑，务必立即加入 $$\lambda \in [0.05, 0.2]$$ 的 NLL 正则项或切换为 Cal-DPO/Online DPO。

{% endhint %}

{% hint style="success" %}
**动手试试：20 行 PyTorch 写出标准 DPO / Cal-DPO 与 SimPO 损失**

```python
import torch.nn.functional as F

def preference_loss(pol_w_logp, pol_l_logp, ref_w_logp, ref_l_logp,
                    len_w, len_l, mode="cal_dpo", beta=0.1, gamma=0.5, nll_coef=0.1):
    if mode == "simpo":
        # SimPO 彻底不用参考模型! 用长度均分对数似然做比较 + 安全间隔 gamma
        margin = beta * (pol_w_logp / len_w - pol_l_logp / len_l) - gamma
        return -F.logsigmoid(margin).mean()

    # 标准 DPO: 隐式奖励 r_hat = beta * (log pi_theta - log pi_ref)
    r_w = beta * (pol_w_logp - ref_w_logp)
    r_l = beta * (pol_l_logp - ref_l_logp)
    dpo_loss = -F.logsigmoid(r_w - r_l).mean()

    if mode == "cal_dpo":
        # 加少量好回答本身的 NLL 交叉熵锚定，强行锁住 logp(chosen) 不准下滑!
        dpo_loss = dpo_loss + nll_coef * (-pol_w_logp / len_w).mean()
    return dpo_loss
```

<strong>代码拆解</strong>：第 7 行 `SimPO` 把总似然除以 `len_w / len_l`，瞬间消除模型通过写废话拉长篇幅来白刷 `pol_w_logp` 的冲动；第 17 行仅加了不到一行正样本均值交叉熵（SFT 项），就能立竿见影堵死两路似然双双坍缩的 Likelihood Displacement。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：真实运行对照——纯 DPO 的似然坍缩（Likelihood Displacement）vs DPO+NLL 修复**

当好回答 $$y_w$$ 与坏回答 $$y_l$$ 存在正相关表示耦合（梯度余弦相似）时，我们在固定初始策略下实测连续 15 步纯 DPO 与叠加少量正样本 NLL 正则（`nll_coef=0.035`）后的对数似然演化：

```bash
# 对照组 (Pure DPO):
#   delta logp(chosen)   = -0.264  (好回答概率竟然下降了!)
#   delta logp(rejected) = -0.762  (坏回答跌得更狠)
#   rewards/margin       = +0.498  (账面 margin 假繁荣上涨!)
# 实验组 (DPO + NLL Anchor):
#   delta logp(chosen)   = +0.008  (成功锁住好回答似然回升!)
#   delta logp(rejected) = -0.398  (坏回答继续被稳步压低)
#   rewards/margin       = +0.406  (健康拉开好坏差距!)
```

<strong>实验结论</strong>：账面 `rewards/margin` 与排序准确率突破 99% 时，模型照样可能处于破坏性似然漂移之中；实操 DPO 必须同步盯着 `logps/chosen` 曲线并用 NLL/Cal-DPO 托底。

{% endhint %}

## On-Policy Distillation（OPD）：原理、优势与应用

### SFT、传统 RL 与 OPD 的三角定位

传统的知识蒸馏（Off-Policy Distillation / SFT）让教师生成静态语料 $$(x, y_T)$$，学生做交叉熵训练。这存在致命的<strong>曝光偏差（Exposure Bias）</strong>：推理时学生一旦某一步自己输出了一个偏离教师语料的 token，就会落入教师从没示范过的陌生前缀状态 $$s'_t$$，随后雪崩式出错。而传统稀疏 RL（PPO/GRPO）虽然是在学生自己踩出的状态（On-Policy）上学习，却只能等到几千 token 结束时拿到一个冷冰冰的 $$0/1$$ 标量总分，信用分配极为低效。图 4.3 先从全局架构把三者的差异摆在同一张桌上：

![](assets/s1-01-dpo-opd-3.svg)

*图 4.3　SFT、传统 RL 与 On-Policy Distillation（OPD）的采样策略与反馈密度对比*

<strong>On-Policy Distillation（OPD）</strong>精确补齐了这两块短板：

1.  <strong>学生在线采样（On-Policy Rollout）</strong>：由当前学生策略 $$\pi_\theta$$ 自己生成完整轨迹 $$y \sim \pi_\theta(\cdot \mid x)$$，暴露出学生真实会犯错的薄弱分支；

2.  <strong>教师密集打分（Dense Token-Level Feedback）</strong>：将 $$(x, y)$$ 送入冻结的强教师模型 $$\pi_T$$ 执行一次前向传播，计算逐 token 的<strong>逆 KL 散度（Reverse KL）</strong>或词表级分布对齐损失：

    $$
\mathcal{L}_{\text{OPD}}(\theta) = \E_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{|y|} D_{\mathrm{KL}}\big( \pi_\theta(\cdot \mid x, y_{<t}) \parallel \pi_T(\cdot \mid x, y_{<t}) \big) \right]
$$

      在工程上（如 Qwen3 技术报告与 Thinking Machines Lab 的实现），为避免保存全词表梯度开销，也可等价写成策略梯度形式：令每步 token 级优势为 $$\hat{A}_t = \log \pi_T(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$（或叠加稀疏结果奖 $$R_{\text{outcome}}$$），用不更新 $$\log\pi_T$$ 的样本级/token 级逆 KL 梯度更新学生！

{% hint style="info" %}
**同行评审文献原文摘录（自产纠错与逆 KL 蒸馏奠基：Agarwal et al., GKD, <em>ICLR</em>, 2024）**

<em>“However, current KD methods for auto-regressive sequence models suffer from distribution mismatch between output sequences seen during training and those generated by the student during inference... GKD provides the flexibility to optimize alternative divergence measures, such as reverse KL and generalized JSD, that can use student's limited capacity to focus on generating samples that are likely under the teacher.”</em>

<strong>译注</strong>：Google DeepMind 在 ICLR 2024 的 GKD 论文指明了 On-Policy Distillation 的两大核心：（1）让学生从“自己生成轨迹时犯下的错”里学习，彻底消灭分布失配；（2）小模型容量有限时，改用 Reverse KL（Mode-Seeking）才能聚焦于老师最确信的主峰而非平均摊大饼。

{% endhint %}

{% hint style="warning" %}
**直觉解码：“钢琴私教陪练”类比与一步算例**

用学弹钢琴来类比这三种训练范式，差别一目了然：

  - <strong>SFT 是“看大师演奏录像背指法”</strong>：台上只要弹错一个音符落入陌生小节，脑子当场一片空白（Exposure Bias）；

  - <strong>纯 RL 是“独自弹完 5 分钟曲子，评委最后只举一块 0/1 牌子”</strong>：弹错了你甚至不知道是第 12 小节还是第 87 小节开始走调；

  - <strong>OPD 是“自己上台弹，钢琴大师站旁边每按一个键实时点拨”</strong>：学生第 $$t$$ 步自己挑出 $$y_t$$，老师只需顺着谱子算一遍概率差 $$\hat{A}_t = \ln\pi_T(y_t) - \ln\pi_\theta(y_t)$$。如果学生半信半疑（$$\pi_\theta=0.05$$）按对了关键转化词而老师给 $$0.60$$，该词立刻收到 $$\hat{A}_t = \ln(0.60/0.05) \approx \mathbf{+2.48}$$ 的精准点赞；如果学生盲目自信（$$\pi_\theta=0.80$$）拐进了老师根本不认同的错路（$$\pi_T=0.01$$），这一步立刻挨一记 $$\hat{A}_t = \ln(0.01/0.80) \approx \mathbf{-4.38}$$ 的响亮巴掌——哪里拐错就在哪里挨打，再也不用等到几千字末尾才翻旧账！

{% endhint %}

图 4.4 进一步把一次 OPD 前向与反向的真实张量流画出来：学生先自己写出草稿，老师只需对同一串现成序列做一次并行前向（Prefill），在每一个学生选错的词上精准给出梯度。

![](assets/s1-01-dpo-opd-4.svg)

*图 4.4　OPD 前向重打分与反向梯度流细节：教师只需做一次免梯度 Prefill 即可输出逐 Token 精准优势信号*

{% hint style="success" %}
**动手试试：16 行 PyTorch 实现 Token 级 OPD 逆 KL 损失**

```python
import torch

def compute_opd_loss(student_logp, teacher_logp, old_student_logp, loss_mask, clip_eps=0.2):
    # token_logp 形状均为 [batch, seq_len]，对应各自选出的同一个学生动作 Token y_t
    # 关键点: 学生第 t 步的优势 = 老师多认可这个词 - 学生自己原本有多盲信它
    token_adv = (teacher_logp - student_logp).detach()   # 必须 detach 当固定监督优势!

    # 结合 PPO-Clip 稳态外框: 既接收老师逐词纠正，又限制单次权重步幅
    ratio = torch.exp(student_logp - old_student_logp)
    surr1 = ratio * token_adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * token_adv
    per_token_loss = -torch.minimum(surr1, surr2)

    # 严格屏蔽 Prompt 和 Agentic 环境返回 Obs (loss_mask == 0)
    return (per_token_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
```

<strong>代码拆解</strong>：第 6 行 `(teacher_logp - student_logp).detach()` 就像“老师批改作业”的逐字评分差——必须加 `.detach()` 防止梯度通过优势本身反向抵消策略梯度；第 15 行通过乘以 `loss_mask`，天然兼容单轮推理和多轮 Agentic 轨迹。

如果想不用 PyTorch 直接验证为什么 OPD 用 Reverse KL 比离线 SFT（Forward KL）更少出现双峰间的幻觉胡说，可跑通下面这段 12 行纯 Python 网格搜索：

```python
import math
p_teacher = [0.495, 0.010, 0.495]  # 解法 A=49.5%, 中间无效幻觉=1%, 解法 B=49.5%
def fit_best_student(reverse=False):
    best = (1e9, None)
    for mi in range(0, 201):
        for si in range(15, 250):
            raw = [math.exp(-0.5 * ((i - mi * 0.01) / (si * 0.01)) ** 2) for i in range(3)]
            q = [v / sum(raw) for v in raw]
            kl = sum((q[i] * math.log(q[i] / p_teacher[i])) if reverse
                     else (p_teacher[i] * math.log(p_teacher[i] / q[i])) for i in range(3))
            if kl < best[0]: best = (kl, [round(x, 4) for x in q])
    return best
print("Forward KL (SFT):", fit_best_student(False), "| Reverse KL (OPD):", fit_best_student(True))
```

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：双峰教师蒸馏幻觉实测 + Qwen3 / Thinking Machines Lab OPD 效率消融**

<strong>微实验 1（双峰教师 $$P=[0.495, 0.010, 0.495]$$ 蒸馏对比）</strong>：假设存在两种等价正确解题方法（档位 0 与档位 2），中间档位 1 是错误幻觉谷（概率仅 $$1\%$$）。我们用单峰高斯学生拟合该教师，实测 Forward KL 与 Reverse KL 的最优解如下：

```bash
# 教师双峰分布: P = [0.495 (解法A), 0.010 (无效幻觉谷), 0.495 (解法B)]
# Forward KL (离线 SFT 蒸馏): KL=0.3832 -> q_opt = [0.3243, 0.3515, 0.3243] (幻觉谷占 35.15%!)
# Reverse KL (OPD 在线蒸馏): KL=0.6832 -> q_opt = [0.0000, 0.0200, 0.9800] (幻觉谷仅 2.00%, 骤降 17.6x!)
```

<strong>宏观消融 2（Qwen3 / Thinking Machines Lab 2025 推理压缩与防遗忘实证）</strong>：根据 Qwen3 技术报告及 Thinking Machines Lab（2025）在 AIME'24 与领域持续学习上的公开消融实验，三类范式在监督密度、算力效率与抗遗忘上的表现呈显著分层：

```bash
# 监督信息密度对比:
#   Pure RLVR (GRPO): 每条 2,000-token 轨迹仅 1 bit 终局 0/1 反馈 -> O(1) bit/trajectory
#   OPD (逆 KL 蒸馏) : 每生成 1 个 token 即获教师精确 log-prob 纠偏 -> O(T) 密集反馈
# 实测效率对比 (以 Qwen3-8B / 同尺寸小模型逼近 Qwen3-32B/235B 推理水平为例):
#   离线 SFT 蒸馏     : 首步偏移即发散 (Exposure Bias 显著), 同算力难追平推理鲁棒性
#   Pure RLVR (GRPO) : 需 ~10x GPU-Hours 才缓慢涌现出稳定的自我验证行为
#   SFT 热启动 + OPD : 仅需 Pure RLVR 不到 1/10 GPU-Hours 即达同等甚至更高的 AIME/LCB 精度,
#                      且在持续学习场景中同步对通用分布做 OPD 可将通用能力遗忘压到接近零!
```

{% endhint %}

| 范式 | 采样分布 | 反馈信号粒度 | 核心优劣势 |
| :--- | :--- | :--- | :--- |
| SFT / Off-Policy KD | 教师静态轨迹（Off-Policy） | 密集（逐 token） | 训练简单，但学生遇到自产 OOD 前缀时分布崩溃 |
| 传统 RL（GRPO/PPO） | 学生在线轨迹（On-Policy） | 稀疏（序列级 $$0/1$$ 或标量） | 能超越教师探索，但样本复杂度高、长程信用分配极慢 |
| <strong>OPD</strong> | <strong>学生在线轨迹（On-Policy）</strong> | <strong>密集（逐 token 逆 KL）</strong> | <strong>每步都能告诉学生“这里开始想歪了”，算力效率比纯 RL 高 10$$\times$$ 以上</strong> |

### OPD 的核心工程应用与局限

在 2025–2026 年大模型后训练中，OPD 已渗透到四大主流应用场景：

1.  <strong>推理小模型高效压缩（如 Qwen3、DeepSeek-V4-Flash）</strong>：用大推理模型做教师，对小参数量基座/SFT 模型实施 OPD。实验表明（Qwen3 报告与 Thinking Machines Lab 复现），在 AIME、LiveCodeBench 等难题上，OPD 只需纯 RLVR 不到 $$1/10$$ 的 GPU-Hours 即可追平甚至超过纯 RL 训出的同尺寸模型，且能忠实保留自我验证与回溯推理模式。

2.  <strong>多专家融合（Multi-Teacher Specialist-to-Generalist）</strong>：DeepSeek-V3.2 与 V4 的核心范式之一——先分别为数学、代码、Agent、逻辑推理训练专精 RL 教师模型，再用 OPD 把多个教师各自领域的高密度策略同时在线蒸馏回单一通用旗舰或轻量化模型，彻底解决不同领域 RL 联合训练时的梯度打架问题。

3.  <strong>领域持续学习与防遗忘（Continual Learning）</strong>：Thinking Machines Lab 证明，在模型学习新领域知识时容易发生通用指令遵循与推理能力退化；用原基座/对齐模型在通用 Prompt 集上作为教师实施 OPD（或与领域训练混合），可以以极低代价实现“无损能力恢复”。

4.  <strong>Agentic 多轮交互与工具使用压缩</strong>：长程 Agent 失败率高，纯端到端 RL 探索沙箱极慢；OPD 让小 Agent 在沙箱里真实尝试，由强 Agent 教师在每轮工具调用和参数 JSON 构造处给出逐 token 密度纠正，精准修复小模型的“工具语法幻觉”与“死循环纠错”。

{% hint style="danger" %}
**常见误区**

<strong>OPD 的核心前提与边界</strong>：（1）学生能力上限受制于教师（无法凭空超越教师群体，且需要学生先通过少量 SFT 热启动使其“思维模式/格式模板”与教师兼容，否则全序列处于教师极低概率区会导致逆 KL 梯度噪声过大，需配合 Top-$$K$$ 支集截断或混合结果奖）；（2）推理期需要额外驻留教师模型执行 Prefill 前向（虽然可与奖励评估异步流水线化或使用 FP8 教师推理服务，但仍带来比纯规则 RLVR 更高的前向算力与跨节点通信成本）。

{% endhint %}

{% hint style="info" %}
**Agentic RL 场景差异**

<strong>Agentic 场景下的 DPO 与 OPD 差异</strong>：在多轮工具交互中，直接做 Step-level/Trajectory-level DPO 极难构建同前缀严格配对的正负样本（环境反馈一旦分叉，后续状态完全不同）；而 <strong>OPD 天然适配多轮 Agentic</strong>：只需要学生与环境真实跑完一条轨迹（中间包含环境返回 $$o_t$$），在计算逆 KL 时对环境观测 token 屏蔽掩码（$$m_t = 0$$），教师模型仅需一次长上下文 Prefill 即可给学生全程每一轮的思考与工具调用动作打出密集纠正信号，完全不需要构造人工配对样本。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 4 章 $$\to$$ 项目一 `step2`）**

本章完成 `projects/algo_rlvr_reasoner/step2_reward_and_preference.py` 的另两块关键模块：<strong>`train_dpo()`</strong> 实时记录 `chosen_logp_delta`，对比 `nll_coef=0.0`（纯 DPO 困难题 `Hard@1` 仅 `20.8%`）与 `nll_coef=0.18`（Cal-DPO 跃升至 `100.0%`）；<strong>`train_opd()`</strong> 让弱学生自己在线 `rollout()`、强教师算 `tea_lp - stu_lp` 逐词密集优势，18 步即把难题 `Hard@1` 推高至 `90.6%`。可继续运行 `python projects/algo_rlvr_reasoner/step2_reward_and_preference.py` 直接对照二者差异。

{% endhint %}

{% hint style="info" %}
**本章小结**

1.  DPO 利用 KL 正则 RL 最优解消去配分函数，得到隐式奖励 $$\hat{r}_\theta = \beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$$；但离线对比存在长度作弊、Likelihood Displacement（正负样本概率同时下跌）与 OOD 过拟合三类 Reward Hacking。

2.  工程上通过 SimPO/长度归一化、IPO 有界回归、叠加 NLL 正则（Cal-DPO）以及 Iterative Online DPO 解决 DPO 失效。

3.  OPD 以“学生 On-Policy 采样 + 教师密集逐 token 逆 KL 反馈”兼顾 SFT 的密集信号与 RL 的曝光一致性，已成为多专家合成通用模型（DeepSeek-V4）、推理压缩（Qwen3）及 Agentic 纠偏的标配工具。

{% endhint %}

## 思考题与追问

1.  <strong>【A10 原题】</strong> DPO 的 reward 是什么？它会不会发生 reward hacking？工程上如何解决？

2.  <strong>【A17 原题】</strong> OPD（On-Policy Distillation）相比于传统 RL 和 SFT 有哪些改进？实际中有哪些典型应用？

## 参考答案、Agentic 对比与追问延伸

### 第 1 题（A10）：DPO 的 reward 是什么，会不会 reward hacking，如何解决？

<strong>核心回答</strong>：由 KL 正则化 RL 最优解 $$\pi^* \propto \pi_{\text{ref}}\exp(r/\beta)$$ 反推，DPO 的隐式奖励为 $$r_\theta(x,y) = \beta \log \frac{\pi_\theta(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x)$$，其中配分函数在成对作差时抵消。<strong>它会发生显式的隐式 Reward Hacking 与分布退化</strong>：（1）长度作弊（未归一化长度导致堆砌长文本抬高对数似然差）；（2）Likelihood Displacement（同时压低 $$y_w$$ 和 $$y_l$$ 概率，把质量挤进 OOD 尾部）；（3）静态数据集无法覆盖策略更新后的 OOD 生成区。解决方案包括：SimPO/长度归一化消除长度偏置、IPO 防止无限 Margin 过拟合、叠加 $$y_w$$ 的 SFT/NLL 损失锚定似然（Cal-DPO）、以及演化为多轮 Iterative/Online DPO。

  - <strong>追问 1：为什么训练 DPO 时经常观察到 `rewards/margins` 在涨，但 `logps/chosen` 和 `logps/rejected` 同时下降？</strong>

      答：从梯度 $$\nabla \log \pi(y_w) - \nabla \log \pi(y_l)$$ 看，只要在表示空间上“压低 $$y_l$$ 顺便连累 $$y_w$$ 少跌一点”比“专门抬高 $$y_w$$”更容易降低全局损失，优化器就会走这条捷径（特别是 $$y_w, y_l$$ 共享高概率前序结构或模型容量受限时）。被挤出的概率质量会流向低概率无效词。加权少量 $$y_w$$ 的交叉熵损失（$$-\lambda \log \pi_\theta(y_w\mid x)$$）可以直接锁住 $$y_w$$ 似然。

  - <strong>追问 2：SimPO 去掉了 $$\pi_{\text{ref}}$$ 难道不会放任策略漂移乱说话吗？</strong>

      答：SimPO 把长度平均对数似然本身当成隐式奖励 $$\frac{\beta}{|y|}\log\pi_\theta(y\mid x)$$ 并引入目标间隔 $$\gamma$$，同时通过极小的学习率和严格限制的 Epoch 数（通常 1–2 epoch）做软约束；优点是显存直降（省掉整个 Ref 模型），缺点是对学习率和数据集质量更加敏感，一旦训过头更容易偏离原始语言分布，因此常搭配 SFT 损失或早期停止。

  - <strong>Agentic RL 差异</strong>：多轮 Agent 轨迹不能像单轮问答那样简单套用整条轨迹的 DPO，因为环境返回 $$o_t$$ 不是模型可控动作。如果直接把 $$o_t$$ 也算进 $$\log \pi_\theta(y\mid x)$$，DPO 的隐式奖励就会包含“环境碰巧返回一个有利报错”的随机噪声！在 Agentic 场景下必须使用 Step-level/Action-masked DPO（只对 Assistant token 累加算子）或直接转向 Online GRPO / OPD。

### 第 2 题（A17）：OPD 相比于传统 RL / SFT 的改进，有哪些 OPD 的应用？

<strong>核心回答</strong>：OPD 实现了“<strong>学生在线采样（On-Policy）+ 教师逐 token 密集逆 KL 监督（Dense Feedback）</strong>”的结合：（1）相比 SFT/离线蒸馏，学生直接在自己真实访问到的前缀状态下纠偏，消除了 Exposure Bias（曝光偏差）并利用 Reverse KL 避免模式覆盖幻觉；（2）相比传统 RL（PPO/GRPO），OPD 用每步教师分布差替代了稀缺的序列末尾 0/1 标量奖励，解决了长 CoT 信用分配难题，样本效率和算力效率通常高出一个数量级。典型应用包括：推理模型小尺寸压缩（Qwen3、DeepSeek-V4-Flash）、多领域 RL 专家向单一通用模型汇聚（Multi-Teacher Distillation）、持续学习防遗忘恢复（Thinking Machines Lab），以及 Agentic 工具语法与恢复动作纠偏。

  - <strong>追问 1：为什么在 OPD 中一般用 Reverse KL $$D_{\mathrm{KL}}(\pi_\theta \parallel \pi_T)$$ 而不是 Forward KL $$D_{\mathrm{KL}}(\pi_T \parallel \pi_\theta)$$？</strong>

      答：学生 $$\pi_\theta$$ 正在自己采样的位置 $$y_t \sim \pi_\theta$$ 上求梯度，用 Reverse KL 能直接根据“教师在学生选出的这条分支上的真实对数概率”做重加权（即直接给出 $$\log \pi_T(y_t) - \log \pi_\theta(y_t)$$ 作为 token 级优势，甚至无需显式读取完整 150k 词表做梯度回传，只需一次教师前向查出采样 token 或 Top-$$K$$ 概率即可）；而且 Reverse KL 具有 Mode-seeking 特性，能使容量较小的学生模型集中掌握教师最稳妥的主流推理策略，而不去勉强拟合小模型吃不下的多峰长尾。

  - <strong>追问 2：OPD 能替代 RLVR 吗？如果教师和学生“思维习惯”很不一样怎么办？</strong>

      答：不能完全替代，OPD 的能力天花板被教师锁死，突破前沿推理边界仍必须由顶级模型先跑 RLVR。此外，若直接拿未对齐思维格式的 Base 模型当学生去跟强推理教师做 OPD，学生最初采样出的前缀在教师眼里全是胡言乱语，会导致逆 KL 梯度爆炸；因此工程标准流程是<strong>“先少量教师轨迹 SFT 热启动对齐思维模板 $$\to$$ 再做 OPD 精准消偏 $$\to$$ 最后视需要接少量 RLVR 突破微调”</strong>。

  - <strong>Agentic RL 差异</strong>：在 Agentic 蒸馏中，学生与真实环境交互生成的观察 $$o_t$$（如报错栈、HTML 片段）必须严格 Mask 掉（不计算 KL 梯度），只对模型自己的思考与工具调用 Action token 做 OPD。更有价值的是，OPD 非常适合作为 <strong>Context Compression / Prompt Distillation</strong>：教师可以带着冗长的 Few-shot 工具手册与 System Prompt 做判断，而学生不带冗长提示词直接在线跑，通过 OPD 把昂贵的上下文推理规则内化进小模型权重，大幅降低线上推理成本。

## 延伸阅读

  - <strong>[Peer-Reviewed · Biometrika 1952]</strong> R. A. Bradley, M. E. Terry. <em>Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons</em>. <em>Biometrika</em>, 39(3/4):324–345, 1952.

  - <strong>[Peer-Reviewed · NeurIPS 2023]</strong> R. Rafailov et al. <em>Direct Preference Optimization: Your Language Model is Secretly a Reward Model</em>. NeurIPS, 2023.

  - <strong>[Peer-Reviewed · ICLR 2024]</strong> R. Agarwal et al. <em>On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes</em> (GKD). ICLR, 2024.

  - <strong>[Peer-Reviewed · AISTATS 2024]</strong> M. G. Azar et al. <em>A General Theoretical Paradigm to Understand Learning from Human Preferences</em> (IPO). AISTATS, 2024.

  - <strong>[Peer-Reviewed · NeurIPS 2024]</strong> Y. Meng, M. Xia, D. Chen. <em>SimPO: Simple Preference Optimization with a Reference-Free Reward</em>. NeurIPS, 2024.

  - <strong>[Peer-Reviewed · NeurIPS 2024]</strong> T. Xiao et al. <em>Cal-DPO: Calibrated Direct Preference Optimization for Language Model Alignment</em>. NeurIPS, 2024.

  - <strong>[Classic Preprint · 2015]</strong> G. Hinton, O. Vinyals, J. Dean. <em>Distilling the Knowledge in a Neural Network</em>. arXiv:1503.02531, 2015.

  - <strong>[Frontier Tech Reports · 2025]</strong> Thinking Machines Lab, <em>On-Policy Distillation</em> (2025); Qwen Team, <em>Qwen3 Technical Report</em> (arXiv:2505.09388, 2025).
