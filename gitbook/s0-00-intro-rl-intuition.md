# 从“背课本”到“做题开窍”：大模型强化学习全景直觉

{% hint style="info" %}
**本课目标**

  - 用零高深公式的方式建立 <strong>Pretraining $$\to$$ SFT $$\to$$ RLVR / RLHF $$\to$$ Agentic RL</strong> 四重训练演进的完整画面；

  - 把强化学习最唬人的黑话（策略 $$\pi_\theta$$、轨迹 $$\tau$$、奖励 $$R$$、优势 $$\hat{A}$$、Baseline、KL 安全绳）一次性翻译成每个人都能秒懂的“人话”；

  - 通过一道具体口算题 `17 * 24`，手算走完一整轮强化学习更新，看清“算法”与“Infra 系统”各自卡在整个闭环的哪个节点上。

{% endhint %}

如果你以前只接触过预训练（Pretraining）或监督微调（SFT），第一次翻开大模型强化学习（LLM RL）的论文，很可能会被满屏的 $$D_{\mathrm{KL}}$$、$$\rho_t$$、$$\hat{A}_t$$、Importance Sampling 和 Batch Invariance 吓退。其实拨开这些希腊字母，大模型做 RL 的核心直觉甚至比训练一个神经网络分类器还要朴素。

## 为什么读了万卷书、抄了标准答案，大模型还需要强化学习？

想象你在培养一名准备参加竞赛的学生，他一共经历了四个学习阶段（图 1.1）：

![](assets/s0-00-intro-rl-intuition-1.svg)

*图 1.1　大语言模型从“会背书”到“真会做题、会用工具”的四重演进图谱*

1.  <strong>第一阶段（Pretraining，通读教材）</strong>：模型把互联网上几万亿字的书籍、百科、开源代码全部吞进去，唯一任务是“给定上文，猜下一个词”。这一步让模型变成一个词汇量惊人、博古通今的“超级接龙大师”，但它并不知道你真正想让它怎么老老实实回答问题；

2.  <strong>第二阶段（SFT，临摹标准答案）</strong>：人类教官整理了几十万份《标准问答集》，手把手告诉模型：“别人问数学题时，应该这样一字不差地写解题步骤。”SFT 见效极快，却有一个天生的硬伤——<strong>背书式模仿（Exposure Bias）</strong>。只要考题比课本绕了一点弯，模型稍微偏离了“标准答案第一句”的节奏，后面全凭记忆瞎接，而且绝不会意识到自己算错了；

3.  <strong>第三阶段（RL，刷题对抗与开窍）</strong>：这次不再发标准解题步骤，而是只发题目和一个<strong>裁判（Verifier / Reward Model）</strong>。模型自己去蒙、自己去推，写完一整张草稿再交卷。如果结果对了，系统表扬它这次的用词思路；如果算错了，系统压低它这条错路子的倾向。神奇的事情就在几百万次试错后发生了：模型为了拿到更高通过率，竟自发学会了<strong>“等等，这里算完最好代回去验算一下”</strong>、<strong>“这条辅助线走不通，换另一条路”</strong>——这些思考习惯往往比人类老师手写的标准答案更加灵活老道；

4.  <strong>第四阶段（Agentic RL，实操修 Bug）</strong>：更进一步，如果任务不是纯纸面做题，而是“帮我修好这个 GitHub 仓库的 Bug”，模型每写完一段话就要真去调 Bash 命令、看编译器冷冰冰的报错信息，再根据环境的新反馈决定下一步怎么改。这就是全书处处对比的 <strong>Agentic RL</strong>。

{% hint style="warning" %}
**直觉解码：SFT 和 RL 到底差在哪？**

用一句话概括两者的区别：

  - <strong>SFT 是“照着红字描红”</strong>——老师写好每一个字，你必须第 1 步写 A、第 2 步写 B，不敢越雷池半步；

  - <strong>RL 是“拿着答案校验器自己打草稿”</strong>——不管你用代数法、几何法还是列举法，甚至中途走歪了一小步又发现“哎不对，重写！”，只要最终算对了，你的正确直觉就会被强化。

正因为 SFT 只能复制别人思考过的路，而 RL 奖励模型自己去搜出对的路，现代强推理大模型才会把越来越多的算力从 SFT 搬向 RL。

{% endhint %}

## 黑话翻译机：LLM RL 其实只有这五个零件

传统强化学习（比如教机器人走路、玩 Atari 游戏）发展出了不少学术名词；当研究者把这套框架搬到大语言模型上时，名字虽然沿用了下来，在代码里的物理实体却意外地简单（表 1.1）：

**表 1.1　RL 学术黑话与大模型代码现实的一一对应翻译表**

| RL 术语 | 数学记号 | 在大模型代码里的真实身份（人话） |
| :--- | :--- | :--- |
| <strong>策略（Policy）</strong> | $$\pi_\theta(y_t \mid s_t)$$ | <strong>就是正在训练的这个大模型本身！</strong>给定上文，它在最后一个 Linear + Softmax 层输出的下一词概率分布 |
| <strong>状态（State）</strong> | $$s_t = (x, y_{<t})$$ | <strong>此时此刻上下文窗口里的全部字</strong>（题目 $$x$$ + 已经吐出来的前面 $$t-1$$ 个字；Agent 里还含环境报错） |
| <strong>动作（Action）</strong> | $$a_t = y_t$$ | <strong>下一步从 15 万个词表里挑出哪一个 Token</strong>（比如挑中了 `"408"` 或 `"Wait"`） |
| <strong>轨迹（Trajectory）</strong> | $$\tau = (x, y_1, \dots, y_T)$$ | <strong>一次完整的 Rollout 对话记录</strong>：从发出去的问题到模型吐出结束符 `<EOS>` 的整篇回答 |
| <strong>奖励与优势</strong> | $$R(\tau)$$ 与 $$\hat{A}_t$$ | $$R$$ 是裁判给这篇回答的总分（如对=1，错=0）；$$\hat{A}$$ 则是<strong>“这篇回答比平均水平高出多少”</strong>的点赞/拉踩力度 |

你看，根本没有神秘莫测的“机械臂控制方程”：在大模型里，<strong>Rollout（采样）就是调用 vLLM/SGLang 让模型批量答题</strong>；<strong>Reward 就是写段 Python 规则比对答案或跑一遍单元测试</strong>；<strong>更新策略就是把做对的题里的每个字概率调大一点，把做错的题里的字概率调小一点</strong>！

## 手算一遍：一轮最朴素的 LLM RL 训练究竟在算什么？

为了让你彻底不怕后面的各种公式，我们先不用任何微积分符号，手动模拟一轮针对题目 `"17 * 24 = ?"`（提示词 $$x$$，正确答案 `408`）的 <strong>GRPO</strong> 训练。

### 第一步：同题画四份草稿（Group Rollout）

现在我们把同一道题复制 $$G=4$$ 份发给推理引擎（开一点温度系数 `temp=1.0` 让模型敢于尝试不同思路），得到 4 份答案并送给数学验证器打分：

  - <strong>草稿 1</strong>：`"17*20=340, 17*4=68, 340+68=408"` $$\implies$$ 答对了！奖励 $$R_1 = \mathbf{1}$$；

  - <strong>草稿 2</strong>：`"17*24=418"` $$\implies$$ 算错了！奖励 $$R_2 = \mathbf{0}$$；

  - <strong>草稿 3</strong>：`"20*24-3*24=480-72=408"` $$\implies$$ 用巧算也答对了！奖励 $$R_3 = \mathbf{1}$$；

  - <strong>草稿 4</strong>：`"10*24+7*20=380"` $$\implies$$ 漏算了个位，奖励 $$R_4 = \mathbf{0}$$。

### 第二步：算出“点赞/拉踩力度”（Advantage）

光看 $$R \in \{0, 1\}$$ 似乎还行，但如果另一道题只有格式分 $$+0.2$$ 和完全做对分 $$+1.0$$ 呢？要是直接拿 $$R > 0$$ 去乘概率梯度，模型做错了只拿了格式分 $$+0.2$$ 竟然也会被<strong>正向表扬</strong>！所以必须先算这 4 份草稿的平均水平 $$\bar{R}$$：

$$
\bar{R} = \frac{1 + 0 + 1 + 0}{4} = 0.5
$$

用每一份的分数减去平均分 $$\bar{R}$$（即减去 <strong>Baseline</strong>），就得到了最直观的相对好坏（Advantage）：

| 草稿 | 原始分 $$R_i$$ | 相对优势 $$A_i = R_i - \bar{R}$$ | 对模型参数的影响方向 |
| :--- | :--- | :--- | :--- |
| 草稿 1（拆十位个位） | $$1$$ | $$+0.5$$ | <strong>表扬！</strong>提高这里面每个字出现的概率 |
| 草稿 2（瞎猜 418） | $$0$$ | $$-0.5$$ | <strong>批评！</strong>压低把 17 乘 24 猜成 418 的倾向 |
| 草稿 3（凑整巧算） | $$1$$ | $$+0.5$$ | <strong>表扬！</strong>模型学会：凑整减去尾数也算得通 |
| 草稿 4（算漏一步） | $$0$$ | $$-0.5$$ | <strong>批评！</strong>抑制半途算漏 7*4 的错误习惯 |

### 第三步：为什么不能直接把对的答案猛调到 100%？（引出 Clip 与 KL）

新手最常问：既然草稿 1 和草稿 3 对了，那我直接像 SFT 一样猛调参数让它们的概率变成 $$1.0$$ 不行吗？<strong>绝对不行！</strong>至少有三个致命后果：

1.  <strong>瞎猫蒙对会带偏全盘</strong>：万一草稿 3 中间某一步写了一个奇怪的乱码词后恰好歪打正着凑出了 `408`，直接猛拉概率会让模型明天碰到所有题都开始背那个奇怪乱码词；

2.  <strong>熵坍缩（模式单一化）</strong>：如果你只死命放大草稿 1 的概率，草稿 3 甚至未来第 5 种更优雅的解题思路概率就会被挤到 $$0$$，模型变得只会背一种死板做法，失去举一反三的潜力；

3.  <strong>语言崩溃</strong>：如果忘了套一根连着初始好学生模型 $$\pi_{\text{ref}}$$ 的“安全绳”（即 <strong>KL 散度约束</strong>），模型会迅速发现：“原来只要用机器火星文乱写一堆数字再塞个 408 也能拿 1 分”，很快退化成连人话都不会说的做题机器！

于是工业界才发明了 <strong>PPO Clip</strong>（把单次概率变化比率 $$r_t$$ 限制在 $$[0.8, 1.2]$$ 的安全栏杆里）以及各式各样的后继算法。

### 把全书放到一张闭环图里：算法和 Infra 到底分别管哪一段？

图 1.2 画出了真实 GPU 集群上 LLM RL 训练每一分钟都在循环运转的 6 步流水线。读懂了这张图，后面 14 章你都能立刻对号入座！

![](assets/s0-00-intro-rl-intuition-2.svg)

*图 1.2　LLM RL 端到端闭环架构全景：上半圈主要是推理引擎与沙盒调度（Infra），下半圈是损失设计（算法）与分布式反传*

{% hint style="success" %}
**动手试试：25 行 PyTorch 代码跑通你的第一个策略梯度（带 Baseline + 裁剪）**

哪怕手头没有 8 张 H100，你也可以在笔记本电脑 CPU 上跑下面这 25 行代码。我们让一个 4 选 1 的极简策略学会选出唯一能拿满分 `R=1` 的选项（比如第 2 个选项）：

```python
import torch
import torch.nn.functional as F

torch.manual_seed(42)
logits = torch.zeros(4, requires_grad=True)  # 初始均匀分布: 每个选项概率 25%
ref_probs = torch.full((4,), 0.25)           # 参考模型安全绳
rewards_table = torch.tensor([0.0, 0.0, 1.0, 0.0])  # 只有下标 2 是正确答案!
optimizer = torch.optim.Adam([logits], lr=0.1)

for step in range(40):
    probs = F.softmax(logits, dim=-1)
    idx = torch.multinomial(probs, num_samples=8, replacement=True)  # Rollout G=8 次
    r = rewards_table[idx]
    adv = r - r.mean()                       # 核心一步: 减去组平均 Baseline!

    old_logp = F.log_softmax(logits.detach(), dim=-1)[idx]
    new_logp = F.log_softmax(logits, dim=-1)[idx]
    ratio = torch.exp(new_logp - old_logp)   # 重要性采样比率 r_t

    # PPO Clip 目标 + 微弱 KL 正则
    pg_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
    kl = (probs * (torch.log(probs + 1e-8) - torch.log(ref_probs))).sum()
    loss = pg_loss + 0.02 * kl

    optimizer.zero_grad(); loss.backward(); optimizer.step()

print("训练后各选项概率:", F.softmax(logits, dim=-1).detach().round(decimals=3))
# 你会亲眼看到下标 2 的概率平稳爬升到 0.9+，而不是粗暴炸掉!
```

{% endhint %}

## 带着问题往下读：全书学习路线预览

弄懂上面那幅 6 步闭环后，你自然而然会冒出几个极好的工程疑问——而这恰恰就是后面每一章要为你揭开的谜底：

  - <strong>第 2–3 章（数学基石与奖励探索）</strong>：刚刚代码里那句 `torch.exp(new_logp - old_logp)` 和 `kl` 到底从哪来的？没有标准答案的写作题和代码沙盒 Agent 该怎样设计不被钻空子的 Reward？

  - <strong>第 4 章（DPO 与在线策略蒸馏）</strong>：如果连 GPU 采样 Rollout 都觉得贵，能不能直接拿现成的“好/坏回答对”离线对齐（DPO）？如果已经有个更聪明的老师模型，怎样用“学生自己做草稿、老师逐字批改”（OPD）实现 $$10\times$$ 提速？

  - <strong>第 5–6 章（PPO / GRPO 与八大新算法）</strong>：把 Critic 砍掉之后，GRPO 的 `/std` 为什么反而会“错杀送分题笔误”？为什么后面短短两年又涌现出 Dr.GRPO、DAPO、GSPO、CISPO、SAPO、DPPO、MaxRL、SimKO 这么多新名字？

  - <strong>第 7–8 章（MoE 训推不一致与边界 Scaling）</strong>：为什么一模一样的算法放到 DeepSeek 这种 671B 稀疏 MoE 大模型上突然就炸成乱码？RL 到底只是在“把原本会的题变稳”，还是真能把模型“推向从没解出过的新边界”？

  - <strong>第 9–15 章（分布式与异步 Infra 全景）</strong>：8 张 80GB 显卡为啥塞不下一个 72B 训练？为什么锁死了 `temperature=0`，相同的问题换个并发 Batch Size 居然吐出不同的词？98 张卡干等 2 张卡的“长尾气泡”怎么靠 AReaL 和 `slime` 的异步流水线彻底消灭？

{% hint style="info" %}
**本章小结**

1.  <strong>四阶段各司其职</strong>：Pretraining 灌知识与说话能力，SFT 教基础问答格式，RLVR/RLHF 靠试错奖惩激发自省搜索，Agentic RL 在真实工具环境里学会排错恢复。

2.  <strong>LLM RL 并不神秘</strong>：策略 $$\pi_\theta$$ 就是模型输出的词表概率分布，Rollout 就是批量推理，Advantage 就是“比组内平均好多少”，更新就是安全受控地拧动好/坏答案对应词元的概率旋钮。

3.  <strong>算法与系统一体两面</strong>：后面所有看似繁复的剪裁公式、KL 估计算子和异步框架，本质上都在解决同一件事——如何在少算力浪费、不翻车崩盘的前提下，稳稳地把模型越练越聪明。

{% endhint %}

## 思考题与自测

1.  在“17 * 24”的 4 份草稿例子中，如果 4 份草稿全部算对（$$R=[1, 1, 1, 1]$$）或全部算错（$$R=[0, 0, 0, 0]$$），请问这一步算出来的组内相对优势 $$A_i = R_i - \bar{R}$$ 是多少？这对 GPU 算力意味着什么？

2.  为什么在做数学或代码 RL 之前，工业界通常还是会先做一点点“冷启动 SFT（Cold-Start SFT）”？直接拿完全没微调过的基座模型去刷题可能会发生什么？

## 参考答案

1.  <strong>全对或全错组的优势为零</strong>：无论全对还是全错，每份草稿的 $$R_i$$ 都恰好等于组平均 $$\bar{R}$$，因此 $$A_i = 0$$，策略梯度全部为 $$0$$——相当于这 4 次昂贵的 GPU 生成彻底白跑了！这也正是第 6 章将介绍的 <strong>DAPO Dynamic Sampling（动态采样过滤）</strong>和第 13 章 <strong>APRIL 过采样</strong>诞生的直接动机。

2.  <strong>冷启动 SFT 的护航作用</strong>：未经任何指令微调的基座模型还习惯像背文章一样“续写题目”或用错格式（比如根本不按要求写 `\boxed{...}`），导致前几千次采样通过率几乎是 $$0\%$$，根本收不到哪怕一条正奖励（遭遇“冷启动稀疏奖励死亡谷”）。先喂几千条高质量样例对齐基本思考与作答格式，就像先教学生看懂答题卡怎么填涂，能大幅缩短 RL 摸索起步时间。

## 延伸阅读

  - A. Karpathy. <em>Deep Dive into LLMs like ChatGPT</em> (Post-Training / RL Intuition). 2025.

  - DeepSeek-AI. <em>DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning</em>. arXiv:2501.12948, 2025.
