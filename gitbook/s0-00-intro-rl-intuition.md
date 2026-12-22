# 从 SFT 到 Agentic RL：大模型训练概念与闭环全景

{% hint style="info" %}
**本课目标**

  - 从零看清 <strong>Pretraining $$\to$$ SFT $$\to$$ RLHF / RLVR $$\to$$ Agentic RL</strong> 每一步的数据长什么样、Loss 算在哪里、解决前一步什么痛点，以及哪些是 30 年前的经典概念、哪些是 2025–2026 的最新突破；

  - 彻底搞懂初学者最容易卡壳的四个核心工程概念：<strong>SFT 掩码训练</strong>、<strong>RLHF（Reward Model 两步法）</strong>、<strong>Rollout（采样与存概率）</strong>以及 <strong>Agentic RL（多轮工具交互与 `loss_mask`）</strong>；

  - 手算一道题并跑通 25 行 PyTorch 代码，亲眼看到“算法公式”与“Infra 系统”各自卡在 6 步闭环的哪个位置。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基石 · 1992]</strong> REINFORCE 策略梯度与 Baseline 减方差（Williams 1992）——现代所有 GRPO/PPO 算法的老祖宗；

  - <strong>[现代对齐起点 · 2017–2022]</strong> PPO（Schulman 2017）与两阶段 RLHF（Christiano 2017 / InstructGPT 2022）——确立了 Reward Model 与 KL 安全绳范式；

  - <strong>[LLM SFT 规范 · 2021–2023]</strong> Prompt Masking（`ignore_index=-100`）监督微调与对话模版标准；

  - <strong>[前沿新概念 · 2024–2026]</strong> GRPO 去 Critic（DeepSeekMath 2024.02）、RLVR 可验证推理（DeepSeek-R1 2025.01）与多轮工具沙盒 Agentic RL（2025–2026 主战场）。

{% endhint %}

如果你以前只听说过微调（SFT），甚至完全没有接触过强化学习，直接去看大模型强化学习（LLM RL）的论文，很可能会被一堆陌生名词迎头砸懵：<strong>SFT 到底是怎么训的？RLHF 和最近火热的推理 RL（RLVR）有啥区别？工程师嘴里天天挂着的 Rollout 到底和普通推理（Inference）有啥不同？Agentic RL 又是怎么“用工具试错”的？哪些技术早在三十年前就定了型，哪些又是最近一两年才冒出来的新玩法？</strong>

这一章我们坚持<strong>“以图带路 $$\to$$ 拆解可运行代码 $$\to$$ 实验对比说话”</strong>的三步法，用看得见的时间线、数据格式与真实终端对照结果，把这些基石概念一次性讲透。图 1.1 先给出全书核心概念的新旧演进地图，帮你在脑中建立坐标系。

![](assets/s0-00-intro-rl-intuition-1.svg)

*图 1.1　全书技术演进时间轴（1992–2026）：区分三十年前的经典基石概念与近两年的前沿工程突破*

## 起点：从“通读杂书”到 SFT，再到 RLHF 与推理强化

有了上面这张时间地图，再看培养大语言模型的五个递进阶段就会格外清晰（图 1.2）：

![](assets/s0-00-intro-rl-intuition-2.svg)

*图 1.2　大语言模型训练五阶段全景图：为什么我们不能只停留在 SFT，而要一路走向 RLHF、RLVR 与 Agentic RL*

下面我们依次把最核心、最容易混淆的四个概念拆开来看代码和数据。

### 什么是 SFT（监督微调）？数据长什么样，代码怎么写？

刚经过预训练（Pretraining）的基座模型只会“续写文章”——你问它“`17 * 24 等于多少？`”，它可能继续帮你往下编第二道题“`18 * 25 等于多少？`”，因为它以为自己在续写一份数学试卷。

<strong>SFT（Supervised Fine-Tuning，监督微调）</strong>的目的非常单纯：<strong>把模型从“续写接龙器”改造成“老实回答问题的助手”</strong>。训练数据的格式就是一份人工写好标准答案的问答集：

> `Prompt (问题): "请计算 17 * 24，并给出简短步骤。"`
>
> `Response (标准答案): "17*20=340，17*4=68，相加得 408。"`

在代码里，我们会把 Prompt 和 Response 拼成一串 Token 送进大模型，让模型预测每个位置的下一个词。但有一个<strong>新手必踩的大细节：我们只想教模型背熟“怎么回答”，绝不想浪费力气教它背诵“问题本身”！</strong>因此在 PyTorch 里，会把 Prompt 部分的标签统一设为 `-100`（PyTorch 交叉熵的默认忽略值 `ignore_index=-100`）：

```python
import torch, torch.nn.functional as F

# 假设拼接后的序列共 6 个 Token: 前 2 个是问题(Prompt), 后 4 个是标准答案(Response)
input_ids = torch.tensor([[101, 102,  201, 202, 203, 2]])   # 2 是 <EOS> 结束符
labels    = torch.tensor([[-100, -100, 201, 202, 203, 2]]) # Prompt 位置全部标 -100!

logits = model(input_ids).logits          # 形状 [batch=1, seq=6, vocab_size]
# 自回归错位对齐: 用第 t 步的输出 logits[:, :-1] 去预测第 t+1 步的 labels[:, 1:]
shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
shift_labels = labels[:, 1:].reshape(-1)
sft_loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
```

{% hint style="warning" %}
**直觉解码：SFT 代码逐行拆解 + 为什么只靠 SFT 不够？**

1.  <strong>逐行看代码</strong>：第 4 行 `labels` 里前两个 `-100` 是“掩码”，第 9 行 `ignore_index=-100` 告诉损失函数只对后 4 个标准答案 Token 求平均交叉熵；第 7 行 `[:, :-1]` 错位切片是因为语言模型永远是在第 $$t$$ 格猜第 $$t+1$$ 格的词。

2.  <strong>为什么 SFT 天生有瓶颈？（模仿死记 vs 考场应变）</strong>：SFT 本质是<strong>“照红字描红”</strong>——只要第 1 步标准答案写 `"17*20"`，它就死记第一步必须吐出 `"17*20"`。万一考场遇到新题它稍微写了另一条路（比如先拆 `20*24`），它脱离了平时背过的标准轨迹，后面每一步都会因为没见过自己写的上文而越偏越远（学术上叫<strong>曝光偏差 Exposure Bias</strong>）；更重要的是，SFT 阶段没有“对错裁判”，模型自己犯错时永远不会喊停重算。

{% endhint %}

### 什么是 RLHF？为什么它比 SFT 多一个“打分裁判模型”？

很多场景（比如写周报、润色邮件、拒绝危险请求）根本<strong>没有唯一的“标准答案”</strong>——人工没法像背数学口诀那样只写死一份正确答案。那怎么办？OpenAI 等团队在 ChatGPT 早期推广了一套经典办法：<strong>RLHF（Reinforcement Learning from Human Feedback，基于人类反馈的强化学习）</strong>。

它的核心思路就像“美术比赛评分”——比起让老师自己动手画 10 万幅标准画，让老师从模型画的 A、B 两幅里挑出“哪幅更好看”要容易 10 倍！于是 RLHF 拆成了图 1.3 中的清晰两阶段：

![](assets/s0-00-intro-rl-intuition-3.svg)

*图 1.3　经典 RLHF 两段式全景：人类不直接手写标准答案，而是先标注偏好的好坏对训练出奖励模型 RM，再由 RM 作为自动裁判驱动 RL 训练*

看看<strong>奖励模型（Reward Model, RM）</strong>在代码里是怎么训出来的：其实它就是在 SFT 模型顶部把词表分类头换成了一个只输出 1 个标量实数的线性层 `score_head = nn.Linear(hidden_dim, 1)`！

```python
import torch.nn.functional as F

# x 为同一个问题；y_w 是人类更喜欢的回答，y_l 是人类较不喜欢的回答
score_chosen   = reward_model(x, y_w)  # 标量分数 r(x, y_w)，形状 [batch]
score_rejected = reward_model(x, y_l)  # 标量分数 r(x, y_l)，形状 [batch]

# Bradley-Terry 成对排序损失: 希望好回答的分数严格高于坏回答 (等价于二分类交叉熵)
rm_loss = -F.logsigmoid(score_chosen - score_rejected).mean()
```

{% hint style="info" %}
**同行评审文献原文摘录（RLHF 两阶段范式：Ouyang et al., NeurIPS 2022）**

<em>“We collect a dataset of comparisons between model outputs, where labelers indicate which output they prefer... We fine-tune the supervised policy to optimize this reward using the PPO algorithm.”</em>

<strong>译注</strong>：我们在模型生成的多组回答上收集“哪条更好”的人类偏好友好度排序，训练出奖励模型，再用 PPO 强化学习去优化监督微调后的策略（2022 年确立了现代大模型 RLHF 对齐工业范式）。

{% endhint %}

<strong>那什么又是 RLVR 呢？</strong>近两年（2024–2025）DeepSeek-R1、OpenAI o1 等强推理模型证明了一件事：如果是<strong>数学题、代码题、单元测试</strong>，答案的对错本来就能用 Python 脚本或编译器 $$100\%$$ 客观验证（叫做 <strong>RLVR, Reinforcement Learning with Verifiable Rewards</strong>），<strong>根本不需要人类标注、也不需要专门训一个容易被骗的神经网络 RM</strong>——直接拿验证脚本当裁判即可！这一范式传承了 2017 年 AlphaGo Zero 用“纯规则胜负”击败人类经验的思路，并于 2025 年在发表于 <em>Nature</em> 的 DeepSeek-R1 论文中在大语言模型上获得全面验证。

{% hint style="info" %}
**同行评审文献原文摘录（纯 RL 超越人类样本：Silver et al., <em>Nature</em>, 2017；DeepSeek-AI, <em>Nature</em>, 2025）**

<em>“Here we introduce an algorithm based solely on reinforcement learning, without human data, guidance or domain knowledge beyond game rules.”</em> —— D. Silver et al., <em>Nature</em> 550 (2017)

<em>“Here we show that the reasoning abilities of LLMs can be incentivized through pure reinforcement learning (RL), obviating the need for human-labelled reasoning trajectories. The proposed RL framework facilitates the emergent development of advanced reasoning patterns, such as self-reflection, verification and dynamic strategy adaptation.”</em> —— DeepSeek-AI, <em>Nature</em> 645 (2025)

<strong>译注</strong>：正像 2017 年 AlphaGo Zero 证明不喂人类棋谱只靠棋盘胜负规则也能练出超越人类的棋艺一样，2025 年 DeepSeek-R1 在 <em>Nature</em> 上证明了大模型的“自我反思、验算与动态换策略”等高级推理能力，无需人工手写海量思维链轨迹，纯靠可验证结果奖励的 RL 就能自发涌现。

{% endhint %}

### 什么是 Rollout？它和普通的“模型推理”有什么区别？

几乎所有大模型新人第一次读 RL 论文，都会卡在 <strong>Rollout</strong> 这个词上：“我用 `model.generate()` 推理不就行了吗，为什么 RL 非要造一个叫 Rollout 的环节？”

用一句话点破：<strong>普通推理只把“文字答案”吐给用户就结束；而 RL 里的 Rollout，是让模型开着探索温度（`temp > 0`）针对每道题同时滚出 $$G$$ 条不同完整解题路径，并像飞机“黑匣子”一样把中途每一步的内部状态（Token ID 和当时的概率）完整打包存下来当下一轮训练的教材！</strong>

图 1.4 展示了同一道题在 Rollout 引擎里的真实发生了什么：

![](assets/s0-00-intro-rl-intuition-4.svg)

*图 1.4　RL 中的 Rollout（轨迹采样）全貌：不止生成文本，还必须同步记录每个 Token 的 ID、生成概率与掩码供后续反传纠偏使用*

看看最核心的一段 Rollout 采样代码（逐行理解模型是怎么自己生成训练教材的）：

```python
import torch, torch.nn.functional as F

@torch.no_grad()  # 重点: Rollout 纯采样阶段不求梯度，不建计算图，极致省显存!
def rollout_one_trajectory(actor_model, prompt_ids, max_new_tokens=64, temp=1.0):
    seq = prompt_ids.clone()
    sampled_tokens, old_log_probs = [], []

    for _ in range(max_new_tokens):
        logits = actor_model(seq).logits[:, -1, :] / temp  # 只取最后一个词的预测分数
        log_probs = F.log_softmax(logits, dim=-1)          # 转为对数概率
        probs = log_probs.exp()
        next_token = torch.multinomial(probs, num_samples=1)  # 按概率随机探索(不是greedy argmax!)

        # 关键一步! 把此刻选中这个词时的旧对数概率 old_logp 一起记住
        chosen_logp = log_probs.gather(dim=-1, index=next_token)
        sampled_tokens.append(next_token)
        old_log_probs.append(chosen_logp)
        seq = torch.cat([seq, next_token], dim=-1)
        if next_token.item() == EOS_TOKEN_ID:
            break

    return torch.cat(sampled_tokens, dim=-1), torch.cat(old_log_probs, dim=-1)
```

{% hint style="warning" %}
**直觉解码：为什么 Rollout 必须用 `multinomial` 随机采且要死记住 `old_log_probs`？**

1.  <strong>为什么不用确定性的 `argmax`？</strong> 如果温度为 0 每次都挑最稳的那个词，复制 $$G=4$$ 份题目只会画出 4 份一模一样的草稿！模型永远发现不了更聪明的解法，算出来的相对好坏全是 0，训练直接卡死；

2.  <strong>为什么要存 `old_log_probs`？</strong> 后面用这批数据反传更新参数时，模型权重已经被改了 1 步或好几步，当前模型的概率 $$\pi_\theta$$ 和刚刚 Rollout 采样那一刻的老概率 $$\pi_{\text{old}}$$ 已经不一致了——`ratio = exp(new_logp - old_logp)` 正是靠它来算步子有没有跨太大、防止原地练炸的！（这就是第 2.2 节即将深讲的“重要性采样”）

{% endhint %}

### 什么是 Agentic RL？它和“纯做数学题”在代码和结构上差在哪？

搞懂了单轮做题（Prompt $$\to$$ 一段回答 $$\to$$ 裁判打分），你自然会问：<strong>Agentic RL（智能体强化学习）又是什么高级玩意？</strong>

区别只在<strong>“回答中途会不会停下来和外部世界真实互动”</strong>！

  - <strong>传统单轮 RL</strong>：就像闭卷考——发下题目后，模型一口气从头写到结尾 `<EOS>`，交卷之前谁也不理谁；

  - <strong>Agentic RL</strong>：就像开卷上机修 Bug——模型自己写了十几个词决定调一次 `pytest` 工具，推理引擎立刻<strong>暂停生成</strong>，把命令真的丢进 Docker 沙盒里运行，再把终端吐出来的红色报错日志<strong>拼回上下文后面</strong>，让模型看清报错后再继续想下一步怎么改代码（图 1.5）。

![](assets/s0-00-intro-rl-intuition-5.svg)

*图 1.5　Agentic RL 多轮交互轨迹与 `loss_mask` 隔离：只有蓝色框里“模型自己决定说出的词与工具指令”才参与梯度训练（`mask=1`），环境报错与终端输出（虚线灰框）必须设为 `mask=0`*

看看这在多轮 Rollout 代码里是怎么实现的——核心其实就是<strong>一个 `while` 对话循环 + 一个生死攸关的 `loss_mask` 列表</strong>：

```python
# Agentic RL 多轮交互 Rollout 核心循环
token_ids = tokenizer.encode(user_prompt)
loss_mask = [0] * len(token_ids)   # 用户题目不算模型自己生成的动作 -> mask=0

for turn in range(max_turns):
    # 1. 模型自回归生成一段思考和工具调用 (比如 <tool_call>pytest</tool_call>)
    act_ids, stop_reason = llm_engine.generate_until_tool_or_eos(token_ids)
    token_ids.extend(act_ids)
    loss_mask.extend([1] * len(act_ids))  # 模型自己说的词必须参与梯度更新 -> mask=1!

    if stop_reason == "eos":
        break

    # 2. 真去外部 Docker 沙盒 / API 执行工具，拿回终端输出或报错信息
    env_output_text = sandbox_env.execute(tokenizer.decode(act_ids))
    obs_ids = tokenizer.encode(env_output_text)
    token_ids.extend(obs_ids)
    loss_mask.extend([0] * len(obs_ids))  # 极其关键: 终端报错是环境给的，绝不训练预测报错 -> mask=0!

reward = sandbox_env.evaluate_final_state()  # 跑隐藏单元测试验收整库是否真修好了
```

{% hint style="warning" %}
**直觉解码：为什么 Agentic RL 非要加 `loss_mask=0`？工程难度大在哪？**

  - <strong>如果忘记对环境返回值设 `loss_mask=0` 会发生什么？</strong> 一旦这一次最终修对了（`reward=1`），梯度不仅会表扬模型怎么写代码，还会强迫模型<strong>“努力学会在没有沙盒的情况下凭空输出 `AssertionError` 这串报错日志”</strong>——模型直接变成自编自导终端输出的“幻觉狂”！

  - <strong>为什么 Agentic RL 对 Infra 引擎是噩梦级考验？</strong> 单轮做题每道题只问一次推理引擎；而 Agentic 场景下 1 道题可能循环调用沙盒 15 轮（每轮都要等编译器或浏览器返回），长短极其不均（长尾问题），且每新一轮都要把前面已经看过的历史代码和报错（`token_ids`）再次喂给引擎——如果推理引擎没有<strong>前缀 KV Cache 树复用（SGLang RadixAttention）</strong>和<strong>无损 Token 接力（TITO）</strong>，算力会成倍浪费。第 10、13、14 章将专门解决这些问题。

{% endhint %}

## 黑话翻译机：LLM RL 归根结底只有这五个零件

把前面 SFT、RLHF、Rollout、Agentic 串联起来后，再看教科书上各种唬人的 RL 学术术语，其实它们在大模型代码里的物理实体只有表 1.1 这 5 个零件：

**表 1.1　RL 学术黑话与大模型代码现实的一一对应翻译表**

| RL 术语 | 数学记号 | 在大模型代码里的真实身份（人话） |
| :--- | :--- | :--- |
| <strong>策略（Policy）</strong> | $$\pi_\theta(y_t \mid s_t)$$ | <strong>就是正在训练的这个大模型本身！</strong>给定上文，它在最后一个 Linear + Softmax 层输出的下一词概率分布 |
| <strong>状态（State）</strong> | $$s_t = (x, y_{<t})$$ | <strong>此时此刻上下文窗口里的全部字</strong>（题目 $$x$$ + 已吐出来的前 $$t-1$$ 个字；Agent 里含环境返回值） |
| <strong>动作（Action）</strong> | $$a_t = y_t$$ | <strong>下一步从 15 万个词表里挑出哪一个 Token</strong>（比如挑中了 `"408"` 或 `"Wait"`） |
| <strong>轨迹（Trajectory）</strong> | $$\tau = (x, y_1, \dots, y_T)$$ | <strong>一次完整的 Rollout 对话记录</strong>：从发出问题到模型吐出结束符 `<EOS>` 的整篇草稿 |
| <strong>奖励与优势</strong> | $$R(\tau)$$ 与 $$\hat{A}_t$$ | $$R$$ 是裁判（RM 或单测）给这篇回答的总分；$$\hat{A}$$ 则是<strong>“比同题平均水平高出多少”</strong>的点赞/拉踩力度 |

## 手算一遍：一轮最朴素的 LLM RL 训练究竟在算什么？

为了让你彻底不怕后面的各种公式，我们先不用任何微积分符号，手动模拟一轮针对题目 `"17 * 24 = ?"`（提示词 $$x$$，正确答案 `408`）的 <strong>GRPO</strong> 训练。先看图 1.6 建立最直观的空间图景：同一道题派出 4 个分身写草稿，通过组平均线决定“抬高谁、压低谁”。

![](assets/s0-00-intro-rl-intuition-6.svg)

*图 1.6　GRPO 同题组对比的物理直觉：用四份草稿的平均分 $$\bar{R}=0.5$$ 当标尺，高于均线给正梯度激励，低于均线给负梯度抑制*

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

图 1.7 画出了真实 GPU 集群上 LLM RL 训练每一分钟都在循环运转的 6 步流水线。读懂了这张图，后面 14 章你都能立刻对号入座！

![](assets/s0-00-intro-rl-intuition-7.svg)

*图 1.7　LLM RL 端到端闭环架构全景：上半圈主要是推理引擎与沙盒调度（Infra），下半圈是损失设计（算法）与分布式反传*

{% hint style="success" %}
**动手试试：25 行 PyTorch 代码跑通你的第一个完整 RL 闭环（附逐行拆解）**

哪怕手头没有 8 张 H100，你也可以在笔记本 CPU 上跑通下面这 25 行完整 RL 循环（对应图 1.7 的全部 6 步）。我们让一个 4 选 1 的极简策略学会选出唯一满分选项（下标 2）：

```python
import torch, torch.nn.functional as F

torch.manual_seed(42)
logits = torch.zeros(4, requires_grad=True)         # 1. 策略网络参数 (初始 4 项概率各 25%)
ref_probs = torch.full((4,), 0.25)                  # 冻结的参考模型安全绳 (KL 锚点)
rewards_table = torch.tensor([0.0, 0.0, 1.0, 0.0])  # 裁判规则: 只有下标 2 算对拿 1.0 分
optimizer = torch.optim.Adam([logits], lr=0.1)

for step in range(40):
    with torch.no_grad():                           # [Step 2] Rollout 采样阶段无需建图
        old_probs = F.softmax(logits, dim=-1)
        idx = torch.multinomial(old_probs, num_samples=8, replacement=True) # 采样 G=8 次
        old_logp = torch.log(old_probs[idx] + 1e-8) # 牢记采样那一刻的老对数概率

    r = rewards_table[idx]                          # [Step 3] Verifier 判卷打分
    adv = r - r.mean()                              # [Step 4] 减去组平均 Baseline 算出相对优势

    new_probs = F.softmax(logits, dim=-1)           # [Step 5] Trainer 带梯度重算新概率
    new_logp = torch.log(new_probs[idx] + 1e-8)
    ratio = torch.exp(new_logp - old_logp)          # 概率变化倍数 r_t = pi_new / pi_old

    # PPO Clip 安全栏杆 [0.8, 1.2] + 微弱 KL 安全绳
    pg_loss = -torch.minimum(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
    kl = (new_probs * (torch.log(new_probs + 1e-8) - torch.log(ref_probs))).sum()
    loss = pg_loss + 0.02 * kl

    optimizer.zero_grad(); loss.backward(); optimizer.step() # [Step 6] 原地更新权重进入下一轮

print("训练后各选项概率:", F.softmax(logits, dim=-1).detach().round(decimals=3))
```

<strong>代码逐行对照图 1.7 拆解：</strong>

  - 第 10–13 行是 <strong>Rollout 阶段</strong>：特意包裹在 `torch.no_grad()` 里只抽样并留存 `idx` 和 `old_logp`；真实分布式集群中这一段跑在 vLLM / SGLang 上。

  - 第 16 行 `r - r.mean()` 把绝对分转成“正赞/负踩”，即便将来所有选项都拿正分（如格式分 $$+0.2$$、对题 $$+1.0$$），表现最差的那几条依然会拿到负优势而被压低。

  - 第 18–20 行是 <strong>Trainer 重算与比率纠偏</strong>：由于这里单卡同进程共享 `logits`，实际只是再算一次带梯度的 `new_logp`；跨卡异步集群里，则相当于 Megatron-LM 重算前向然后同步刷回推理引擎。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：真实运行对照——SFT 原地踏步 vs 无基线 REINFORCE vs GRPO 组基线**

为了让你直观感受“为什么必须减去组均值 Baseline 并加上 Clip 安全栏杆”，我们在 Python（固定随机种子 42，$$G=4$$，奖励包含共有格式基础分 $$+1.0$$ 与正确附加分 $$+1.0$$）下分别运行 30 步更新，实测统计单样本梯度方差与正确选项概率 `P(ok)` 变化：

```bash
# 对照组 1 (SFT 固定标签起点, 无探索裁判): P(ok) 停留在 0.250
# 对照组 2 (无 Baseline REINFORCE, 直接拿正奖励 r 乘梯度):
#   样本级梯度方差 mean_grad_var = 0.4969  (正确/错误样本全部朝正方向推, 方差剧烈!)
# 实验组 3 (GRPO 组内减均值 Baseline, adv = r - mean(r)):
#   Step 0: P(ok)=0.250 -> Step 10: 0.339 -> Step 29: 0.563
#   样本级梯度方差 mean_grad_var = 0.0123  (梯度方差直接骤降 40.5 倍!)
```

<strong>实验结论</strong>：哪怕在只有 4 个选项的玩具环境里，只要存在“格式基础分”等正向偏移，<strong>去掉 Baseline 就会让梯度方差暴涨 $$40.5\times$$</strong>，被迫只能把学习率压极小；加上 `r - r.mean()` 后，高分选项被鼓励、低分选项同步被压制，方差立刻稳定收敛。

{% endhint %}

## 带着问题往下读：全书学习路线预览

弄懂上面从 SFT、RLHF、Rollout 到 Agentic RL 的整套逻辑后，你自然会冒出几个核心工程疑问——这正是后面每章要为你拆透的内容：

  - <strong>第 2–3 章（数学基石与奖励探索）</strong>：刚刚代码里那句 `torch.exp(new_logp - old_logp)` 和 `kl` 的严谨来源是什么？没有标准答案的开放写作和代码沙盒 Agent 该怎样设计不被钻空子的 Reward？

  - <strong>第 4 章（DPO 与在线策略蒸馏）</strong>：如果连 GPU Rollout 采样都觉得贵，能不能直接拿 RLHF 的好坏偏好对离线训（DPO）？如果有强老师模型，怎么用“学生做草稿、老师逐字批改”（OPD）实现提速？

  - <strong>第 5–6 章（PPO / GRPO 与八大新算法）</strong>：把 Critic 砍掉之后，GRPO 的 `/std` 为什么会误伤简单题笔误？为什么后面涌现出 Dr.GRPO、DAPO、GSPO、CISPO、SAPO、DPPO、MaxRL、SimKO 这么多变体？

  - <strong>第 7–8 章（MoE 训推不一致与边界 Scaling）</strong>：为什么一模一样的算法放到 DeepSeek 这种 671B 稀疏 MoE 上会突然炸成乱码？RL 到底只是在“压缩现有会的题”，还是真能向外突破能力边界？

  - <strong>第 9–15 章（分布式与异步 Infra 全景）</strong>：8 张 80GB 显卡为啥塞不下 72B GRPO 训练？为什么锁死 `temperature=0` 换个并发批大小依然会结果漂移？千卡集群里最慢 5% 长尾怎么靠 AReaL 和 `slime` 的异步流水线消灭？

  - <strong>第 16 章（循序渐进双线大项目与全栈合体）</strong>：学完可独立交付 <strong>项目一（算法主线 `algo_rlvr_reasoner`）</strong> 与 <strong>项目二（Infra 主线 `infra_async_engine`）</strong>，并用总入口 `run_fullstack_demo.py` 将两者合体为端到端闭环！

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 1 章 $$\to$$ 项目一 `step1`）**

本讲义配套<strong>零第三方依赖的循序渐进工程项目</strong>（位于仓库 `projects/` 目录），你可以选择拆成<strong>算法大项目</strong>（第 1–8 章）+ <strong>Infra 大项目</strong>（第 9–15 章）分别交付，也可以在第 16 章直接合体联动。
本章解锁 <strong>项目一第 1 块积木</strong> `projects/algo_rlvr_reasoner/step1_policy_model.py`：用纯 Python 实现真实可微的 4 步自回归推理策略网络 `MicroAutoregressiveLM`、Prompt 屏蔽掩码 `ignore_index=-100` 的冷启动 SFT，以及记录 `old_logprobs` 的 `rollout()` 黑匣子。立即运行第一块积木（实测 SFT 在简单题上手即通，但在 Hard 组合题上因曝光偏差 `Pass@1` 仅为 `16.7%`）：

```bash
python projects/algo_rlvr_reasoner/step1_policy_model.py
```

{% endhint %}

{% hint style="info" %}
**本章小结**

1.  <strong>四项核心机制各司其职</strong>：SFT 靠遮罩 Prompt 的交叉熵教模型按格式作答；RLHF 靠人类偏好对先训裁判 RM 再带练对齐；RLVR 用客观脚本省掉 RM；Agentic RL 在沙盒多轮互动，并用 `loss_mask=0` 严格屏蔽外部工具输出。

2.  <strong>Rollout 绝非普通推理</strong>：Rollout 在探索温度下并发采样多种路径，且必须连带保存 `token_ids`、`old_logp` 与 `loss_mask` 作为下轮策略纠偏的凭据。

3.  <strong>算法与系统一体两面</strong>：后面所有剪裁公式、KL 估计算子、TITO 接力与异步调度，本质都在追求同一个工程目标——省卡、稳练、把长尾空转压到最低。

{% endhint %}

## 思考题与自测

1.  在“17 * 24”的 4 份草稿例子中，如果 4 份草稿全部算对（$$R=[1, 1, 1, 1]$$）或全部算错（$$R=[0, 0, 0, 0]$$），请问这一步算出来的组内相对优势 $$A_i = R_i - \bar{R}$$ 是多少？这对 GPU 算力意味着什么？

2.  在 Agentic RL 的多轮循环代码中，如果粗心把终端报错返回 `env_output_text` 对应的 `loss_mask` 也设成了 `1`（而不是 `0`），训练几个 Epoch 后模型会出现什么怪现象？

## 参考答案

1.  <strong>全对或全错组的优势为零</strong>：无论全对还是全错，每份草稿的 $$R_i$$ 都恰好等于组平均 $$\bar{R}$$，因此 $$A_i = 0$$，策略梯度全部为 $$0$$——相当于这 4 次昂贵的 GPU 生成彻底白跑了！这也正是第 6 章将介绍的 <strong>DAPO Dynamic Sampling（动态采样过滤）</strong>和第 13 章 <strong>APRIL 过采样</strong>诞生的直接动机。

2.  <strong>幻觉模仿环境输出（Self-Hallucinating Tool Output）</strong>：如果对环境返回的报错日志设为 `loss_mask=1`，当那条最终侥幸修复 Bug 的整条轨迹拿到正奖励 $$R=1$$ 时，优化器会把“输出 `AssertionError / pytest summary` 这些本来属于终端的文字”的概率一起调高。结果模型很快学会在写完工具调用指令后不等沙盒执行，直接自己编造一条“测试全部通过”的假日志出来自欺欺人，彻底破坏工具交互协议。

## 延伸阅读

  - <strong>[Peer-Reviewed · Nature 2015]</strong> V. Mnih et al. <em>Human-level control through deep reinforcement learning</em>. <em>Nature</em>, 518:529–533, 2015.

  - <strong>[Peer-Reviewed · Nature 2017]</strong> D. Silver et al. <em>Mastering the game of Go without human knowledge</em> (AlphaGo Zero). <em>Nature</em>, 550:354–359, 2017.

  - <strong>[Peer-Reviewed · NeurIPS 2017]</strong> P. F. Christiano et al. <em>Deep Reinforcement Learning from Human Preferences</em>. NeurIPS, 2017.

  - <strong>[Peer-Reviewed · NeurIPS 2020]</strong> N. Stiennon et al. <em>Learning to summarize from human feedback</em>. NeurIPS, 2020.

  - <strong>[Peer-Reviewed · NeurIPS 2022]</strong> L. Ouyang et al. <em>Training language models to follow instructions with human feedback</em> (InstructGPT). NeurIPS, 2022.

  - <strong>[Peer-Reviewed · Nature 2025]</strong> DeepSeek-AI. <em>DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning</em>. <em>Nature</em>, 645(8081), 2025 (DOI: 10.1038/s41586-025-09422-z; arXiv:2501.12948).

  - <strong>[Frontier Technical Lecture · 2025]</strong> A. Karpathy. <em>Deep Dive into LLMs like ChatGPT</em> (Pretraining / SFT / RLHF / RL Intuition). 2025.
