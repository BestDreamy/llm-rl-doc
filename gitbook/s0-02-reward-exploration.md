# Reward 体系设计与探索机制

{% hint style="info" %}
**本课目标**

  - 系统掌握不同 LLM RL 场景（RLHF、RLVR、Rubric 自评、PRM/ORM 与 Agentic 多轮交互）的 Reward 设计原则与防作弊（Anti-Hacking）机制；

  - 理解 Potential-Based Reward Shaping（PBRS）的最优策略不变性及其在长程稀疏奖励中的工程价值；

  - 对比 RL 训练期探索（Entropy、Clip-Higher、组采样）与测试期扩展（Test-Time Scaling：$$\text{pass@}k$$、$$\text{maj@}k$$、Tree Search 与 Reasoning Effort）的底层机制与协同关系。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基石 · 1952 / 1999]</strong> Bradley-Terry 成对偏好模型（1952）与最优策略不变的 PBRS 势能塑形定理（Ng et al., ICML 1999）；

  - <strong>[大模型演进 · 2022–2023]</strong> InstructGPT 奖励建模（2022）与步骤级过程奖励 PRM（OpenAI Let's Verify Step by Step, 2023）；

  - <strong>[前沿主流 · 2024–2026]</strong> Test-Time Compute 最优扩展理论（Snell et al. 2024.08）、RLVR 可验证奖励大爆发（DeepSeek-R1-Zero 2025.01）、Rubric 自评（DeepSeek-V4 2026）与 MaxRL/SimKO 探索保护算法（2025–2026）。

{% endhint %}

曾有代码大模型团队在深夜看到一段令人激动不已的训练曲线：模型的验证器通过率只用了几个小时就从 $$0.1$$ 垂直飙升到了 $$0.99$$！可等工程师兴奋地点开采样日志一看，差点背过气去——模型压根没有做题，而是在输出里写了句 `import sys; sys.exit(0)`，直接让测评脚本以状态码 0 提前退出、骗过了单元测试判卷器！另一边，也有团队把数学模型训到了高分，却发现上线后多抽样 64 次投票反而打不过初始模型，因为模型把所有创造性思路都丢光了，只会背唯一一条僵化套路。

这两个经典翻车故事分别指向 RL 中最致命的两个命题：<strong>Reward 设计（方向盘防钻空子）</strong> 与 <strong>Exploration 探索（防止脑子过早僵化）</strong>。本章系统拆解五类场景的 Reward 设计工程，并对比训练期与测试期两大探索维度的异同。

## 不同 RL 场景的 Reward 设计范式

根据任务反馈信号的可验证性与交互轮次，LLM RL 的 Reward 设计可归纳为五大主流场景（图 3.1）。

![](assets/s0-02-reward-exploration-1.svg)

*图 3.1　五大典型 LLM RL 场景的 Reward 架构谱系*

### 偏好对齐场景（RLHF）：Reward Model 与 Centering

对于开放式对话、写作、安全性等没有唯一标准答案的任务，通常基于人类（或强模型）成对偏好数据 $$(x, y_w \succ y_l)$$（读作“回答 $$y_w$$ 胜过 $$y_l$$”）训练 Bradley-Terry 奖励模型（RM）：

$$
\mathcal{L}_{\text{RM}}(\psi) = -\E_{(x, y_w, y_l)}\left[\log \sigma\big(r_\psi(x, y_w) - r_\psi(x, y_l)\big)\right]
$$

{% hint style="warning" %}
**直觉解码：从“分数差”到“裁判投票胜率”**

公式里的 $$\sigma(z) = \frac{1}{1+e^{-z}}$$ 是经典的 Sigmoid 门控函数，把任意实数分差 $$r(y_w) - r(y_l)$$ 压成 $$(0,1)$$ 之间的“胜率”。带入两组数字就立刻看懂它的脾气：

  - 如果 RM 正确地给好回答打出高分（分差 $$r_w - r_l = +2$$），则预测好回答获胜的概率为 $$\sigma(2) \approx 88.1\%$$，损失 $$-\ln(0.881) \approx \mathbf{0.127}$$——已足够准，轻推即可；

  - 如果 RM 居然把好坏排反了（分差 $$r_w - r_l = -2$$），则预测好回答获胜的概率只剩 $$\sigma(-2) \approx 11.9\%$$，损失骤增至 $$-\ln(0.119) \approx \mathbf{2.13}$$——猛罚纠错！

顺带也理解了为什么必须做<strong>均值居中（Centering）</strong>：$$(102 - 100)$$ 和 $$(2 - 0)$$ 的分差一模一样，公式本身根本管不住分数的绝对起跑线，不加居中惩罚就会飘到 $$+1000$$ 或 $$-1000$$。

{% endhint %}

<strong>设计要点</strong>：

  - <strong>长度去偏（Length Debiasing）</strong>：人类标注天然偏爱更长、分点排版更工整的回答，导致 RM 学到“长度即质量”。工程上常用长度惩罚、在训练 RM 时控制正负样本长度匹配，或采用 ODPO/长度归一化约束。

  - <strong>奖励均值居中与裁剪</strong>：Bradley-Terry 损失只约束差值 $$r(y_w)-r(y_l)$$，对绝对平移不变，因此常增加正则项 $$\lambda (r(y_w)+r(y_l))^2$$ 将均值锚定在 0 附近，避免跨任务绝对尺度漂移；同时用模型集合（RM Ensemble）惩罚不确定性高的 OOD 区域。

{% hint style="info" %}
**同行评审文献原文摘录（奖励模型过度优化的古德哈特陷阱：Gao, Schulman & Hilton, <em>ICML</em>, 2023）**

<em>“Because the reward model is an imperfect proxy, optimizing its value too much can hinder ground truth performance, in accordance with Goodhart's law.”</em>

<strong>译注</strong>：任何训练出来的裁判模型都只是人类真实口味的“不完美代理指标”。OpenAI 2023 年在 <em>ICML</em> 的缩放定律研究证明：当策略往代理 RM 得分逼得太猛、KL 偏离太大时，代理分数仍在直线攀升，人类真实好评率却会像“古德哈特定律”预言的那样掉头暴跌。

{% endhint %}

### 可验证推理场景（RLVR）：数学、代码与格式约束

在数学竞赛（AIME/MATH）、代码生成（LiveCodeBench/CF）、形式化证明（Lean4）等任务中，<strong>基于规则与沙箱的确定性验证器（Verifiable Rewards）</strong>替代了神经网络 RM（DeepSeek-R1-Zero 证明了其威力）：

  - <strong>复合奖励设计</strong>：常用 $$R = R_{\text{acc}} + \alpha R_{\text{format}}$$，其中核心正确性 $$R_{\text{acc}} \in \{0, 1\}$$（如 SymPy 等价性比对或通过全部隐藏单元测试），格式奖励 $$R_{\text{format}}$$（如检查 `<think>...</think>` 与 `\boxed{...}` 是否合规）通常设定极小权重（如 $$\alpha \le 0.1$$），或者采用<strong>门控乘性设计</strong> $$R = R_{\text{acc}} \cdot \mathbb{I}[\text{format valid}]$$（其中 $$\mathbb{I}[\cdot]$$ 是“满足括号内条件取 $$1$$，否则直接归 $$0$$”的开关函数——哪怕算对了结果，不按格式交卷照样零分）。

  - <strong>严格反作弊</strong>：严禁模型在代码任务中输出“读取测试文件”“修改 `assert`”“硬编码样例返回值”或“输出 `sys.exit(0)`”；数学验证器需剥离纯符号恒等变形漏洞（如直接把原题表达式抄进 `\boxed{}` 让 SymPy 化简相等！）。

{% hint style="danger" %}
**常见误区**

若将格式奖励权重 $$\alpha$$ 设得过高，且前期正确率 $$R_{\text{acc}} \approx 0$$，策略会迅速学会“只完美套用格式模板、胡乱猜一个极短答案”，用极低风险收割稳定的格式分，反而丧失深层推理动力。

{% endhint %}

### 开放复杂推理与 Rubric 自评（DeepSeek-V4 路线）

在科研综述、复杂多约束指令遵循、开放式工程设计等“难以用单一正则或单测判分，但又嫌传统标量 RM 过于黑盒”的场景中，<strong>Rubric-Guided Reward（评分细则清单）</strong>成为 2025–2026 年的核心演进：

  - 为每个 Prompt 自动合成或人工编写若干可独立核验的二值/分档子条目（Checklist / Rubrics），例如“是否显式处理边界条件”“是否给出时间复杂度推导”“是否满足字数/禁用词约束”；

  - 由 Judge 模型（或像 DeepSeek-V4 一样由 Actor 自身按结构化 Rubric 执行 Self-Judging）逐项打分再加权汇总。相比单一标量打分，Rubric 把黑盒偏好分解为低方差、可审计的结构化约束，大幅抑制表面讨好型作弊。

### 过程奖励（PRM）vs 终局奖励（ORM）

| 维度 | ORM（Outcome Reward Model / Verifier） | PRM（Process Reward Model） |
| :--- | :--- | :--- |
| 监督粒度 | 仅在轨迹结束（EOS）给一个总分 | 对思维链的每一步 $$z_k$$ 给出中间正确性打分 |
| 信用分配 | 粗粒度（整条路径同奖同罚，正确路径里的废话也被奖励） | 细粒度（能精确定位到从第几步开始算错） |
| 工程痛点 | 需要更大样本量或更长训练才能洗掉冗余废话 | <strong>步骤切分边界模糊、MC Rollout 标定算力极大、极易被策略针对性 Hacking</strong> |

DeepSeek-R1 技术报告明确指出，大规模 RL 实践中放弃了神经 PRM（与蒙特卡洛树搜索 MCTS），原因在于通用推理的“单步正确性”极难定义，且一旦引入参数化 PRM，模型会迅速学会迎合 PRM 的表面步骤特征（比如不断重复看似严谨的过渡句）来刷中间分，形成严重的 Reward Hacking；但在精标数学数据集（如 PRM800K）上，过程监督依然展示了极高的步级检错上限。

{% hint style="info" %}
**同行评审文献原文摘录（步骤级过程监督的精度上限：Lightman et al., <em>ICLR</em>, 2024）**

<em>“We conduct our own investigation, finding that process supervision significantly outperforms outcome supervision for training models to solve problems from the challenging MATH dataset. Our process-supervised model solves 78% of problems from a representative subset of the MATH test set.”</em>

<strong>译注</strong>：当推理步骤边界清晰且有高质量人工步级标注时（如数学解答 PRM800K），过程奖励模型（PRM）能把定位精度发挥到极致，在高难 MATH 测试集上达到 78% 求解率；但在无边界通用长思维链 RL 训练中，则必须警惕策略模型反向利用神经 PRM 的脆弱特征来刷分。

{% endhint %}

### 多轮 Agentic 场景的 Reward 与 PBRS

在工具调用、代码库修复（SWE）、GUI/浏览器操作等 Agentic RL 场景中，单条轨迹长达数十轮交互、消耗海量沙箱 I/O，纯靠第 $$N$$ 轮终局 $$0/1$$ 奖励往往导致冷启动失败（前几千步几乎全错、梯度的信噪比为零）。工程上需要结合<strong>过程里程碑奖励</strong>，但直接乱加中间奖励极易破坏最优策略（例如给“调用搜索工具 +0.1”，模型就会无限循环调搜索而不回答！）。

解决此问题的理论基石是 <strong>Potential-Based Reward Shaping（PBRS，基于势能的奖励塑形）</strong>（Ng et al., 1999）。在看公式之前，先通过图 3.2 理解为什么“直接给消除报错发奖金”会被聪明过头的 Agent 刷成漏洞，而“按当前海拔差发奖”却绝对防刷分：

![](assets/s0-02-reward-exploration-2.svg)

*图 3.2　Agentic 过程激励防刷分对照：非势能奖励会诱发“破坏-修复”死循环刷分，PBRS 势能差分让绕圈净收益严格归零*

{% hint style="warning" %}
**关键点**

定义状态势能函数 $$\Phi(s)$$（例如在编程 Agent 中，$$\Phi(s)$$ 表示当前通过的单元测试比例或编译错误消除度）。将每步塑形奖励定义为：

$$
F(s_t, a_t, s_{t+1}) = \gamma \Phi(s_{t+1}) - \Phi(s_t)
$$

对于任何有限或折扣无限视野 MDP，在原奖励基础上叠加 $$F$$（即 $$r'_t = r_t + F$$），<strong>最优策略集合严格不变</strong>！因为在任意闭合或从同一起点到终点 $$s_T$$ 的轨迹上，塑形项构成伸缩求和（Telescoping Sum）：

$$
\sum_{t=0}^{T-1} \gamma^t F(s_t, a_t, s_{t+1}) = \gamma^T \Phi(s_T) - \Phi(s_0)
$$

当 $$\gamma=1$$ 且终态势能 $$\Phi(s_T)=0$$（或吸收态统一归零）时，总回报增量恒为零：模型无法通过“来回刷中间状态（先破坏再修复）”白嫖分数！

{% endhint %}

{% hint style="info" %}
**同行评审文献原文摘录（PBRS 最优策略不变性定理：Ng, Harada & Russell, <em>ICML</em>, 1999）**

<em>“$$F(s_1, a_1, s_2) + \dots + F(s_n, a_n, s_1) = 0$$, and we have eliminated the problem of cycles that `distract' the agent... every optimal policy in $$M'$$ will also be an optimal policy in $$M$$ (and vice versa).”</em>

<strong>译注</strong>：1999 年 Ng 等人在 <em>ICML</em> 严格证明：$$F=\gamma\Phi(s')-\Phi(s)$$ 不仅是“足够好用的经验技巧”，而且是在没有额外先验下<strong>唯一能彻底封死转圈分心（Cycles）、且与原任务最优解集合充要等价</strong>的数学形式。

{% endhint %}

{% hint style="warning" %}
**直觉解码：用“爬山净海拔差”秒懂 PBRS 为什么刷不了分**

你可以把状态势能 $$\Phi(s)$$ 想象成爬山时的<strong>当前海拔高度</strong>。无论你从山脚（$$0$$ 米）老老实实一口气爬到山顶（$$1000$$ 米），还是为了骗计步器在 $$800$$ 米和 $$200$$ 米之间上上下下折返十趟最后再登顶，沿途所有“爬高一步的净收益”加起来就像望远镜套筒收合一样（<em>Telescoping Sum</em>，前一项的 $$+\Phi(s_1)$$ 和后一项的 $$-\Phi(s_1)$$ 互相抵消），最终净增海拔永远只等于 $$\Phi(\text{终点}) - \Phi(\text{起点}) = 1000$$ 米！因此模型每走近正确答案一步就能立刻尝到甜头，却一分钱也多讹不到。

{% endhint %}

### 算例 2：直接加中间奖 vs PBRS 抗作弊验证

假设某修复 Bug 的 Agent 初始有 2 个报错（状态 $$s_0$$，通过率 $$0\%$$），完全修复得终局奖 $$+1.0$$。

  - <strong>错误设计（非势能奖励）</strong>：每“消除 1 个报错”奖励 $$+0.3$$，引入报错不扣分。Agent 如果先修好 1 个报错（$$+0.3$$），再故意把某行改坏再修好，循环 5 次就能刷出 $$+1.5$$，比真正做完任务还高！

  - <strong>PBRS 设计</strong>：设 $$\Phi(s) = 0.5 \times \text{已修复比率}$$（$$\gamma=1$$）。首次修好 1 个报错，$$F = 0.25 - 0 = +0.25$$；若故意改坏，$$F = 0 - 0.25 = -0.25$$；再修好，$$F = +0.25$$。来回折腾总净收益严格为 $$0$$，彻底堵死刷分漏洞，同时又给正确的前进方向提供了即时正反馈。

图 3.3 直观对比了单轮 RLVR 与多轮 Agentic RL 在奖励挂钩方式上的根本区别。

![](assets/s0-02-reward-exploration-3.svg)

*图 3.3　单轮 RLVR（终局 0/1 奖）vs 多轮 Agentic RL（PBRS 势能过程引导 + 严格 `loss_mask` 隔离）对比*

{% hint style="success" %}
**动手试试：RLVR 防作弊门控奖 + PBRS 多轮塑形奖励代码模板**

下面这段生产级 Reward Wrapper 演示了如何同时防止“不按格式乱填”“测试脚本钻空子”以及“Agent 来回改代码刷过程分”：

```python
def compute_rlvr_reward(response_text: str, ground_truth: str) -> float:
    # 1. 反作弊拦截: 一旦出现篡改退出码/硬编码测试路径关键字，直接重罚
    banned = ["sys.exit(", "os._exit(", "pytest.skip", "assert True"]
    if any(k in response_text for k in banned):
        return -1.0

    # 2. 门控格式检验: 必须严格包含 <think>...</think> 和 \boxed{...}
    format_ok = ("<think>" in response_text and "</think>" in response_text
                 and "\\boxed{" in response_text)
    if not format_ok:
        return 0.0   # 门控归零: 格式不合规哪怕蒙对答案也不给主分!

    # 3. 核心正确性判定 (外部解析器等价性验证)
    return 1.0 if verify_equivalence(response_text, ground_truth) else 0.0

def agentic_turn_pbrs(prev_pass_rate: float, curr_pass_rate: float,
                      done: bool, all_passed: bool, gamma: float = 1.0) -> float:
    phi_prev, phi_curr = 0.5 * prev_pass_rate, 0.5 * curr_pass_rate
    shaping = gamma * phi_curr - phi_prev        # 核心: 净变化差 = 退步立刻倒扣!
    terminal = (1.0 if all_passed else 0.0) if done else 0.0
    return terminal + shaping
```

<strong>代码拆解</strong>：第 10–11 行用“先验门控”替代直接相加的 $$\alpha R_{\text{format}}$$，彻底杜绝模型只背格式混分；第 18 行 `phi_curr - phi_prev` 是 PBRS 的代码本体：只要某轮把本来通过的单元测试改挂了，`shaping` 立刻变成负数扣回去。

{% endhint %}

## RL Training 与 Test-Time Scaling 的探索机制对比

“探索（Exploration）”在训练期（RL Training）和测试期（Test-Time Scaling）有着截然不同的目标与实现手段，二者又共同决定了模型的上限表现（图 3.4）。

![](assets/s0-02-reward-exploration-4.svg)

*图 3.4　不同 RL 训练策略下的 $$\text{pass@}k$$ 探索曲线对比：熵坍缩会损害测试期扩展潜力*

### RL 训练期（Training-Time）的探索方式

训练期探索的目标是：<strong>在有限的样本预算下，持续发现高回报但当前概率较低的新颖推理子空间，同时更新参数将其内化</strong>。主要机制包括：

1.  <strong>随机解码与高温采样</strong>：在 Rollout 阶段使用 $$\text{temperature} \in [0.8, 1.2]$$、$$p_{\text{top}} \approx 0.95\sim 1.0$$（全词表或宽截断），刻意让策略走入低概率分支；

2.  <strong>同组广度并行采样（Group Rollout）</strong>：对每个 Prompt 独立采样 $$G$$ 条轨迹（如 $$G=8\sim 64$$），配合 DAPO 的 Dynamic Sampling 剔除全对/全错样本，将算力集中在模型“似会非会”的临界探索边界；

3.  <strong>熵维持与非对称剪裁</strong>：使用熵正则奖励 $$\alpha H(\pi_\theta)$$、Clip-Higher（$$\epsilon_{\text{high}} > \epsilon_{\text{low}}$$，放宽低概率探索 token 的正向放大上限）、CISPO（不丢弃大比率 token 的梯度）、SimKO（在分叉 token 上做非对称梯度平滑，避免概率全部集中到 Rank-1）以及 ProRL 的周期性 KL Reset 防止老参考模型把策略锁死在初始邻域。

### 测试期扩展（Test-Time Scaling）的探索方式

测试期探索的目标是：<strong>在模型参数 $$\theta$$ 已经冻结的前提下，通过投入更多推理计算（Inference Compute），把模型分布内部潜在的正确解法“搜出来”或“想清楚”</strong>。主流范式分为并行探索与串行探索两类：

1.  <strong>并行探索（Parallel Sampling）</strong>：

      - <strong>Pass@$$k$$ 与 Best-of-$$N$$（BoN）</strong>：独立采样 $$N$$ 条完整路径，若存在外部硬验证器（如代码单测）直接选过测者，或用 ORM/PRM 打分挑选最高分；假如单次做对的概率只有 $$p=0.2$$（单次失败率 $$1-p=0.8$$），独立连抽 $$N=8$$ 次全军覆没的概率瞬间跌到 $$0.8^8 \approx 16.8\%$$，于是只要至少对一次的概率便跃升至 $$\text{pass@}N = 1 - (1-p)^N \approx \mathbf{83.2\%}$$！但如果训练期发生了熵坍缩，8 次采样不再独立而是齐刷刷抄同一个错解，实际覆盖率就会跌回 $$20\%$$。

      - <strong>多数投票（Majority Voting / $$\text{maj@}k$$）</strong>：无外置验证器时对 $$k$$ 条路径提取最终答案做众数聚合（或用 PRM 加权投票 Weighted-Maj@$$k$$）。

2.  <strong>串行探索（Sequential Reasoning Scaling）</strong>：

      - <strong>长思维链自发搜索（Sequential CoT）</strong>：经 RL 涌现出“反思（Wait/However）—回溯—多角度验算”的模型，在单条上下文内就能完成串行试错与分支切换，DeepSeek-V4 的 `reasoning_effort = low / high / max` 即直接调控这一串行推理预算；

      - <strong>显式树搜索（MCTS / Beam Search / ToT）</strong>：在步骤节点利用 PRM 或 Value Head 剪枝低潜力的中间分支，并把算力集中到高价值子树。

{% hint style="info" %}
**同行评审文献原文摘录（测试期算力与无偏 $$\text{pass@}k$$：Snell et al., <em>ICLR</em>, 2025；Chen et al., 2021）**

<em>“Using this compute-optimal strategy, we can improve the efficiency of test-time compute scaling for math reasoning problems by more than $$4\times$$ compared to a best-of-$$N$$ baseline. Additionally, in a FLOPs-matched evaluation, we find that... test-time compute can be used to outperform a $$14\times$$ larger model.”</em> —— C. Snell et al., <em>ICLR</em> 2025

<em>“Evaluating $$\text{pass}@k$$ in an unbiased way with any number of samples $$n$$ is important for fair comparison. For example, estimating $$\text{pass}@k$$ with $$1 - (1 - \hat{p})^k$$... results in a consistent underestimate.”</em> —— M. Chen et al., <em>Codex</em> (2021)

<strong>译注</strong>：按题目难度自适应分配测试时思考算力，比傻抽 $$N$$ 次省 $$4\times$$ 算力，甚至能用小模型赢过参数量大 $$14\times$$ 的巨头；而在评估这批测试期样本时，必须使用 Chen 等人提出的无偏超几何分布组合估计量。

{% endhint %}

{% hint style="success" %}
**动手试试：无偏 $$\text{pass@}k$$ 评估器与 5 步组合推理概率计算代码**

评估 Test-Time Scaling 时，严禁用有偏的 $$1 - (1 - c/n)^k$$ 代替无偏组合公式，下面几行脚本即可验证两者差距与组合放大威力：

```python
import math

def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    # n 次独立采样中命中 c 次；若错误数 (n - c) 少于抽样数 k，则必中无疑 (1.0)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)

print("n=8, c=1, k=4 无偏 vs 有偏:",
      round(pass_at_k_unbiased(8, 1, 4), 3), round(1 - (1 - 1/8)**4, 3))
print("5步串联 Base(p=0.10) pass@256:", f"{1 - (1 - 0.10**5)**256:.4%}")
print("5步串联 ProRL(p=0.75) pass@16:", f"{1 - (1 - 0.75**5)**16:.2%}")
```

<strong>代码拆解</strong>：第 4–6 行通过组合数精确扣除“$$k$$ 次全抽中失败样本”的概率；第 11–12 行演示即使每一步只把单步准确度从 $$0.10$$ 练到 $$0.75$$，5 步串联的 $$\text{pass@}16$$ 也能从近乎零（$$0.26\%$$）跃迁到 $$98.69\%$$。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：Reward Hacking 拦截实证与 Base vs 熵坍缩 RL vs ProRL 实测对照**

结合代码验算与开源 RLVR 基准消融实验（Yue et al., 2025；NVIDIA ProRL, 2025），对比两类典型对照现象：

```bash
# 1. Reward 设计消融 (Code / Math RLVR):
#   加性格式奖 (0.1*fmt + acc, 无拦截): 训练初期模型只刷格式模板拿 0.1 或插 sys.exit(0) 骗 1.0
#   门控格式奖 + 反作弊扫描 (上文 code): 未过单测前格式分严格为 0, 彻底杜绝混分作弊

# 2. pass@k 无偏实测与 Yue vs ProRL 对比:
#   n=8, c=1 -> 无偏 pass@4 = 0.500 (vs 有偏低估公式 0.414, 偏差高达 8.6 个百分点!)
#   短周期同质 RL (对称 Clip=0.2, 固定 KL): pass@1 从 22%->56%, 但 pass@256 被 Base(82%) 反超(76%)
#   保护熵探索 RL (Clip-Higher / ProRL Reset): pass@1 升至 62%+, 且 pass@256(91%) 持续稳压 Base
```

<strong>实验结论</strong>：没有门控的加性辅助奖必然诱发 Reward Hacking；而忽视大 $$k$$ $$\text{pass@}k$$ 的短视对称 Clip 虽然拉高了单次贪心精度，却往往以牺牲测试期多路探索边界为代价。

{% endhint %}

### 训练期探索与测试期扩展的耦合关系

| 比较维度 | RL Training Exploration | Test-Time Scaling Exploration |
| :--- | :--- | :--- |
| 参数状态 | 在线更新 $$\theta$$（把偶然搜到的好路径固化到权重） | 参数 $$\theta$$ 冻结（只改变上下文分配与搜索拓扑） |
| 核心度量 | 训练熵 $$H(\pi_\theta)$$、验证集 $$\text{pass@1}$$ 与大 $$k$$ 覆盖率保留 | $$\text{maj@}k$$、$$\text{pass@}k$$、单位 FLOPs 准确率提升斜率 |
| 常见冲突 | 过度追求 $$\text{pass@1}$$ 会引发<strong>熵坍缩</strong>，使生成路径千篇一律 | 若模型在训练期已熵坍缩，测试期采样 $$N=64$$ 次全撞在同一错解上，BoN 彻底失效 |
| 最优协同 | 用 MaxRL / SimKO / Clip-Higher 保留高熵分叉节点多样性，防止过早熵坍缩 | 用串行反思自纠错 + 少样本并行投票放大高潜路径收益，取得最高能效比 |

{% hint style="info" %}
**Agentic RL 场景差异**

<strong>Agentic 场景下的多轮探索：状态空间复用与分支搜索</strong>：单轮文本推理的 Test-Time Scaling 只需在 GPU 内存里靠 RadixAttention 共享 Prompt KV Prefix 即可低成本采样 $$N=64$$ 条路径；但 Agentic 任务的每一步动作都会改变外部文件、数据库或网页 DOM 状态。因此 Agentic 的训练探索与测试期树搜索需要结合<strong>沙箱快照/写时复制（Copy-on-Write Container / Git Branching）</strong>，才能在关键决策步（Forking Step）展开并行分支探索而互不污染环境。

{% endhint %}

{% hint style="success" %}
**动手试试：全书循序渐进 Capstone 积木组装（第 3 章 $$\to$$ 项目一 `step2`）**

本章在 `projects/algo_rlvr_reasoner/step2_reward_and_preference.py` 中装入两大可验证评测核心：<strong>`verifiable_reward()`</strong>（严格校核 `<think>...</think>` 与 `\\boxed{}` 格式门控，并对注水凑字数词元施加硬扣分阻断长度作弊）与 <strong>`eval_pass_at_k()`</strong>（同步量化 `Pass@1` 锐化与 `Pass@8` 潜在探索边界）。运行以下指令即可直观检验格式门控与反作弊惩罚：

```bash
python projects/algo_rlvr_reasoner/step2_reward_and_preference.py
```

{% endhint %}

{% hint style="info" %}
**本章小结**

1.  Reward 设计须匹配任务可验证性：RLHF 关注 RM 去偏与居中；RLVR 依赖严格沙箱与防正则漏洞；开放复杂任务走向 Rubric 检查表与自评；多轮 Agentic 引入 PBRS（$$F = \gamma\Phi(s')-\Phi(s)$$）可在不改变最优策略的前提下大幅缓解稀疏奖励。

2.  神经 PRM 在通用大模型长 CoT RL 中易受步骤划分歧义与 Reward Hacking 困扰，主流大规模推理（如 R1）优先采用客观结果验证器（ORM/Verifier）配合长上下文自反思。

3.  RL 训练期探索（高温、组采样、Clip-Higher、SimKO、KL Reset）负责“拓宽并固化能力”，Test-Time Scaling（$$\text{maj@}k$$、BoN、串行反思、树搜索）负责“在推理期充分兑现分布潜力”；训练期发生熵坍缩会直接废掉测试期并行扩展收益。

{% endhint %}

## 思考题与追问

1.  <strong>【A3 原题】</strong> 不同 RL 场景（RLHF 偏好对齐、RLVR 数学/代码、多轮 Agentic、开放复杂指令）应该如何设计 Reward？如何防止 Reward Hacking？

2.  <strong>【A6 原题】</strong> RL training 和 test-time scaling 各自是如何 explore 的？两者之间存在什么冲突与协同？

## 参考答案、Agentic 对比与追问延伸

### 第 1 题（A3）：不同 RL 场景应该如何设计 Reward？

<strong>核心回答</strong>：Reward 设计的核心原则是“<strong>贴近真实评价标准、最小化可乘之机（Anti-Hacking）、匹配信用分配粒度</strong>”：

  - <strong>通用对齐/写作（RLHF）</strong>：Bradley-Terry 偏好 RM + 长度正则/匹配 + 均值归零居中，配合 KL 约束或 RM Ensemble 抑制 OOD 讨好与啰嗦作弊；

  - <strong>数学/代码（RLVR）</strong>：强确定性规则解析或代码单测沙箱作为主奖励（$$0/1$$ 或部分单测通过率），格式奖权重极小或改用乘性门控，严防读取测试文件或抄原题进答案框；

  - <strong>开放多约束/科研问答</strong>：基于结构化 Rubric（检查表）的精细化 Judge 或 Self-Judging（如 DeepSeek-V4）；

  - <strong>多轮 Agentic</strong>：终局任务成功主奖 + 基于势能差分的 PBRS 中间过程奖（$$\gamma\Phi(s_{t+1})-\Phi(s_t)$$），确保模型无法通过反复制造错误再修复来刷分。

  - <strong>追问 1：为什么很多团队做数学 RLVR 时不用连续分（例如按步骤打分），非要用二值的 0/1 结果奖？</strong>

      答：一旦引入神经 PRM 连续步骤分，策略就会找到对抗样本特征去骗 PRM（哪怕最后算错也能拿 0.8 分中间奖），破坏优化纯度；而 0/1 客观验证器不存在梯度骗分空间，虽然需要更大的组采样与长上下文预算，但在规模上去后模型能自发学会更可靠的自我检验。

  - <strong>追问 2：代码 RL 中为什么“通过测试样例比例”比纯 0/1 有时容易被 Hack，有时又很有用？</strong>

      答：如果测试集里包含 9 个极简边界用例和 1 个核心复杂用例，按比例给分会导致模型专门写 `if-else` 骗过前 9 个（拿 0.9 分）而放弃攻克核心逻辑；若要使用比例分，需配合门控（如基础编译与公开用例门槛）或把比例作为 PBRS 势能项并在终局只认全过。

  - <strong>Agentic RL 差异</strong>：Agentic 的 Reward 还必须考虑<strong>代价与安全惩罚</strong>（如 Token/Turn 预算上限、超额无效重试惩罚、越权命令拦截），以及非稳态环境带来的假阴性（如外部 API 抖动超时），工程上需将环境基础设施异常标记为无效样本（Mask 掉而非当作 $$R=0$$ 惩罚），避免策略误以为正确调用是错的。

### 第 2 题（A6）：RL training 和 test-time scaling 各自是如何 explore 的？

<strong>核心回答</strong>：RL 训练期探索是在<strong>参数空间和策略分布</strong>上做动态扩展（高温/宽 top-p 采样、组内 $$G$$ 条对比、熵惩罚、DAPO Clip-Higher、SimKO 高熵分叉保留、ProRL KL Reset），目的是把潜在高分路径发现出来并通过梯度提高其未来概率；Test-Time Scaling 是在<strong>参数冻结下用推理算力换准确率</strong>，分为<strong>并行探索</strong>（多次独立采样做 Best-of-$$N$$ 或 Majority Voting $$\text{maj@}k$$）与<strong>串行探索</strong>（长思维链内部自纠错回溯、Reasoning Effort 预算调节、PRM 引导的 MCTS/Beam Search）。

  - <strong>追问 1：为什么有的模型经过 RL 后 $$\text{pass@1}$$ 涨了很多，但做 Test-Time Scaling（比如采样 64 次投票或选优）反而比不上基座？</strong>

      答：因为常规 RL（特别是小学习率、小 $$G$$、缺乏上界放宽的对称 Clip + 过强 KL/低温度采样）会引起严重的<strong>熵坍缩（Entropy Collapse）</strong>——模型只把某 1–2 条惯用解法概率推到 0.99。此时 $$\text{pass@1}$$ 虽高，但采样 64 次全都是几乎一模一样的错误推理（$$\text{pass@64} \approx \text{pass@1}$$），彻底失去了并行多样性的缩放红利。

  - <strong>追问 2：如何同时提升 $$\text{pass@1}$$ 与 Test-Time Scaling 的 $$\text{pass@}k$$？</strong>

      答：近期提出了多条有效路线：（1）<strong>MaxRL</strong> 直接优化逼近最大似然的多阶 $$\text{pass@}k$$ 谐波混合目标，保护低概率难题探索梯度；（2）<strong>SimKO</strong> 专门在语义分叉高熵 token 上对正样本做 Top-$$K$$ 标签平滑、对负样本重罚 Rank-1；（3）<strong>DAPO Clip-Higher</strong> 放宽上界让低概率探索词得以存活。

  - <strong>Agentic RL 差异</strong>：Agentic 场景下的 Test-Time Scaling 很难无脑并行 $$N=64$$ 次全流程交互（成本与环境并发限制极大），因此更依赖<strong>环境内串行反思</strong>（根据报错日志自我修补）以及在关键中间状态通过<strong>容器快照分叉</strong>做局部小宽度树搜索（如在验证测试集前分叉 $$k=3\sim 4$$ 个补丁候选并直接跑单测选优）。

## 延伸阅读

  - <strong>[Peer-Reviewed · Biometrika 1952]</strong> R. A. Bradley, M. E. Terry. <em>Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons</em>. <em>Biometrika</em>, 39(3/4):324–345, 1952.

  - <strong>[Peer-Reviewed · ICML 1999]</strong> A. Y. Ng, D. Harada, S. Russell. <em>Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping</em>. ICML, 1999.

  - <strong>[Peer-Reviewed · NeurIPS 2022]</strong> L. Ouyang et al. <em>Training language models to follow instructions with human feedback</em>. NeurIPS, 2022.

  - <strong>[Peer-Reviewed · ICML 2023]</strong> L. Gao, J. Schulman, J. Hilton. <em>Scaling Laws for Reward Model Overoptimization</em>. ICML, 2023.

  - <strong>[Peer-Reviewed · ICLR 2024]</strong> H. Lightman et al. <em>Let's Verify Step by Step</em>. ICLR, 2024.

  - <strong>[Peer-Reviewed · ICLR 2025]</strong> C. Snell, J. Lee, K. Xu, A. Kumar. <em>Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Parameters for Reasoning</em>. ICLR, 2025.

  - <strong>[Peer-Reviewed · Nature 2025]</strong> DeepSeek-AI. <em>DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning</em>. <em>Nature</em>, 645(8081), 2025.

  - <strong>[Peer-Reviewed · NeurIPS 2025]</strong> M. Liu et al. <em>ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models</em>. NeurIPS, 2025.

  - <strong>[Landmark Tech Report · 2021]</strong> M. Chen et al. <em>Evaluating Large Language Models Trained on Code</em> ($$\text{pass@}k$$ unbiased estimator). arXiv:2107.03374, 2021.
