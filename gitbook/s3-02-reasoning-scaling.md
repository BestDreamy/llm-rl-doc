# 推理能力涌现与 RL 能力边界 Scaling

{% hint style="info" %}
**本课目标**

  - 从全训练生命周期（Pretraining $$\to$$ Mid-training $$\to$$ SFT $$\to$$ RL）厘清 LLM 推理能力究竟在哪一阶段产生、各阶段如何分工；

  - 深度辨析前沿争议：“RL 究竟只是锐化既有分布（Elicitation），还是能够真正拓展模型能力边界（Boundary Expansion）”；

  - 结合 NVIDIA ProRL / ProRL v2 等长周期 RL 研究，掌握突破熵坍缩与 KL 束缚、持续 Scale RL 训练边界的完整工程算法配方。

{% endhint %}

{% hint style="warning" %}
**技术年轮：新旧概念图谱**

  - <strong>[经典基座演进 · 2020–2022]</strong> GPT-3 预训练先验（2020）、Instruction SFT（2021–2022）与思维链 CoT（Wei et al., 2022）；

  - <strong>[长思考涌现 · 2024–2025.01]</strong> 数学/代码 Mid-training 退火（Qwen2.5 / DeepSeek-V3, 2024）与 <strong>DeepSeek-R1-Zero</strong> 验证 RL 涌现自省；

  - <strong>[边界激辩与长程突破 · 2025.04–2026]</strong> <strong>Yue et al.</strong> 提出 $$\text{pass@}k$$ 锐化质疑（2025.04）；<strong>NVIDIA ProRL / ProRL v2</strong>（2025.05–08）用上千步 KL Reset 证伪“RL 不能拓宽边界”，与多轮 Agentic Horizon Scaling 成为 2025–2026 前沿共识。

{% endhint %}

在经历了 PPO/GRPO 配方普及与 MoE 训推对齐后，研究者面对一个更加本质的哲学与科学拷问：<strong>推理能力究竟是在后训练 RL 中“横空出世”的，还是早已蛰伏于预训练底座之中？当我们持续把 RL 训上千步甚至上万步时，模型到底是在提高“第一枪命中率（$$\text{pass@}1$$）”，还是真能解锁底座即使采样一万次也绝对解不出的全新难题（$$\text{pass@}k$$ 边界突破）？</strong>

## 追本溯源：推理能力到底是在哪个训练阶段诞生的？

回答“LLM 推理能力在哪个阶段产生”，绝不能用单一阶段概括——工程与消融实验清晰表明，现代推理模型的能力是<strong>四阶段接力塑形（Four-Stage Funnel）</strong>的结果，每一阶段承担不可替代的职能（图 8.1 与表 8.1）。

![](assets/s3-02-reasoning-scaling-1.svg)

*图 8.1　大语言模型推理能力产生的四阶段接力漏斗*

**表 8.1　四大训练阶段对 LLM 推理能力的具体贡献与可替代性分析**

| 训练阶段 | 赋予的核心能力 | 代表性实证现象 | 若缺失该阶段会怎样 |
| :--- | :--- | :--- | :--- |
| 1. Pretraining | 符号表征、领域知识、基本逻辑蕴含与潜在可组合原语（Latent Priors） | Yue 等工作验证：纯 Base 模型在大样本 $$\text{pass@}256$$ 下已能偶发给出竞赛级正解 | RL 变成无源之水，模型缺乏知识与基础推理原语，完全无法靠试错起步 |
| 2. Mid-training（退火阶段） | 高密度思维链模式、长下文注意力保持、数学与代码形式化语言惯性 | Qwen2.5-Math/Coder、Llama-3 退火阶段大幅决定后续 RL 起步线（Base Ceiling） | 长链推理中极易语义飘移、重复或忘却前文条件，RL 上限严重受阻 |
| 3. Cold-Start SFT | 结构化输出规范（`<think>`）、可读语言一致性、基础工具 Schema 调用 | R1-Zero 无冷启动即混用中英文且格式杂乱；引入数千条冷启动 SFT 后大幅改善 | 模型并非不能思考，而是难以控制输出结构与可读性，初期极高格式惩罚拖慢收敛 |
| 4. RL（RLVR / Agentic RL） | <strong>策略搜素与元认知调控</strong>：分支回溯（Backtracking）、验证验算、从失败路径折返以及按难度自适应分配 Test-Time Compute | R1-Zero 的 Aha Moment；在固定底座上将 $$\text{pass@}1$$ 从 $$15\%$$ 推升至 $$70\%+$$ | 模型只停留在一次性前向“模仿平滑 CoT”，极易在第一步走岔后一条道走到黑，无法自我纠偏 |

{% hint style="danger" %}
**常见误区**

在讨论 A18 时，面试与研究中存在两种极端误区：

  - <strong>误区一：“推理全靠 RL 凭空创造，Pretraining 只需背知识”</strong>。事实证明，若把未经足够代码/数学预训练或 Mid-training 退火的弱 Base 直接拿去跑 GRPO，几乎不可能靠随机采样攒出正确的长链证明来获得正奖励（Sparse Reward 下的 Cold-Start 死亡谷）；

  - <strong>误区二：“RL 一点新推理都不会，只是像个格式过滤开关”</strong>。正如 DeepSeek-R1 与 Qwen 的消融实验所示，在同等参数和相同数据来源下，仅靠 SFT 模仿静态长 CoT 只能学到“画虎画皮”的冗长模板，一旦题目分布微调、分支变多，准确率急剧跳水；只有 RL 阶段在千万级真实环境试错信号中才能内化出<strong>在不确定处停顿反思、校验边界条件</strong>的动态搜索行为。

{% endhint %}

{% hint style="info" %}
**Agentic RL 场景差异**

在 <strong>Agentic RL</strong> 中，A18 的阶段分工更趋明显：Pretraining 和 SFT 可以教会模型“如何正确写一条 JSON 格式的工具调用请求”，却<strong>极难教会模型如何在真实沙盒返回一行冷冰冰的 `SyntaxError` 或 `HTTP 403` 后调整假设、更换检索词或回滚 git 状态</strong>。因为静态预训练语料极少完整保留真实多轮试错—失败—诊断—成功的全轨迹（通常只展示最终润色好的成功代码），唯有进入交互式环境展开多轮 Agentic RL，模型才能真正习得面向未知动态环境的状态推理与恢复能力。

{% endhint %}

## 尖峰对决：RL 只是“圈出老本”，还是能真拓宽能力边界？

这是 2025–2026 年 RLVR 领域最核心、也最容易吵翻天的理论交锋。有人嘲讽 RL“根本没教模型任何新知识，只是把本来就知道的答案抽出来”；也有人拿出数千步训练曲线反击说模型真的攻克了过去连蒙 256 次都零命中的难题。先看图 8.2，两张图直接揭示两派看似水火不容的真相：当模型只练“短周期单域死扣”时确实会压缩大 $$k$$ 覆盖；但一旦靠多任务 RL 把 5 个基础子步骤成功率各自从 $$0.10$$ 练到 $$0.75$$，整道 5 步奥赛题的一次成功概率会从 $$0.001\%$$ 暴涨两万多倍来到 $$23.73\%$$！

![](assets/s3-02-reasoning-scaling-2.svg)

*图 8.2　RL 能力边界激辩的数学统一视角：短周期纯浓缩路径会挤窄大 $$k$$，而长周期组合泛化靠指数乘法开辟新可达区*

讨论这一边界问题时，领域内统一使用的测量尺子是 <strong>$$\text{pass@}k$$ 曲线</strong>：

$$
\text{pass@}k = 1 - \left( 1 - \hat{p}_{\text{correct}} \right)^k \quad \text{或无偏估计} \quad 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}
$$

其中 $$\text{pass@}1$$ 衡量<strong>第一枪命中率（稳不稳）</strong>，而大 $$k$$（如 $$k=256$$）的 $$\text{pass@}k$$ 则代表<strong>拼命换多种做法试 $$k$$ 次，底座肚子里到底有没有装过这个解法（上限广度）</strong>。右边的无偏组合公式其实非常直观：假设给一道题共生成了 $$n=4$$ 份回答，其中有 $$c=1$$ 份做对（剩下 $$3$$ 份全错）；现在随机从中盲抽 $$k=2$$ 份交卷，全抽到错卷的抽法只有 $$\binom{3}{2}=3$$ 种，总抽法共有 $$\binom{4}{2}=6$$ 种，所以这 2 份里至少含 1 份正确答案的精确无偏概率就是 $$1 - 3/6 = \mathbf{50\%}$$（消除了小样本直接套 $$(1-c/n)^k$$ 带来的偏低估计误差）。

### 观点 A：锐化与引出假说（Elicitation / Sharpening View）

Yue 等人（2025，<em>Does RL Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?</em>）对多种开源 RLVR 模型在 MATH、AIME、LiveCodeBench 等任务上进行了大 $$k$$（高达 $$k=256$$ 甚至 $$1024$$）系统评估，得出了震撼一时的结论：

  - <strong>交叉超越现象</strong>：在 $$k=1$$ 时，RLVR 模型以巨大优势碾压 Base 模型；然而随着 $$k$$ 增大，<strong>Base 模型的 $$\text{pass@}k$$ 曲线持续攀升，并在 $$k \ge 64$$ 或 $$256$$ 处反超甚至显著超越 RLVR 模型！</strong>

  - <strong>机制归因</strong>：在传统数百步短周期 RLVR 中，策略梯度主要起<strong>概率质量浓缩（Sharpening）</strong>作用——它把原本就存在但分散在 Base 模型长尾中的“有效推理子路径”从 $$1\%$$ 提纯到 $$80\%$$，同时顺便压低了策略熵，导致许多非主流解法概率几乎降为零，反而使得大 $$k$$ 覆盖面略微收窄。而<strong>知识蒸馏（从更强教师 Distill）则能真正把大 $$k$$ 上限整条向上抬升</strong>。

{% hint style="info" %}
**同行评审文献原文摘录（短周期 RLVR 边界收敛观察：Yue et al., <em>NeurIPS</em> Oral, 2025）**

<em>“We observe that while RLVR-trained models outperform their base models at smaller values of $$k$$ (e.g., $$k = 1$$), base models achieve higher pass@$$k$$ score when $$k$$ is large. Moreover, we observe that the reasoning capability boundary of LLMs often narrows as RLVR training progresses.”</em>

<strong>译注</strong>：Yue 等人在 <em>NeurIPS</em> 2025 口头报告中揭示了一个犀利现象：常规短周期单域 RL 会让大模型的思路越走越“尖”，单次试水（$$k=1$$）极准，但拼几百次多样性（$$k=256$$）反而不如还没训过 RL 的基座。

{% endhint %}

### 观点 B：突破上限假说（Compositional Discovery & Prolonged RL View）

以 <strong>NVIDIA ProRL</strong>（Prolonged RL）以及一系列关于组合泛化（Compositional Generalization）与环境发现的工作为代表，研究者指出了 Yue 等人实验结论成立的隐含前提——<strong>训练步数太短、任务同质化、且受限于固定 Reference 惩罚过早停滞</strong>。当打破这些限制时，RL 确实能够在严格意义上<strong>拓展能力边界</strong>（令原本 Base 在可观测大 $$k$$ 下零命中 `0%` 的难题变为 `>0%`）：

1.  <strong>组合深度放大效应（Combinatorial Amplification）</strong>：假设解决某项陌生新任务需要连续无误地串联 5 个相对独立的原子推理子技能 $$S_1 \circ S_2 \circ S_3 \circ S_4 \circ S_5$$。尽管每个原子技能都在 Base 模型预训练范围内（单步命中概率各约 $$p_j \approx 0.1$$），但 Base 一次性不出错连走 5 步的概率只有 $$(0.1)^5 = 10^{-5}$$——即使抽样 $$k=1000$$ 次，$$\text{pass@}1000 = 1 - (1-10^{-5})^{1000} \approx 1\%$$，几乎相当于“能力边界之外”。如果通过多任务 RL 课程分别强化每个子步骤的成功先验（把每步命中率提升到 $$p'_j = 0.8$$），组合命中率瞬间跃升为 $$(0.8)^5 = 32.8\%$$，$$\text{pass@}16 > 99.8\%$$！此时 RL 本质上<strong>利用中间演化重新编织了技能连线</strong>，令过去绝无可能采样到的新解变得稳定可及。

2.  <strong>长周期突破熵墙（ProRL 实证）</strong>：NVIDIA ProRL 将 RL 持续训至 $$2000\sim 3000+$$ 步并动态释放 KL 锁链后，在多个高难度逻辑谜题、推理代码合成与多步骤 Reasoning Gym 任务上观测到：<strong>Base 模型即使在极大采样预算（如 $$k=256$$）下准确率仍为 $$0\%$$ 的实例中，ProRL 依然在 $$\text{pass@}1$$ 和 $$\text{pass@}k$$ 上录得显著正突破</strong>，且答案路径创造力指数（Creativity Index）相对 Base 显著上升。

3.  <strong>环境真值交互驱动的新策略发现（Agentic Discovery）</strong>：纯文本数学题里模型只能和自己的先验对话；但在真实编译器/生物分子模拟器/代码执行器中，Agent 试错会不断从外界接收 <strong>Base 语料中从未包含的物理或系统规律状态转移</strong>，从而催生出类似 AlphaGo “第 37 手”的超分布策略迁移。

{% hint style="info" %}
**同行评审文献原文摘录（长周期 ProRL 突破基座天花板实证：Liu et al., <em>NeurIPS</em>, 2025）**

<em>“In this work, we challenge prevailing assumptions by demonstrating that prolonged RL (ProRL) training can uncover novel reasoning strategies that are inaccessible to base models, even under extensive sampling... including scenarios where base models fail entirely regardless of the number of attempts.”</em>

<strong>译注</strong>：NVIDIA 团队发表于 <em>NeurIPS</em> 2025 的 ProRL 直接给出针锋相对的强反例：只要解除 KL 橡皮筋锚定锁死并维持多任务持续探索训练到数千步，RL 完全可以解出基座模型无论抽多少次都彻底失败（0% 命中）的新型推理难题！

{% endhint %}

{% hint style="warning" %}
**直觉解码：拼乐高积木的“指数乘法”与 ProRL 的“橡皮筋松绑术”**

上面两派争论可以用一句话拉平：

  - <strong>为什么短 RL 像“挑水缸”</strong>？如果基地本来有 100 根思路，短周期 RL 只把命中率最高的那 3 根打磨成 90 分，另外 97 根慢慢忘掉，自然 $$k=1$$ 爆表、$$k=256$$ 被老模型反超；

  - <strong>为什么长 RL 真能造新能力</strong>？想象一道需要连续扣准 $$5$$ 块乐高积木的奥赛大题，Base 每块积木单独只有 $$10\%$$ 概率扣对，5 块全对的概率只有 $$0.1^5 = \mathbf{0.001\%}$$（一辈子都碰不上一回，妥妥在能力圈之外）；而如果把 5 种单项能力分别训到 $$80\%$$ 稳度，连扣 5 块的概率一下子暴涨 $$32\,800$$ 倍来到 $$0.8^5 = \mathbf{32.8\%}$$——过去永远解不出的题今天十几遍就搞定！

  - <strong>那为什么普通 GRPO 训到 800 步自己就不动了</strong>？因为公式里死绑着一根栓在老起点 $$\pi_{\text{init}}$$ 上的<strong>橡皮筋（KL 惩罚）</strong>：走得越远，橡皮筋往回拽的力道越大，跑到 800 步时往前探索的力气正好被橡皮筋抵消光！ProRL 的高明之处就是每隔一阵就“把钉子拔出来重新钉在当前位置”（Reference Reset）——安全绳依然在、不会发疯乱说话，却再也不会被几千步前的老锚点死死勒死！

{% endhint %}

{% hint style="info" %}
**案例：组合放大的真实数字演算（$$p=0.10 \to 0.75$$）**

设 Base 模型解单步基础命题的概率为 $$p=0.10$$。面对一道需要将 4 步异构推导（如先几何代换、再不等式放缩、后归纳校验、最后边值特例排错）全部做对的奥赛题：

  - <strong>Base 模型能力表观</strong>：一次性串联成功概率为 $$0.10^4 = 10^{-4}$$。在合理测试预算 $$k=256$$ 下，期望命中次数仅 $$0.0256$$，$$\text{pass@}256 \approx 2.53\%$$；若为 5 步题（$$10^{-5}$$），$$\text{pass@}256 \approx 0.25\%$$（工程观测几乎等于不可解，界外）。

  - <strong>短周期未解耦 RL（仅提升表面信心与主路径温度集中）</strong>：容易过早收敛到前几步熟悉的局部模式，反而在新颖第 3、第 4 步分支处丧失多样性，表现符合 Yue 等人观察的“大 $$k$$ 被 Base 反超”。

  - <strong>长期跨任务 RL（如 ProRL 在丰富子技能环境训练后）</strong>：各原子子能力分布被分别重塑并提升到 $$p'=0.75$$，此时 5 步复杂组合成功概率提升至 $$0.75^5 \approx 23.7\%$$，$$\text{pass@}16 = 1 - (1-0.237)^{16} = 98.7\%$$——<strong>从“采样一千次全灭”变为“十余次必破”，实现了真实可测的能力边界外扩</strong>。

{% endhint %}

## 橡皮筋不断之术：ProRL 如何把 RL 稳定 Scale 到三千步以上？

如果说 DeepSeek-V3.2 从系统和稳定化算子视角扩展了 MoE RL，那么 <strong>NVIDIA ProRL 与 ProRL v2</strong> 则系统剖析了<strong>如何在单模型上把 RL 优化过程持续推进至数千步（Prolonged RL）而不遭遇饱和天花板</strong>。传统 GRPO 往往训到 $$300\sim 800$$ 步即出现平台期，根源在于两大自我扼杀机制：

1.  <strong>Reference Anchor 橡皮筋拉力枯竭</strong>：只要目标里还保留着指向初始冻结模型 $$\pi_{\text{ref}} = \pi_{\text{init}}$$ 的逆向 KL 惩罚 $$\beta D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$，随着 $$\pi_\theta$$ 离底座越来越远，KL 惩罚项绝对值单调暴涨，像一根越拉越紧的橡皮筋最终彻底抵消新正奖励带来的探索梯度；

2.  <strong>探索熵坍缩与优化器惯性硬化</strong>：固定 $$\epsilon$$ 上界剪裁迅速榨干低概率分叉词；Adam 二阶矩动量积累及固定难度题目反复过拟合令策略彻底僵化。

为此，ProRL / ProRL v2 给出了一套高度可复用的 <strong>Scaling RL 训练边界六维配方</strong>（图 8.3）：

![](assets/s3-02-reasoning-scaling-3.svg)

*图 8.3　传统固定参考锚点 RL 与 ProRL 周期性重置 Reference Policy 对长程能力边界突破的差异示意*

1.  <strong>周期性 Reference Policy 与优化器状态重置（KL Reference Reset）</strong>：当监控到验证集性能停滞或 KL 值攀升逼近设定阈值时，将<strong>当前最新策略 $$\pi_\theta$$ 快照提升为全新的参考模型 $$\pi_{\text{ref}} \leftarrow \operatorname{stop\_grad}(\pi_\theta)$$</strong>，并同步清空 Adam 的一阶/二阶动量缓存（Optimizer State Reset）。这巧妙地把原本指向起点、随步数无限增大的全局刚性绳索，转化为只约束单周期局部平滑过渡的<strong>滑动信任域锚点</strong>，允许策略在不崩溃的前提下跨过多个分布盆地持续迁移！

2.  <strong>DAPO Clip-Higher 与熵健康维持</strong>：将正向剪裁上界放宽至 $$\epsilon_{\text{high}}=0.28\sim 0.4$$（配合可选熵正则项），专门保留低概率新思路 token，防止长期训练后期策略退化成低熵确定性背诵机器。

3.  <strong>跨学科高度多样化 Verifiable Task Mixing（多任务混训）</strong>：ProRL 验证了一项反直觉现象——在包含竞赛数学、逻辑谜题（Knights & Knaves、数独/推理迷宫）、代码合成、指令严格遵循与定理证明的<strong>异构多任务池</strong>中混训，不仅不会互相干扰，反而能把在逻辑游戏里学到的严密排查技能迁移到代码调试与数学证明中，整体上限显著优于单域纯数学训练。

4.  <strong>Dynamic Sampling 与渐进式难度课程（Curriculum）</strong>：随着模型变强，大量早期的简单题目全部达成 $$100\%$$ 正确率导致 GRPO 优势为零；必须实时踢出“已掌握全对题”，持续引入或动态合成难度恰处于“局部最优挑战带（$$0.2 \le \text{pass@}k \le 0.7$$）”的新题与反例。

5.  <strong>ProRL v2 精细长度调度（Scheduled Cosine Length Penalty）</strong>：长期 RL 极易学会“堆字数讨好难样本”的冗余习惯；ProRL v2 改用余弦曲线动态调节过长惩罚与软上限阈值，配合 REINFORCE++-baseline 稳健方差缩放与分段上下文渐进拓展（如 $$8\text{k} \to 16\text{k} \to 32\text{k}$$），在不损失短题效率的基础上释放极长程思考潜力。

6.  <strong>与 Test-Time Scaling（验证器/多分支搜索）正向闭环</strong>：训练边界的提升不仅拉高 $$\text{pass@}1$$，还与测试期自洽投票/树搜索形成合力——当 RL 将新难题的底层命中率从 $$0\%$$ 提至 $$15\%$$ 时，测试期仅需 $$N=16\sim 32$$ 并发与 ORM/PRM 筛选即可将该类难题推进至 $$90\%+$$ 可用水平（这也是第 3 章第 3.2节探讨的 Training-Time 与 Test-Time 协同）。

{% hint style="success" %}
**动手试试：PyTorch / 训练循环伪代码实现 ProRL Reference Reset 看门狗**

```python
class ProRLReferenceManager:
    def __init__(self, kl_reset_threshold: float = 0.08, max_steps_per_stage: int = 800):
        self.kl_thresh = kl_reset_threshold
        self.max_steps = max_steps_per_stage
        self.steps_since_reset = 0

    def maybe_reset(self, step: int, mean_kl: float, actor, ref_model, optimizer):
        self.steps_since_reset += 1
        should_reset = (
            mean_kl > self.kl_thresh
            or self.steps_since_reset >= self.max_steps
        )
        if should_reset:
            # 1. 将当前 Actor 权重深拷贝提升为新滑动 Reference 锚点
            ref_model.load_state_dict(actor.state_dict())
            for p in ref_model.parameters():
                p.requires_grad_(False)
            # 2. 重置 Adam exp_avg / exp_avg_sq，避免旧梯度的动量偏置阻碍新阶段探索
            optimizer.state.clear()
            self.steps_since_reset = 0
            print(f"[ProRL Step {step}] Triggered Reference & Optimizer Reset (KL={mean_kl:.4f})")
            return True
        return False
```

<strong>代码逐行拆解</strong>：第 7–10 行是“步数或 KL 熔断看门狗”——一旦模型偏离旧参考起点太远（`mean_kl > 0.08`）或连续走满 800 步，触发重置；第 12–14 行把最新的 `actor` 参数拷进 `ref_model` 并冻结梯度（把橡皮筋锚点拔下来钉到当前山腰位置）；第 16 行调用 `optimizer.state.clear()` 清空 Adam 过去几百步攒下的老动量（否则之前“贴着老起点走”的历史惯性还会继续拽着参数不肯探索新山头）。

{% endhint %}

{% hint style="success" %}
**对照实验与结果实证：组合放大数学验算 + Yue et al. (2025) vs NVIDIA ProRL (2025) 边界实证**

先用精确数值核验 5 步组合推理在单步准确率从 $$0.10$$ 提高到 $$0.75$$ 后的边界突破幅度，再把两篇 <em>NeurIPS</em> 2025 标杆实证放在统一坐标尺度下对照：

```bash
# 数值验算 (5 步串联异构推理任务):
#   Base 基座 (单步成功率 p=0.10): 5步全对 p_seq = 0.001000% -> 即使抽样 k=256 次, pass@256 = 0.2557% (能力界外!)
#   ProRL 后  (单步稳度升至 p=0.75): 5步全对 p_seq = 23.730469% -> 只需抽样 k=16 次,  pass@16  = 98.6890% (跨界突破!)

# 实验 A (Yue et al., NeurIPS 2025 — 常规短周期单域 RLVR on MATH / AIME / LiveCodeBench):
#   Qwen2.5-Base vs GRPO-RLVR (数百步, 固定 KL 锚点, 对称 Clip=0.2):
#     pass@1  : RLVR 大幅领先 Base (概率质量高度集中到主路径)
#     pass@256: Base 反超常规 RLVR! (低熵坍缩压缩了长尾分支, 未突破大 k 上限)

# 实验 B (NVIDIA ProRL / ProRL v2, NeurIPS 2025 — 3,000+ 步 KL Reset + 多域 Task Mixing):
#   在 5 类推理与 Reasoning Gym 基准上评估 pass@1 与 pass@128:
#     不仅 pass@1 大幅领先同基座短 RL 模型, 在多项推理难题与代码任务上 pass@128 同样严格超越 Base!
#     甚至在 Base 采样 k=256 次仍 0% 命中的高阶组合新题上, ProRL v2 依然打出了稳定正成功率!
```

<strong>实验结论</strong>：能力边界是否扩大，直接取决于“是否用 Reference Reset 解除橡皮筋死锁”以及“是否通过异构任务混训放大原子子技能的组合概率”。

{% endhint %}

{% hint style="success" %}
**和系统与工程的联系**

周期性重置 Reference Policy（$$\pi_{\text{ref}} \leftarrow \pi_\theta$$）不仅有算法边界拓展收益，在工程系统里还有一个直接的<strong>显存大红利</strong>：在同步或共卡部署架构中，当你准备执行 Reset 前的最后时刻，若原本需要两套独立权重留驻显存或 CPU 内存（初始 $$\pi_{\text{init}}$$ 与当前 $$\pi_\theta$$），随着滑动更新策略成熟，在需要重置切换瞬间往往可以直接从刚刚广播到推理机的最新 BF16 权重快照覆写 CPU/GPU Ref 缓冲区，而无需永久锁定原始预训练 Checkpoint。另一方面，由于周期重置后策略被允许走出更远的距离，务必配合监控<strong>通用语言流畅度与灾难遗忘评测集（如 IFEval、MMLU-Pro）</strong>，或混入少量通用/OPD 数据防走偏。

{% endhint %}

{% hint style="success" %}
**动手试试：项目一【算法主线 Capstone】正式合龙与全链路总验收（第 8 章）**

将本章的周期滑动锚点 `kl_reset_every=10` 接回 `step3_pg_ppo_grpo.py` 后，由第 1–8 章一路搭建的<strong>独立作品集项目一（`algo_rlvr_reasoner`）正式全部落成！</strong> 从随机基座（`Overall@1=1.7%`）到冷启动 SFT（`46.9%`，`Hard@1=16.7%`）再到 `CISPO+ProRL`（`Overall@1=100.0%`，`Hard@1=100.0%`），一键运行整套算法演进总报告：

```bash
python projects/algo_rlvr_reasoner/run_capstone_algo.py
```

{% endhint %}

{% hint style="info" %}
**本章小结**

  - A18 阐明推理能力跨越“Pretraining（知识与组合原语）$$\to$$ Mid-training（长程 CoT 骨干）$$\to$$ Cold-Start SFT（格式与工具结构）$$\to$$ RL（自省纠错与搜索）”四级接力。

  - A15 厘清短周期、窄任务的 RLVR 往往只起到“锐化与引出底座潜能（Sharpening/Elicitation）”作用，大 $$k$$ 下可被 Base 反超；但凭借<strong>组合深度放大、长期解耦探索与真实环境交互</strong>，RL 能打破原有采样可达极限，实质拓展边界。

  - A16 总结了以 ProRL / ProRL v2 为代表的 Scale 边界六大杠杆：周期性 Reference/Optimizer 重置、Clip-Higher、多域可验证任务混训、动态难度课程、余弦长度惩罚以及与 Test-Time Scaling 协同。

{% endhint %}

## 思考题与追问

1.  <strong>【A18 原题】</strong> LLM 的推理能力是在哪一个训练阶段产生的？Pretraining、Mid-training、SFT、RL 分别起什么核心作用？

2.  <strong>【A15 原题】</strong> RL 究竟能否拓展 LLM 的能力边界？如何调和 Yue 等人（$$\text{pass@}k$$ 反超）与 NVIDIA ProRL（零起点突破）两组貌似矛盾的实验证据？

3.  <strong>【A16 原题】</strong> 结合 ProRL / ProRL v2 等工作，谈谈当 RL 训练步数突破上千步时遇到瓶颈该如何持续 Scale RL 训练边界？

4.  <strong>【追问延伸】</strong> 如果每次 KL 变大就触发 Reference Reset，模型会不会像无头苍蝇一样彻底遗忘预训练语言能力（Reward Hacking 或乱码漂移）？工程上如何给滑动 Reference 加装“安全护栏”？

## 参考答案、Agentic 对比与追问延伸

1.  <strong>A18 解答</strong>：推理能力非单一阶段“无中生有”，而是四阶段协作的结果：Pretraining 埋下世界知识、代码结构与多步组合原语；Mid-training 退火通过密集数学/逻辑数据构筑长程推理惯性；Cold-Start SFT 统一 `<think>` 思考格式与指令对齐，避免冷启动死亡谷；RL 则通过千万次可验证试错激发反思、回溯、验算与算力重分配等高阶搜索元策略。

      <strong>Agentic 差异</strong>：Agentic 多轮交互中的“碰壁诊断—环境试错—错误恢复”能力几乎完全无法通过静态 Pretraining/SFT 直接学会，必须依赖与真实工具沙盒耦合的 RL 交互阶段才能涌现。

2.  <strong>A15 解答</strong>：两组实验看似矛盾实则<strong>边界条件不同</strong>：当训练预算较短（$$<500$$ 步）、单一领域（仅竞赛数学）、持续强绑定初始 KL 锚点且使用常规双向剪裁时，RL 的主要贡献是概率集中（提高 $$\text{pass@}1$$ 但挤压多样性熵，导致大 $$k$$ 略逊 Base）；而一旦借助组合技能拆分提升单步原子概率、通过 ProRL 解除历史 KL 束缚或引入外部真实环境信号，RL 就能跨越采样概率鸿沟，使原本 $$\text{pass@}256 \approx 0\%$$ 的组合新题变得高概率可解，实现了能力边界外扩。

      <strong>Agentic 差异</strong>：Agentic 环境反馈带来了预训练语料之外的新状态转移动力学（例如特定 API 组合报错规律），其能力边界扩展表现得比纯封闭题库推理更直接显著。

3.  <strong>A16 解答</strong>：Scale RL 边界的核心策略围绕 ProRL 谱系展开：（1）<strong>周期性 Reference Policy Reset 与优化器状态清零</strong>，消除随训练增长的 KL 死拉力；（2）<strong>Clip-Higher 与熵管理</strong>保护罕见探索分支；（3）<strong>Dynamic Sampling + 动态难度课程</strong>把算力持续聚焦在 $$0 < \text{pass} < 1$$ 挑战前沿；（4）<strong>多异构领域混训</strong>触发跨任务策略迁移；（5）<strong>ProRL v2 余弦长度调度与分段序列拓展</strong>防止空洞刷长度。

      <strong>Agentic 差异</strong>：Agentic 长周期 Scale 除步数外还需 Scale <strong>环境复杂度与交互轮数课程（Multi-Turn Horizon Scaling）</strong>，由 $$2\sim 4$$ 步浅任务逐步推进至 $$20\sim 50$$ 步长程任务，并结合 TITO 与环境沙盒弹性扩缩。

4.  <strong>追问：ProRL 滑动 Reference 如何防遗忘与跑偏？</strong> 工程上常用的三重护栏包括：（1）保留极小系数或周期校验初始模型锚点 $$\pi_{\text{init}}$$ 上限，一旦通用指令集验证分下跌立即回滚或加大重置周期；（2）在多任务混训池中按比例保留通用对话、安全合规及多老师在线蒸馏（OPD）损失，利用教师分布持续锚定语言底座风格；（3）Reset 触发条件不仅看 KL 值，还需绑定“验证集性能增益趋零且 entropy 尚在安全阈值内”。

## 延伸阅读

  - <strong>[Peer-Reviewed · NeurIPS 2022]</strong> J. Wei et al. <em>Chain-of-Thought Prompting Elicits Reasoning in Large Language Models</em>. NeurIPS, 2022.

  - <strong>[Peer-Reviewed · ICLR 2025]</strong> C. Snell, J. Lee, K. Xu, A. Kumar. <em>Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Parameters for Reasoning</em>. ICLR, 2025.

  - <strong>[Peer-Reviewed · Nature 2025]</strong> DeepSeek-AI. <em>DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning</em>. <em>Nature</em>, 645(8081), 2025.

  - <strong>[Peer-Reviewed · NeurIPS 2025 Oral]</strong> Y. Yue et al. <em>Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?</em> NeurIPS, 2025 (arXiv:2504.13837).

  - <strong>[Peer-Reviewed · NeurIPS 2025]</strong> M. Liu et al. (NVIDIA). <em>ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models</em>. NeurIPS, 2025 (arXiv:2505.24864, 及 <em>ProRL v2</em>).

  - <strong>[Peer-Reviewed · NeurIPS 2025]</strong> Q. Yu et al. <em>DAPO: An Open-Source LLM Reinforcement Learning System at Scale</em>. NeurIPS, 2025.

  - <strong>[Landmark Tech Report · 2021]</strong> M. Chen et al. <em>Evaluating Large Language Models Trained on Code</em> ($$\text{pass@}k$$ unbiased estimator). arXiv:2107.03374, 2021.

  - <strong>[Frontier Preprint · 2025]</strong> K. Gandhi et al. <em>Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs</em>. arXiv:2503.01307, 2025.
