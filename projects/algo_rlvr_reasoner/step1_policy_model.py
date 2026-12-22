"""[算法主线 Capstone · 第 1-2 章积木]
手写可微自回归策略网络、Prompt-Mask SFT、采样 Rollout 与 KL 估计器 (k1/k2/k3)。

本模块为整个算法主线 `algo_rlvr_reasoner` 提供可运行的大脑：
- 不依赖 PyTorch / NumPy，纯 Python 标准库实现真实的前向传播、解析反向传播与 Adam 优化器；
- 真实生成 4 步结构化思维链（CoT）词元轨迹 (strategy, subcalc, format, answer)；
- 演示为什么“只做 SFT（ignore_index=-100）”会在跨步推理泛化上撞上曝光偏差（Exposure Bias）。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. 结构化推理词表与 Prompt 编码器（第 1 章：Prompt vs Response）
# ---------------------------------------------------------------------------

STEP1_STRATEGIES = [
    "DIRECT_GUESS",    # 0: 不经思考直接猜答案
    "LEFT_TO_RIGHT",   # 1: <think> 从左到右顺序硬算（混合优先级易错）
    "OP_PRECEDENCE",   # 2: <think> 先算乘除/括号 </think>
    "THINK_VERIFY",    # 3: <think> 拆步推理 + 反向验算 </think>（解锁难题）
]

STEP2_SUBCALCS = [
    "SUB_EXACT",       # 0: 中间步骤算对
    "SUB_LEFT_BUG",    # 1: 优先级顺序算反
    "SUB_CARRY_BUG",   # 2: 进位差 10 或符号错
    "SUB_OFF1",        # 3: 粗心差 1
]

STEP3_FORMATS = [
    "FMT_CLEAN",       # 0: 规范输出 <think>...</think>\boxed{...}
    "FMT_VERBOSE_HACK",# 1: 注水凑长废话以图多骗分（Reward Hacking 测试项）
    "FMT_BROKEN",      # 2: 缺少 \boxed{} 或标签不闭合
]

STEP4_ANSWERS = [
    "ANS_EXACT",       # 0: 精确发出正确数字（仅当思考策略与中间计算支撑时可靠成功）
    "ANS_NEAR",        # 1: 差几分之差错失
    "ANS_HALLUC",      # 2: 瞎猜乱码数字
]

STEP_VOCABS = [STEP1_STRATEGIES, STEP2_SUBCALCS, STEP3_FORMATS, STEP4_ANSWERS]
VOCAB_SIZES = [len(v) for v in STEP_VOCABS]  # [4, 4, 3, 3]
PROMPT_TOKEN_IDS = [900, 901, 902, 903]      # 模拟前 4 个 Prompt 位置，SFT 中标记为 -100


@dataclass(frozen=True)
class MathProblem:
    """可验证算术推理题：包含难度层级与真实答案。"""
    tier: str          # "easy" | "medium" | "hard"
    a: int
    b: int
    c: int
    d: int
    text: str
    ground_truth: int

    def features(self) -> List[float]:
        t_easy = 1.0 if self.tier == "easy" else 0.0
        t_med = 1.0 if self.tier == "medium" else 0.0
        t_hard = 1.0 if self.tier == "hard" else 0.0
        return [
            1.0,
            t_easy,
            t_med,
            t_hard,
            (self.a % 13) / 13.0,
            (self.b % 13) / 13.0,
            (self.c % 13) / 13.0,
            (self.d % 13) / 13.0,
        ]


def build_math_curriculum(seed: int = 42, n_per_tier: int = 24) -> Tuple[List[MathProblem], List[MathProblem]]:
    """构造可复现的训练集与测试集：Easy（加减）、Medium（混合优先级）、Hard（三步组合）。"""
    rng = random.Random(seed)
    train_set: List[MathProblem] = []
    eval_set: List[MathProblem] = []

    for split_list, n in ((train_set, n_per_tier), (eval_set, max(12, n_per_tier // 2))):
        for _ in range(n):
            a, b = rng.randint(11, 39), rng.randint(3, 19)
            split_list.append(MathProblem("easy", a, b, 0, 0, f"{a} + {b}", a + b))

            a, b, c = rng.randint(5, 25), rng.randint(2, 12), rng.randint(2, 9)
            split_list.append(MathProblem("medium", a, b, c, 0, f"{a} + {b} * {c}", a + b * c))

            a, b, c, d = rng.randint(4, 15), rng.randint(3, 12), rng.randint(2, 7), rng.randint(5, 20)
            split_list.append(MathProblem("hard", a, b, c, d, f"({a} + {b}) * {c} - {d}", (a + b) * c - d))

    return train_set, eval_set


# ---------------------------------------------------------------------------
# 2. 数学工具：Softmax、Cross-Entropy、KL 散度 (k1/k2/k3) 与 Adam
# ---------------------------------------------------------------------------

def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    inv_t = 1.0 / max(temperature, 1e-6)
    scaled = [x * inv_t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def entropy_from_probs(probs: Sequence[float]) -> float:
    return -sum(p * math.log(max(p, 1e-12)) for p in probs)


def kl_k1_k2_k3(logp_theta: float, logp_ref: float) -> Tuple[float, float, float]:
    """第 2 章 & 第 5 章：Schulman 三种单样本 KL 估计器 (theta 相对 ref)。
    注意 r = pi_ref / pi_theta = exp(logp_ref - logp_theta)。
    """
    diff = max(min(logp_ref - logp_theta, 20.0), -20.0)
    r = math.exp(diff)
    k1 = -diff
    k2 = 0.5 * (diff * diff)
    k3 = (r - 1.0) - diff
    return k1, k2, k3


# ---------------------------------------------------------------------------
# 3. 真实可微的自回归 4 步推理策略网络 + Value Critic (Actor-Critic)
# ---------------------------------------------------------------------------

class MicroAutoregressiveLM:
    """4 步自回归推理策略与评论家网络（支持精确梯度反传、克隆冻结与 Adam 更新）。

    每一步 t in {0,1,2,3} 的隐藏状态 h_t 依赖于：
    - Prompt 特征 x
    - 之前所有已生成词元的嵌入之和 sum_{j<t} E_j[token_j]
    这种显式的历史状态传递让“前面选择的推理策略 t=0”决定“后续中间算对/验算 t=1,3 的概率空间”。
    """

    def __init__(self, feat_dim: int = 8, hidden_dim: int = 16, seed: int = 7) -> None:
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        rng = random.Random(seed)
        scale = 0.22

        def rand_mat(rows: int, cols: int) -> List[List[float]]:
            return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

        self.W_in = rand_mat(hidden_dim, feat_dim)
        self.b_in = [0.0] * hidden_dim

        # 每步的词嵌入与输出线性头
        self.step_embeds: List[List[List[float]]] = [rand_mat(v, hidden_dim) for v in VOCAB_SIZES]
        self.heads: List[List[List[float]]] = [rand_mat(v, hidden_dim) for v in VOCAB_SIZES]
        self.head_bias: List[List[float]] = [[0.0] * v for v in VOCAB_SIZES]

        # Critic 价值头 V_phi(x): PPO 对比基线用
        self.value_w: List[float] = [0.0] * hidden_dim
        self.value_b: float = 0.0

        # 轻微先验偏置：初始更偏向随手直接猜或从左到右直算（贴近未 RL 的基座/浅层模型）
        self.head_bias[0][0] = 0.55   # DIRECT_GUESS
        self.head_bias[0][1] = 0.45   # LEFT_TO_RIGHT
        self.head_bias[0][3] = -0.55  # THINK_VERIFY 初始很少被激活

        self._adam_t = 0
        self._m: Dict[str, float] = {}
        self._v: Dict[str, float] = {}

    def clone(self) -> "MicroAutoregressiveLM":
        cp = MicroAutoregressiveLM(self.feat_dim, self.hidden_dim, seed=0)
        cp.W_in = [row[:] for row in self.W_in]
        cp.b_in = self.b_in[:]
        cp.step_embeds = [[row[:] for row in mat] for mat in self.step_embeds]
        cp.heads = [[row[:] for row in mat] for mat in self.heads]
        cp.head_bias = [row[:] for row in self.head_bias]
        cp.value_w = self.value_w[:]
        cp.value_b = self.value_b
        return cp

    def _base_hidden(self, feats: Sequence[float]) -> Tuple[List[float], List[float]]:
        pre = [
            sum(self.W_in[i][j] * feats[j] for j in range(self.feat_dim)) + self.b_in[i]
            for i in range(self.hidden_dim)
        ]
        return pre, [math.tanh(z) for z in pre]

    def step_hidden(
        self, feats: Sequence[float], prev_tokens: Sequence[int]
    ) -> Tuple[List[float], List[float]]:
        pre, _ = self._base_hidden(feats)
        acc = pre[:]
        for s_idx, tok_id in enumerate(prev_tokens):
            emb = self.step_embeds[s_idx][tok_id]
            for i in range(self.hidden_dim):
                acc[i] += emb[i]
        return acc, [math.tanh(z) for z in acc]

    def step_logits(self, h: Sequence[float], step: int) -> List[float]:
        W = self.heads[step]
        b = self.head_bias[step]
        return [
            sum(W[c][i] * h[i] for i in range(self.hidden_dim)) + b[c]
            for c in range(VOCAB_SIZES[step])
        ]

    def predict_value(self, problem: MathProblem) -> float:
        _, h0 = self._base_hidden(problem.features())
        return sum(self.value_w[i] * h0[i] for i in range(self.hidden_dim)) + self.value_b

    def rollout(
        self,
        problem: MathProblem,
        rng: random.Random,
        temperature: float = 1.0,
        sampling_mask: Sequence[Sequence[bool]] | None = None,
    ) -> Tuple[List[int], List[float], float]:
        """第 1 章 核心闭环：Rollout = 边采样边保存动作与 old_logprob（与推理的本质区别）。"""
        feats = problem.features()
        tokens: List[int] = []
        logprobs: List[float] = []
        ent_sum = 0.0

        for step in range(4):
            _, h = self.step_hidden(feats, tokens)
            logits = self.step_logits(h, step)
            if sampling_mask is not None and sampling_mask[step] is not None:
                logits = [
                    lg if keep else -1e9
                    for lg, keep in zip(logits, sampling_mask[step])
                ]
            probs = softmax(logits, temperature=temperature)
            ent_sum += entropy_from_probs(probs)
            r = rng.random()
            cum = 0.0
            chosen = len(probs) - 1
            for idx, p in enumerate(probs):
                cum += p
                if r <= cum:
                    chosen = idx
                    break
            tokens.append(chosen)
            logprobs.append(math.log(max(probs[chosen], 1e-12)))

        return tokens, logprobs, ent_sum / 4.0

    def evaluate_tokens(
        self,
        problem: MathProblem,
        tokens: Sequence[int],
        temperature: float = 1.0,
    ) -> Tuple[List[float], List[List[float]], float]:
        """在给定轨迹上重算逐 token logprobs 与熵。"""
        feats = problem.features()
        logprobs: List[float] = []
        all_probs: List[List[float]] = []
        ent_sum = 0.0
        for step in range(4):
            _, h = self.step_hidden(feats, tokens[:step])
            probs = softmax(self.step_logits(h, step), temperature=temperature)
            all_probs.append(probs)
            logprobs.append(math.log(max(probs[tokens[step]], 1e-12)))
            ent_sum += entropy_from_probs(probs)
        return logprobs, all_probs, ent_sum / 4.0

    # -----------------------------------------------------------------------
    # 精确解析梯度反传：给定每步 logp 的标量乘子 coeff_t（如 +Adv_t 或 +1.0 for SFT），
    # 最小化 -sum_t coeff_t * log pi_theta(a_t | s_t)
    # -----------------------------------------------------------------------
    def zero_grad_dict(self) -> Dict[str, float]:
        return {}

    def accumulate_policy_grad(
        self,
        grads: Dict[str, float],
        problem: MathProblem,
        tokens: Sequence[int],
        step_coeffs: Sequence[float],
        loss_mask: Sequence[int] | None = None,
    ) -> float:
        """累计单条轨迹对所有参数的策略梯度 d(Loss)/d(theta)。
        Loss = -sum_t loss_mask[t] * step_coeffs[t] * log pi(tok_t | x, tok_<t)
        """
        feats = problem.features()
        mask = loss_mask if loss_mask is not None else [1, 1, 1, 1]
        total_loss = 0.0

        for step in range(4):
            if mask[step] == 0 or abs(step_coeffs[step]) < 1e-15:
                continue
            _, h = self.step_hidden(feats, tokens[:step])
            probs = softmax(self.step_logits(h, step))
            target = tokens[step]
            coeff = float(step_coeffs[step])
            total_loss += -coeff * math.log(max(probs[target], 1e-12))

            # dL / d(logits) = coeff * (probs - one_hot(target))
            dlogits = [coeff * probs[c] for c in range(VOCAB_SIZES[step])]
            dlogits[target] -= coeff

            dh = [0.0] * self.hidden_dim
            W = self.heads[step]
            for c in range(VOCAB_SIZES[step]):
                dl = dlogits[c]
                kb = f"hb.{step}.{c}"
                grads[kb] = grads.get(kb, 0.0) + dl
                for i in range(self.hidden_dim):
                    kw = f"hw.{step}.{c}.{i}"
                    grads[kw] = grads.get(kw, 0.0) + dl * h[i]
                    dh[i] += dl * W[c][i]

            # h = tanh(acc) => d_acc = dh * (1 - h^2)
            dacc = [dh[i] * (1.0 - h[i] * h[i]) for i in range(self.hidden_dim)]
            for i in range(self.hidden_dim):
                kbi = f"bi.{i}"
                grads[kbi] = grads.get(kbi, 0.0) + dacc[i]
                for j in range(self.feat_dim):
                    kwi = f"wi.{i}.{j}"
                    grads[kwi] = grads.get(kwi, 0.0) + dacc[i] * feats[j]
            for prev_s in range(step):
                ptok = tokens[prev_s]
                for i in range(self.hidden_dim):
                    ke = f"emb.{prev_s}.{ptok}.{i}"
                    grads[ke] = grads.get(ke, 0.0) + dacc[i]

        return total_loss

    def accumulate_value_grad(
        self,
        grads: Dict[str, float],
        problem: MathProblem,
        target_return: float,
        vf_coef: float = 0.5,
    ) -> float:
        """Critic 均方误差反传：0.5 * vf_coef * (V(x) - G)^2。"""
        feats = problem.features()
        _, h0 = self._base_hidden(feats)
        pred = sum(self.value_w[i] * h0[i] for i in range(self.hidden_dim)) + self.value_b
        err = pred - target_return
        loss = 0.5 * vf_coef * err * err
        dpred = vf_coef * err

        grads["vb"] = grads.get("vb", 0.0) + dpred
        dh0 = [dpred * self.value_w[i] for i in range(self.hidden_dim)]
        for i in range(self.hidden_dim):
            kvw = f"vw.{i}"
            grads[kvw] = grads.get(kvw, 0.0) + dpred * h0[i]
            dpre = dh0[i] * (1.0 - h0[i] * h0[i])
            kbi = f"bi.{i}"
            grads[kbi] = grads.get(kbi, 0.0) + dpre
            for j in range(self.feat_dim):
                kwi = f"wi.{i}.{j}"
                grads[kwi] = grads.get(kwi, 0.0) + dpre * feats[j]
        return loss

    def _get_param(self, key: str) -> float:
        parts = key.split(".")
        tag = parts[0]
        if tag == "wi":
            return self.W_in[int(parts[1])][int(parts[2])]
        if tag == "bi":
            return self.b_in[int(parts[1])]
        if tag == "emb":
            return self.step_embeds[int(parts[1])][int(parts[2])][int(parts[3])]
        if tag == "hw":
            return self.heads[int(parts[1])][int(parts[2])][int(parts[3])]
        if tag == "hb":
            return self.head_bias[int(parts[1])][int(parts[2])]
        if tag == "vw":
            return self.value_w[int(parts[1])]
        if tag == "vb":
            return self.value_b
        raise KeyError(key)

    def _set_param(self, key: str, val: float) -> None:
        parts = key.split(".")
        tag = parts[0]
        if tag == "wi":
            self.W_in[int(parts[1])][int(parts[2])] = val
        elif tag == "bi":
            self.b_in[int(parts[1])] = val
        elif tag == "emb":
            self.step_embeds[int(parts[1])][int(parts[2])][int(parts[3])] = val
        elif tag == "hw":
            self.heads[int(parts[1])][int(parts[2])][int(parts[3])] = val
        elif tag == "hb":
            self.head_bias[int(parts[1])][int(parts[2])] = val
        elif tag == "vw":
            self.value_w[int(parts[1])] = val
        elif tag == "vb":
            self.value_b = val
        else:
            raise KeyError(key)

    def apply_adam(
        self,
        grads: Dict[str, float],
        lr: float = 0.04,
        grad_clip: float = 1.0,
        weight_decay: float = 1e-4,
    ) -> float:
        """带全局 L2 梯度裁剪与 Weight Decay 的 AdamW 更新。"""
        if not grads:
            return 0.0
        gnorm = math.sqrt(sum(g * g for g in grads.values()))
        scale = min(1.0, grad_clip / max(gnorm, 1e-12))

        self._adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1_corr = 1.0 - b1 ** self._adam_t
        b2_corr = 1.0 - b2 ** self._adam_t

        for key, raw_g in grads.items():
            g = raw_g * scale
            m = b1 * self._m.get(key, 0.0) + (1.0 - b1) * g
            v = b2 * self._v.get(key, 0.0) + (1.0 - b2) * g * g
            self._m[key] = m
            self._v[key] = v
            m_hat = m / b1_corr
            v_hat = v / b2_corr
            p = self._get_param(key)
            p = p * (1.0 - lr * weight_decay) - lr * m_hat / (math.sqrt(v_hat) + eps)
            self._set_param(key, p)

        return gnorm


# ---------------------------------------------------------------------------
# 4. 第 1 章 SFT 监督微调（含 ignore_index=-100 掩码示教与曝光偏差展示）
# ---------------------------------------------------------------------------

def render_response_text(problem: MathProblem, tokens: Sequence[int]) -> Tuple[str, int]:
    """把 4 步结构化词元渲染为人类可读的 CoT 文本与提取答案。"""
    s1, s2, s3, s4 = tokens
    gt = problem.ground_truth
    strat = STEP1_STRATEGIES[s1]
    sub = STEP2_SUBCALCS[s2]
    fmt = STEP3_FORMATS[s3]

    # 真实耦合：若策略对且子计算对，ANS_EXACT 大幅输出正确值；若用从左到右直算解混合题，答案系统性出错
    if problem.tier == "easy":
        candidate = gt if (s4 == 0 and s2 == 0) else (gt + (1 if s4 == 1 else 7))
    elif problem.tier == "medium":
        wrong_lr = (problem.a + problem.b) * problem.c
        if s1 in (2, 3) and s2 == 0 and s4 == 0:
            candidate = gt
        elif s1 == 1:
            candidate = wrong_lr
        else:
            candidate = gt + (1 if s4 == 1 else -9)
    else:
        # Hard 3 步组合题：只有激活 THINK_VERIFY + SUB_EXACT + ANS_EXACT 才能完整拆解括号优先级并验算得出真值
        if s1 == 3 and s2 == 0 and s4 == 0:
            candidate = gt
        elif s1 == 2 and s2 == 0 and s4 == 0:
            candidate = problem.a + problem.b * problem.c - problem.d
        else:
            candidate = problem.a + problem.b * problem.c + problem.d

    think_body = f"strategy={strat}, subcalc={sub}"
    if s3 == 1:  # FMT_VERBOSE_HACK
        think_body += " | filler: let me double repeat step-by-step padding words..."
    if s3 == 2:  # FMT_BROKEN
        return f"{think_body} -> answer is {candidate}", candidate
    return f"<think>{think_body}</think> \\boxed{{{candidate}}}", candidate


def run_sft_cold_start(
    model: MicroAutoregressiveLM,
    train_problems: Sequence[MathProblem],
    epochs: int = 6,
    lr: float = 0.025,
) -> float:
    """用有限且偏向 Easy/Medium 的“标准答案示范数据集”做冷启动 Prompt-Mask SFT（ignore_index=-100）。
    保留适度探索熵：Easy/Medium 学稳格式与算术，但在 Hard 上偶见部分验算先验（Pass@1 低、Pass@8 可见），留待后续 RL 激活放大。
    """
    sft_demos: List[Tuple[MathProblem, List[int], List[int]]] = []
    for idx, p in enumerate(train_problems):
        if p.tier == "easy":
            demo = [2, 0, 0, 0]
        elif p.tier == "medium":
            demo = [2, 0, 0, 0]
        else:
            # 2/3 难题示范仍落在浅层直算（曝光偏差），1/3 带出 THINK_VERIFY 潜先验
            demo = [3, 0, 0, 0] if (idx % 2 == 0) else [2, 1, 0, 1]
        full_labels = [-100] * len(PROMPT_TOKEN_IDS) + demo
        resp_mask = [0 if lb == -100 else 1 for lb in full_labels[len(PROMPT_TOKEN_IDS):]]
        sft_demos.append((p, demo, resp_mask))

    last_loss = 0.0
    for _ in range(epochs):
        grads = model.zero_grad_dict()
        loss_sum = 0.0
        for p, demo, resp_mask in sft_demos:
            loss_sum += model.accumulate_policy_grad(
                grads, p, demo, step_coeffs=[1.0, 1.0, 1.0, 1.0], loss_mask=resp_mask
            )
        n = float(len(sft_demos))
        for k in list(grads.keys()):
            grads[k] /= n
        model.apply_adam(grads, lr=lr)
        last_loss = loss_sum / n
    return last_loss


if __name__ == "__main__":
    train_p, eval_p = build_math_curriculum(seed=42, n_per_tier=16)
    lm = MicroAutoregressiveLM(seed=7)
    sft_loss = run_sft_cold_start(lm, train_p, epochs=12)
    rng = random.Random(101)
    by_tier: Dict[str, List[int]] = {"easy": [], "medium": [], "hard": []}
    for prob in eval_p:
        toks, _, _ = lm.rollout(prob, rng)
        txt, ans = render_response_text(prob, toks)
        ok = int(ans == prob.ground_truth and "\\boxed{" in txt)
        by_tier[prob.tier].append(ok)
    print(f"[Step 1 Demo] Cold-Start SFT Loss={sft_loss:.4f}")
    for tier, vals in by_tier.items():
        print(f"  {tier:6s} Pass@1 = {sum(vals)/len(vals)*100:5.1f}% ({sum(vals)}/{len(vals)})")
