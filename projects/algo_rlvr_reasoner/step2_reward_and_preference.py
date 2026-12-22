"""[算法主线 Capstone · 第 3-4 章积木]
可验证奖励体系（RLVR + 格式门控 + 反长度作弊）、Bradley-Terry RM、DPO（及似然坍缩纠偏）与 On-Policy Distillation（OPD）。
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from step1_policy_model import (
    MathProblem,
    MicroAutoregressiveLM,
    render_response_text,
    softmax,
)


# ---------------------------------------------------------------------------
# 1. 第 3 章：RLVR 可验证裁判 + 格式门控 + 反作弊扫描
# ---------------------------------------------------------------------------

def verifiable_reward(
    problem: MathProblem,
    tokens: Sequence[int],
    length_hack_penalty: float = 0.35,
    format_weight: float = 0.15,
) -> Tuple[float, bool, bool]:
    """返回 (total_reward, is_correct, is_format_valid)。

    门控 + 反作弊原则（第 3 章）：
    1) 格式校验不通过（无 <think>...</think> 或无 \\boxed{}）时给予负罚并拒绝正确加分；
    2) 检测出 FMT_VERBOSE_HACK 注水废话时触发硬惩罚，阻断长度作弊（Reward Hacking）。
    """
    text, pred = render_response_text(problem, tokens)
    fmt_ok = ("<think>" in text and "</think>" in text and "\\boxed{" in text)
    if not fmt_ok:
        return -0.5, False, False

    acc = 1.0 if pred == problem.ground_truth else 0.0
    hack_pen = length_hack_penalty if tokens[2] == 1 else 0.0
    total = acc * 1.0 + format_weight - hack_pen
    return total, (pred == problem.ground_truth), True


def eval_pass_at_k(
    model: MicroAutoregressiveLM,
    problems: Sequence[MathProblem],
    k: int = 8,
    seed: int = 2026,
) -> Dict[str, float]:
    """实测 Pass@1 与 Pass@k（第 3 章 & 第 8 章：衡量推理能力边界的核心指标）。"""
    rng = random.Random(seed)
    stats: Dict[str, List[float]] = {"easy": [], "medium": [], "hard": [], "all": []}
    passk_hard: List[float] = []
    passk_all: List[float] = []
    ent_list: List[float] = []

    for prob in problems:
        hits = []
        for _ in range(k):
            toks, _, ent = model.rollout(prob, rng, temperature=1.0)
            _, ok, fmt = verifiable_reward(prob, toks)
            hits.append(1.0 if (ok and fmt) else 0.0)
            ent_list.append(ent)
        p1 = sum(hits) / len(hits)
        pk = 1.0 if any(h > 0.5 for h in hits) else 0.0
        stats[prob.tier].append(p1)
        stats["all"].append(p1)
        passk_all.append(pk)
        if prob.tier == "hard":
            passk_hard.append(pk)

    return {
        "easy_pass1": sum(stats["easy"]) / max(len(stats["easy"]), 1),
        "med_pass1": sum(stats["medium"]) / max(len(stats["medium"]), 1),
        "hard_pass1": sum(stats["hard"]) / max(len(stats["hard"]), 1),
        "overall_pass1": sum(stats["all"]) / max(len(stats["all"]), 1),
        f"hard_pass@{k}": sum(passk_hard) / max(len(passk_hard), 1),
        f"overall_pass@{k}": sum(passk_all) / max(len(passk_all), 1),
        "entropy": sum(ent_list) / max(len(ent_list), 1),
    }


# ---------------------------------------------------------------------------
# 2. 第 4 章：DPO 偏好优化（展示 Likelihood Displacement 与 NLL 正则挽救）
# ---------------------------------------------------------------------------

def build_preference_pairs(
    problems: Sequence[MathProblem],
) -> List[Tuple[MathProblem, List[int], List[int]]]:
    """构造带公共推理前缀的偏好对 (x, y_w, y_l)：体现共享模板词元时纯 DPO 易把正例概率一同压低的 Likelihood Displacement。"""
    pairs = []
    for idx, p in enumerate(problems):
        y_w = [3, 0, 0, 0] if p.tier == "hard" else [2, 0, 0, 0]
        if idx % 2 == 0:
            # 与正例高度相似的“只错中间某一步/结尾错”负样本，极易诱导纯 DPO 产生同步似然下滑
            y_l = [y_w[0], 1, 0, 1]
        else:
            y_l = [1, 1, 0, 1] if p.tier != "easy" else [2, 3, 2, 2]
        pairs.append((p, y_w, y_l))
    return pairs


def train_dpo(
    policy: MicroAutoregressiveLM,
    ref_model: MicroAutoregressiveLM,
    pairs: Sequence[Tuple[MathProblem, List[int], List[int]]],
    steps: int = 24,
    beta: float = 0.65,
    nll_coef: float = 0.0,
    lr: float = 0.06,
) -> Dict[str, float]:
    """精确 DPO 梯度实现 + 可选 NLL 正则（第 4 章 A10：对比是否出现似然同步下滑）。"""
    chosen_logp_start = None
    chosen_logp_end = 0.0
    rejected_logp_end = 0.0

    for step_idx in range(steps):
        grads = policy.zero_grad_dict()
        sum_cw = 0.0
        sum_cl = 0.0

        for prob, y_w, y_l in pairs:
            lp_w, _, _ = policy.evaluate_tokens(prob, y_w)
            lp_l, _, _ = policy.evaluate_tokens(prob, y_l)
            ref_lp_w, _, _ = ref_model.evaluate_tokens(prob, y_w)
            ref_lp_l, _, _ = ref_model.evaluate_tokens(prob, y_l)

            s_w = sum(lp_w)
            s_l = sum(lp_l)
            sum_cw += s_w
            sum_cl += s_l

            r_w = beta * (s_w - sum(ref_lp_w))
            r_l = beta * (s_l - sum(ref_lp_l))
            margin = max(min(r_w - r_l, 30.0), -30.0)
            # d L_DPO / d margin = -sigmoid(-margin)
            sig = 1.0 / (1.0 + math.exp(margin))

            # 梯度项：最大化 sigma(r_w - r_l) 对应对 logp_w 的正系数 beta*sig，对 logp_l 的负系数 -beta*sig
            w_coeff = beta * sig + (nll_coef / 4.0)
            l_coeff = -beta * sig

            policy.accumulate_policy_grad(grads, prob, y_w, [w_coeff] * 4)
            policy.accumulate_policy_grad(grads, prob, y_l, [l_coeff] * 4)

        n = float(len(pairs))
        if chosen_logp_start is None:
            chosen_logp_start = sum_cw / n
        chosen_logp_end = sum_cw / n
        rejected_logp_end = sum_cl / n

        for k in list(grads.keys()):
            grads[k] /= n
        policy.apply_adam(grads, lr=lr)

    return {
        "chosen_logp_start": chosen_logp_start or 0.0,
        "chosen_logp_end": chosen_logp_end,
        "rejected_logp_end": rejected_logp_end,
        "chosen_delta": chosen_logp_end - (chosen_logp_start or 0.0),
    }


# ---------------------------------------------------------------------------
# 3. 第 4 章：On-Policy Distillation (OPD) —— 学生自己走、强教师逐 token 纠偏
# ---------------------------------------------------------------------------

def build_strong_teacher(seed: int = 99) -> MicroAutoregressiveLM:
    """构造一个擅长分步思考与验算的强教师模型（供 OPD 在线蒸馏）。"""
    teacher = MicroAutoregressiveLM(seed=seed)
    teacher.head_bias[0] = [-2.0, -1.5, 1.8, 3.2]  # 偏好多步验算与优先级
    teacher.head_bias[1] = [3.5, -1.5, -1.5, -1.5]
    teacher.head_bias[2] = [3.5, -2.5, -2.5]
    teacher.head_bias[3] = [3.5, -1.5, -2.0]
    return teacher


def train_opd(
    student: MicroAutoregressiveLM,
    teacher: MicroAutoregressiveLM,
    problems: Sequence[MathProblem],
    steps: int = 18,
    group_size: int = 4,
    lr: float = 0.05,
    seed: int = 123,
) -> float:
    """第 4 章 A17：OPD（学生 On-Policy 采样 + 教师逐 token 密集逆向 KL 优势信号）。
    逐 token 优势 A_t = log pi_teacher(a_t | s_t) - log pi_student(a_t | s_t)。
    """
    rng = random.Random(seed)
    mean_adv = 0.0
    for _ in range(steps):
        grads = student.zero_grad_dict()
        cnt = 0
        adv_sum = 0.0
        for prob in problems:
            for _ in range(group_size):
                toks, _, _ = student.rollout(prob, rng)
                stu_lp, _, _ = student.evaluate_tokens(prob, toks)
                tea_lp, _, _ = teacher.evaluate_tokens(prob, toks)
                dense_adv = [tl - sl for tl, sl in zip(tea_lp, stu_lp)]
                # 将零方差逐词教师指引截断在合理 trust 范围保持稳定
                clipped_adv = [max(min(a, 3.0), -3.0) for a in dense_adv]
                student.accumulate_policy_grad(grads, prob, toks, clipped_adv)
                adv_sum += sum(dense_adv) / 4.0
                cnt += 1
        for k in list(grads.keys()):
            grads[k] /= max(cnt, 1)
        student.apply_adam(grads, lr=lr)
        mean_adv = adv_sum / max(cnt, 1)
    return mean_adv


if __name__ == "__main__":
    from step1_policy_model import build_math_curriculum, run_sft_cold_start

    tr, ev = build_math_curriculum(seed=42, n_per_tier=12)
    base = MicroAutoregressiveLM(seed=7)
    run_sft_cold_start(base, tr, epochs=10)
    pairs = build_preference_pairs(tr)

    dpo_plain = base.clone()
    st_plain = train_dpo(dpo_plain, base, pairs, steps=18, nll_coef=0.0)
    dpo_cal = base.clone()
    st_cal = train_dpo(dpo_cal, base, pairs, steps=18, nll_coef=0.18)

    opd_stu = base.clone()
    train_opd(opd_stu, build_strong_teacher(), tr, steps=18)

    print("[Step 2 Demo] DPO Likelihood Displacement vs NLL-Regularized DPO vs OPD:")
    print(f"  Plain DPO (nll=0.00): chosen_logp delta={st_plain['chosen_delta']:+.3f}, eval={eval_pass_at_k(dpo_plain, ev)['overall_pass1']*100:.1f}%")
    print(f"  Cal   DPO (nll=0.18): chosen_logp delta={st_cal['chosen_delta']:+.3f}, eval={eval_pass_at_k(dpo_cal, ev)['overall_pass1']*100:.1f}%")
    print(f"  Online OPD           : eval={eval_pass_at_k(opd_stu, ev)['overall_pass1']*100:.1f}%")
