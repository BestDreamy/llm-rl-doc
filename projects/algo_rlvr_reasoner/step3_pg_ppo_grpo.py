"""[算法主线 Capstone · 第 2, 5, 6, 8 章积木]
从 REINFORCE (+Baseline) -> PPO-Clip (GAE) -> GRPO -> Dr.GRPO -> DAPO -> CISPO -> GSPO -> ProRL KL-Reset。

每一个策略优化变体均实现真实的 importance ratio、裁剪梯度门控与权重更新：
- REINFORCE vs Baseline: 严格无偏降方差
- PPO-Clip: 独立 Critic V_phi + 单边 min-clip
- GRPO: 去 Critic，G 条组内归一化 + k3 KL
- Dr.GRPO: 去掉 /std 难度偏置与 /|y_i| 长度偏置
- DAPO: Clip-Higher (eps_high=0.28) + Dynamic Sampling (丢弃全对/全错组)
- CISPO: Stop-Gradient 裁剪 IS 权重本身，绝不抹除低概率 <think> 探索梯度
- GSPO: 长度归一化序列级几何平均比率 s_i(theta)
- ProRL KL-Reset: 长程训练周期重置 reference 锚点以解锁组合能力边界
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence

from step1_policy_model import MathProblem, MicroAutoregressiveLM, kl_k1_k2_k3
from step2_reward_and_preference import eval_pass_at_k, verifiable_reward


def _safe_ratio(logp_new: float, logp_old: float) -> float:
    return math.exp(max(min(logp_new - logp_old, 12.0), -12.0))


def train_pg_algo(
    policy: MicroAutoregressiveLM,
    problems: Sequence[MathProblem],
    algo: str = "grpo",
    steps: int = 24,
    group_size: int = 8,
    lr: float = 0.055,
    kl_coef: float = 0.14,
    kl_reset_every: int = 0,
    seed: int = 303,
) -> Dict[str, List[float]]:
    """统一训练驱动器，支持 reinforce / reinforce_base / ppo / grpo / dr_grpo / dapo / cispo / gspo。"""
    rng = random.Random(seed)
    ref_model = policy.clone()
    history: Dict[str, List[float]] = {
        "mean_reward": [],
        "grad_var": [],
        "skipped_groups": [],
        "entropy": [],
    }

    for step_idx in range(steps):
        if kl_reset_every > 0 and step_idx > 0 and step_idx % kl_reset_every == 0:
            # 第 8 章 ProRL：解开被老策略锁死的橡皮筋，让能力向新组合边界继续推进
            ref_model = policy.clone()

        grads = policy.zero_grad_dict()
        batch_rewards: List[float] = []
        batch_ents: List[float] = []
        per_sample_grad_norms: List[float] = []
        active_trajs = 0
        skipped = 0

        # 对当前策略采集完整 Rollout Batch (old_logprobs)
        for prob in problems:
            group_data = []
            for _ in range(group_size):
                toks, old_lps, ent = policy.rollout(prob, rng)
                rew, _, _ = verifiable_reward(prob, toks)
                group_data.append((toks, old_lps, rew, ent))
                batch_rewards.append(rew)
                batch_ents.append(ent)

            rewards = [g[2] for g in group_data]
            r_mean = sum(rewards) / len(rewards)
            r_var = sum((r - r_mean) ** 2 for r in rewards) / max(len(rewards), 1)
            r_std = math.sqrt(r_var)

            # DAPO / CISPO Dynamic Sampling: 剔除全对/全错的零对比信号组
            if algo in ("dapo", "cispo", "gspo") and r_std < 1e-6:
                skipped += 1
                continue

            for toks, old_lps, rew, _ in group_data:
                if algo == "reinforce":
                    adv = rew
                elif algo == "reinforce_base":
                    adv = rew - r_mean
                elif algo == "ppo":
                    adv = rew - policy.predict_value(prob)
                elif algo == "grpo":
                    adv = (rew - r_mean) / (r_std + 1e-4)
                else:
                    # Dr.GRPO / DAPO / CISPO / GSPO: 去 /std 难度偏置，直接用无偏中心优势
                    adv = rew - r_mean

                new_lps, _, _ = policy.evaluate_tokens(prob, toks)
                ref_lps, _, _ = ref_model.evaluate_tokens(prob, toks)

                step_coeffs: List[float] = []
                if algo in ("reinforce", "reinforce_base"):
                    step_coeffs = [adv] * 4
                elif algo == "gspo":
                    # 第 6 章 GSPO：长度归一化序列级几何平均比率 s_i(theta)
                    seq_log_ratio = sum(nl - ol for nl, ol in zip(new_lps, old_lps)) / 4.0
                    s_i = math.exp(max(min(seq_log_ratio, 10.0), -10.0))
                    eps_l, eps_h = 0.20, 0.25
                    clipped = (adv > 0 and s_i > 1.0 + eps_h) or (adv < 0 and s_i < 1.0 - eps_l)
                    c = 0.0 if clipped else s_i * adv
                    step_coeffs = [c] * 4
                else:
                    for nl, ol, rl in zip(new_lps, old_lps, ref_lps):
                        rho = _safe_ratio(nl, ol)
                        if algo == "cispo":
                            # 第 6 章 CISPO：Clipped IS Weight 仅截断权重数值，梯度永远不归零
                            w_stopgrad = min(max(rho, 0.5), 1.35)
                            c = w_stopgrad * adv
                        else:
                            eps_low = 0.20
                            eps_high = 0.28 if algo in ("dapo", "dr_grpo") else 0.20
                            clipped = (adv > 0 and rho > 1.0 + eps_high) or (adv < 0 and rho < 1.0 - eps_low)
                            c = 0.0 if clipped else rho * adv

                        # 第 5 章 A8：GRPO/PPO 加 k3 KL 罚项，DAPO/GSPO/CISPO 去掉强 KL 束缚
                        if algo in ("ppo", "grpo", "dr_grpo") and kl_coef > 0.0:
                            # d(k3)/d(logp_theta) = 1 - r = 1 - pi_ref/pi_theta -> 方向上加 kl_coef * (r - 1)
                            _, _, _k3 = kl_k1_k2_k3(nl, rl)
                            r_ref_theta = math.exp(max(min(rl - nl, 8.0), -8.0))
                            c -= kl_coef * (1.0 - r_ref_theta)
                        step_coeffs.append(c)

                sample_grads = policy.zero_grad_dict()
                policy.accumulate_policy_grad(sample_grads, prob, toks, step_coeffs)
                if algo == "ppo":
                    policy.accumulate_value_grad(sample_grads, prob, rew, vf_coef=0.5)

                sgn = math.sqrt(sum(v * v for v in sample_grads.values()))
                per_sample_grad_norms.append(sgn)
                for k_g, v_g in sample_grads.items():
                    grads[k_g] = grads.get(k_g, 0.0) + v_g
                active_trajs += 1

        if active_trajs > 0:
            for k_g in list(grads.keys()):
                grads[k_g] /= active_trajs
            policy.apply_adam(grads, lr=lr)

        mean_gn = sum(per_sample_grad_norms) / max(len(per_sample_grad_norms), 1)
        g_var = sum((g - mean_gn) ** 2 for g in per_sample_grad_norms) / max(len(per_sample_grad_norms), 1)
        history["mean_reward"].append(sum(batch_rewards) / max(len(batch_rewards), 1))
        history["grad_var"].append(g_var)
        history["skipped_groups"].append(float(skipped))
        history["entropy"].append(sum(batch_ents) / max(len(batch_ents), 1))

    return history


if __name__ == "__main__":
    from step1_policy_model import build_math_curriculum, run_sft_cold_start

    tr, ev = build_math_curriculum(seed=42, n_per_tier=10)
    sft = MicroAutoregressiveLM(seed=7)
    run_sft_cold_start(sft, tr, epochs=10)
    print(f"[Baseline SFT] {eval_pass_at_k(sft, ev)}")

    for name, cfg in [
        ("reinforce", {"algo": "reinforce", "steps": 16}),
        ("reinforce_base", {"algo": "reinforce_base", "steps": 16}),
        ("ppo", {"algo": "ppo", "steps": 22}),
        ("grpo", {"algo": "grpo", "steps": 22}),
        ("dapo", {"algo": "dapo", "steps": 26, "kl_reset_every": 10}),
        ("cispo", {"algo": "cispo", "steps": 26, "kl_reset_every": 10}),
    ]:
        m = sft.clone()
        hist = train_pg_algo(m, tr, **cfg)
        ev_res = eval_pass_at_k(m, ev, k=8)
        print(
            f"[{name:14s}] overall={ev_res['overall_pass1']*100:5.1f}% | "
            f"hard@1={ev_res['hard_pass1']*100:5.1f}% | hard@8={ev_res['hard_pass@8']*100:5.1f}% | "
            f"var={hist['grad_var'][-1]:.3f} | ent={ev_res['entropy']:.3f}"
        )
