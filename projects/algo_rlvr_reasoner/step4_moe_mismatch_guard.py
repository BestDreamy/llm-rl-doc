"""[算法主线 Capstone · 第 7 章积木]
MoE 训推不一致（路由分叉与级联放大）模拟与三路纠偏策略对比（Naive / TIS / IcePop / R3 Keep-Routing）。

真实还原第 7 章核心机制：
- 推理引擎（FP8 / Split-K 动态 Batch）中的 Top-2 Router 发生微小 logits 抖动，导致部分 Token 选到不同专家；
- 多层残差级联后导致 pi_train / pi_infer 出现尖刺 (rho > 4 或 rho < 0.25)；
- 对比 Naive GRPO、TIS (单边截断)、IcePop (双边 [alpha, beta] 过滤) 与 R3 (Keep-Routing 前向掩码回放)。
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from step1_policy_model import MathProblem, MicroAutoregressiveLM, softmax
from step2_reward_and_preference import eval_pass_at_k, verifiable_reward


class SparseMoEGuardWrapper:
    """在基础策略之上挂载可微 Top-2/8 稀疏专家门控与训推扰动模拟器。"""

    def __init__(self, base: MicroAutoregressiveLM, num_experts: int = 8, top_k: int = 2, seed: int = 55) -> None:
        self.base = base
        self.num_experts = num_experts
        self.top_k = top_k
        rng = random.Random(seed)
        self.router_w = [
            [rng.gauss(0.0, 0.28) for _ in range(base.hidden_dim)]
            for _ in range(num_experts)
        ]
        # 专家各自的轻量残差偏置，使选错专家确实造成概率分布漂移 rho != 1
        self.expert_bias = [0.22 * math.sin(e + 0.7) for e in range(num_experts)]

    def _router_probs(
        self,
        h: Sequence[float],
        noise_std: float,
        rng: random.Random,
        replay_topk: Sequence[int] | None = None,
    ) -> Tuple[List[int], float]:
        logits = [
            sum(self.router_w[e][i] * h[i] for i in range(self.base.hidden_dim))
            + (rng.gauss(0.0, noise_std) if noise_std > 0 else 0.0)
            for e in range(self.num_experts)
        ]
        if replay_topk is not None:
            chosen = list(replay_topk)
        else:
            ranked = sorted(range(self.num_experts), key=lambda e: logits[e], reverse=True)
            chosen = ranked[: self.top_k]

        probs = softmax(logits)
        shift = sum(probs[e] * self.expert_bias[e] for e in chosen)
        return chosen, shift

    def moe_step_logp(
        self,
        prob: MathProblem,
        prev_tokens: Sequence[int],
        step: int,
        target_tok: int,
        noise_std: float,
        rng: random.Random,
        replay_topk: Sequence[int] | None = None,
    ) -> Tuple[float, List[int]]:
        _, h = self.base.step_hidden(prob.features(), prev_tokens)
        experts, shift = self._router_probs(h, noise_std=noise_std, rng=rng, replay_topk=replay_topk)
        raw_logits = self.base.step_logits(h, step)
        # 选定专家组合改变目标 logit 曲线，模拟 60 层残差级联放大效应
        adj_logits = [
            lg + (shift * (4.2 if c % 2 == experts[0] % 2 else -4.2))
            for c, lg in enumerate(raw_logits)
        ]
        probs = softmax(adj_logits)
        return math.log(max(probs[target_tok], 1e-12)), experts


def run_moe_mismatch_comparison(
    sft_base: MicroAutoregressiveLM,
    problems: Sequence[MathProblem],
    eval_problems: Sequence[MathProblem],
    steps: int = 24,
    group_size: int = 8,
    infer_router_noise: float = 0.75,
) -> Dict[str, Dict[str, float]]:
    """在同一份含 FP8/Split-K 推理路由噪声的任务上对比 4 种纠偏模式。"""
    results: Dict[str, Dict[str, float]] = {}

    for mode in ("naive", "tis", "icepop", "r3"):
        rng = random.Random(777)
        policy = sft_base.clone()
        moe = SparseMoEGuardWrapper(policy, seed=55)
        spikes = 0
        route_flips = 0
        masked_tokens = 0
        total_tokens = 0

        for _ in range(steps):
            grads = policy.zero_grad_dict()
            cnt = 0
            for prob in problems:
                trajs = []
                for _ in range(group_size):
                    toks, _, _ = policy.rollout(prob, rng)
                    # 推理端按含噪路由实际生成了行为对数概率 & Top-K 掩码
                    infer_lps = []
                    infer_routes = []
                    for s in range(4):
                        lp_i, r_i = moe.moe_step_logp(prob, toks[:s], s, toks[s], noise_std=infer_router_noise, rng=rng)
                        infer_lps.append(lp_i)
                        infer_routes.append(r_i)
                    rew, _, _ = verifiable_reward(prob, toks)
                    trajs.append((toks, infer_lps, infer_routes, rew))

                rews = [t[3] for t in trajs]
                mean_r = sum(rews) / len(rews)
                std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rews) / len(rews))
                if std_r < 1e-6:
                    continue

                for toks, infer_lps, infer_routes, rew in trajs:
                    adv = rew - mean_r
                    coeffs: List[float] = []
                    for s in range(4):
                        replay = infer_routes[s] if mode == "r3" else None
                        train_lp, tr_routes = moe.moe_step_logp(
                            prob, toks[:s], s, toks[s], noise_std=0.0, rng=rng, replay_topk=replay
                        )
                        if set(tr_routes) != set(infer_routes[s]):
                            route_flips += 1
                        rho = math.exp(max(min(train_lp - infer_lps[s], 8.0), -8.0))
                        total_tokens += 1
                        if rho > 1.8 or rho < 0.55:
                            spikes += 1

                        if mode == "naive":
                            w = rho
                        elif mode == "tis":
                            w = min(rho, 1.5)
                        elif mode == "icepop":
                            if 0.6 <= rho <= 1.6:
                                w = rho
                            else:
                                w = 0.0
                                masked_tokens += 1
                        else:  # r3
                            w = min(max(rho, 0.7), 1.5)

                        coeffs.append(w * adv)

                    policy.accumulate_policy_grad(grads, prob, toks, coeffs)
                    cnt += 1

            if cnt > 0:
                for k_g in list(grads.keys()):
                    grads[k_g] /= cnt
                policy.apply_adam(grads, lr=0.055)

        ev = eval_pass_at_k(policy, eval_problems, k=8, seed=2026)
        ev["mismatch_spikes"] = float(spikes)
        ev["route_flips"] = float(route_flips)
        ev["icepop_masked_pct"] = (masked_tokens / max(total_tokens, 1)) * 100.0
        results[mode] = ev

    return results


if __name__ == "__main__":
    from step1_policy_model import build_math_curriculum, run_sft_cold_start

    tr, ev = build_math_curriculum(seed=42, n_per_tier=10)
    base = MicroAutoregressiveLM(seed=7)
    run_sft_cold_start(base, tr, epochs=10)
    res = run_moe_mismatch_comparison(base, tr, ev, steps=18)
    print("[Step 4 Demo] MoE Mismatch Remediation Comparison:")
    for mode, stats in res.items():
        print(
            f"  {mode:7s}: overall={stats['overall_pass1']*100:5.1f}% | hard@1={stats['hard_pass1']*100:5.1f}% | "
            f"spikes={int(stats['mismatch_spikes']):4d} | masked={stats['icepop_masked_pct']:4.1f}%"
        )
