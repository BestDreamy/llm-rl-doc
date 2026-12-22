"""[算法主线 Capstone · 第 1-8 章串联总入口]
一键完整复现大语言模型强化学习算法从零到一的全链路实验演进：
  1. 未微调基座 (Base)
  2. 冷启动监督微调 (SFT, ignore_index=-100) -> 暴露跨步推理曝光偏差
  3. 偏好对齐与在线蒸馏 (Plain DPO vs Cal-DPO vs OPD)
  4. 策略梯度演进 (REINFORCE -> PPO-Clip -> GRPO -> DAPO+CISPO+KL-Reset)
  5. MoE 训推偏移防护 (Naive vs TIS vs IcePop vs R3)
"""
from __future__ import annotations

from step1_policy_model import MicroAutoregressiveLM, build_math_curriculum, run_sft_cold_start
from step2_reward_and_preference import (
    build_preference_pairs,
    build_strong_teacher,
    eval_pass_at_k,
    train_dpo,
    train_opd,
)
from step3_pg_ppo_grpo import train_pg_algo
from step4_moe_mismatch_guard import run_moe_mismatch_comparison


def run_all(verbose: bool = True):
    train_p, eval_p = build_math_curriculum(seed=42, n_per_tier=12)

    base = MicroAutoregressiveLM(seed=7)
    base_res = eval_pass_at_k(base, eval_p, k=8)

    sft = base.clone()
    sft_loss = run_sft_cold_start(sft, train_p, epochs=6)
    sft_res = eval_pass_at_k(sft, eval_p, k=8)

    pairs = build_preference_pairs(train_p)
    dpo_plain = sft.clone()
    dpo_plain_stat = train_dpo(dpo_plain, sft, pairs, steps=24, beta=0.65, nll_coef=0.0)
    dpo_plain_res = eval_pass_at_k(dpo_plain, eval_p, k=8)

    dpo_cal = sft.clone()
    dpo_cal_stat = train_dpo(dpo_cal, sft, pairs, steps=24, beta=0.65, nll_coef=0.18)
    dpo_cal_res = eval_pass_at_k(dpo_cal, eval_p, k=8)

    opd_stu = sft.clone()
    train_opd(opd_stu, build_strong_teacher(), train_p, steps=18)
    opd_res = eval_pass_at_k(opd_stu, eval_p, k=8)

    ppo_m = sft.clone()
    ppo_hist = train_pg_algo(ppo_m, train_p, algo="ppo", steps=24)
    ppo_res = eval_pass_at_k(ppo_m, eval_p, k=8)

    grpo_m = sft.clone()
    grpo_hist = train_pg_algo(grpo_m, train_p, algo="grpo", steps=24, kl_coef=0.14)
    grpo_res = eval_pass_at_k(grpo_m, eval_p, k=8)

    dapo_prorl_m = sft.clone()
    dapo_hist = train_pg_algo(dapo_prorl_m, train_p, algo="cispo", steps=30, kl_coef=0.0, kl_reset_every=10)
    dapo_res = eval_pass_at_k(dapo_prorl_m, eval_p, k=8)

    moe_res = run_moe_mismatch_comparison(sft, train_p, eval_p, steps=24)

    summary = {
        "base": base_res,
        "sft": sft_res,
        "dpo_plain": {**dpo_plain_res, **dpo_plain_stat},
        "dpo_cal": {**dpo_cal_res, **dpo_cal_stat},
        "opd": opd_res,
        "ppo": {**ppo_res, "grad_var": ppo_hist["grad_var"][-1]},
        "grpo": {**grpo_res, "grad_var": grpo_hist["grad_var"][-1]},
        "dapo_cispo_prorl": {**dapo_res, "grad_var": dapo_hist["grad_var"][-1]},
        "moe": moe_res,
    }

    if verbose:
        print("=" * 84)
        print("  项目一【算法主线 Capstone】：Tiny-RLVR-Reasoner 全阶段实证演进报告")
        print("=" * 84)
        print(f"Stage 0 Base Random   | Overall@1={base_res['overall_pass1']*100:5.1f}% | Hard@1={base_res['hard_pass1']*100:5.1f}% | Hard@8={base_res['hard_pass@8']*100:5.1f}%")
        print(f"Stage 1 Cold-Start SFT| Overall@1={sft_res['overall_pass1']*100:5.1f}% | Hard@1={sft_res['hard_pass1']*100:5.1f}% | Hard@8={sft_res['hard_pass@8']*100:5.1f}% (loss={sft_loss:.3f})")
        print(f"Stage 2 Plain DPO     | Overall@1={dpo_plain_res['overall_pass1']*100:5.1f}% | Hard@1={dpo_plain_res['hard_pass1']*100:5.1f}% | chosen_logp delta={dpo_plain_stat['chosen_delta']:+.3f}")
        print(f"Stage 2 Cal-DPO (NLL) | Overall@1={dpo_cal_res['overall_pass1']*100:5.1f}% | Hard@1={dpo_cal_res['hard_pass1']*100:5.1f}% | chosen_logp delta={dpo_cal_stat['chosen_delta']:+.3f}")
        print(f"Stage 2 Online OPD    | Overall@1={opd_res['overall_pass1']*100:5.1f}% | Hard@1={opd_res['hard_pass1']*100:5.1f}% | Hard@8={opd_res['hard_pass@8']*100:5.1f}%")
        print(f"Stage 3 PPO-Clip(GAE) | Overall@1={ppo_res['overall_pass1']*100:5.1f}% | Hard@1={ppo_res['hard_pass1']*100:5.1f}% | Hard@8={ppo_res['hard_pass@8']*100:5.1f}%")
        print(f"Stage 3 GRPO (k3 KL)  | Overall@1={grpo_res['overall_pass1']*100:5.1f}% | Hard@1={grpo_res['hard_pass1']*100:5.1f}% | Hard@8={grpo_res['hard_pass@8']*100:5.1f}%")
        print(f"Stage 3 CISPO+ProRL   | Overall@1={dapo_res['overall_pass1']*100:5.1f}% | Hard@1={dapo_res['hard_pass1']*100:5.1f}% | Hard@8={dapo_res['hard_pass@8']*100:5.1f}% | ent={dapo_res['entropy']:.3f}")
        print("-" * 84)
        print("Stage 4 MoE 训推纠偏对比 (推理路由噪声 sigma=0.75):")
        for mode, st in moe_res.items():
            print(f"  {mode:7s} -> Overall@1={st['overall_pass1']*100:5.1f}% | Hard@1={st['hard_pass1']*100:5.1f}% | Spikes={int(st['mismatch_spikes']):4d} | Flips={int(st['route_flips']):4d} | Masked={st['icepop_masked_pct']:4.1f}%")
        print("=" * 84)

    return summary


if __name__ == "__main__":
    run_all(verbose=True)
