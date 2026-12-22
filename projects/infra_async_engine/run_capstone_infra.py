"""[Infra 主线 Capstone · 第 9-15 章串联总入口]
一键运行完整 Infra 系统栈基准验证，定量对比“朴素同步基线” vs “全栈异步确定性引擎”在显存、碎片、数值稳定性与吞吐上的真实差距。
"""
from __future__ import annotations

import random

from stage1_precision_memory import (
    chunked_cross_entropy_peak,
    compare_int8_vs_fp8_outlier,
    plan_grpo_static_memory_gb,
    simulate_bf16_vs_fp32_master,
)
from stage2_paged_radix_kv import benchmark_kv_allocators
from stage3_parallel_determinism import (
    lpt_pack_sequences,
    simulate_multi_all_reduce_bug,
    verify_batch_invariance,
)
from stage4_async_tito_scheduler import compare_naive_string_vs_tito, simulate_rollout_engines


def run_all(verbose: bool = True):
    bf = simulate_bf16_vs_fp32_master()
    q = compare_int8_vs_fp8_outlier()
    ce = chunked_cross_entropy_peak(total_tokens=16384, vocab_size=152064, chunk_size=512)
    mem_naive = plan_grpo_static_memory_gb(72.0, 8, use_kl=True, shared_weights=False, cpu_offload=False)
    mem_opt = plan_grpo_static_memory_gb(72.0, 8, use_kl=True, shared_weights=True, cpu_offload=True)

    kv = benchmark_kv_allocators()

    rng = random.Random(42)
    lens = [rng.randint(150, 420) if i % 6 != 0 else rng.randint(1800, 4096) for i in range(64)]
    pack = lpt_pack_sequences(lens, num_ranks=8)
    ar = simulate_multi_all_reduce_bug(64)
    bi = verify_batch_invariance()

    tito = compare_naive_string_vs_tito()
    async_res = simulate_rollout_engines()

    if verbose:
        print("=" * 88)
        print("  项目二【Infra 主线 Capstone】：Mini-Async-RL-Engine 全栈压测与对照报告")
        print("=" * 88)
        print(f"[Stage 1 显存与精度] 72B Static: Naive={mem_naive['total_gpu_gb']:.0f} GB -> Shared+Offload={mem_opt['total_gpu_gb']:.0f} GB")
        print(f"                     Pure BF16={bf['pure_bf16']:.6f} (frozen={bool(bf['bf16_frozen'])}) | FP32 Master={bf['fp32_master_bf16_view']:.6f}")
        print(f"                     Outlier: INT8 err={q['int8_rel_err_pct']:.1f}% ({int(q['int8_zeros'])}/7 zeros) | FP8 E4M3 err={q['fp8_rel_err_pct']:.2f}%")
        print(f"                     Chunked CE: {ce['full_logits_gb']:.2f} GB -> {ce['chunk_logits_gb']:.3f} GB ({ce['mem_reduction_x']:.0f}x save, diff={ce['max_loss_diff']:.2e})")
        print(f"[Stage 2 KV 引擎   ] Slab Waste={kv['contiguous_waste_pct']:.2f}% -> Paged(16) Waste={kv['paged_waste_pct']:.2f}% | Radix Hit={kv['radix_prefix_hit_pct']:.2f}%")
        print(f"[Stage 3 并行与确定] 8-Rank Idle: Naive={pack['naive_idle_pct']:.1f}% -> LPT={pack['lpt_idle_pct']:.1f}%")
        print(f"                     Split-K=1({bi['split_k1']:.1f}) vs K=8({bi['split_k8']:.1f}) drift | atomic={int(bi['atomic_unique_outputs'])}/20 | Fixed-Tree diff={bi['invariant_diff']:.1f}")
        print(f"[Stage 4 TITO/异步 ] TITO Drift Guard={bool(tito['token_drift_happened'])} -> preserved {tito['tito_ids']}")
        print(f"                     Unbounded mean_tau={async_res['unbounded_async']['mean_tau']:.2f} -> Bounded+APRIL mean_tau={async_res['bounded_april_async']['mean_tau']:.2f} ({async_res['bounded_april_async']['speedup_vs_sync']:.2f}x goodput!)")
        print("=" * 88)

    return {
        "mem_naive": mem_naive,
        "mem_opt": mem_opt,
        "bf": bf,
        "quant": q,
        "chunked_ce": ce,
        "kv": kv,
        "packing": pack,
        "allreduce": ar,
        "batch_invariance": bi,
        "tito": tito,
        "async": async_res,
    }


if __name__ == "__main__":
    run_all(verbose=True)
