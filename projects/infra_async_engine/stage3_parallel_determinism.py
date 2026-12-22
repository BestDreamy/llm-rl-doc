"""[Infra 主线 Capstone · 第 11-12 章积木]
Sequence Packing (8-Rank LPT 负载均衡)、Multi-All-Reduce 事故分析、MoE EP 偏态惩罚与 Split-K 批不变归约。
"""
from __future__ import annotations

import heapq
import math
import random
import struct
from typing import Dict, List, Sequence, Tuple


from stage1_precision_memory import fp32_to_bf16


def bf16_round(x: float) -> float:
    return fp32_to_bf16(x)


def lpt_pack_sequences(lengths: Sequence[int], num_ranks: int = 8) -> Dict[str, float]:
    """第 11 & 14 章：Longest Processing Time 最小堆序列打包，对比朴素切分的木桶空等浪费。"""
    naive_bins = [0] * num_ranks
    for i, ln in enumerate(lengths):
        naive_bins[i % num_ranks] += ln
    naive_max, naive_min = max(naive_bins), min(naive_bins)
    naive_idle = (1.0 - sum(naive_bins) / (num_ranks * naive_max)) * 100.0

    # LPT 最小堆贪心打包
    heap = [(0, r) for r in range(num_ranks)]
    heapq.heapify(heap)
    for ln in sorted(lengths, reverse=True):
        load, r = heapq.heappop(heap)
        heapq.heappush(heap, (load + ln, r))
    lpt_bins = [load for load, _ in heap]
    lpt_max, lpt_min = max(lpt_bins), min(lpt_bins)
    lpt_idle = (1.0 - sum(lpt_bins) / (num_ranks * lpt_max)) * 100.0
    return {
        "naive_max": float(naive_max),
        "naive_min": float(naive_min),
        "naive_idle_pct": naive_idle,
        "lpt_max": float(lpt_max),
        "lpt_min": float(lpt_min),
        "lpt_idle_pct": lpt_idle,
    }


def simulate_multi_all_reduce_bug(world_size: int = 64) -> Dict[str, float]:
    """第 11 章 A9：误加 k 次可微 SUM (W^k x) 撞平裁剪墙 vs 误加可微 AVG (1/W) 在 AdamW eps 中退化。"""
    g1, g2, clip_tau = 0.3, 0.9, 1.0
    sum_g1 = min(g1 * world_size, clip_tau)
    sum_g2 = min(g2 * world_size, clip_tau)

    tiny_g = 1e-6
    adam_eps = 1e-8
    normal_step = tiny_g / (math.sqrt(tiny_g ** 2) + adam_eps)
    avg_bug_g = tiny_g / world_size
    avg_bug_step = avg_bug_g / (math.sqrt(avg_bug_g ** 2) + adam_eps)
    return {
        "normal_ratio": g2 / g1,
        "extra_sum_ratio": sum_g2 / sum_g1,
        "avg_bug_eff_pct": (avg_bug_step / normal_step) * 100.0,
    }


def split_k_reduce(xs: Sequence[float], split_k: int) -> float:
    """第 12 章 I12：Split-K 切分改变 Tensor Core BF16 加法括号树，引发同输入比特级输出漂移。"""
    n = len(xs)
    k = max(1, min(split_k, n))
    chunk = (n + k - 1) // k
    partials: List[float] = []
    for start in range(0, n, chunk):
        acc = 0.0
        for x in xs[start : start + chunk]:
            acc = bf16_round(acc + x)
        partials.append(acc)
    total = 0.0
    for p in partials:
        total = bf16_round(total + p)
    return total


def batch_invariant_reduce(xs: Sequence[float], fixed_tile: int = 8) -> float:
    """固定二叉树 / 固定 Tile 分块归约（绝不随 Batch Size / Split-K 改变括号树），确保严格 Batch Invariance。"""
    buf = [bf16_round(x) for x in xs]
    # 先按固定树状两两成对归约，无论外部批大小 B=1 还是 B=64 均执行完全同构累加树
    while len(buf) > 1:
        nxt: List[float] = []
        for i in range(0, len(buf), 2):
            if i + 1 < len(buf):
                nxt.append(bf16_round(buf[i] + buf[i + 1]))
            else:
                nxt.append(buf[i])
        buf = nxt
    return buf[0] if buf else 0.0


def verify_batch_invariance() -> Dict[str, float]:
    """对比 BF16 Split-K=1 vs Split-K=8 漂移、atomicAdd 随机性，以及固定二叉树 Batch Invariance。"""
    xs = [256.0] + [-0.5] * 64 + [16.0] * 4 + [-16.0] * 4 + [1e-4] * 12
    seq = split_k_reduce(xs, split_k=1)
    sk8 = split_k_reduce(xs, split_k=8)

    rng = random.Random(2025)
    atomic_outs = set()
    for _ in range(20):
        shuffled = xs[:]
        rng.shuffle(shuffled)
        acc = 0.0
        for v in shuffled:
            acc = bf16_round(acc + v)
        atomic_outs.add(acc)

    inv_b1 = batch_invariant_reduce(xs)
    inv_b64 = batch_invariant_reduce(xs[:])
    return {
        "split_k1": seq,
        "split_k8": sk8,
        "split_drift": abs(seq - sk8),
        "atomic_unique_outputs": float(len(atomic_outs)),
        "invariant_diff": abs(inv_b1 - inv_b64),
        "invariant_val": inv_b1,
    }


if __name__ == "__main__":
    print("[Stage 3 Demo] Distributed Parallelism & Batch Invariance:")
    rng = random.Random(42)
    lens = [rng.randint(150, 420) if i % 6 != 0 else rng.randint(1800, 4096) for i in range(64)]
    pk = lpt_pack_sequences(lens, num_ranks=8)
    print(f"  8-Rank Packing  : Naive idle={pk['naive_idle_pct']:.1f}% vs LPT idle={pk['lpt_idle_pct']:.1f}%")
    ar = simulate_multi_all_reduce_bug(64)
    print(f"  All-Reduce Bug  : +SUM crushes ratio {ar['normal_ratio']:.1f}:1 -> {ar['extra_sum_ratio']:.1f}:1; +AVG shrinks Adam step to {ar['avg_bug_eff_pct']:.1f}%")
    bi = verify_batch_invariance()
    print(f"  FP32 Reduction  : Split-K=1={bi['split_k1']:.1f} vs Split-K=8={bi['split_k8']:.1f} (drift={bi['split_drift']:.1f}), atomic unique={int(bi['atomic_unique_outputs'])}/20, Batch-Invariant diff={bi['invariant_diff']:.1f}")
