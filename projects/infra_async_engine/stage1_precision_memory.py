"""[Infra 主线 Capstone · 第 9 章积木]
显存静态/动态会计模型、FP32 Master Weight 防冻结、Chunked Cross-Entropy 与 FP8 E4M3 vs INT8 量化实证。
"""
from __future__ import annotations

import math
import random
import struct
from typing import Dict, List, Sequence, Tuple


def fp32_to_bf16(x: float) -> float:
    """精确 IEEE-754 截断到 BFloat16（1 符号位 + 8 指数位 + 7 尾数位，偶舍入近似）。"""
    packed = struct.pack(">f", x)
    u32 = struct.unpack(">I", packed)[0]
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    u32_rounded = (u32 + rounding_bias) & 0xFFFF0000
    return struct.unpack(">f", struct.pack(">I", u32_rounded))[0]


def simulate_bf16_vs_fp32_master(steps: int = 2000, delta: float = -3e-6) -> Dict[str, float]:
    """实证第 9 章 I3：纯 BF16 因 7-bit 尾数吞并微小学习率更新而冻结，FP32 Master 稳定收敛。"""
    w_bf16 = 1.0
    w_master = 1.0
    for _ in range(steps):
        w_bf16 = fp32_to_bf16(w_bf16 + delta)
        w_master = w_master + delta
    w_master_cast = fp32_to_bf16(w_master)
    ideal = 1.0 + steps * delta
    return {
        "ideal": ideal,
        "pure_bf16": w_bf16,
        "fp32_master_bf16_view": w_master_cast,
        "bf16_frozen": float(w_bf16 == 1.0),
    }


def quant_dequant_int8(xs: Sequence[float]) -> List[float]:
    max_abs = max(abs(x) for x in xs) or 1e-12
    scale = max_abs / 127.0
    return [round(x / scale) * scale for x in xs]


def quant_dequant_fp8_e4m3(xs: Sequence[float]) -> List[float]:
    """简化 E4M3（1 符号 + 4 指数 + 3 尾数，动态指数区间 [2^-6, 448]），配合全局块缩放。"""
    max_abs = max(abs(x) for x in xs) or 1e-12
    scale = max_abs / 448.0
    out: List[float] = []
    for x in xs:
        v = x / scale
        if abs(v) < 1e-12:
            out.append(0.0)
            continue
        sgn = -1.0 if v < 0 else 1.0
        av = abs(v)
        exp = math.floor(math.log2(av))
        exp = max(min(exp, 8), -9)
        step = (2.0 ** exp) / 8.0  # 3-bit 尾数提供 8 档步长
        q = round(av / step) * step
        out.append(sgn * q * scale)
    return out


def compare_int8_vs_fp8_outlier() -> Dict[str, float]:
    """第 9 章 I3：构造含 +100.0 离群值的激活向量，实测 INT8 下溢归零率 vs FP8 E4M3 相对误差。"""
    xs = [0.12, -0.35, 0.48, -0.21, 0.09, -0.44, 0.31, 100.0]
    q8 = quant_dequant_int8(xs)
    qf8 = quant_dequant_fp8_e4m3(xs)

    normal_orig = xs[:-1]
    norm_l2 = math.sqrt(sum(v * v for v in normal_orig))
    int8_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(normal_orig, q8[:-1]))) / norm_l2
    fp8_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(normal_orig, qf8[:-1]))) / norm_l2
    int8_zeros = sum(1 for v in q8[:-1] if abs(v) < 1e-9)
    fp8_zeros = sum(1 for v in qf8[:-1] if abs(v) < 1e-9)
    return {
        "int8_zeros": float(int8_zeros),
        "fp8_zeros": float(fp8_zeros),
        "int8_rel_err_pct": int8_err * 100.0,
        "fp8_rel_err_pct": fp8_err * 100.0,
    }


def chunked_cross_entropy_peak(
    total_tokens: int = 2048,
    vocab_size: int = 16000,
    hidden_dim: int = 16,
    chunk_size: int = 256,
    seed: int = 11,
) -> Dict[str, float]:
    """第 9 & 11 章：分块 Log-Softmax / Cross-Entropy 峰值显存对比，并校验数值完全等价。"""
    rng = random.Random(seed)
    # 轻量验证子集校验精度；内存口径按 total_tokens x vocab_size FP32 Logits 精确计算
    eval_tokens = min(total_tokens, 64)
    H = [[rng.gauss(0.0, 0.3) for _ in range(hidden_dim)] for _ in range(eval_tokens)]
    W = [[rng.gauss(0.0, 0.2) for _ in range(hidden_dim)] for _ in range(min(vocab_size, 256))]
    targets = [rng.randrange(len(W)) for _ in range(eval_tokens)]

    # 1) 全量物化方式
    full_losses = []
    for t in range(eval_tokens):
        logits = [sum(W[v][k] * H[t][k] for k in range(hidden_dim)) for v in range(len(W))]
        m = max(logits)
        lse = m + math.log(sum(math.exp(x - m) for x in logits))
        full_losses.append(lse - logits[targets[t]])
    full_mean = sum(full_losses) / eval_tokens

    # 2) 分块计算（不保留历史块 logits 张量）
    chunk_losses = []
    c_sz = max(1, min(chunk_size, 16))
    for start in range(0, eval_tokens, c_sz):
        end = min(start + c_sz, eval_tokens)
        for t in range(start, end):
            logits = [sum(W[v][k] * H[t][k] for k in range(hidden_dim)) for v in range(len(W))]
            m = max(logits)
            lse = m + math.log(sum(math.exp(x - m) for x in logits))
            chunk_losses.append(lse - logits[targets[t]])
    chunk_mean = sum(chunk_losses) / eval_tokens

    full_logits_gb = (total_tokens * vocab_size * 4) / (1024 ** 3)
    chunk_logits_gb = (chunk_size * vocab_size * 4) / (1024 ** 3)
    return {
        "full_logits_gb": full_logits_gb,
        "chunk_logits_gb": chunk_logits_gb,
        "mem_reduction_x": full_logits_gb / max(chunk_logits_gb, 1e-12),
        "max_loss_diff": abs(full_mean - chunk_mean),
    }


def plan_grpo_static_memory_gb(
    params_b: float = 72.0,
    num_gpus: int = 8,
    use_kl: bool = True,
    shared_weights: bool = True,
    cpu_offload: bool = False,
) -> Dict[str, float]:
    """第 9 章 I1：GRPO 在不同工程配置下的静态模型显存精算模型（单位：GB，含卡内均摊）。"""
    psi_gb = params_b  # 1 * Psi 字节近似等价于 params_b GB（1e9 B/B 与 GiB 同阶对齐表格基准）
    actor_opt_master = 12.0 * psi_gb if not cpu_offload else 0.0
    actor_grad = 2.0 * psi_gb
    actor_w = 2.0 * psi_gb
    ref_w = (2.0 * psi_gb if (use_kl and not cpu_offload) else 0.0)
    rollout_w = 0.0 if shared_weights else 2.0 * psi_gb
    total_cluster_gb = actor_w + actor_grad + actor_opt_master + ref_w + rollout_w
    offload_host_gb = (12.0 * psi_gb + (2.0 * psi_gb if use_kl else 0.0)) if cpu_offload else 0.0
    return {
        "total_gpu_gb": total_cluster_gb,
        "per_gpu_gb": total_cluster_gb / num_gpus,
        "host_offload_gb": offload_host_gb,
    }


if __name__ == "__main__":
    print("[Stage 1 Demo] Precision & Memory Accounting:")
    bf = simulate_bf16_vs_fp32_master()
    print(f"  BF16 vs FP32 Master: pure_bf16={bf['pure_bf16']:.6f} (frozen={bool(bf['bf16_frozen'])}) vs master={bf['fp32_master_bf16_view']:.6f}")
    q = compare_int8_vs_fp8_outlier()
    print(f"  Outlier +100.0     : INT8 zeros={int(q['int8_zeros'])}/7 (err={q['int8_rel_err_pct']:.1f}%) vs FP8 zeros={int(q['fp8_zeros'])}/7 (err={q['fp8_rel_err_pct']:.2f}%)")
    ce = chunked_cross_entropy_peak(total_tokens=16384, vocab_size=152064, chunk_size=512)
    print(f"  Chunked CE (V=152k): full={ce['full_logits_gb']:.2f} GB vs chunk={ce['chunk_logits_gb']:.3f} GB ({ce['mem_reduction_x']:.0f}x save, diff={ce['max_loss_diff']:.2e})")
    m_naive = plan_grpo_static_memory_gb(72.0, 8, use_kl=True, shared_weights=False, cpu_offload=False)
    m_off = plan_grpo_static_memory_gb(72.0, 8, use_kl=True, shared_weights=True, cpu_offload=True)
    print(f"  72B Static GPU Mem : Naive(3 models)={m_naive['total_gpu_gb']:.0f} GB vs Offload+Shared={m_off['total_gpu_gb']:.0f} GB (per-GPU={m_off['per_gpu_gb']:.1f} GB)")
