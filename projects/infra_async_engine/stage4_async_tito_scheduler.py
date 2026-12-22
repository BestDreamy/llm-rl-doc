"""[Infra 主线 Capstone · 第 13-15 章积木]
TITO (Token-In Token-Out) Agentic 沙盒拼接、有界异步 Rollout 调度器、Staleness 门控与 APRIL Partial Rollout。
"""
from __future__ import annotations

from collections import deque
import heapq
import random
from typing import Deque, Dict, List, Sequence, Tuple


# ---------------------------------------------------------------------------
# 1. 第 14 章：TITO (Token-In Token-Out) 防 BPE 边界重新拼接漂移
# ---------------------------------------------------------------------------

class MiniBPETokenizer:
    """极简子词词表：故意包含合并规则 "ab" -> 99（演示字符串重编码会吃掉原边界产生新 Token ID!）。"""

    VOCAB = {"a": 10, "b": 11, "c": 12, "ab": 99, "\n": 13, "ok": 20, "0": 30, "1": 31}
    REV = {v: k for k, v in VOCAB.items()}

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        i = 0
        while i < len(text):
            if i + 2 <= len(text) and text[i : i + 2] in self.VOCAB:
                ids.append(self.VOCAB[text[i : i + 2]])
                i += 2
            else:
                ids.append(self.VOCAB.get(text[i], 999))
                i += 1
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.REV.get(tid, "?") for tid in ids)


def compare_naive_string_vs_tito() -> Dict[str, object]:
    """对比多轮 Agent 交互中 Naive 文本拼接重编码 vs TITO 整数序列直拼的边界漂移。"""
    tok = MiniBPETokenizer()
    assistant_ids = [10]       # 模型采样时逐字吐出 "a" (id=10) 並记录 logp(id=10)
    obs_text = "b1"            # 外部沙盒立刻返回 "b1"

    naive_reencoded = tok.encode(tok.decode(assistant_ids) + obs_text)  # "ab1" -> [99, 31]! 原 id=10 消失了!
    tito_ids = assistant_ids + tok.encode(obs_text)                     # [10, 11, 31]! 严格保留 id=10!
    tito_loss_mask = [1] * len(assistant_ids) + [0] * (len(tito_ids) - len(assistant_ids))
    return {
        "assistant_orig": assistant_ids,
        "naive_reencoded": naive_reencoded,
        "tito_ids": tito_ids,
        "tito_loss_mask": tito_loss_mask,
        "token_drift_happened": assistant_ids[0] != naive_reencoded[0],
    }


# ---------------------------------------------------------------------------
# 2. 第 13 & 15 章：Sync vs Unbounded Async vs Bounded Async + APRIL 仿真器
# ---------------------------------------------------------------------------

def simulate_rollout_engines(
    total_prompts: int = 160,
    group_size: int = 8,
    num_rollout_workers: int = 48,
    num_train_workers: int = 16,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """对比三大调度范式下的长尾阻塞、陈旧度 Staleness(tau) 分布与有效训练吞吐 (Goodput)。"""
    rng = random.Random(seed)
    prompt_groups: List[List[float]] = []
    for _ in range(total_prompts):
        # 5% 长尾极端推理链 / 沙盒工具卡顿（6x 标准耗时）
        lens = [6.0 if rng.random() < 0.05 else rng.uniform(0.85, 1.15) for _ in range(group_size)]
        prompt_groups.append(lens)

    # 1) 全同步共卡引擎（每步等全组 8 条 + 全局最慢尾巴结束才能进入训练）
    total_gpus = num_rollout_workers + num_train_workers
    sync_roll_time = sum(max(g) for g in prompt_groups) / (total_gpus / group_size)
    sync_train_time = total_prompts * 0.25
    sync_total_time = sync_roll_time + sync_train_time
    sync_tput = total_prompts / sync_total_time

    # 2) 无界纯异步 FIFO（生产率 1.35x > 消费率，队列无限制堆积导致极端陈旧）
    rng_u = random.Random(7)
    fifo: Deque[int] = deque()
    unbounded_taus: List[int] = []
    for step_t in range(1, 201):
        produced = 2 if rng_u.random() < 0.35 else 1
        for _ in range(produced):
            fifo.append(step_t)
        if fifo:
            ver = fifo.popleft()
            unbounded_taus.append(step_t - ver)

    # 3) 有界背压队列 (cap=4) + 过期丢弃 (max_tau=8) + APRIL 过采样主动中止最慢长尾（re-prefill 仅多花 8% 开销）
    rng_b = random.Random(7)
    bounded: Deque[int] = deque()
    bounded_taus: List[int] = []
    dropped = 0
    for step_t in range(1, 201):
        if len(bounded) < 4:
            produced = 2 if rng_b.random() < 0.35 else 1
            for _ in range(produced):
                if len(bounded) < 4:
                    bounded.append(step_t)
        while bounded and (step_t - bounded[0] > 8):
            bounded.popleft()
            dropped += 1
        if bounded:
            ver = bounded.popleft()
            bounded_taus.append(step_t - ver)

    # 48R + 16T 异步解耦 + APRIL (丢弃 >1.8x 极少数长尾并按 8% 重预填充接力，无全组木桶阻塞)
    async_steps_time = 0.0
    for g in prompt_groups:
        # APRIL 过采样 25% 抢先集齐有效样本，对超前长尾中断并按局部前缀成本接力
        sorted_g = sorted(g)
        kept = sorted_g[:group_size]
        capped = [min(x, 1.8) + (0.12 if x > 1.8 else 0.0) for x in kept]
        async_steps_time += sum(capped) / num_rollout_workers

    trainer_time = total_prompts * 0.25 * (total_gpus / max(num_train_workers, 1)) * 0.26
    async_total_time = max(async_steps_time, trainer_time)
    async_tput = total_prompts / async_total_time

    return {
        "sync": {
            "total_time": sync_total_time,
            "goodput_prompts_per_t": sync_tput,
            "mean_tau": 0.0,
            "max_tau": 0.0,
        },
        "unbounded_async": {
            "mean_tau": sum(unbounded_taus) / len(unbounded_taus),
            "max_tau": float(max(unbounded_taus)),
            "stale_gt8": float(sum(1 for t in unbounded_taus if t > 8)),
        },
        "bounded_april_async": {
            "total_time": async_total_time,
            "goodput_prompts_per_t": async_tput,
            "speedup_vs_sync": async_tput / sync_tput,
            "mean_tau": sum(bounded_taus) / len(bounded_taus),
            "max_tau": float(max(bounded_taus)),
            "stale_gt8": float(sum(1 for t in bounded_taus if t > 8)),
            "expired_dropped": float(dropped),
        },
    }


if __name__ == "__main__":
    print("[Stage 4 Demo] TITO & Bounded Async APRIL Engine:")
    tito = compare_naive_string_vs_tito()
    print(f"  TITO Boundary Check : orig={tito['assistant_orig']} -> naive_str={tito['naive_reencoded']} (DRIFT={tito['token_drift_happened']}) vs TITO={tito['tito_ids']} mask={tito['tito_loss_mask']}")
    eng = simulate_rollout_engines()
    print(f"  Sync Barrier        : goodput={eng['sync']['goodput_prompts_per_t']:.3f} prompts/t (tau=0)")
    print(f"  Unbounded FIFO      : mean_tau={eng['unbounded_async']['mean_tau']:.2f}, max={int(eng['unbounded_async']['max_tau'])}, >8={int(eng['unbounded_async']['stale_gt8'])}/200")
    print(f"  Bounded + APRIL     : goodput={eng['bounded_april_async']['goodput_prompts_per_t']:.3f} ({eng['bounded_april_async']['speedup_vs_sync']:.2f}x speedup), mean_tau={eng['bounded_april_async']['mean_tau']:.2f}, max={int(eng['bounded_april_async']['max_tau'])}, >8={int(eng['bounded_april_async']['stale_gt8'])}")
