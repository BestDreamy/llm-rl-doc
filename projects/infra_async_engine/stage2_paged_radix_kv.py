"""[Infra 主线 Capstone · 第 10 章积木]
PagedAttention 固定物理块页表分配器 + RadixAttention 前缀树缓存（支持共享锁定与 LRU 叶子驱逐）。
"""
from __future__ import annotations

from collections import OrderedDict
import random
from typing import Dict, List, Optional, Sequence, Tuple


class PagedKVAllocator:
    """第 10 章：以固定大小 block_size=16 消除 Contiguous Slab 的外部与内部碎片浪费。"""

    def __init__(self, total_blocks: int, block_size: int = 16) -> None:
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.free_blocks: List[int] = list(range(total_blocks - 1, -1, -1))
        self.page_tables: Dict[int, List[int]] = {}

    def allocate_seq(self, req_id: int, num_tokens: int) -> bool:
        need = (num_tokens + self.block_size - 1) // self.block_size
        if len(self.free_blocks) < need:
            return False
        self.page_tables[req_id] = [self.free_blocks.pop() for _ in range(need)]
        return True

    def free_seq(self, req_id: int) -> None:
        blocks = self.page_tables.pop(req_id, [])
        self.free_blocks.extend(blocks)

    @property
    def used_tokens_capacity(self) -> int:
        used_blocks = self.total_blocks - len(self.free_blocks)
        return used_blocks * self.block_size


class RadixNode:
    def __init__(self, token_tuple: Tuple[int, ...] = (), parent: Optional["RadixNode"] = None) -> None:
        self.tokens = token_tuple
        self.parent = parent
        self.children: Dict[int, RadixNode] = {}
        self.ref_count: int = 0
        self.last_used: int = 0
        self.kv_len: int = len(token_tuple)


class RadixTreeKVCache:
    """第 10 章 SGLang 核心结构：对共享 Prompt（GRPO G 路分支）与多轮 Agent 前缀实现 O(1) 复用与 LRU 叶子淘汰。"""

    def __init__(self, capacity_tokens: int) -> None:
        self.capacity = capacity_tokens
        self.root = RadixNode()
        self.cached_tokens = 0
        self._tick = 0
        self._all_nodes: List[RadixNode] = []

    def _evict_lru_leaf(self) -> bool:
        # 只能淘汰零引用的空闲叶子（Locked Running 页绝不被淘汰!）
        evictable = [
            nd for nd in self._all_nodes
            if nd.ref_count == 0 and len(nd.children) == 0 and nd.parent is not None
        ]
        if not evictable:
            return False
        victim = min(evictable, key=lambda n: n.last_used)
        victim.parent.children.pop(victim.tokens[0], None)
        self._all_nodes.remove(victim)
        self.cached_tokens -= victim.kv_len
        return True

    def insert_and_lock(self, token_ids: Sequence[int]) -> Tuple[int, RadixNode]:
        """匹配最长共享前缀，按需插入剩余分支并锁定全部祖先节点（返回命中前缀 Token 数与叶子句柄）。"""
        self._tick += 1
        cur = self.root
        matched = 0
        n = len(token_ids)
        path_nodes = []

        while matched < n:
            nxt = cur.children.get(token_ids[matched])
            if nxt is None:
                break
            # 沿当前节点 tokens 段逐位比较
            common = 0
            max_c = min(len(nxt.tokens), n - matched)
            while common < max_c and nxt.tokens[common] == token_ids[matched + common]:
                common += 1
            if common == len(nxt.tokens):
                cur = nxt
                cur.last_used = self._tick
                path_nodes.append(cur)
                matched += common
            else:
                # 节点分裂：把共享前半截抽出为中间节点
                prefix = nxt.tokens[:common]
                suffix = nxt.tokens[common:]
                split = RadixNode(prefix, parent=cur)
                split.ref_count = nxt.ref_count
                split.last_used = self._tick
                nxt.tokens = suffix
                nxt.kv_len = len(suffix)
                nxt.parent = split
                split.children[suffix[0]] = nxt
                cur.children[prefix[0]] = split
                self._all_nodes.append(split)
                cur = split
                path_nodes.append(cur)
                matched += common
                break

        if matched < n:
            rem = tuple(token_ids[matched:])
            while self.cached_tokens + len(rem) > self.capacity:
                if not self._evict_lru_leaf():
                    break
            leaf = RadixNode(rem, parent=cur)
            leaf.last_used = self._tick
            cur.children[rem[0]] = leaf
            self._all_nodes.append(leaf)
            self.cached_tokens += len(rem)
            cur = leaf
            path_nodes.append(cur)

        for nd in path_nodes:
            nd.ref_count += 1
        return matched, cur

    def unlock(self, leaf: RadixNode) -> None:
        cur: Optional[RadixNode] = leaf
        while cur is not None and cur is not self.root:
            cur.ref_count = max(0, cur.ref_count - 1)
            cur = cur.parent


def benchmark_kv_allocators(seed: int = 2026) -> Dict[str, float]:
    """实测：128 条混合 CoT 轨迹的 Contiguous vs Paged(16) 碎片浪费 + GRPO+Agent Radix 前缀命中率。"""
    rng = random.Random(seed)
    max_len = 4096
    lengths = [rng.randint(96, 380) if i % 5 != 0 else rng.randint(1500, 3900) for i in range(128)]
    real_tokens = sum(lengths)

    contiguous_tokens = len(lengths) * max_len
    paged = PagedKVAllocator(total_blocks=16000, block_size=16)
    for rid, ln in enumerate(lengths):
        paged.allocate_seq(rid, ln)
    paged_tokens = paged.used_tokens_capacity

    # 验证 GRPO (G=8 同 Prompt 512 tokens) + 3 轮 Agentic 工具拼接下的 Radix 命中率
    radix = RadixTreeKVCache(capacity_tokens=40000)
    total_prefill_need = 0
    total_hits = 0
    for q in range(8):
        prompt = [100 + q] * 512
        for g in range(4):
            turn1 = prompt + [1000 + q * 10 + g] * 64
            hit1, h1 = radix.insert_and_lock(turn1)
            total_prefill_need += len(turn1)
            total_hits += hit1
            radix.unlock(h1)

            turn2 = turn1 + [2000 + g] * 128 + [3000 + g] * 48
            hit2, h2 = radix.insert_and_lock(turn2)
            total_prefill_need += len(turn2)
            total_hits += hit2
            radix.unlock(h2)

    return {
        "real_tokens": float(real_tokens),
        "contiguous_waste_pct": (1.0 - real_tokens / contiguous_tokens) * 100.0,
        "paged_waste_pct": (1.0 - real_tokens / paged_tokens) * 100.0,
        "radix_prefix_hit_pct": (total_hits / total_prefill_need) * 100.0,
    }


if __name__ == "__main__":
    res = benchmark_kv_allocators()
    print("[Stage 2 Demo] KV Cache Memory & Prefix Tree Benchmark:")
    print(f"  Contiguous Slab Waste : {res['contiguous_waste_pct']:5.2f}%")
    print(f"  PagedAttention(16)    : {res['paged_waste_pct']:5.2f}% waste")
    print(f"  RadixAttention Hit    : {res['radix_prefix_hit_pct']:5.2f}% tokens reused across GRPO+Agent turns")
