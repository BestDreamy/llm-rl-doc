# 项目二（Infra 主线 Capstone）：`infra_async_engine`

对应讲义 **Part 4–Part 6（第 9–15 章）**，循序渐进构建一个覆盖“低精度显存管理 $\to$ Paged/Radix KV $\to$ 并行与批不变归约 $\to$ TITO 与有界异步 APRIL 调度”的微系统引擎与压测套件：

| 模块 | 对应章节 | 核心积木 | 可运行命令 |
| :--- | :--- | :--- | :--- |
| `stage1_precision_memory.py` | 第 9 章 | GRPO 静态显存规划、BF16 冻结 vs FP32 主权重、FP8 E4M3 抗离群值、分块交叉熵 | `python projects/infra_async_engine/stage1_precision_memory.py` |
| `stage2_paged_radix_kv.py` | 第 10 章 | PagedAttention(16) 物理块分配器 + RadixAttention 前缀树缓存与 LRU 叶子驱逐 | `python projects/infra_async_engine/stage2_paged_radix_kv.py` |
| `stage3_parallel_determinism.py` | 第 11–12 章 | 8-Rank LPT 紧凑打包、Multi-All-Reduce 防护与固定二叉树 Batch Invariance 核 | `python projects/infra_async_engine/stage3_parallel_determinism.py` |
| `stage4_async_tito_scheduler.py` | 第 13–15 章 | TITO 整数直拼防 BPE 漂移、有界异步队列、Staleness 门控与 APRIL 长尾中止接力 | `python projects/infra_async_engine/stage4_async_tito_scheduler.py` |
| `run_capstone_infra.py` | 第 9–15 章串联 | 一键执行全栈系统对比并输出显存、碎片、确定性与异步加速比总表 | `python projects/infra_async_engine/run_capstone_infra.py` |
