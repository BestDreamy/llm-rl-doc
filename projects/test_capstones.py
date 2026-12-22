"""端到端单元测试套件：验证项目一（算法 RLVR）、项目二（异步 Infra 引擎）与全栈合体均真实收敛并满足不变量。"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "algo_rlvr_reasoner"))
sys.path.insert(0, str(ROOT / "infra_async_engine"))
sys.path.insert(0, str(ROOT))

import run_capstone_algo  # type: ignore
import run_capstone_infra  # type: ignore
import run_fullstack_demo  # type: ignore


class CapstoneTests(unittest.TestCase):
    def test_algo_progression(self):
        res = run_capstone_algo.run_all(verbose=False)
        self.assertGreater(res["sft"]["overall_pass1"], res["base"]["overall_pass1"])
        self.assertGreater(res["dapo_cispo_prorl"]["hard_pass1"], res["sft"]["hard_pass1"])
        self.assertGreaterEqual(res["dapo_cispo_prorl"]["overall_pass1"], 0.85)
        self.assertEqual(res["moe"]["r3"]["route_flips"], 0.0)

    def test_infra_benchmarks(self):
        res = run_capstone_infra.run_all(verbose=False)
        self.assertEqual(res["bf"]["bf16_frozen"], 1.0)
        self.assertLess(res["quant"]["fp8_zeros"], res["quant"]["int8_zeros"])
        self.assertLess(res["kv"]["paged_waste_pct"], 2.0)
        self.assertGreater(res["kv"]["radix_prefix_hit_pct"], 60.0)
        self.assertLess(res["packing"]["lpt_idle_pct"], 5.0)
        self.assertGreater(res["batch_invariance"]["split_drift"], 10.0)
        self.assertEqual(res["batch_invariance"]["invariant_diff"], 0.0)
        self.assertTrue(res["tito"]["token_drift_happened"])
        self.assertLessEqual(res["async"]["bounded_april_async"]["mean_tau"], 4.0)
        self.assertGreater(res["async"]["bounded_april_async"]["speedup_vs_sync"], 1.8)

    def test_fullstack_integration(self):
        res = run_fullstack_demo.run_fullstack(seed=2026)
        self.assertGreater(res["after"]["overall_pass1"], res["before"]["overall_pass1"])
        self.assertGreater(res["after"]["hard_pass1"], res["before"]["hard_pass1"])
        self.assertEqual(res["max_batch_inv_diff"], 0.0)
        self.assertGreater(res["mean_tau"], 0.5)
        self.assertLessEqual(res["mean_tau"], 3.5)


if __name__ == "__main__":
    unittest.main()
