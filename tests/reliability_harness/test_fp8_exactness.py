"""Tests for Check 3: FP8 exactness metrics engine & SM89 Triton/PTX check."""

from __future__ import annotations

import unittest

from reliability_harness.checks.fp8_exactness import (
    compare_fp8_byte_arrays,
    fp32_to_e4m3fn_byte,
    run_check,
    verify_cpu_metrics_engine,
)
from reliability_harness.schema import CheckStatus


def _has_sm89_fp8_triton() -> bool:
    try:
        import torch
        import triton  # noqa: F401

        if not torch.cuda.is_available() or not hasattr(torch, "float8_e4m3fn"):
            return False
        return tuple(torch.cuda.get_device_capability(0)) >= (8, 9)
    except Exception:
        return False


class TestFp8Exactness(unittest.TestCase):
    def test_pure_python_e4m3fn_encoding_and_saturation(self) -> None:
        self.assertEqual(fp32_to_e4m3fn_byte(0.0), 0x00)
        self.assertEqual(fp32_to_e4m3fn_byte(1.0), 0x38)  # exp=7 (0111), mant=0
        self.assertEqual(fp32_to_e4m3fn_byte(-1.0), 0xB8)
        self.assertEqual(fp32_to_e4m3fn_byte(448.0), 0x7E)
        self.assertEqual(fp32_to_e4m3fn_byte(999.0), 0x7E)
        self.assertEqual(fp32_to_e4m3fn_byte(-999.0), 0xFE)

    def test_compare_fp8_byte_arrays_metrics(self) -> None:
        cmp = compare_fp8_byte_arrays(
            [0x38, 0x38, 0x40, 0x40],
            [0x38, 0x39, 0x40, 0x40],
            ref_vals=[1.0, 1.0, 2.0, 2.0],
            cand_vals=[1.0, 1.125, 2.0, 2.0],
            ref_scales=[0.25],
            cand_scales=[0.2500001],
        )
        self.assertEqual(cmp["total_elements"], 4)
        self.assertEqual(cmp["exact_matches"], 3)
        self.assertEqual(cmp["mismatch_count"], 1)
        self.assertAlmostEqual(cmp["byte_match_rate"], 0.75)
        self.assertAlmostEqual(cmp["max_abs_diff"], 0.125)
        self.assertGreater(cmp["max_scale_err"], 0.0)

    def test_verify_cpu_metrics_engine(self) -> None:
        res = verify_cpu_metrics_engine()
        self.assertTrue(res["cpu_metrics_engine_ok"])

    def test_run_check_live_or_cpu_rollup(self) -> None:
        res = run_check()
        self.assertTrue(res.metrics["cpu_metrics_engine_ok"])
        if _has_sm89_fp8_triton():
            self.assertIn(res.status, (CheckStatus.FINDING, CheckStatus.PASS))
            self.assertGreaterEqual(res.metrics["ptx_cvt_byte_match_min"], 0.9999)
            self.assertTrue(res.metrics["empty_batch_m0_ok"])
            self.assertTrue(res.metrics["cuda_graph_deterministic"])
        else:
            self.assertEqual(res.status, CheckStatus.SKIPPED)


if __name__ == "__main__":
    unittest.main()
