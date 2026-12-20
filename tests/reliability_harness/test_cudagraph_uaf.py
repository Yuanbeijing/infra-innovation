"""Tests for Check 1: CUDA Graph resize_() UAF churn vs LockedWorkspacePool."""

from __future__ import annotations

import unittest

from reliability_harness.checks.cudagraph_uaf import (
    LockedWorkspacePool,
    WorkspaceLockedError,
    run_check,
    verify_cpu_pool_invariants,
)
from reliability_harness.schema import CheckStatus


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class TestCudaGraphUaf(unittest.TestCase):
    def test_locked_workspace_pool_cpu_invariants(self) -> None:
        pool = LockedWorkspacePool(initial_bytes=4096, device="cpu")
        ptr0 = pool.lock()
        self.assertTrue(pool.is_locked)
        with self.assertRaises(WorkspaceLockedError):
            pool.resize_request(65536)
        with self.assertRaises(WorkspaceLockedError):
            pool.get_view(8192)
        self.assertEqual(pool.base_ptr, ptr0)

        view = pool.get_view(1024)
        self.assertEqual(len(view), 1024)

        pool.unlock()
        self.assertFalse(pool.is_locked)
        pool.resize_request(16384)
        self.assertEqual(pool.capacity_bytes, 16384)

    def test_verify_cpu_pool_invariants_helper(self) -> None:
        res = verify_cpu_pool_invariants()
        self.assertTrue(res["cpu_pool_invariants_ok"])
        self.assertTrue(res["oversized_resize_rejected"])
        self.assertTrue(res["pointer_preserved"])

    def test_run_check_skipped_when_gpu_skipped(self) -> None:
        res = run_check(skip_gpu_reason="unit_cpu_mode")
        self.assertEqual(res.status, CheckStatus.SKIPPED)
        self.assertTrue(res.metrics["cpu_pool_invariants_ok"])

    def test_run_check_live_or_cpu_rollup(self) -> None:
        res = run_check()
        self.assertTrue(res.metrics["cpu_pool_invariants_ok"])
        if _has_cuda():
            self.assertEqual(res.status, CheckStatus.PASS)
            self.assertTrue(res.metrics["old_ptr_reused"])
            self.assertTrue(res.metrics["neg_graph_output_corrupted"])
            self.assertEqual(res.metrics["neg_sample_val"], 99)
            self.assertTrue(res.metrics["pointer_preserved"])
            self.assertTrue(res.metrics["resize_rejected"])
            self.assertFalse(res.metrics["pos_graph_output_corrupted"])
        else:
            self.assertEqual(res.status, CheckStatus.SKIPPED)


if __name__ == "__main__":
    unittest.main()
