"""Tests for Check 4: P2P / pinned zero-copy / cudaMemcpyBatchAsync 4-branch policy."""

from __future__ import annotations

import unittest

from reliability_harness.checks.p2p_batch_memcpy import (
    CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER,
    CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_NOT_SUPPORTED,
    CUDA_SUCCESS,
    HGGC_ERROR_NOT_IMPLEMENTED,
    BatchMemcpyFallbackPolicy,
    BatchMemcpyFatalError,
    run_check,
    verify_fallback_state_machine,
)
from reliability_harness.schema import CheckStatus


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class TestP2pBatchMemcpy(unittest.TestCase):
    def test_four_branch_policy_and_zero_log_storm(self) -> None:
        policy = BatchMemcpyFallbackPolicy()
        clears = 0
        fallbacks = 0

        def clear() -> None:
            nonlocal clears
            clears += 1

        def fb() -> None:
            nonlocal fallbacks
            fallbacks += 1

        # Branch 1: cudaSuccess -> 0 lookups, 0 fallbacks, 0 warnings
        self.assertEqual(
            policy.execute(lambda: CUDA_SUCCESS, fb, clear, lambda _: "cudaSuccess"),
            "batch_ok",
        )
        self.assertEqual(policy.error_name_lookups, 0)
        self.assertEqual(policy.fallback_calls, 0)
        self.assertEqual(policy.log_count, 0)

        # Branch 2: cudaErrorNotSupported -> clears sticky, falls back, no permanent latch
        self.assertEqual(
            policy.execute(
                lambda: CUDA_ERROR_NOT_SUPPORTED,
                fb,
                clear,
                lambda _: "cudaErrorNotSupported",
            ),
            "per_call_fallback",
        )
        self.assertFalse(policy.permanently_disabled)
        self.assertEqual(clears, 1)
        self.assertEqual(fallbacks, 1)

        # Branch 4: cudaErrorInvalidValue -> raises without latching
        with self.assertRaises(BatchMemcpyFatalError):
            policy.execute(
                lambda: CUDA_ERROR_INVALID_VALUE,
                fb,
                clear,
                lambda _: "cudaErrorInvalidValue",
            )
        self.assertFalse(policy.permanently_disabled)

        # Branch 3: hggcErrorNotImplemented (998) across N=100 calls -> log_count == 1
        for i in range(100):
            out = policy.execute(
                lambda: HGGC_ERROR_NOT_IMPLEMENTED,
                fb,
                clear,
                lambda _: "hggcErrorNotImplemented",
            )
            self.assertEqual(out, "permanent_fallback" if i == 0 else "latched_fallback")

        self.assertTrue(policy.permanently_disabled)
        self.assertEqual(policy.log_count, 1)
        self.assertEqual(policy.batch_calls, 4)  # 1 success + 1 not_supp + 1 invalid + 1 first 998
        self.assertEqual(policy.fallback_calls, 101)

    def test_newer_driver_also_latches_once(self) -> None:
        policy = BatchMemcpyFallbackPolicy()
        for _ in range(25):
            policy.execute(
                lambda: CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER,
                lambda: None,
                lambda: None,
                lambda _: "cudaErrorCallRequiresNewerDriver",
            )
        self.assertTrue(policy.permanently_disabled)
        self.assertEqual(policy.log_count, 1)
        self.assertEqual(policy.batch_calls, 1)

    def test_verify_fallback_state_machine_helper(self) -> None:
        res = verify_fallback_state_machine()
        self.assertTrue(res["state_machine_ok"])
        self.assertEqual(res["branch_998_latch_log_count"], 1)
        self.assertEqual(res["branch_998_calls_total"], 100)

    def test_run_check_live_or_cpu_rollup(self) -> None:
        res = run_check()
        self.assertTrue(res.metrics["state_machine_ok"])
        self.assertEqual(res.metrics["log_count_over_100_calls"], 1)
        if _has_cuda():
            self.assertIn(res.status, (CheckStatus.PASS, CheckStatus.FINDING))
            self.assertTrue(res.metrics["cuda_available"])
        else:
            self.assertEqual(res.status, CheckStatus.PASS)


if __name__ == "__main__":
    unittest.main()
