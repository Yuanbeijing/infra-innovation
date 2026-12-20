"""Tests for Check 2: Cross-stream hang bisector & isolated process-group watchdog."""

from __future__ import annotations

import sys
import unittest

from reliability_harness.checks.cross_stream_hang import CellSpec, run_check
from reliability_harness.runner import run_isolated_command
from reliability_harness.schema import CheckStatus


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class TestCrossStreamHang(unittest.TestCase):
    def test_dry_run_bisector_isolates_finding(self) -> None:
        res = run_check(dry_run_bisector=True)
        self.assertEqual(res.status, CheckStatus.FINDING)
        self.assertTrue(res.metrics["bisector_ran"])
        self.assertTrue(res.metrics["isolated_stream_k_race"])
        self.assertIn(
            "SM89/CUTLASS rowwise torch._scaled_mm side-stream hang isolated",
            res.findings,
        )
        # Matrix (4) + bounded bisector (3) = 7 cases
        self.assertEqual(len(res.cases), 7)

    def test_injectable_cell_runner_all_pass(self) -> None:
        seen_ids: list[str] = []

        def fake_runner(spec: CellSpec) -> dict:
            seen_ids.append(spec.cell_id)
            return {"cell_id": spec.cell_id, "status": "PASS"}

        res = run_check(cell_runner=fake_runner)
        self.assertEqual(res.status, CheckStatus.PASS)
        self.assertFalse(res.metrics["bisector_ran"])
        self.assertEqual(len(seen_ids), 4)

    def test_subprocess_watchdog_catches_mock_hang_without_blocking(self) -> None:
        def mock_hanging_runner(spec: CellSpec) -> dict:
            if spec.kind == "rowwise_scaled_mm" and spec.side_stream and not spec.launch_blocking and spec.iters >= 16:
                outcome = run_isolated_command(
                    [
                        sys.executable,
                        "-c",
                        "import time; print('HARNESS_HEARTBEAT:ENTERING_TARGET', flush=True); time.sleep(20)",
                    ],
                    timeout_s=0.4,
                    grace_s=0.3,
                )
                return {
                    "cell_id": spec.cell_id,
                    "status": "HANG_TIMEOUT" if outcome.timed_out else "PASS",
                    "killed_pg": outcome.killed_pg,
                    "heartbeat_seen": outcome.heartbeat_seen,
                }
            return {"cell_id": spec.cell_id, "status": "PASS"}

        res = run_check(cell_runner=mock_hanging_runner)
        self.assertEqual(res.status, CheckStatus.FINDING)
        self.assertTrue(res.metrics["bisector_ran"])
        side_case = next(
            c for c in res.cases if c["cell_id"] == "side_stream_rowwise_scaled_mm"
        )
        self.assertTrue(side_case["killed_pg"])
        self.assertTrue(side_case["heartbeat_seen"])

    def test_live_or_cpu_rollup_never_hangs_parent(self) -> None:
        res = run_check(cell_timeout_s=6.0)
        if _has_cuda():
            self.assertIn(
                res.status,
                (CheckStatus.FINDING, CheckStatus.PASS, CheckStatus.SKIPPED),
            )
        else:
            self.assertEqual(res.status, CheckStatus.SKIPPED)


if __name__ == "__main__":
    unittest.main()
