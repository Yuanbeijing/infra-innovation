"""Tests for Check 2: Cross-stream hang bisector & isolated process-group watchdog."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from reliability_harness.checks.cross_stream_hang import (
    CellSpec,
    _install_linux_parent_death_signal,
    run_check,
)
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

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _wait_pids_dead(self, pids: list[int], deadline_s: float = 3.0) -> list[int]:
        end = time.monotonic() + deadline_s
        while time.monotonic() < end:
            alive = [p for p in pids if self._pid_alive(p)]
            if not alive:
                return []
            time.sleep(0.05)
        return [p for p in pids if self._pid_alive(p)]

    def test_parent_sigterm_kills_sigterm_ignoring_child_and_grandchild(self) -> None:
        """Regression test for orphaned worker leak (PID 1575251 class)."""
        repo_root = str(Path(__file__).resolve().parents[2])
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "pids.json"
            grandchild_code = (
                "import signal, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "time.sleep(60)"
            )
            child_code = (
                "import json, os, signal, subprocess, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"gc = subprocess.Popen([sys.executable, '-c', {grandchild_code!r}], "
                "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
                f"open({str(pid_file)!r}, 'w').write(json.dumps({{'child': os.getpid(), 'grandchild': gc.pid}})); "
                "time.sleep(60)"
            )
            runner_code = (
                f"import sys; sys.path.insert(0, {repo_root!r}); "
                "from reliability_harness.runner import run_isolated_command; "
                f"run_isolated_command([sys.executable, '-c', {child_code!r}], timeout_s=30.0, grace_s=0.3)"
            )
            runner_proc = subprocess.Popen(
                [sys.executable, "-c", runner_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                deadline = time.monotonic() + 5.0
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(pid_file.exists(), "Child+grandchild did not write PID file")
                pids = json.loads(pid_file.read_text(encoding="utf-8"))
                child_pid = int(pids["child"])
                gc_pid = int(pids["grandchild"])
                self.assertTrue(self._pid_alive(child_pid))
                self.assertTrue(self._pid_alive(gc_pid))

                runner_proc.send_signal(signal.SIGTERM)
                runner_proc.wait(timeout=5.0)
                if runner_proc.stdout is not None:
                    runner_proc.stdout.close()
                if runner_proc.stderr is not None:
                    runner_proc.stderr.close()
                survivors = self._wait_pids_dead([child_pid, gc_pid], deadline_s=3.0)
                self.assertEqual(survivors, [], f"Orphaned PIDs survived parent SIGTERM: {survivors}")
            finally:
                # Defensive cleanup so a failed assertion never leaks sleepers
                if runner_proc.poll() is None:
                    runner_proc.kill()
                    runner_proc.wait(timeout=2.0)
                if runner_proc.stdout is not None:
                    runner_proc.stdout.close()
                if runner_proc.stderr is not None:
                    runner_proc.stderr.close()
                if pid_file.exists():
                    pids = json.loads(pid_file.read_text(encoding="utf-8"))
                    for p in (int(pids["child"]), int(pids["grandchild"])):
                        try:
                            os.kill(p, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    @unittest.skipUnless(sys.platform == "linux", "PR_SET_PDEATHSIG is Linux-specific")
    def test_linux_pdeathsig_kills_worker_on_parent_sigkill(self) -> None:
        """Even uncatchable SIGKILL of parent terminates PR_SET_PDEATHSIG worker."""
        repo_root = str(Path(__file__).resolve().parents[2])
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "worker.pid"
            worker_code = (
                f"import os, signal, sys, time; sys.path.insert(0, {repo_root!r}); "
                "from reliability_harness.checks.cross_stream_hang import _install_linux_parent_death_signal; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "ok = _install_linux_parent_death_signal(); "
                "assert ok, 'prctl(PR_SET_PDEATHSIG) failed'; "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "time.sleep(60)"
            )
            parent_code = (
                "import os, subprocess, sys, time; "
                "env = dict(os.environ); env['HARNESS_PARENT_PID'] = str(os.getpid()); "
                f"subprocess.Popen([sys.executable, '-c', {worker_code!r}], "
                "env=env, start_new_session=True, "
                "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
                "time.sleep(60)"
            )
            parent_proc = subprocess.Popen([sys.executable, "-c", parent_code])
            worker_pid = -1
            try:
                deadline = time.monotonic() + 5.0
                while not pid_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertTrue(pid_file.exists(), "Worker did not register PID")
                worker_pid = int(pid_file.read_text(encoding="utf-8").strip())
                self.assertTrue(self._pid_alive(worker_pid))

                # Uncatchable SIGKILL on parent -> Linux kernel must SIGKILL worker!
                parent_proc.kill()
                parent_proc.wait(timeout=5.0)
                survivors = self._wait_pids_dead([worker_pid], deadline_s=3.0)
                self.assertEqual(survivors, [], f"Worker {worker_pid} survived parent SIGKILL")
            finally:
                if parent_proc.poll() is None:
                    parent_proc.kill()
                    parent_proc.wait(timeout=2.0)
                if worker_pid > 0:
                    try:
                        os.kill(worker_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    unittest.main()
