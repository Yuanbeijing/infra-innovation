"""Tests for process-group watchdog termination, heartbeat classification, and zero deadlock."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

from runtime_probe.watchdog import HEARTBEAT_MARKER, run_isolated_probe


class TestWatchdog(unittest.TestCase):
    def test_fast_passing_probe(self) -> None:
        code = f'print("{HEARTBEAT_MARKER}"); print("OK")'
        out = run_isolated_probe(code, timeout_s=3.0)
        self.assertFalse(out.timed_out)
        self.assertFalse(out.hang_detected)
        self.assertTrue(out.heartbeat_seen)
        self.assertEqual(out.returncode, 0)
        self.assertIn("OK", out.stdout)

    def test_hang_detected_when_heartbeat_seen(self) -> None:
        code = (
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"print({HEARTBEAT_MARKER!r}, flush=True)\n"
            "time.sleep(30)\n"
        )
        out = run_isolated_probe(code, timeout_s=0.35, grace_s=0.25)
        self.assertTrue(out.timed_out)
        self.assertTrue(out.hang_detected)
        self.assertTrue(out.heartbeat_seen)
        self.assertEqual(out.termination_signal, "SIGKILL")

    def test_timed_out_without_heartbeat(self) -> None:
        code = "import time; time.sleep(30)"
        out = run_isolated_probe(code, timeout_s=0.3, grace_s=0.2)
        self.assertTrue(out.timed_out)
        self.assertFalse(out.hang_detected)
        self.assertFalse(out.heartbeat_seen)
        self.assertEqual(out.termination_signal, "SIGTERM")

    def test_process_group_kills_grandchild_and_large_output_no_deadlock(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = Path(tmpdir) / "grandchild.pid"
            code = (
                "import subprocess, sys, time\n"
                "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                f"open({str(pid_file)!r}, 'w').write(str(gc.pid))\n"
                "print('X' * 200000, flush=True)\n"
                f"print({HEARTBEAT_MARKER!r}, flush=True)\n"
                "time.sleep(30)\n"
            )
            out = run_isolated_probe(code, timeout_s=0.5, grace_s=0.3)
            self.assertTrue(out.timed_out)
            self.assertTrue(out.hang_detected)
            self.assertGreater(len(out.stdout), 100_000)

            # Verify grandchild process in the same session/group was also terminated
            self.assertTrue(pid_file.exists())
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(gc_pid, 0)

    def test_grandchild_killed_even_when_direct_child_exits_on_sigterm(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = Path(tmpdir) / "gc_survive.pid"
            code = (
                "import os, signal, subprocess, sys, time\n"
                "subprocess.Popen([sys.executable, '-c', "
                f"\"import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(30)\"])\n"
                "for _ in range(50):\n"
                f"    if os.path.exists({str(pid_file)!r}): break\n"
                "    time.sleep(0.02)\n"
                f"print({HEARTBEAT_MARKER!r}, flush=True)\n"
                "time.sleep(30)\n"
            )
            out = run_isolated_probe(code, timeout_s=0.4, grace_s=0.25)
            self.assertTrue(out.timed_out)
            self.assertTrue(out.hang_detected)
            self.assertEqual(out.termination_signal, "SIGKILL")
            self.assertTrue(pid_file.exists())
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            with self.assertRaises(ProcessLookupError):
                os.kill(gc_pid, 0)


if __name__ == "__main__":
    unittest.main()
