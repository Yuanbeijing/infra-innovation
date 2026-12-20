"""Unit tests for reliability_harness schema, CLI, watchdog, and remote SSH runner."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

from reliability_harness.cli import build_parser, main as cli_main
from reliability_harness.remote import (
    SshCommandResult,
    classify_ssh_failure,
    parse_nvidia_smi_csv,
    run_remote_host,
    select_idle_gpu,
)
from reliability_harness.runner import run_checks, run_isolated_command
from reliability_harness.schema import CheckResult, CheckStatus, HarnessReport


class TestSchemaAndPureStdlibImports(unittest.TestCase):
    def test_import_does_not_require_torch_or_triton(self) -> None:
        code = (
            "import sys; "
            "import reliability_harness; "
            "import reliability_harness.cli; "
            "import reliability_harness.remote; "
            "import reliability_harness.checks.cudagraph_uaf; "
            "import reliability_harness.checks.cross_stream_hang; "
            "import reliability_harness.checks.fp8_exactness; "
            "import reliability_harness.checks.p2p_batch_memcpy; "
            "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
            "assert 'triton' not in sys.modules, 'triton imported eagerly'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_report_json_roundtrip(self) -> None:
        check = CheckResult(
            check_id="cudagraph_uaf",
            status=CheckStatus.PASS,
            duration_ms=12.3,
            summary="ok",
            metrics={"cpu_pool_invariants_ok": True},
            cases=[{"case": "c1"}],
            findings=[],
            remediation=None,
        )
        report = HarnessReport(
            host="thinkbook",
            host_status="ONLINE",
            environment={"python_version": "3.12.3"},
            occupancy=[],
            checks={"cudagraph_uaf": check},
            diagnostics=["clean"],
        )
        parsed = HarnessReport.from_dict(json.loads(report.to_json()))
        self.assertEqual(parsed.host, "thinkbook")
        self.assertEqual(parsed.host_status, "ONLINE")
        self.assertEqual(parsed.checks["cudagraph_uaf"].status, CheckStatus.PASS)
        self.assertTrue(parsed.checks["cudagraph_uaf"].metrics["cpu_pool_invariants_ok"])


class TestCliAndWatchdog(unittest.TestCase):
    def test_cli_arg_parsing_and_json_out(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["--checks", "p2p_batch_memcpy", "--timeout", "15", "--json-out", "out.json"]
        )
        self.assertEqual(args.checks, "p2p_batch_memcpy")
        self.assertEqual(args.timeout, 15.0)
        self.assertEqual(args.json_out, "out.json")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "rep.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(
                    [
                        "--checks",
                        "p2p_batch_memcpy",
                        "--timeout",
                        "10",
                        "--json-out",
                        out_path,
                        "--host-alias",
                        "unit-host",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out_path))
            with open(out_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(data["host"], "unit-host")
            self.assertIn("p2p_batch_memcpy", data["checks"])

    def test_unknown_check_cli_exits_without_traceback(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "reliability_harness", "--checks", "nonexistent_check"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback (most recent call last)", proc.stderr)
        self.assertIn("Unknown check", proc.stderr)

    def test_unknown_check_raises(self) -> None:
        with self.assertRaises(ValueError):
            run_checks("nonexistent_check")

    def test_watchdog_sigterm_sigkill_process_group(self) -> None:
        # Subprocess ignores SIGTERM and spawns a grandchild; watchdog must escalate to SIGKILL on pg
        script = (
            "import signal, subprocess, sys, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "print('HARNESS_HEARTBEAT:ENTERING_TARGET', flush=True); "
            "time.sleep(30)"
        )
        t0 = time.perf_counter()
        outcome = run_isolated_command(
            [sys.executable, "-c", script],
            timeout_s=0.6,
            grace_s=0.4,
        )
        elapsed = time.perf_counter() - t0
        self.assertTrue(outcome.timed_out)
        self.assertTrue(outcome.killed_pg)
        self.assertTrue(outcome.heartbeat_seen)
        self.assertLess(elapsed, 5.0)


class TestRemoteRunnerMock(unittest.TestCase):
    def test_nvidia_smi_parsing_and_idle_selection(self) -> None:
        busy_csv = "\n".join(
            f"{i}, PPU-ZW810E, 100, 68000, 98304" for i in range(8)
        )
        occ = parse_nvidia_smi_csv(busy_csv)
        self.assertEqual(len(occ), 8)
        self.assertIsNone(select_idle_gpu(occ))

        mixed_csv = (
            "0, PPU-ZW810E, 100, 70000, 98304\n"
            "1, PPU-ZW810E, 2, 1024, 98304\n"
        )
        occ_mixed = parse_nvidia_smi_csv(mixed_csv)
        self.assertEqual(select_idle_gpu(occ_mixed), 1)

    def test_ssh_failure_classification(self) -> None:
        self.assertEqual(
            classify_ssh_failure(
                SshCommandResult(255, "", "Host key verification failed.")
            ),
            "AUTH_OR_HOSTKEY_ERROR",
        )
        self.assertEqual(
            classify_ssh_failure(
                SshCommandResult(255, "", "ssh: connect to host x: Connection timed out")
            ),
            "UNREACHABLE",
        )
        self.assertEqual(
            classify_ssh_failure(SshCommandResult(124, "", "", timed_out=True)),
            "UNREACHABLE",
        )

    def test_ppu_busy_skips_gpu_and_cleans_tmp(self) -> None:
        commands: list[str] = []

        def fake_ssh(
            host: str,
            remote_cmd: str,
            *,
            timeout_s: float = 15.0,
            stdin_bytes: bytes | None = None,
        ) -> SshCommandResult:
            commands.append(remote_cmd)
            if "nvidia-smi" in remote_cmd:
                return SshCommandResult(
                    0,
                    "0, PPU-ZW810E, 100, 65000, 98304\n1, PPU-ZW810E, 100, 72000, 98304\n",
                    "",
                )
            if "tar -xzf" in remote_cmd:
                return SshCommandResult(0, "", "")
            if "-m reliability_harness" in remote_cmd:
                # Verify PPU env vars and CUDA_VISIBLE_DEVICES='' (shell-quoted) when busy
                self.assertIn("CUDA_VISIBLE_DEVICES=", remote_cmd)
                self.assertIn("--skip-gpu-reason", remote_cmd)
                self.assertIn("PPU_SDK=/usr/local/PPU_SDK", remote_cmd)
                rep = run_checks(
                    ["p2p_batch_memcpy"],
                    host_alias="ppu",
                    host_status="BUSY",
                    skip_gpu_reason="BUSY: all GPUs above occupancy threshold",
                )
                return SshCommandResult(0, rep.to_json(), "")
            if "rm -rf" in remote_cmd:
                return SshCommandResult(0, "CLEAN\n", "")
            return SshCommandResult(1, "", "unexpected cmd")

        report = run_remote_host("ppu", checks="p2p_batch_memcpy", ssh_executor=fake_ssh)
        self.assertEqual(report.host_status, "BUSY")
        self.assertEqual(len(report.occupancy), 2)
        self.assertEqual(report.checks["p2p_batch_memcpy"].status, CheckStatus.SKIPPED)
        self.assertTrue(report.checks["p2p_batch_memcpy"].metrics["state_machine_ok"])
        self.assertTrue(any("verified clean" in d for d in report.diagnostics))
        self.assertTrue(any("rm -rf /tmp/reliability_harness_" in c for c in commands))

    def test_cleanup_runs_even_on_remote_execution_error(self) -> None:
        commands: list[str] = []

        def fake_ssh(
            host: str,
            remote_cmd: str,
            *,
            timeout_s: float = 15.0,
            stdin_bytes: bytes | None = None,
        ) -> SshCommandResult:
            commands.append(remote_cmd)
            if remote_cmd == "echo OK":
                return SshCommandResult(0, "OK\n", "")
            if "tar -xzf" in remote_cmd:
                return SshCommandResult(0, "", "")
            if "-m reliability_harness" in remote_cmd:
                return SshCommandResult(1, "", "boom")
            if "rm -rf" in remote_cmd:
                return SshCommandResult(0, "CLEAN\n", "")
            return SshCommandResult(1, "", "unexpected")

        report = run_remote_host("yuan-ms-7a94", ssh_executor=fake_ssh)
        self.assertEqual(report.host_status, "ERROR")
        self.assertTrue(any("rm -rf /tmp/reliability_harness_" in c for c in commands))
        self.assertTrue(any("verified clean" in d for d in report.diagnostics))

    def test_cleanup_runs_and_reports_on_upload_failure(self) -> None:
        commands: list[str] = []

        def fake_ssh(
            host: str,
            remote_cmd: str,
            *,
            timeout_s: float = 15.0,
            stdin_bytes: bytes | None = None,
        ) -> SshCommandResult:
            commands.append(remote_cmd)
            if remote_cmd == "echo OK":
                return SshCommandResult(0, "OK\n", "")
            if "tar -xzf" in remote_cmd:
                return SshCommandResult(1, "", "disk full")
            if "rm -rf" in remote_cmd:
                return SshCommandResult(0, "CLEAN\n", "")
            return SshCommandResult(1, "", "unexpected")

        report = run_remote_host("yuan-ms-7a94", ssh_executor=fake_ssh)
        self.assertEqual(report.host_status, "ERROR")
        self.assertTrue(any("Remote upload failed" in d for d in report.diagnostics))
        self.assertTrue(any("rm -rf /tmp/reliability_harness_" in c for c in commands))
        self.assertTrue(any("verified clean" in d for d in report.diagnostics))


if __name__ == "__main__":
    unittest.main()
