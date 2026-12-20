"""Tests for SSH runner flags, PPU occupancy guard, auth/unreachable handling, and /tmp cleanup."""

from __future__ import annotations

import json
import unittest

from runtime_probe.schema import HostReport, ProbeResult, ProbeStatus
from runtime_probe.ssh_runner import (
    SSH_BASE_FLAGS,
    SshCommandResult,
    build_ssh_command,
    parse_nvidia_smi_csv,
    probe_remote_host,
    select_idle_gpu,
)


class TestSshRunner(unittest.TestCase):
    def test_mandatory_ssh_flags(self) -> None:
        cmd = build_ssh_command("xavier", "uname -a")
        self.assertEqual(cmd[:1], ["ssh"])
        for flag in SSH_BASE_FLAGS:
            self.assertIn(flag, cmd)
        self.assertIn("BatchMode=yes", cmd)
        self.assertIn("ConnectTimeout=5", cmd)
        self.assertIn("ServerAliveInterval=3", cmd)
        self.assertIn("ServerAliveCountMax=1", cmd)

    def test_mac_mini_hostkey_error_without_mutating_known_hosts(self) -> None:
        def fake_ssh(cmd, stdin_bytes, timeout_s):
            return SshCommandResult(
                returncode=255,
                stdout="",
                stderr="Host key verification failed.\r\n",
            )

        rep = probe_remote_host("mac-mini", ssh_exec=fake_ssh)
        self.assertEqual(rep.host_status, "AUTH_OR_HOSTKEY_ERROR")

    def test_xavier_unreachable_fast_fail(self) -> None:
        def fake_ssh(cmd, stdin_bytes, timeout_s):
            return SshCommandResult(
                returncode=255,
                stdout="",
                stderr="Connection closed by 192.0.2.123 port 22",
            )

        rep = probe_remote_host("xavier", ssh_exec=fake_ssh)
        self.assertEqual(rep.host_status, "UNREACHABLE")

    def test_ppu_busy_skips_gpu_and_cleans_tmp(self) -> None:
        commands_seen: list[str] = []
        busy_csv = "\n".join(
            f"{i}, PPU-ZW810E, 100, 65000, 98304, 33304" for i in range(8)
        )

        def fake_ssh(cmd, stdin_bytes, timeout_s):
            remote_cmd = cmd[-1]
            commands_seen.append(remote_cmd)
            if remote_cmd == "uname -a":
                return SshCommandResult(0, "Linux ppu-node 5.10 x86_64", "")
            if "nvidia-smi --query-gpu" in remote_cmd:
                return SshCommandResult(0, f"{busy_csv}\n---TABLE---\n| PPU-ZW810E 100% |", "")
            if "mkdir -p /tmp/runtime_probe_" in remote_cmd:
                return SshCommandResult(0, "", "")
            if "-m runtime_probe run" in remote_cmd:
                self.assertIn("--host-busy", remote_cmd)
                self.assertIn("--cache-dir /tmp/runtime_probe_", remote_cmd)
                self.assertIn("source /usr/local/PPU_SDK/envsetup.sh", remote_cmd)
                self.assertIn("TRITON_PTXAS_PATH=/usr/local/PPU_SDK/CUDA_SDK/bin/ptxas", remote_cmd)
                fake_rep = HostReport(
                    host_alias="ppu",
                    host_status="BUSY",
                    probes=[
                        ProbeResult(
                            probe_id="triton_toolchain_env",
                            probe_version="1.0.0",
                            status=ProbeStatus.SUPPORTED_WITH_CAVEATS,
                            summary="GPU JIT skipped (BUSY)",
                            duration_ms=5.0,
                            metrics={"gpu_jit_status": "SKIPPED", "gpu_jit_reason": "BUSY"},
                        )
                    ],
                )
                return SshCommandResult(0, fake_rep.to_json(), "")
            if "rm -rf /tmp/runtime_probe_" in remote_cmd:
                self.assertIn("test ! -e /tmp/runtime_probe_", remote_cmd)
                return SshCommandResult(0, "", "")
            return SshCommandResult(1, "", f"Unexpected command: {remote_cmd}")

        rep = probe_remote_host("ppu", ssh_exec=fake_ssh)
        self.assertEqual(rep.host_status, "BUSY")
        self.assertEqual(len(rep.occupancy), 8)
        self.assertTrue(any("cleanup verified=True" in d for d in rep.diagnostics))
        self.assertTrue(any("rm -rf /tmp/runtime_probe_" in c for c in commands_seen))

    def test_ppu_idle_card_selection(self) -> None:
        csv_text = (
            "0, PPU-ZW810E, 100, 70000, 98304, 28304\n"
            "1, PPU-ZW810E, 0, 500, 98304, 97804\n"
        )
        occ = parse_nvidia_smi_csv(csv_text)
        self.assertEqual(len(occ), 2)
        self.assertEqual(select_idle_gpu(occ), 1)
        self.assertIsNone(select_idle_gpu([occ[0]]))

    def test_ppu_empty_or_failed_occupancy_fails_closed_and_forwards_no_cache(self) -> None:
        seen_cmds: list[str] = []

        def fake_ssh(cmd, stdin_bytes, timeout_s):
            remote_cmd = cmd[-1]
            seen_cmds.append(remote_cmd)
            if remote_cmd == "uname -a":
                return SshCommandResult(0, "Linux ppu-node 5.10 x86_64", "")
            if "nvidia-smi --query-gpu" in remote_cmd:
                return SshCommandResult(1, "", "nvidia-smi failed")
            if "mkdir -p /tmp/runtime_probe_" in remote_cmd:
                return SshCommandResult(0, "", "")
            if "-m runtime_probe run" in remote_cmd:
                self.assertIn("--host-busy", remote_cmd)
                self.assertIn("--no-cache", remote_cmd)
                rep = HostReport(host_alias="ppu", host_status="BUSY", probes=[])
                return SshCommandResult(0, rep.to_json(), "")
            if "rm -rf /tmp/runtime_probe_" in remote_cmd:
                return SshCommandResult(0, "", "")
            return SshCommandResult(1, "", f"Unexpected: {remote_cmd}")

        rep = probe_remote_host("ppu", ssh_exec=fake_ssh, no_cache=True)
        self.assertEqual(rep.host_status, "BUSY")
        self.assertTrue(any("failing closed" in d for d in rep.diagnostics))
        self.assertTrue(any("--host-busy" in c and "--no-cache" in c for c in seen_cmds))


if __name__ == "__main__":
    unittest.main()
