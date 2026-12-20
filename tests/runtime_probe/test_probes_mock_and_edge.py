"""Tests for all 8 probes (mocked fault modes) and Xavier/Jetson edge hooks."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from runtime_probe.edge_hooks import detect_edge_fallbacks
from runtime_probe.probes import PROBE_ORDER, _find_cuda_include_dirs, run_probe, select_batch_memcpy_abi
from runtime_probe.schema import ProbeStatus


class TestProbesMockAndEdge(unittest.TestCase):
    def _mock_meta(self, **hw_sw_overrides: object) -> dict[str, object]:
        hw = {
            "hostname": "mock-host",
            "os": "Linux 6.8",
            "arch": "x86_64",
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "compute_capability": "8.9",
            "gpu_count": 1,
            "host_mem_available_bytes": 64 * 1024**3,
        }
        sw = {
            "python_version": "3.12.13",
            "torch_version": "2.8.0+cu128",
            "triton_version": "3.4.0",
            "cuda_version": "12.8",
            "driver_version": "595.112.07",
            "sdk_version": "cuda-12.8",
        }
        hw.update(hw_sw_overrides.get("hardware", {}))  # type: ignore[arg-type]
        sw.update(hw_sw_overrides.get("software", {}))  # type: ignore[arg-type]
        edge = detect_edge_fallbacks(hw, env={})
        return {
            "hardware": hw,
            "software": sw,
            "relevant_env": {},
            "edge_profile": edge,
        }

    def test_abi_dispatch_12_8_vs_13_0(self) -> None:
        abi128 = select_batch_memcpy_abi(12080)
        self.assertEqual(abi128["arg_count"], 9)
        self.assertTrue(abi128["has_fail_idx"])

        abi130 = select_batch_memcpy_abi(13000)
        self.assertEqual(abi130["arg_count"], 8)
        self.assertFalse(abi130["has_fail_idx"])

        abi_old = select_batch_memcpy_abi(12040)
        self.assertEqual(abi_old["arg_count"], 0)

    def test_probe_cuda_memcpy_batch_async_error_998(self) -> None:
        meta = self._mock_meta(
            hardware={"gpu_name": "PPU-ZW810E", "compute_capability": "8.0"},
            software={"sdk_version": "ppu-2.1.0", "cuda_version": "13.0"},
        )
        res = run_probe(
            "cuda_memcpy_batch_async",
            metadata=meta,
            runner_override=lambda *_: {
                "outcome": "EXECUTED",
                "runtime_version": 13000,
                "abi": "cuda_13_8arg",
                "stderr_excerpt": "[HGRT ERR] hggcMemcpyBatchAsync not implemented",
                "streams": {
                    "stream_0": {"rc": 998, "error_name": "hggcErrorNotImplemented", "sync_rc": 0},
                    "side_stream": {"rc": 998, "error_name": "hggcErrorNotImplemented", "sync_rc": 0},
                },
            },
        )
        self.assertEqual(res.status, ProbeStatus.DEGRADED_FALLBACK)
        self.assertEqual(res.metrics["error_code"], 998)
        self.assertTrue(res.metrics["permanent_disable"])
        self.assertTrue(res.metrics["hgrt_stderr_detected"])

    def test_probe_cuda_header_version_macro_quirk(self) -> None:
        meta = self._mock_meta()
        res = run_probe(
            "cuda_header_version_macro",
            metadata=meta,
            runner_override=lambda *_: {
                "compiler": "g++",
                "include_dirs": ["/usr/local/PPU_SDK/CUDA_SDK/include"],
                "runtime_only": {"ok": False, "returncode": 1, "stderr": "#error CUDA_VERSION_MISSING"},
                "cuda_then_runtime": {"ok": True, "returncode": 0, "stderr": ""},
            },
        )
        self.assertEqual(res.status, ProbeStatus.SUPPORTED_WITH_CAVEATS)
        self.assertIn("<cuda.h>", res.remediation or "")

    def test_probe_sm89_scaled_mm_side_stream_hang(self) -> None:
        meta = self._mock_meta()
        res = run_probe(
            "sm89_scaled_mm_rowwise_stream",
            metadata=meta,
            runner_override=lambda *_: {
                "shape": {"M": 128, "K": 2560, "N": 9216, "iters": 32},
                "cells": {
                    "default_stream_rowwise": {"status": "PASS", "duration_ms": 120.0},
                    "side_stream_rowwise": {"status": "HANG_DETECTED", "duration_ms": 8000.0},
                    "cuda_graph_rowwise": {"status": "HANG_DETECTED", "duration_ms": 8000.0},
                    "side_stream_per_tensor_control": {"status": "PASS", "duration_ms": 95.0},
                },
            },
        )
        self.assertEqual(res.status, ProbeStatus.SUPPORTED_WITH_CAVEATS)
        self.assertIn("252bb4a398", res.remediation or "")

    def test_probe_nvml_mismatch_degraded_fallback(self) -> None:
        meta = self._mock_meta()
        res = run_probe(
            "nvml_and_driver_health",
            metadata=meta,
            runner_override=lambda *_: {
                "nvml_ok": False,
                "nvml_error": "NVMLError_LibRmVersionMismatch",
                "cuda_driver_ok": True,
                "cuda_driver_error": None,
                "tegra_detected": False,
            },
        )
        self.assertEqual(res.status, ProbeStatus.DEGRADED_FALLBACK)
        self.assertEqual(res.metrics["fallback_platform"], "NonNvmlCudaPlatform")

    def test_probe_unified_memory_clamping(self) -> None:
        meta = self._mock_meta()
        res = run_probe(
            "unified_memory_bounds",
            metadata=meta,
            runner_override=lambda *_: {
                "reported_available_bytes": 48 * 1024**3,
                "device_total_memory_bytes": 32 * 1024**3,
                "is_integrated": True,
                "host_mem_available_bytes": 48 * 1024**3,
            },
        )
        self.assertEqual(res.status, ProbeStatus.DEGRADED_FALLBACK)
        self.assertTrue(res.metrics["clamped"])
        self.assertEqual(res.metrics["effective_available_bytes"], 32 * 1024**3)

    def test_probe_flash_attn_missing_fallback(self) -> None:
        meta = self._mock_meta()
        res = run_probe(
            "flash_attn_availability",
            metadata=meta,
            runner_override=lambda *_: {
                "found": {},
                "errors": {"flash_attn": "ModuleNotFoundError: No module named 'flash_attn'"},
            },
        )
        self.assertEqual(res.status, ProbeStatus.DEGRADED_FALLBACK)
        self.assertIn("TRITON_ATTN", res.metrics["fallback_backends"])

    def test_probe_triton_ppu_busy_skips_gpu_jit(self) -> None:
        meta = self._mock_meta()
        res = run_probe(
            "triton_toolchain_env",
            metadata=meta,
            host_busy=True,
            runner_override=lambda *_: {
                "triton_import_ok": True,
                "triton_version": "3.4.0",
                "is_ppu": True,
                "missing_ppu_vars": [],
                "gpu_jit_status": "SKIPPED",
                "gpu_jit_reason": "BUSY",
            },
        )
        self.assertEqual(res.status, ProbeStatus.SUPPORTED_WITH_CAVEATS)
        self.assertEqual(res.metrics["gpu_jit_status"], "SKIPPED")
        self.assertEqual(res.metrics["gpu_jit_reason"], "BUSY")

    def test_xavier_edge_hooks_all_detection_paths(self) -> None:
        # 1) Env override
        p1 = detect_edge_fallbacks(
            {"arch": "x86_64"},
            env={"RUNTIME_PROBE_EDGE_PROFILE": "xavier"},
        )
        self.assertTrue(p1.is_edge_platform)
        self.assertEqual(p1.platform_tag, "jetson-xavier-sm72")
        self.assertFalse(p1.nvml_required)
        self.assertTrue(p1.unified_memory_cap)
        self.assertFalse(p1.fp8_hw_supported)
        self.assertEqual(p1.preferred_attention_backends, ["TRITON_ATTN", "TORCH_SDPA"])
        self.assertEqual(p1.cudagraph_max_batch, "conservative")

        # 2) aarch64 + sm_72
        p2 = detect_edge_fallbacks({"arch": "aarch64", "compute_capability": "7.2"}, env={})
        self.assertTrue(p2.is_edge_platform)
        self.assertIn("arch_cc:aarch64+sm_72", p2.detection_reasons)

        # 3) Tegra sysfs/etc markers
        with tempfile.TemporaryDirectory() as tmpdir:
            rel = Path(tmpdir) / "nv_tegra_release"
            fw = Path(tmpdir) / "tegra-firmware"
            rel.write_text("# R35 (release)", encoding="utf-8")
            fw.mkdir()
            p3 = detect_edge_fallbacks(
                {
                    "arch": "aarch64",
                    "tegra_release_path": str(rel),
                    "tegra_firmware_path": str(fw),
                },
                env={},
            )
            self.assertTrue(p3.is_edge_platform)
            self.assertIn("marker:/etc/nv_tegra_release", p3.detection_reasons)
            self.assertIn("marker:/sys/class/tegra-firmware", p3.detection_reasons)

        # 4) Standard discrete GPU
        p4 = detect_edge_fallbacks({"arch": "x86_64", "compute_capability": "8.9"}, env={})
        self.assertFalse(p4.is_edge_platform)
        self.assertTrue(p4.fp8_hw_supported)
        self.assertTrue(p4.nvml_required)

        self.assertEqual(len(PROBE_ORDER), 8)

    def test_batch_memcpy_newer_driver_and_header_distinction_and_cli_error(self) -> None:
        meta = self._mock_meta()
        # 1) cudaErrorCallRequiresNewerDriver latches permanent_disable=True
        res_drv = run_probe(
            "cuda_memcpy_batch_async",
            metadata=meta,
            runner_override=lambda *_: {
                "outcome": "EXECUTED",
                "runtime_version": 12080,
                "streams": {
                    "stream_0": {"rc": 35, "error_name": "cudaErrorCallRequiresNewerDriver", "sync_rc": 0},
                    "side_stream": {"rc": 35, "error_name": "cudaErrorCallRequiresNewerDriver", "sync_rc": 0},
                },
            },
        )
        self.assertEqual(res_drv.status, ProbeStatus.DEGRADED_FALLBACK)
        self.assertTrue(res_drv.metrics["permanent_disable"])

        # 2) Standard NVIDIA CUDA header distinction vs PPU
        res_nv_hdr = run_probe(
            "cuda_header_version_macro",
            metadata=meta,
            runner_override=lambda *_: {
                "compiler": "g++",
                "include_dirs": ["/usr/local/cuda/include"],
                "is_ppu_sdk": False,
                "cudart_version_defined": True,
                "runtime_only": {"ok": False, "returncode": 1, "stderr": "CUDA_VERSION_MISSING"},
                "cuda_then_runtime": {"ok": True, "returncode": 0, "stderr": ""},
            },
        )
        self.assertEqual(res_nv_hdr.status, ProbeStatus.SUPPORTED_WITH_CAVEATS)
        self.assertIn("Standard NVIDIA", res_nv_hdr.caveats[0])

        # 3) _find_cuda_include_dirs never stacks multiple versions
        self.assertLessEqual(len(_find_cuda_include_dirs()), 1)

        # 4) MPS on Darwin with torch absent returns SKIPPED
        meta_no_torch = self._mock_meta(software={"torch_version": "not_installed"})
        with mock.patch("runtime_probe.probes.platform.system", return_value="Darwin"):
            res_mps = run_probe("mps_backend_availability", metadata=meta_no_torch)
        self.assertEqual(res_mps.status, ProbeStatus.SKIPPED)

        # 5) CLI invalid --probes exits cleanly with code 2 and no traceback
        proc = subprocess.run(
            [sys.executable, "-m", "runtime_probe", "run", "--probes", "nonexistent_probe"],
            cwd=str(Path(__file__).resolve().parents[2]),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback (most recent call last)", proc.stderr)


if __name__ == "__main__":
    unittest.main()
