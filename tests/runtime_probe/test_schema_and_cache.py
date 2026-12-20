"""Tests for runtime_probe schema, canonical fingerprinting, and graded atomic caching."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from runtime_probe.cache import ProbeCache, compute_cache_key, ttl_for_status
from runtime_probe.schema import CacheKeyContext, HostReport, ProbeResult, ProbeStatus


class TestSchemaAndCache(unittest.TestCase):
    def _sample_ctx(self, **overrides: object) -> CacheKeyContext:
        base = dict(
            probe_id="sm89_scaled_mm_rowwise_stream",
            probe_version="1.0.0",
            arch="x86_64",
            gpu_name="NVIDIA GeForce RTX 4090",
            compute_capability="8.9",
            driver_version="595.112.07",
            sdk_version="cuda-12.8",
            torch_version="2.8.0+cu128",
            triton_version="3.4.0",
            relevant_env={"CUDA_LAUNCH_BLOCKING": "0"},
        )
        base.update(overrides)
        return CacheKeyContext(**base)  # type: ignore[arg-type]

    def test_host_report_json_roundtrip(self) -> None:
        res = ProbeResult(
            probe_id="cuda_memcpy_batch_async",
            probe_version="1.0.0",
            status=ProbeStatus.DEGRADED_FALLBACK,
            summary="998 fallback",
            duration_ms=12.5,
            metrics={"error_code": 998},
            caveats=["stream=0 failed"],
            remediation="Use cudaMemcpyAsync",
        )
        report = HostReport(
            host_alias="ppu",
            host_status="ONLINE",
            hardware={"arch": "x86_64"},
            software={"python_version": "3.12.7"},
            probes=[res],
            diagnostics=["ok"],
        )
        loaded = HostReport.from_json(report.to_json())
        self.assertEqual(loaded.host_alias, "ppu")
        self.assertEqual(loaded.probes[0].status, ProbeStatus.DEGRADED_FALLBACK)
        self.assertEqual(loaded.probes[0].metrics["error_code"], 998)

    def test_graded_ttl_policy(self) -> None:
        self.assertEqual(ttl_for_status(ProbeStatus.SUPPORTED), 604_800)
        self.assertEqual(ttl_for_status(ProbeStatus.SUPPORTED_WITH_CAVEATS), 604_800)
        self.assertEqual(ttl_for_status(ProbeStatus.UNSUPPORTED), 604_800)
        self.assertEqual(ttl_for_status(ProbeStatus.DEGRADED_FALLBACK), 86_400)
        self.assertEqual(ttl_for_status(ProbeStatus.HANG_DETECTED), 3_600)
        self.assertEqual(ttl_for_status(ProbeStatus.TIMED_OUT), 3_600)
        self.assertEqual(ttl_for_status(ProbeStatus.ERROR), 0)
        self.assertEqual(ttl_for_status(ProbeStatus.SKIPPED), 0)

    def test_cache_key_normalizes_gpu_identity_and_invalidates_on_change(self) -> None:
        ctx_a = self._sample_ctx()
        ctx_b = self._sample_ctx()
        self.assertEqual(compute_cache_key(ctx_a), compute_cache_key(ctx_b))

        ctx_driver_changed = self._sample_ctx(driver_version="595.120.00")
        self.assertNotEqual(compute_cache_key(ctx_a), compute_cache_key(ctx_driver_changed))

        ctx_env_changed = self._sample_ctx(relevant_env={"CUDA_LAUNCH_BLOCKING": "1"})
        self.assertNotEqual(compute_cache_key(ctx_a), compute_cache_key(ctx_env_changed))

    def test_cache_hit_expiry_quarantine_and_non_cached_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = ProbeCache(cache_dir=tmpdir, enabled=True)
            ctx = self._sample_ctx()
            res = ProbeResult(
                probe_id=ctx.probe_id,
                probe_version=ctx.probe_version,
                status=ProbeStatus.HANG_DETECTED,
                summary="Quarantined hang",
                duration_ms=8000.0,
            )
            self.assertTrue(cache.put(ctx, res, now=1_000.0))

            hit = cache.get(ctx, now=1_500.0)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertTrue(hit.cached)
            self.assertEqual(hit.status, ProbeStatus.HANG_DETECTED)

            # Quarantine expires at 1000 + 3600 = 4600
            self.assertIsNone(cache.get(ctx, now=4_600.0))

            # ERROR and SKIPPED are never cached
            for bad_status in (ProbeStatus.ERROR, ProbeStatus.SKIPPED):
                err_ctx = self._sample_ctx(probe_id=f"probe_{bad_status.value}")
                err_res = ProbeResult(
                    probe_id=err_ctx.probe_id,
                    probe_version="1.0.0",
                    status=bad_status,
                    summary="not cached",
                    duration_ms=1.0,
                )
                self.assertFalse(cache.put(err_ctx, err_res, now=1_000.0))
                self.assertIsNone(cache.get(err_ctx, now=1_001.0))

    def test_corrupt_cache_file_and_disabled_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = ProbeCache(cache_dir=tmpdir, enabled=True)
            ctx = self._sample_ctx()
            res = ProbeResult(
                probe_id=ctx.probe_id,
                probe_version=ctx.probe_version,
                status=ProbeStatus.SUPPORTED,
                summary="ok",
                duration_ms=5.0,
            )
            cache.put(ctx, res, now=100.0)
            files = list(Path(tmpdir).glob("*.json"))
            self.assertEqual(len(files), 1)
            files[0].write_text("{corrupt json", encoding="utf-8")

            # Must not crash; returns graceful cache miss
            self.assertIsNone(cache.get(ctx, now=101.0))
            st = cache.status(now=101.0)
            self.assertEqual(st["corrupt_entries"], 1)

            # Disabled cache never reads or writes
            no_cache = ProbeCache(cache_dir=Path(tmpdir) / "unused", enabled=False)
            self.assertFalse(no_cache.put(ctx, res, now=100.0))
            self.assertFalse((Path(tmpdir) / "unused").exists())

            # Clear removes entries
            self.assertEqual(cache.clear(), 1)
            self.assertEqual(cache.status()["total_entries"], 0)


if __name__ == "__main__":
    unittest.main()
