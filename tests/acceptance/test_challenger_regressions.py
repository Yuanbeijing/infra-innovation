"""Adversarial Gate 2 regression & boundary tests for infra-innovation.

Compatible with both:
  - python3 -m unittest discover -s tests/acceptance -t . -p "test_*.py" -v
  - pytest -v tests/
"""

from __future__ import annotations

import json
import multiprocessing
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reliability_harness.checks.cudagraph_uaf import (
    LockedWorkspacePool,
    WorkspaceLockedError,
)
from reliability_harness.checks.p2p_batch_memcpy import (
    BatchMemcpyFallbackPolicy,
    BatchMemcpyFatalError,
    CUDA_ERROR_INVALID_VALUE,
    CUDA_ERROR_NOT_SUPPORTED,
    CUDA_SUCCESS,
    HGGC_ERROR_NOT_IMPLEMENTED,
)
from reliability_harness.runner import run_isolated_command
from runtime_probe.cache import ProbeCache, compute_cache_key, ttl_for_status
from runtime_probe.edge_hooks import detect_edge_fallbacks
from runtime_probe.probes import PROBE_SPEC_MAP, build_cache_context, collect_host_metadata
from runtime_probe.schema import CacheKeyContext, ProbeResult, ProbeStatus
from runtime_probe.watchdog import run_isolated_probe
from vllm_entry_points.hybrid_vision_eviction import (
    BlockPool,
    EvictionEvent,
    OptionAPagedFAPlanner,
    OptionBCompactionFAPlanner,
    PrefixCacheRegistry,
    dense_time_aware_attention_ref,
)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _cleanup_pid_file(pid_file: Path) -> None:
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            if _pid_alive(pid):
                os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def _cache_worker(cache_dir: str, ctx_dict: dict, worker_idx: int) -> None:
    cache = ProbeCache(cache_dir=cache_dir)
    ctx = CacheKeyContext(**ctx_dict)
    for j in range(10):
        res = ProbeResult(
            probe_id=ctx.probe_id,
            probe_version=ctx.probe_version,
            status=ProbeStatus.SUPPORTED,
            summary=f"worker {worker_idx} iter {j}",
            duration_ms=float(j),
        )
        cache.put(ctx, res, now=1000.0 + j)
        got = cache.get(ctx, now=1000.0 + j)
        if got is not None and got.status != ProbeStatus.SUPPORTED:
            raise AssertionError(f"Unexpected status {got.status}")
        _ = cache.status(now=1000.0 + j)


class TestWatchdogProcessGroupRegressions(unittest.TestCase):
    """Regression tests for process-group grandchild SIGKILL escalation."""

    def test_runtime_probe_watchdog_kills_grandchild_when_child_exits_on_sigterm(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            gc_pid_file = Path(tmpdir) / "gc.pid"
            try:
                script = (
                    "import os, signal, subprocess, sys, time\n"
                    "subprocess.Popen([sys.executable, '-c', "
                    f"\"import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    f"open({str(gc_pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)\"])\n"
                    "for _ in range(50):\n"
                    f"    if os.path.exists({str(gc_pid_file)!r}): break\n"
                    "    time.sleep(0.02)\n"
                    "print('PROBE_HEARTBEAT:ENTERING_TARGET', flush=True)\n"
                    "time.sleep(60)\n"
                )
                t0 = time.monotonic()
                outcome = run_isolated_probe(script, timeout_s=0.4, grace_s=0.3)
                elapsed = time.monotonic() - t0
                time.sleep(0.1)
                self.assertTrue(gc_pid_file.exists())
                gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
                self.assertTrue(outcome.timed_out)
                self.assertTrue(outcome.hang_detected)
                self.assertFalse(
                    _pid_alive(gc_pid),
                    f"Grandchild PID {gc_pid} survived watchdog SIGTERM->SIGKILL escalation",
                )
                self.assertLess(
                    elapsed,
                    0.4 + 0.3 + 1.0,
                    f"Watchdog exceeded timeout_s + grace_s + 1s ({elapsed:.3f}s)",
                )
            finally:
                _cleanup_pid_file(gc_pid_file)

    def test_reliability_harness_watchdog_kills_devnull_grandchild_when_child_exits_on_sigterm(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            gc_pid_file = Path(tmpdir) / "gc.pid"
            try:
                script = (
                    "import os, signal, subprocess, sys, time\n"
                    "subprocess.Popen([sys.executable, '-c', "
                    f"\"import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    f"open({str(gc_pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)\"], "
                    "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                    "for _ in range(50):\n"
                    f"    if os.path.exists({str(gc_pid_file)!r}): break\n"
                    "    time.sleep(0.02)\n"
                    "print('HARNESS_HEARTBEAT:ENTERING_TARGET', flush=True)\n"
                    "time.sleep(60)\n"
                )
                t0 = time.monotonic()
                outcome = run_isolated_command(
                    [sys.executable, "-u", "-c", script],
                    timeout_s=0.4,
                    grace_s=0.3,
                )
                elapsed = time.monotonic() - t0
                time.sleep(0.1)
                self.assertTrue(gc_pid_file.exists())
                gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
                self.assertTrue(outcome.timed_out)
                self.assertTrue(outcome.heartbeat_seen)
                self.assertFalse(
                    _pid_alive(gc_pid),
                    f"Grandchild PID {gc_pid} (DEVNULL stdio) survived runner SIGTERM->SIGKILL",
                )
                self.assertLess(elapsed, 0.4 + 0.3 + 1.0)
            finally:
                _cleanup_pid_file(gc_pid_file)


class TestCliErrorPathRegressions(unittest.TestCase):
    """Regression tests for clean CLI error reporting without unhandled tracebacks."""

    def test_runtime_probe_unknown_probe_exits_without_traceback(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "runtime_probe", "run", "--probes", "nonexistent_probe"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("Traceback (most recent call last)", proc.stderr)

    def test_reliability_harness_unknown_check_exits_without_traceback(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "reliability_harness", "--checks", "nonexistent_check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertNotIn("Traceback (most recent call last)", proc.stderr)


class TestBoundaryAndDifferentialInvariants(unittest.TestCase):
    """Boundary, concurrency, state-machine, and M3 differential regression checks."""

    def test_cache_concurrency_corrupt_invalidation_and_ttl_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx_kwargs = dict(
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
            procs = [
                multiprocessing.Process(target=_cache_worker, args=(tmpdir, ctx_kwargs, i))
                for i in range(4)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=15)
                self.assertEqual(p.exitcode, 0)
            self.assertEqual(list(Path(tmpdir).glob("*.tmp")), [])

            ctx = CacheKeyContext(**ctx_kwargs)
            cache = ProbeCache(cache_dir=tmpdir)
            key = compute_cache_key(ctx)
            entry_path = cache._entry_path(ctx.probe_id, key)
            for bad in ("", "{", "[]", '{"cache_key":"wrong"}'):
                entry_path.write_text(bad, encoding="utf-8")
                self.assertIsNone(cache.get(ctx, now=100.0))

            for status, ttl in (
                (ProbeStatus.SUPPORTED, 604_800),
                (ProbeStatus.DEGRADED_FALLBACK, 86_400),
                (ProbeStatus.HANG_DETECTED, 3_600),
            ):
                self.assertEqual(ttl_for_status(status), ttl)
                sub = Path(tmpdir) / status.value
                c2 = ProbeCache(cache_dir=sub)
                self.assertTrue(
                    c2.put(ctx, ProbeResult(ctx.probe_id, ctx.probe_version, status, "ok", 1.0), now=1000.0)
                )
                self.assertIsNotNone(c2.get(ctx, now=1000.0 + ttl - 0.001))
                self.assertIsNone(c2.get(ctx, now=1000.0 + ttl))

            m0 = collect_host_metadata(env={"CUDA_VISIBLE_DEVICES": "0"}, skip_gpu_init=True)
            m1 = collect_host_metadata(env={"CUDA_VISIBLE_DEVICES": "3,7"}, skip_gpu_init=True)
            spec = PROBE_SPEC_MAP["cuda_memcpy_batch_async"]
            self.assertEqual(
                compute_cache_key(build_cache_context(spec, m0)),
                compute_cache_key(build_cache_context(spec, m1)),
            )

    def test_edge_hooks_p2p_state_machine_and_locked_pool_boundaries(self) -> None:
        prof = detect_edge_fallbacks(
            {
                "arch": "aarch64",
                "compute_capability": "sm_72",
                "tegra_release_path": "/nonexistent/tegra",
                "tegra_firmware_path": "/nonexistent/fw",
            },
            env={"RUNTIME_PROBE_EDGE_PROFILE": "xavier"},
        )
        self.assertTrue(prof.is_edge_platform)
        self.assertEqual(prof.platform_tag, "jetson-xavier-sm72")
        self.assertFalse(prof.nvml_required)
        self.assertFalse(prof.fp8_hw_supported)

        policy = BatchMemcpyFallbackPolicy()
        names = {
            CUDA_SUCCESS: "cudaSuccess",
            CUDA_ERROR_NOT_SUPPORTED: "cudaErrorNotSupported",
            CUDA_ERROR_INVALID_VALUE: "cudaErrorInvalidValue",
            HGGC_ERROR_NOT_IMPLEMENTED: "hggcErrorNotImplemented",
        }
        self.assertEqual(policy.execute(lambda: CUDA_SUCCESS, lambda: None, lambda: None, names.get), "batch_ok")
        self.assertEqual(policy.execute(lambda: CUDA_ERROR_NOT_SUPPORTED, lambda: None, lambda: None, names.get), "per_call_fallback")
        self.assertFalse(policy.permanently_disabled)
        with self.assertRaises(BatchMemcpyFatalError):
            policy.execute(lambda: CUDA_ERROR_INVALID_VALUE, lambda: None, lambda: None, names.get)
        self.assertFalse(policy.permanently_disabled)
        self.assertEqual(policy.execute(lambda: HGGC_ERROR_NOT_IMPLEMENTED, lambda: None, lambda: None, names.get), "permanent_fallback")
        for _ in range(25):
            self.assertEqual(policy.execute(lambda: HGGC_ERROR_NOT_IMPLEMENTED, lambda: None, lambda: None, names.get), "latched_fallback")
        self.assertEqual(policy.log_count, 1)

        pool = LockedWorkspacePool(4096, backend="python")
        ptr = pool.lock()
        self.assertEqual(len(pool.get_view(4096)), 4096)
        self.assertEqual(pool.resize_request(4096), ptr)
        with self.assertRaises(WorkspaceLockedError):
            pool.get_view(4097)
        with self.assertRaises(WorkspaceLockedError):
            pool.resize_request(4097)
        pool.unlock()
        pool.resize_request(4097)
        self.assertEqual(pool.capacity_bytes, 4097)

    def test_m3_randomized_differential_and_prefix_isolation(self) -> None:
        rng = random.Random(20261219)

        def rand_mat(r: int, c: int) -> list[list[float]]:
            return [[rng.uniform(-1.5, 1.5) for _ in range(c)] for _ in range(r)]

        for trial in range(10):
            pa = OptionAPagedFAPlanner(BlockPool(total_pages=64), block_size=64)
            pb = OptionBCompactionFAPlanner(BlockPool(total_pages=64), block_size=64)
            pa.init_sequence("seq")
            pb.init_sequence("seq")
            ak, av = [], []
            for step in range(3):
                n_tok = rng.randint(20, 60)
                kr, vr = rand_mat(n_tok, 6), rand_mat(n_tok, 6)
                kinds = ["image_pad" if (i % 3 != 0) else "text" for i in range(n_tok)]
                obs = [step if k == "image_pad" else None for k in kinds]
                ak.extend(kr)
                av.extend(vr)
                pa.append_tokens("seq", kr, vr, kinds, obs)
                pb.append_tokens("seq", kr, vr, kinds, obs)
                pa.evict_expired_observations("seq", keep_recent_observations=1, protected_prefix_end=10)
                pb.evict_expired_observations("seq", keep_recent_observations=1, protected_prefix_end=10)

            dm = pa.get_sequence_state("seq").dead_mask
            q = rand_mat(4, 6)
            ref = dense_time_aware_attention_ref(q, ak, av, dm, causal=True)
            oa, _ = pa.attend("seq", q, causal=True)
            ob, _ = pb.attend("seq", q, causal=True)
            max_a = max(abs(x - y) for r1, r2 in zip(ref, oa) for x, y in zip(r1, r2))
            max_b = max(abs(x - y) for r1, r2 in zip(ref, ob) for x, y in zip(r1, r2))
            self.assertLess(max_a, 1e-5, f"trial {trial} OptionA diff={max_a}")
            self.assertLess(max_b, 1e-5, f"trial {trial} OptionB diff={max_b}")

        reg = PrefixCacheRegistry()
        tokens = list(range(256))
        ev = [EvictionEvent(block_index=2, cutoff_obs_id=1, logical_pos_at_edit=128)]
        reg.publish_sequence("s1", tokens, 64, [1, 2, 3, 4], protected_prefix_end=64, eviction_events=ev)
        self.assertEqual(len(reg.lookup_prefix("s2", tokens, 64, protected_prefix_end=64, eviction_events=ev)), 2)
        self.assertEqual(len(reg.lookup_prefix("s1", tokens, 64, protected_prefix_end=64, eviction_events=ev)), 4)


if __name__ == "__main__":
    unittest.main()
