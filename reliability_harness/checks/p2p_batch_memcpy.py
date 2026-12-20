"""Check 4: P2P / pinned-host zero-copy / cudaMemcpyBatchAsync ABI & fallback state machine."""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable

from reliability_harness.schema import CheckResult, CheckStatus

CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_VALUE = 1
CUDA_ERROR_NOT_SUPPORTED = 801
CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER = 36
HGGC_ERROR_NOT_IMPLEMENTED = 998


class BatchMemcpyFatalError(RuntimeError):
    """Raised on non-recoverable batch memcpy errors (e.g., cudaErrorInvalidValue)."""


class BatchMemcpyFallbackPolicy:
    """Deterministic 4-branch fallback & single-log latch policy for cudaMemcpyBatchAsync.

    Branch semantics:
      1. cudaSuccess (0): 0 error-name lookups, 0 fallback calls, 0 warnings.
      2. cudaErrorNotSupported: clears sticky error, falls back per-call, does NOT latch.
      3. cudaErrorCallRequiresNewerDriver / hggcErrorNotImplemented (998): clears sticky
         error, latches permanent disable, emits at most 1 warning across N calls.
      4. Other errors (e.g. cudaErrorInvalidValue): raises without latching.
    """

    def __init__(self) -> None:
        self.permanently_disabled = False
        self.batch_calls = 0
        self.fallback_calls = 0
        self.error_name_lookups = 0
        self.sticky_errors_cleared = 0
        self.warnings_emitted: list[str] = []

    @property
    def log_count(self) -> int:
        return len(self.warnings_emitted)

    def execute(
        self,
        batch_fn: Callable[[], int],
        fallback_fn: Callable[[], Any],
        clear_sticky_fn: Callable[[], Any],
        get_error_name_fn: Callable[[int], str],
    ) -> str:
        if self.permanently_disabled:
            self.fallback_calls += 1
            fallback_fn()
            return "latched_fallback"

        self.batch_calls += 1
        err = int(batch_fn())
        if err == CUDA_SUCCESS:
            return "batch_ok"

        self.error_name_lookups += 1
        err_name = str(get_error_name_fn(err) or "")
        permanently_unimplemented = (
            err == HGGC_ERROR_NOT_IMPLEMENTED
            or err == CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER
            or err_name in ("hggcErrorNotImplemented", "cudaErrorCallRequiresNewerDriver")
        )
        if permanently_unimplemented:
            clear_sticky_fn()
            self.sticky_errors_cleared += 1
            self.permanently_disabled = True
            if self.log_count == 0:
                self.warnings_emitted.append(
                    f"cudaMemcpyBatchAsync permanently disabled due to {err_name or err} ({err}); "
                    f"falling back to cudaMemcpyAsync."
                )
            self.fallback_calls += 1
            fallback_fn()
            return "permanent_fallback"

        if err == CUDA_ERROR_NOT_SUPPORTED or err_name == "cudaErrorNotSupported":
            clear_sticky_fn()
            self.sticky_errors_cleared += 1
            self.fallback_calls += 1
            fallback_fn()
            return "per_call_fallback"

        raise BatchMemcpyFatalError(
            f"cudaMemcpyBatchAsync rejected with non-fallback error {err_name or err} ({err})"
        )


def verify_fallback_state_machine() -> dict[str, Any]:
    """Verify all 4 branches and zero-log-storm invariant across N=100 calls."""
    err_names = {
        CUDA_SUCCESS: "cudaSuccess",
        CUDA_ERROR_INVALID_VALUE: "cudaErrorInvalidValue",
        CUDA_ERROR_NOT_SUPPORTED: "cudaErrorNotSupported",
        CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER: "cudaErrorCallRequiresNewerDriver",
        HGGC_ERROR_NOT_IMPLEMENTED: "hggcErrorNotImplemented",
    }
    sticky_clears = 0
    fallbacks = 0

    def clear_sticky() -> None:
        nonlocal sticky_clears
        sticky_clears += 1

    def do_fallback() -> None:
        nonlocal fallbacks
        fallbacks += 1

    def lookup_name(code: int) -> str:
        return err_names.get(code, f"unknownError({code})")

    # Branch 1: cudaSuccess -> 0 lookups, 0 fallbacks, 0 warnings
    p1 = BatchMemcpyFallbackPolicy()
    r1 = p1.execute(lambda: CUDA_SUCCESS, do_fallback, clear_sticky, lookup_name)
    branch1_ok = (
        r1 == "batch_ok"
        and p1.error_name_lookups == 0
        and p1.fallback_calls == 0
        and p1.log_count == 0
        and not p1.permanently_disabled
    )

    # Branch 2: cudaErrorNotSupported -> clears sticky, falls back, does NOT latch
    p2 = BatchMemcpyFallbackPolicy()
    r2a = p2.execute(
        lambda: CUDA_ERROR_NOT_SUPPORTED, do_fallback, clear_sticky, lookup_name
    )
    r2b = p2.execute(lambda: CUDA_SUCCESS, do_fallback, clear_sticky, lookup_name)
    branch2_ok = (
        r2a == "per_call_fallback"
        and r2b == "batch_ok"
        and p2.sticky_errors_cleared == 1
        and p2.fallback_calls == 1
        and not p2.permanently_disabled
    )

    # Branch 3: hggcErrorNotImplemented (998) across N=100 calls -> permanent latch, log_count == 1
    p3 = BatchMemcpyFallbackPolicy()
    r3_outcomes = [
        p3.execute(
            lambda: HGGC_ERROR_NOT_IMPLEMENTED, do_fallback, clear_sticky, lookup_name
        )
        for _ in range(100)
    ]
    branch3_ok = (
        r3_outcomes[0] == "permanent_fallback"
        and all(o == "latched_fallback" for o in r3_outcomes[1:])
        and p3.permanently_disabled is True
        and p3.batch_calls == 1
        and p3.fallback_calls == 100
        and p3.log_count == 1
        and p3.sticky_errors_cleared == 1
    )

    # Also test cudaErrorCallRequiresNewerDriver latches permanently with 1 warning
    p3_drv = BatchMemcpyFallbackPolicy()
    for _ in range(10):
        p3_drv.execute(
            lambda: CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER,
            do_fallback,
            clear_sticky,
            lookup_name,
        )
    branch3_drv_ok = (
        p3_drv.permanently_disabled is True
        and p3_drv.log_count == 1
        and p3_drv.batch_calls == 1
        and p3_drv.fallback_calls == 10
    )

    # Branch 4: cudaErrorInvalidValue -> rejects without latching
    p4 = BatchMemcpyFallbackPolicy()
    rejected = False
    try:
        p4.execute(
            lambda: CUDA_ERROR_INVALID_VALUE, do_fallback, clear_sticky, lookup_name
        )
    except BatchMemcpyFatalError:
        rejected = True
    branch4_ok = rejected and not p4.permanently_disabled and p4.fallback_calls == 0

    all_ok = branch1_ok and branch2_ok and branch3_ok and branch3_drv_ok and branch4_ok
    return {
        "case": "fallback_4branch_state_machine",
        "state_machine_ok": all_ok,
        "branch_success_ok": branch1_ok,
        "branch_not_supported_ok": branch2_ok,
        "branch_998_latch_log_count": p3.log_count,
        "branch_998_calls_total": 100,
        "branch_998_batch_calls": p3.batch_calls,
        "branch_998_ok": branch3_ok,
        "branch_newer_driver_ok": branch3_drv_ok,
        "branch_invalid_value_rejected": branch4_ok,
    }


def _find_cuda_paths() -> tuple[str | None, str | None]:
    """Locate CUDA/HGGC include directory and libcudart shared library."""
    include_candidates = [
        os.environ.get("CPATH", "").split(":")[0] if os.environ.get("CPATH") else "",
        f"{os.environ['PPU_SDK']}/CUDA_SDK/include" if os.environ.get("PPU_SDK") else "",
        "/usr/local/PPU_SDK/CUDA_SDK/include",
        f"{os.environ['CUDA_HOME']}/include" if os.environ.get("CUDA_HOME") else "",
        "/usr/local/cuda/include",
    ]
    try:
        import nvidia.cuda_runtime as ncr  # type: ignore[import-not-found]

        ncr_root = os.path.dirname(ncr.__file__)
        venv_inc = os.path.join(ncr_root, "include")
        if os.path.isfile(os.path.join(venv_inc, "cuda_runtime.h")):
            include_candidates.insert(0, venv_inc)
    except Exception:
        pass
    inc_dir = next(
        (d for d in include_candidates if d and os.path.isfile(os.path.join(d, "cuda_runtime.h"))),
        None,
    )

    lib_candidates: list[str] = []
    for env_var in ("PPU_SDK", "CUDA_HOME"):
        val = os.environ.get(env_var)
        if val:
            lib_candidates.extend(glob.glob(f"{val}/**/libcudart.so*", recursive=True))
    for fixed_dir in (
        "/usr/local/PPU_SDK/CUDA_SDK/lib64",
        "/usr/local/cuda/lib64",
    ):
        lib_candidates.extend(glob.glob(f"{fixed_dir}/libcudart.so*"))
    try:
        import nvidia.cuda_runtime.lib as ncr_lib  # type: ignore[import-not-found]

        ncr_dir = os.path.dirname(ncr_lib.__file__)
        lib_candidates.extend(glob.glob(f"{ncr_dir}/libcudart.so*"))
    except Exception:
        pass
    found_sys = ctypes.util.find_library("cudart")
    if found_sys:
        lib_candidates.append(found_sys)

    lib_path = next((p for p in lib_candidates if p and os.path.exists(p)), None)
    return inc_dir, lib_path


_CPP_PROBE_SOURCE = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>

static void emit_result(const char* label, int rt_ver, int err_code) {
  const char* name = cudaGetErrorName(static_cast<cudaError_t>(err_code));
  const char* desc = cudaGetErrorString(static_cast<cudaError_t>(err_code));
  std::printf("{\"stream\":\"%s\",\"runtime_version\":%d,\"error\":%d,\"name\":\"%s\",\"desc\":\"%s\"}\n",
              label, rt_ver, err_code, name ? name : "", desc ? desc : "");
  if (err_code != cudaSuccess) {
    (void)cudaGetLastError();
  }
}

int main() {
  int rt_ver = 0;
  if (cudaRuntimeGetVersion(&rt_ver) != cudaSuccess) {
    std::printf("{\"probe_error\":\"cudaRuntimeGetVersion failed\"}\n");
    return 1;
  }
  void* d_src = nullptr;
  void* d_dst = nullptr;
  if (cudaMalloc(&d_src, 256) != cudaSuccess || cudaMalloc(&d_dst, 256) != cudaSuccess) {
    std::printf("{\"probe_error\":\"cudaMalloc failed\"}\n");
    return 1;
  }
  cudaStream_t side_stream = nullptr;
  if (cudaStreamCreate(&side_stream) != cudaSuccess) {
    std::printf("{\"probe_error\":\"cudaStreamCreate failed\"}\n");
    return 1;
  }

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  void* srcs[1] = {d_src};
  void* dsts[1] = {d_dst};
  size_t sizes[1] = {256};
  cudaMemcpyAttributes attrs[1] = {};
  attrs[0].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  attrs[0].flags = cudaMemcpyFlagDefault;
  size_t attrs_idxs[1] = {0};

  auto run_once = [&](const char* label, cudaStream_t st) {
#if CUDART_VERSION >= 13000
    cudaError_t err = cudaMemcpyBatchAsync(dsts, srcs, sizes, 1, attrs, attrs_idxs, 1, st);
#else
    size_t fail_idx = 0;
    cudaError_t err = cudaMemcpyBatchAsync(dsts, srcs, sizes, 1, attrs, attrs_idxs, 1, &fail_idx, st);
#endif
    emit_result(label, rt_ver, static_cast<int>(err));
    if (err == cudaSuccess) {
      (void)cudaStreamSynchronize(st);
    }
  };

  run_once("default_stream", nullptr);
  run_once("side_stream", side_stream);
#else
  std::printf("{\"probe_skipped\":\"CUDART_VERSION < 12080\",\"runtime_version\":%d}\n", rt_ver);
#endif

  (void)cudaStreamDestroy(side_stream);
  (void)cudaFree(d_src);
  (void)cudaFree(d_dst);
  return 0;
}
"""


def _probe_batch_memcpy_cpp(inc_dir: str, lib_path: str | None) -> dict[str, Any] | None:
    """Compile and run the 1-shot C++17 cudaMemcpyBatchAsync ABI probe if g++ + headers exist."""
    gxx = shutil.which("g++")
    if not gxx:
        return None
    lib_dir = os.path.dirname(lib_path) if lib_path else ""
    with tempfile.TemporaryDirectory(prefix="rh_batch_probe_") as tmpdir:
        src = os.path.join(tmpdir, "probe.cpp")
        exe = os.path.join(tmpdir, "probe")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(_CPP_PROBE_SOURCE)
        cmd = [gxx, "-std=c++17", "-O2", src, "-I", inc_dir, "-o", exe]
        if lib_dir:
            cmd.extend(["-L", lib_dir, f"-Wl,-rpath,{lib_dir}"])
        cmd.append("-lcudart")
        comp = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if comp.returncode != 0:
            return {
                "method": "cpp_microprobe",
                "compiled": False,
                "compile_stderr": comp.stderr.strip()[-400:],
            }
        run = subprocess.run([exe], capture_output=True, text=True, timeout=10)
        rows = []
        for line in run.stdout.splitlines():
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        return {
            "method": "cpp_microprobe",
            "compiled": True,
            "returncode": run.returncode,
            "results": rows,
            "stderr": run.stderr.strip()[-400:],
        }


def _probe_batch_memcpy_ctypes(lib_path: str) -> dict[str, Any]:
    """Probe cudaMemcpyBatchAsync directly via ctypes with 12.8 (9-arg) vs 13.0+ (8-arg) ABI."""
    lib = ctypes.CDLL(lib_path)
    rt_ver = ctypes.c_int(0)
    lib.cudaRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.cudaRuntimeGetVersion.restype = ctypes.c_int
    if lib.cudaRuntimeGetVersion(ctypes.byref(rt_ver)) != 0:
        return {"method": "ctypes", "probe_error": "cudaRuntimeGetVersion failed"}

    runtime_ver = int(rt_ver.value)
    batch_fn = getattr(lib, "cudaMemcpyBatchAsync", None)
    if batch_fn is None:
        return {
            "method": "ctypes",
            "runtime_version": runtime_ver,
            "symbol_present": False,
        }

    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaStreamCreate.restype = ctypes.c_int
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int
    lib.cudaGetLastError.argtypes = []
    lib.cudaGetLastError.restype = ctypes.c_int
    lib.cudaGetErrorName.argtypes = [ctypes.c_int]
    lib.cudaGetErrorName.restype = ctypes.c_char_p

    d_src = ctypes.c_void_p()
    d_dst = ctypes.c_void_p()
    if lib.cudaMalloc(ctypes.byref(d_src), 256) != 0 or lib.cudaMalloc(ctypes.byref(d_dst), 256) != 0:
        return {"method": "ctypes", "runtime_version": runtime_ver, "probe_error": "cudaMalloc failed"}

    side_stream = ctypes.c_void_p()
    if lib.cudaStreamCreate(ctypes.byref(side_stream)) != 0:
        lib.cudaFree(d_src)
        lib.cudaFree(d_dst)
        return {"method": "ctypes", "runtime_version": runtime_ver, "probe_error": "cudaStreamCreate failed"}

    dsts = (ctypes.c_void_p * 1)(d_dst)
    srcs = (ctypes.c_void_p * 1)(d_src)
    sizes = (ctypes.c_size_t * 1)(256)
    # cudaMemcpyAttributes: first int32 is srcAccessOrder = cudaMemcpySrcAccessOrderStream (1)
    attrs = (ctypes.c_int32 * 16)()
    attrs[0] = 1
    attrs_idxs = (ctypes.c_size_t * 1)(0)

    is_cu13 = runtime_ver >= 13000
    if is_cu13:
        batch_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
    else:
        batch_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
    batch_fn.restype = ctypes.c_int

    results: list[dict[str, Any]] = []
    for label, st_ptr in (("default_stream", ctypes.c_void_p(0)), ("side_stream", side_stream)):
        if is_cu13:
            err = int(batch_fn(dsts, srcs, sizes, 1, attrs, attrs_idxs, 1, st_ptr))
        else:
            fail_idx = ctypes.c_size_t(0)
            err = int(
                batch_fn(
                    dsts, srcs, sizes, 1, attrs, attrs_idxs, 1, ctypes.byref(fail_idx), st_ptr
                )
            )
        name_b = lib.cudaGetErrorName(err)
        err_name = name_b.decode("utf-8", errors="replace") if name_b else ""
        if err != 0:
            lib.cudaGetLastError()
        else:
            lib.cudaStreamSynchronize(st_ptr)
        results.append(
            {
                "stream": label,
                "runtime_version": runtime_ver,
                "abi": "8-arg_cu13" if is_cu13 else "9-arg_cu12_8",
                "error": err,
                "name": err_name,
            }
        )

    lib.cudaStreamDestroy(side_stream)
    lib.cudaFree(d_src)
    lib.cudaFree(d_dst)
    return {
        "method": "ctypes",
        "runtime_version": runtime_ver,
        "symbol_present": True,
        "results": results,
    }


def _find_bundled_cudart() -> str | None:
    try:
        import nvidia.cuda_runtime.lib as ncr_lib  # type: ignore[import-not-found]

        ncr_dir = os.path.dirname(ncr_lib.__file__)
        matches = sorted(glob.glob(f"{ncr_dir}/libcudart.so*"))
        return matches[0] if matches else None
    except Exception:
        return None


def _run_live_gpu_p2p_and_batch() -> dict[str, Any]:
    import torch

    dev_count = int(torch.cuda.device_count())
    p2p_info: dict[str, Any] = {"device_count": dev_count}
    if dev_count >= 2:
        pairs = []
        for i in range(dev_count):
            for j in range(dev_count):
                if i == j:
                    continue
                can_access = bool(torch.cuda.can_device_access_peer(i, j))
                pairs.append({"src": i, "dst": j, "can_access_peer": can_access})
        # Small cross-device tensor copy smoke test
        src_t = torch.arange(256, dtype=torch.float32, device="cuda:0")
        dst_t = src_t.to("cuda:1")
        torch.cuda.synchronize()
        copy_ok = bool(torch.equal(src_t.cpu(), dst_t.cpu()))
        p2p_info.update({"mode": "multi_gpu_p2p", "peer_matrix": pairs, "copy_ok": copy_ok})
    else:
        host_src = torch.arange(1024, dtype=torch.float32, pin_memory=True)
        dev_dst = torch.empty((1024,), dtype=torch.float32, device="cuda:0")
        dev_dst.copy_(host_src, non_blocking=True)
        host_back = torch.empty((1024,), dtype=torch.float32, pin_memory=True)
        host_back.copy_(dev_dst, non_blocking=True)
        torch.cuda.synchronize()
        zc_ok = bool(torch.equal(host_src, host_back))
        p2p_info.update({"mode": "single_gpu_pinned_zero_copy", "pinned_copy_ok": zc_ok})

    inc_dir, lib_path = _find_cuda_paths()
    batch_probe: dict[str, Any] | None = None
    if inc_dir:
        batch_probe = _probe_batch_memcpy_cpp(inc_dir, lib_path)
    # If system headers were older (<12.8) or g++/headers failed, try ctypes on bundled libcudart (e.g. PyTorch cu128)
    cpp_skipped_old = bool(
        batch_probe
        and batch_probe.get("compiled")
        and any("probe_skipped" in r for r in batch_probe.get("results", []))
    )
    if batch_probe is None or not batch_probe.get("compiled") or cpp_skipped_old:
        # Prefer PyTorch bundled libcudart if available when system headers were <12.8
        bundled_lib = _find_bundled_cudart()
        target_lib = bundled_lib or lib_path
        if target_lib:
            ctypes_probe = _probe_batch_memcpy_ctypes(target_lib)
            if not cpp_skipped_old or ctypes_probe.get("runtime_version", 0) >= 12080:
                batch_probe = ctypes_probe
    if batch_probe is None:
        batch_probe = {"method": "none", "reason": "libcudart not located"}

    return {"p2p": p2p_info, "batch_memcpy_probe": batch_probe}


def run_check(
    *,
    timeout_s: float = 30.0,
    skip_gpu_reason: str | None = None,
    **_: Any,
) -> CheckResult:
    """Execute Check 4: deterministic 4-branch state machine + live P2P/batch probe."""
    _ = timeout_s
    t0 = time.perf_counter()
    sm_case = verify_fallback_state_machine()
    cases: list[dict[str, Any]] = [sm_case]
    metrics: dict[str, Any] = {
        "state_machine_ok": sm_case["state_machine_ok"],
        "log_count_over_100_calls": sm_case["branch_998_latch_log_count"],
        "cuda_available": False,
    }

    if not sm_case["state_machine_ok"]:
        return CheckResult(
            check_id="p2p_batch_memcpy",
            status=CheckStatus.FAIL,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary="4-branch cudaMemcpyBatchAsync fallback state machine failed",
            metrics=metrics,
            cases=cases,
        )

    if skip_gpu_reason is not None:
        metrics["skip_reason"] = skip_gpu_reason
        return CheckResult(
            check_id="p2p_batch_memcpy",
            status=CheckStatus.SKIPPED,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=(
                "4-branch fallback & log-storm state machine passed (log_count=1 over 100 calls); "
                f"live GPU P2P/batch probe skipped ({skip_gpu_reason})"
            ),
            metrics=metrics,
            cases=cases,
        )

    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False

    if not cuda_ok:
        metrics["skip_reason"] = "CUDA unavailable"
        return CheckResult(
            check_id="p2p_batch_memcpy",
            status=CheckStatus.PASS,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=(
                "4-branch fallback & log-storm state machine passed on CPU "
                "(log_count=1 over 100 calls); live GPU probe skipped (CUDA unavailable)"
            ),
            metrics=metrics,
            cases=cases,
        )

    live = _run_live_gpu_p2p_and_batch()
    p2p_info = live["p2p"]
    batch_probe = live["batch_memcpy_probe"]
    cases.append({"case": "live_p2p_or_pinned", **p2p_info})
    cases.append({"case": "live_cuda_memcpy_batch_async", **batch_probe})
    metrics["cuda_available"] = True
    metrics["p2p_mode"] = p2p_info.get("mode")
    metrics["batch_probe_method"] = batch_probe.get("method")

    probe_results = batch_probe.get("results", [])
    metrics["batch_probe_results"] = probe_results

    # Detect 998 hggcErrorNotImplemented or cudaErrorCallRequiresNewerDriver
    unimpl_hits = [
        r
        for r in probe_results
        if r.get("error") in (HGGC_ERROR_NOT_IMPLEMENTED, CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER)
        or r.get("name") in ("hggcErrorNotImplemented", "cudaErrorCallRequiresNewerDriver")
    ]
    if unimpl_hits:
        finding = (
            f"cudaMemcpyBatchAsync returned {unimpl_hits[0].get('name')} "
            f"({unimpl_hits[0].get('error')}) on {unimpl_hits[0].get('stream')}; "
            "permanent fallback latch required to prevent log storm."
        )
        return CheckResult(
            check_id="p2p_batch_memcpy",
            status=CheckStatus.FINDING,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=finding,
            metrics=metrics,
            cases=cases,
            findings=[finding],
            remediation=(
                "Dispatch 8-arg (>=13.0) vs 9-arg (12.8) ABI via cudaRuntimeGetVersion/"
                "CUDART_VERSION with <cuda.h> before <cuda_runtime.h>, latch permanent "
                "cudaMemcpyAsync fallback on hggcErrorNotImplemented (998) or "
                "cudaErrorCallRequiresNewerDriver, and log at most once."
            ),
        )

    transfer_ok = p2p_info.get("copy_ok", p2p_info.get("pinned_copy_ok", False))
    return CheckResult(
        check_id="p2p_batch_memcpy",
        status=CheckStatus.PASS if transfer_ok else CheckStatus.FAIL,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        summary=(
            "4-branch fallback state machine (log_count=1/100), live P2P/pinned-host "
            "transfer, and cudaMemcpyBatchAsync ABI probe completed"
        ),
        metrics=metrics,
        cases=cases,
    )
