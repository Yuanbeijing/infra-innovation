"""Eight lightweight 1-shot runtime capability self-test probes."""

from __future__ import annotations

import ctypes.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from runtime_probe.cache import ProbeCache, compute_cache_key
from runtime_probe.edge_hooks import EdgePlatformProfile, detect_edge_fallbacks
from runtime_probe.schema import (
    CacheKeyContext,
    HostReport,
    ProbeResult,
    ProbeStatus,
    utc_now_iso,
)
from runtime_probe.watchdog import run_isolated_probe

RELEVANT_ENV_KEYS = (
    "PPU_SDK",
    "CUDA_SDK",
    "TRITON_PTXAS_PATH",
    "CPATH",
    "LIBRARY_PATH",
    "CUDA_LAUNCH_BLOCKING",
    "RUNTIME_PROBE_EDGE_PROFILE",
)


@dataclass(frozen=True, slots=True)
class ProbeSpec:
    probe_id: str
    probe_version: str
    description: str
    requires_gpu: bool


PROBE_SPECS: tuple[ProbeSpec, ...] = (
    ProbeSpec(
        probe_id="cuda_memcpy_batch_async",
        probe_version="1.0.0",
        description="1-shot cudaMemcpyBatchAsync ABI & error 998 fallback probe",
        requires_gpu=True,
    ),
    ProbeSpec(
        probe_id="cuda_header_version_macro",
        probe_version="1.0.0",
        description="Checks whether <cuda_runtime.h> defines CUDA_VERSION without <cuda.h>",
        requires_gpu=False,
    ),
    ProbeSpec(
        probe_id="sm89_scaled_mm_rowwise_stream",
        probe_version="1.0.0",
        description="Isolated Stream-K rowwise torch._scaled_mm hang probe (M=128,K=2560,N=9216)",
        requires_gpu=True,
    ),
    ProbeSpec(
        probe_id="nvml_and_driver_health",
        probe_version="1.0.0",
        description="Independent NVML vs libcuda/Tegra driver health probe (vllm#72321)",
        requires_gpu=False,
    ),
    ProbeSpec(
        probe_id="unified_memory_bounds",
        probe_version="1.0.0",
        description="Unified/integrated memory available > total clamping check (sglang#47655)",
        requires_gpu=True,
    ),
    ProbeSpec(
        probe_id="flash_attn_availability",
        probe_version="1.0.0",
        description="Isolated FlashAttention extension import check (vllm#63267)",
        requires_gpu=False,
    ),
    ProbeSpec(
        probe_id="mps_backend_availability",
        probe_version="1.0.0",
        description="Apple Silicon MPS backend availability and 1-shot tensor op probe",
        requires_gpu=False,
    ),
    ProbeSpec(
        probe_id="triton_toolchain_env",
        probe_version="1.0.0",
        description="Triton import, PPU env validation, and gated 1-element JIT probe",
        requires_gpu=False,
    ),
)

PROBE_ORDER: tuple[str, ...] = tuple(spec.probe_id for spec in PROBE_SPECS)
PROBE_SPEC_MAP: dict[str, ProbeSpec] = {spec.probe_id: spec for spec in PROBE_SPECS}


def select_batch_memcpy_abi(runtime_version: int) -> dict[str, Any]:
    """Select exact cudaMemcpyBatchAsync ABI based on CUDA runtime version.

    - CUDA >= 13.0 (13000+): 8 arguments (failIdx removed)
    - CUDA 12.8..12.9 (12080..12999): 9 arguments (includes size_t *failIdx)
    - CUDA < 12.8: unsupported
    """
    if runtime_version >= 13000:
        return {
            "abi_version": "cuda_13_8arg",
            "arg_count": 8,
            "has_fail_idx": False,
            "signature": "(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream)",
        }
    if runtime_version >= 12080:
        return {
            "abi_version": "cuda_12_8_9arg",
            "arg_count": 9,
            "has_fail_idx": True,
            "signature": "(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, failIdx, stream)",
        }
    return {
        "abi_version": "unsupported_pre_12_8",
        "arg_count": 0,
        "has_fail_idx": False,
        "signature": None,
    }


def _read_proc_meminfo() -> dict[str, int]:
    info: dict[str, int] = {}
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.is_file():
        return info
    try:
        for line in meminfo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            parts = val.strip().split()
            if parts and parts[0].isdigit():
                unit_mult = 1024 if len(parts) > 1 and parts[1].lower() == "kb" else 1
                info[key.strip()] = int(parts[0]) * unit_mult
    except OSError:
        pass
    return info


def collect_host_metadata(
    *,
    env: Mapping[str, str] | None = None,
    skip_gpu_init: bool = False,
) -> dict[str, Any]:
    """Collect host hardware/software metadata using lazy optional imports."""
    env_map = env if env is not None else os.environ
    meminfo = _read_proc_meminfo()
    uname = platform.uname()

    hardware: dict[str, Any] = {
        "hostname": uname.node,
        "os": f"{uname.system} {uname.release}",
        "arch": uname.machine,
        "cpu_count": os.cpu_count() or 1,
        "host_mem_total_bytes": meminfo.get("MemTotal"),
        "host_mem_available_bytes": meminfo.get("MemAvailable"),
        "gpu_name": "none",
        "compute_capability": "none",
        "gpu_count": 0,
    }
    software: dict[str, Any] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "torch_version": "not_installed",
        "triton_version": "not_installed",
        "cuda_version": "none",
        "driver_version": "none",
        "sdk_version": "none",
    }

    try:
        import torch  # type: ignore[import-not-found]

        software["torch_version"] = str(getattr(torch, "__version__", "unknown"))
        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
        if cuda_ver:
            software["cuda_version"] = str(cuda_ver)
            software["sdk_version"] = f"cuda-{cuda_ver}"

        if not skip_gpu_init:
            try:
                if torch.cuda.is_available():
                    cnt = int(torch.cuda.device_count())
                    hardware["gpu_count"] = cnt
                    if cnt > 0:
                        props = torch.cuda.get_device_properties(0)
                        hardware["gpu_name"] = str(props.name)
                        hardware["compute_capability"] = f"{props.major}.{props.minor}"
                        hardware["gpu_total_memory_bytes"] = int(props.total_memory)
                        hardware["is_integrated"] = bool(getattr(props, "is_integrated", False))
            except Exception as exc:
                software["torch_cuda_init_error"] = f"{type(exc).__name__}: {exc}"
    except ImportError:
        pass

    try:
        import triton  # type: ignore[import-not-found]

        software["triton_version"] = str(getattr(triton, "__version__", "unknown"))
    except Exception as exc:
        if not isinstance(exc, ImportError):
            software["triton_import_error"] = f"{type(exc).__name__}: {exc}"

    if "PPU_SDK" in env_map:
        software["sdk_version"] = f"ppu-{Path(env_map['PPU_SDK']).name}"
    ppu_ver_file = Path("/usr/local/PPU_SDK/version")
    if ppu_ver_file.is_file():
        try:
            ver_txt = ppu_ver_file.read_text(encoding="utf-8", errors="replace").strip()
            if ver_txt:
                software["ppu_sdk_version"] = ver_txt
                software["sdk_version"] = f"ppu-{ver_txt}"
        except OSError:
            pass

    if not skip_gpu_init:
        smi = shutil.which("nvidia-smi")
        if smi:
            try:
                proc = subprocess.run(
                    [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    software["driver_version"] = proc.stdout.strip().splitlines()[0].strip()
            except (OSError, subprocess.TimeoutExpired):
                pass

    if uname.system == "Darwin" and hardware["gpu_name"] == "none":
        hardware["gpu_name"] = "apple-mps-candidate"
        software["sdk_version"] = f"darwin-{uname.release}"

    relevant_env = {k: str(env_map[k]) for k in RELEVANT_ENV_KEYS if k in env_map}
    edge_profile = detect_edge_fallbacks(
        {
            "arch": hardware["arch"],
            "gpu_name": hardware["gpu_name"],
            "compute_capability": hardware["compute_capability"],
        },
        env=env_map,
    )

    return {
        "hardware": hardware,
        "software": software,
        "relevant_env": relevant_env,
        "edge_profile": edge_profile,
    }


def build_cache_context(
    spec: ProbeSpec,
    metadata: Mapping[str, Any],
) -> CacheKeyContext:
    hw = metadata["hardware"]
    sw = metadata["software"]
    return CacheKeyContext(
        probe_id=spec.probe_id,
        probe_version=spec.probe_version,
        arch=str(hw.get("arch", "unknown")),
        gpu_name=str(hw.get("gpu_name", "none")),
        compute_capability=str(hw.get("compute_capability", "none")),
        driver_version=str(sw.get("driver_version", "none")),
        sdk_version=str(sw.get("sdk_version", "none")),
        torch_version=str(sw.get("torch_version", "not_installed")),
        triton_version=str(sw.get("triton_version", "not_installed")),
        relevant_env=dict(metadata.get("relevant_env") or {}),
    )


def _extract_last_json_line(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


class _CudaMemcpyAttributes(ctypes.Structure):
    pass


# Subprocess probe uses inline C struct matching CUDA 12.8/13.0 cudaMemcpyAttributes
_BATCH_MEMCPY_SUBPROCESS_CODE = r'''
import ctypes, ctypes.util, glob, json, os, sys

class CudaMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

class CudaMemcpyAttributes(ctypes.Structure):
    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", CudaMemLocation),
        ("dstLocHint", CudaMemLocation),
        ("flags", ctypes.c_uint),
    ]

def find_libcudart():
    candidates = []
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    for base in (
        os.environ.get("PPU_SDK", "") + "/CUDA_SDK/lib64",
        "/usr/local/PPU_SDK/CUDA_SDK/lib64",
        "/usr/local/cuda/lib64",
    ):
        if base and os.path.isdir(base):
            candidates.extend(sorted(glob.glob(os.path.join(base, "libcudart.so*"))))
    try:
        import torch
        tdir = os.path.dirname(torch.__file__)
        candidates.extend(sorted(glob.glob(os.path.join(tdir, "..", "nvidia", "cuda_runtime", "lib", "libcudart.so*"))))
        candidates.extend(sorted(glob.glob(os.path.join(tdir, "lib", "libcudart.so*"))))
    except Exception:
        pass
    seen = set()
    for path in candidates:
        rp = os.path.realpath(path)
        if rp in seen:
            continue
        seen.add(rp)
        try:
            lib = ctypes.CDLL(path)
            if hasattr(lib, "cudaRuntimeGetVersion"):
                return path, lib
        except OSError:
            continue
    return None, None

lib_path, lib = find_libcudart()
if lib is None:
    print(json.dumps({"outcome": "SKIPPED", "reason": "libcudart_not_found"}))
    sys.exit(0)

lib.cudaRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
lib.cudaRuntimeGetVersion.restype = ctypes.c_int
rt_ver = ctypes.c_int(0)
lib.cudaRuntimeGetVersion(ctypes.byref(rt_ver))

lib.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
lib.cudaGetDeviceCount.restype = ctypes.c_int
dev_cnt = ctypes.c_int(0)
rc_dev = lib.cudaGetDeviceCount(ctypes.byref(dev_cnt))
if rc_dev != 0 or dev_cnt.value <= 0:
    print(json.dumps({"outcome": "SKIPPED", "reason": "no_cuda_device", "cudaGetDeviceCount_rc": rc_dev, "runtime_version": rt_ver.value, "libcudart": lib_path}))
    sys.exit(0)

lib.cudaGetErrorName.argtypes = [ctypes.c_int]
lib.cudaGetErrorName.restype = ctypes.c_char_p
lib.cudaGetLastError.argtypes = []
lib.cudaGetLastError.restype = ctypes.c_int

fn = getattr(lib, "cudaMemcpyBatchAsync", None)
if fn is None:
    print(json.dumps({"outcome": "SYMBOL_MISSING", "runtime_version": rt_ver.value, "libcudart": lib_path}))
    sys.exit(0)

if rt_ver.value < 12080:
    print(json.dumps({"outcome": "PRE_12_8", "runtime_version": rt_ver.value, "libcudart": lib_path}))
    sys.exit(0)

lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
lib.cudaMalloc.restype = ctypes.c_int
lib.cudaFree.argtypes = [ctypes.c_void_p]
lib.cudaFree.restype = ctypes.c_int
lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
lib.cudaMemset.restype = ctypes.c_int
lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
lib.cudaStreamCreate.restype = ctypes.c_int
lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
lib.cudaStreamDestroy.restype = ctypes.c_int
lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
lib.cudaStreamSynchronize.restype = ctypes.c_int

src = ctypes.c_void_p()
dst = ctypes.c_void_p()
stream = ctypes.c_void_p()
if lib.cudaMalloc(ctypes.byref(src), 64) != 0 or lib.cudaMalloc(ctypes.byref(dst), 64) != 0:
    print(json.dumps({"outcome": "CUDA_ALLOC_FAILED", "runtime_version": rt_ver.value, "libcudart": lib_path}))
    sys.exit(0)
lib.cudaMemset(src, 0x2A, 64)
lib.cudaStreamCreate(ctypes.byref(stream))

fn.restype = ctypes.c_int
use_8arg = rt_ver.value >= 13000
if use_8arg:
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
        ctypes.POINTER(CudaMemcpyAttributes), ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
        ctypes.c_void_p,
    ]
else:
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
        ctypes.POINTER(CudaMemcpyAttributes), ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
    ]

dsts = (ctypes.c_void_p * 1)(dst)
srcs = (ctypes.c_void_p * 1)(src)
sizes = (ctypes.c_size_t * 1)(64)
attrs = (CudaMemcpyAttributes * 1)()
attrs[0].srcAccessOrder = 1  # cudaMemcpySrcAccessOrderStream
attrs_idxs = (ctypes.c_size_t * 1)(0)
fail_idx = ctypes.c_size_t(0)

print("PROBE_HEARTBEAT:ENTERING_TARGET", flush=True)
results = {}
for label, st in (("stream_0", ctypes.c_void_p(0)), ("side_stream", stream)):
    if use_8arg:
        rc = fn(dsts, srcs, sizes, 1, attrs, attrs_idxs, 1, st)
    else:
        rc = fn(dsts, srcs, sizes, 1, attrs, attrs_idxs, 1, ctypes.byref(fail_idx), st)
    err_name_b = lib.cudaGetErrorName(rc)
    err_name = err_name_b.decode("utf-8", errors="replace") if err_name_b else f"err_{rc}"
    sync_rc = 0
    if rc == 0:
        sync_rc = lib.cudaStreamSynchronize(st)
    else:
        lib.cudaGetLastError()
    results[label] = {"rc": rc, "error_name": err_name, "sync_rc": sync_rc}

lib.cudaStreamDestroy(stream)
lib.cudaFree(src)
lib.cudaFree(dst)
print(json.dumps({
    "outcome": "EXECUTED",
    "runtime_version": rt_ver.value,
    "abi": "cuda_13_8arg" if use_8arg else "cuda_12_8_9arg",
    "libcudart": lib_path,
    "streams": results,
}))
'''


def _probe_cuda_memcpy_batch_async(
    spec: ProbeSpec,
    metadata: Mapping[str, Any],
    timeout_s: float,
    host_busy: bool,
    runner_override: Callable[..., dict[str, Any]] | None,
) -> ProbeResult:
    if host_busy:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary="Skipped GPU cudaMemcpyBatchAsync probe because host GPUs are BUSY.",
            duration_ms=0.0,
            metrics={"reason": "BUSY"},
        )

    if runner_override is not None:
        raw = runner_override(spec.probe_id, metadata, timeout_s)
        return _grade_batch_memcpy_payload(spec, raw)

    # Run inside isolated subprocess via ctypes so crash/hang/HGRT stderr stays contained
    outcome = run_isolated_probe(_BATCH_MEMCPY_SUBPROCESS_CODE, timeout_s=min(timeout_s, 10.0))
    if outcome.hang_detected:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.HANG_DETECTED,
            summary="cudaMemcpyBatchAsync probe hung after entering target runtime call.",
            duration_ms=outcome.duration_ms,
            metrics={"termination_signal": outcome.termination_signal},
        )
    if outcome.timed_out:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.TIMED_OUT,
            summary="cudaMemcpyBatchAsync probe timed out before target heartbeat.",
            duration_ms=outcome.duration_ms,
            metrics={"termination_signal": outcome.termination_signal},
        )

    payload = _extract_last_json_line(outcome.stdout)
    if payload is None:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.ERROR,
            summary="cudaMemcpyBatchAsync subprocess exited without structured output.",
            duration_ms=outcome.duration_ms,
            error={"returncode": outcome.returncode, "stderr": outcome.stderr[-500:]},
        )
    payload["duration_ms"] = outcome.duration_ms
    payload["stderr_excerpt"] = outcome.stderr.strip()
    return _grade_batch_memcpy_payload(spec, payload)


def _grade_batch_memcpy_payload(spec: ProbeSpec, payload: dict[str, Any]) -> ProbeResult:
    duration_ms = float(payload.get("duration_ms", 0.0))
    outcome = payload.get("outcome", "EXECUTED")
    rt_ver = int(payload.get("runtime_version", 0) or 0)
    abi = select_batch_memcpy_abi(rt_ver) if rt_ver else {"abi_version": payload.get("abi")}

    if outcome == "SKIPPED":
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary=f"cudaMemcpyBatchAsync probe skipped ({payload.get('reason', 'unavailable')}).",
            duration_ms=duration_ms,
            metrics=payload,
        )

    if outcome in ("SYMBOL_MISSING", "PRE_12_8"):
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.DEGRADED_FALLBACK,
            summary="cudaMemcpyBatchAsync unavailable in runtime; fall back to cudaMemcpyAsync.",
            duration_ms=duration_ms,
            metrics={**payload, "abi": abi, "fallback": "cudaMemcpyAsync", "permanent_disable": True},
            caveats=[f"Runtime outcome: {outcome} (runtime_version={rt_ver})"],
            remediation="Use per-item cudaMemcpyAsync fallback.",
        )

    streams = payload.get("streams") or {}
    s0 = streams.get("stream_0") or {}
    ss = streams.get("side_stream") or {}
    rc0 = int(s0.get("rc", -1))
    rcs = int(ss.get("rc", -1))
    name0 = str(s0.get("error_name", ""))
    names = str(ss.get("error_name", ""))

    stderr_excerpt = str(payload.get("stderr_excerpt", ""))
    has_hgrt_err = "[HGRT ERR]" in stderr_excerpt

    if (
        rc0 == 998
        or rcs == 998
        or "hggcErrorNotImplemented" in (name0, names)
        or "cudaErrorCallRequiresNewerDriver" in (name0, names)
    ):
        is_hggc_998 = rc0 == 998 or rcs == 998 or "hggcErrorNotImplemented" in (name0, names)
        err_code = 998 if is_hggc_998 else (rc0 if "cudaErrorCallRequiresNewerDriver" in name0 else rcs)
        err_label = "hggcErrorNotImplemented" if is_hggc_998 else "cudaErrorCallRequiresNewerDriver"
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.DEGRADED_FALLBACK,
            summary=(
                f"cudaMemcpyBatchAsync returned {err_code} ({err_label}); "
                "permanent fallback to cudaMemcpyAsync active."
            ),
            duration_ms=duration_ms,
            metrics={
                **payload,
                "abi": abi,
                "error_code": err_code,
                "error_name": err_label,
                "hgrt_stderr_detected": has_hgrt_err,
                "sticky_error_cleared": True,
                "permanent_disable": True,
                "fallback": "cudaMemcpyAsync",
            },
            caveats=[
                f"cudaMemcpyBatchAsync returned {err_code} ({err_label}) (stream_0={rc0}/{name0}, side_stream={rcs}/{names}).",
                "Must call cudaGetLastError() to clear sticky CUDA error and latch atomic permanent disable flag.",
            ],
            remediation=(
                "Fall back to cudaMemcpyAsync, clear sticky error via cudaGetLastError(), "
                "and atomically latch permanent disable on hggcErrorNotImplemented / cudaErrorCallRequiresNewerDriver."
            ),
        )

    if rc0 == 0 and rcs == 0 and int(s0.get("sync_rc", 0)) == 0 and int(ss.get("sync_rc", 0)) == 0:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED,
            summary=f"cudaMemcpyBatchAsync succeeded on stream=0 and side stream ({abi.get('abi_version')}).",
            duration_ms=duration_ms,
            metrics={**payload, "abi": abi},
        )

    if rcs == 0 and int(ss.get("sync_rc", 0)) == 0 and rc0 == 1:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED_WITH_CAVEATS,
            summary=(
                f"cudaMemcpyBatchAsync succeeded on non-default stream ({abi.get('abi_version')}); "
                f"legacy stream=0 rejected with {name0} (CUDA 12.8 forbids legacy NULL stream)."
            ),
            duration_ms=duration_ms,
            metrics={**payload, "abi": abi},
            caveats=[f"stream_0={rc0} ({name0}): non-default stream required."],
            remediation="Always pass an explicit non-default CUDA stream to cudaMemcpyBatchAsync.",
        )

    return ProbeResult(
        probe_id=spec.probe_id,
        probe_version=spec.probe_version,
        status=ProbeStatus.DEGRADED_FALLBACK,
        summary=(
            f"cudaMemcpyBatchAsync failed (stream_0={rc0}/{name0}, side_stream={rcs}/{names}); "
            "falling back to cudaMemcpyAsync."
        ),
        duration_ms=duration_ms,
        metrics={**payload, "abi": abi, "fallback": "cudaMemcpyAsync"},
        caveats=[f"stream_0={rc0} ({name0}), side_stream={rcs} ({names})"],
        remediation="Clear sticky error via cudaGetLastError() and fall back to cudaMemcpyAsync.",
    )


def _find_cuda_include_dirs() -> list[str]:
    """Select the single active CUDA include root in priority order without stacking."""
    candidates: list[str] = []
    for env_key in ("CUDA_SDK", "PPU_SDK", "CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(str(Path(val) / "CUDA_SDK" / "include"))
            candidates.append(str(Path(val) / "include"))
    candidates.append("/usr/local/PPU_SDK/CUDA_SDK/include")
    try:
        import torch  # type: ignore[import-not-found]

        tdir = Path(torch.__file__).resolve().parent
        candidates.append(str(tdir.parent / "nvidia" / "cuda_runtime" / "include"))
        candidates.append(str(tdir / "include"))
    except Exception:
        pass
    candidates.extend(["/usr/local/cuda/include", "/usr/include"])

    for c in candidates:
        p = Path(c)
        if p.is_dir() and (p / "cuda_runtime.h").is_file() and (p / "cuda.h").is_file():
            return [str(p.resolve())]
    for c in candidates:
        p = Path(c)
        if p.is_dir() and (p / "cuda_runtime.h").is_file():
            return [str(p.resolve())]
    return []


def _probe_cuda_header_version_macro(
    spec: ProbeSpec,
    metadata: Mapping[str, Any],
    timeout_s: float,
    host_busy: bool,
    runner_override: Callable[..., dict[str, Any]] | None,
) -> ProbeResult:
    start = time.monotonic()
    if runner_override is not None:
        raw = runner_override(spec.probe_id, metadata, timeout_s)
        return _grade_header_macro_payload(spec, raw)

    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("nvcc")
    include_dirs = _find_cuda_include_dirs()
    if not compiler or not include_dirs:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary="Skipped CUDA header macro probe (compiler or cuda_runtime.h not found).",
            duration_ms=round((time.monotonic() - start) * 1000.0, 2),
            metrics={"compiler": compiler, "include_dirs": include_dirs},
        )

    inc_flags = [f"-I{d}" for d in include_dirs]
    is_ppu_sdk = any("PPU_SDK" in d for d in include_dirs) or ("PPU_SDK" in os.environ)
    snippet_runtime_only = (
        "#include <cuda_runtime.h>\n"
        "#ifndef CUDA_VERSION\n"
        '#error "CUDA_VERSION_MISSING"\n'
        "#endif\n"
        "int main() { return 0; }\n"
    )
    snippet_cudart_macro = (
        "#include <cuda_runtime.h>\n"
        "#ifndef CUDART_VERSION\n"
        '#error "CUDART_VERSION_MISSING"\n'
        "#endif\n"
        "int main() { return 0; }\n"
    )
    snippet_cuda_then_runtime = (
        "#include <cuda.h>\n"
        "#include <cuda_runtime.h>\n"
        "#ifndef CUDA_VERSION\n"
        '#error "CUDA_VERSION_MISSING"\n'
        "#endif\n"
        "int main() { return 0; }\n"
    )

    def _try_compile(src: str, name: str) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="rp_hdr_") as tmpdir:
            src_path = Path(tmpdir) / f"{name}.cpp"
            obj_path = Path(tmpdir) / f"{name}.o"
            src_path.write_text(src, encoding="utf-8")
            cmd = [compiler, "-c", *inc_flags, str(src_path), "-o", str(obj_path)]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(2.0, min(timeout_s, 10.0)),
                check=False,
            )
            return {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stderr": proc.stderr.strip()[:400],
            }

    res_runtime_only = _try_compile(snippet_runtime_only, "runtime_only")
    res_cudart_macro = _try_compile(snippet_cudart_macro, "cudart_macro")
    res_cuda_then_runtime = _try_compile(snippet_cuda_then_runtime, "cuda_then_runtime")
    duration_ms = round((time.monotonic() - start) * 1000.0, 2)

    return _grade_header_macro_payload(
        spec,
        {
            "compiler": compiler,
            "include_dirs": include_dirs,
            "is_ppu_sdk": is_ppu_sdk,
            "runtime_only": res_runtime_only,
            "cudart_version_defined": bool(res_cudart_macro.get("ok")),
            "cuda_then_runtime": res_cuda_then_runtime,
            "duration_ms": duration_ms,
        },
    )


def _grade_header_macro_payload(spec: ProbeSpec, payload: dict[str, Any]) -> ProbeResult:
    duration_ms = float(payload.get("duration_ms", 0.0))
    if payload.get("skipped"):
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary=str(payload.get("reason", "Header probe skipped.")),
            duration_ms=duration_ms,
            metrics=payload,
        )

    ro = payload.get("runtime_only") or {}
    cr = payload.get("cuda_then_runtime") or {}
    ro_ok = bool(ro.get("ok"))
    cr_ok = bool(cr.get("ok"))
    inc_dirs = payload.get("include_dirs") or []
    is_ppu_sdk = bool(payload.get("is_ppu_sdk")) or any("PPU_SDK" in str(d) for d in inc_dirs)

    if not ro_ok and cr_ok:
        if is_ppu_sdk:
            caveat = "PPU CUDA_SDK/include/cuda_runtime.h omits CUDA_VERSION unless <cuda.h> is included first."
        else:
            cudart_ok = payload.get("cudart_version_defined", True)
            cudart_note = "defines CUDART_VERSION only" if cudart_ok else "omits both CUDA_VERSION and CUDART_VERSION"
            caveat = f"Standard NVIDIA <cuda_runtime.h> {cudart_note}; CUDA_VERSION requires #include <cuda.h>."
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED_WITH_CAVEATS,
            summary="<cuda_runtime.h> alone omits CUDA_VERSION; requires #include <cuda.h> first.",
            duration_ms=duration_ms,
            metrics=payload,
            caveats=[caveat],
            remediation="Always #include <cuda.h> before #include <cuda_runtime.h> and check CUDART_VERSION.",
        )

    if ro_ok and cr_ok:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED,
            summary="CUDA_VERSION macro is defined with both <cuda_runtime.h> alone and <cuda.h> + <cuda_runtime.h>.",
            duration_ms=duration_ms,
            metrics=payload,
        )

    return ProbeResult(
        probe_id=spec.probe_id,
        probe_version=spec.probe_version,
        status=ProbeStatus.UNSUPPORTED,
        summary="CUDA_VERSION macro failed to compile even with <cuda.h> + <cuda_runtime.h>.",
        duration_ms=duration_ms,
        metrics=payload,
        remediation="Verify CUDA_SDK include paths and header installation.",
    )


def _probe_sm89_scaled_mm_rowwise_stream(
    spec: ProbeSpec,
    metadata: Mapping[str, Any],
    timeout_s: float,
    host_busy: bool,
    runner_override: Callable[..., dict[str, Any]] | None,
) -> ProbeResult:
    if host_busy:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary="Skipped sm89_scaled_mm_rowwise_stream probe because host GPUs are BUSY.",
            duration_ms=0.0,
            metrics={"reason": "BUSY"},
        )

    if runner_override is not None:
        raw = runner_override(spec.probe_id, metadata, timeout_s)
        return _grade_sm89_payload(spec, raw)

    hw = metadata["hardware"]
    sw = metadata["software"]
    if sw.get("torch_version") == "not_installed" or int(hw.get("gpu_count", 0)) <= 0:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary="Skipped sm89_scaled_mm_rowwise_stream (CUDA GPU or PyTorch unavailable).",
            duration_ms=0.0,
            metrics={"torch_version": sw.get("torch_version"), "gpu_count": hw.get("gpu_count", 0)},
        )

    edge: EdgePlatformProfile = metadata["edge_profile"]
    if not edge.fp8_hw_supported:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.UNSUPPORTED,
            summary="Edge platform profile disables native FP8 _scaled_mm (SM72/Tegra).",
            duration_ms=0.0,
            metrics={"edge_profile": edge.platform_tag},
        )

    cc_str = str(hw.get("compute_capability", "0.0"))
    try:
        maj, min_ = (int(x) for x in cc_str.split(".", 1))
    except ValueError:
        maj, min_ = 0, 0
    if (maj, min_) < (8, 9):
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.UNSUPPORTED,
            summary=f"GPU compute capability {cc_str} < 8.9 lacks SM89 FP8 tensor cores.",
            duration_ms=0.0,
            metrics={"compute_capability": cc_str},
        )

    cell_timeout = min(float(timeout_s), 8.0)
    cells_to_run = (
        "default_stream_rowwise",
        "side_stream_rowwise",
        "cuda_graph_rowwise",
        "side_stream_per_tensor_control",
    )

    cell_script = r'''
import json, sys, torch

mode = sys.argv[1]
M, K, N = 128, 2560, 9216
iters = 32
device = torch.device("cuda:0")

if not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
    print(json.dumps({"status": "UNSUPPORTED", "reason": "missing_scaled_mm_or_fp8"}))
    sys.exit(0)

a = torch.randn((M, K), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
b = torch.randn((N, K), device=device, dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
sa_row = torch.ones((M, 1), device=device, dtype=torch.float32)
sb_row = torch.ones((1, N), device=device, dtype=torch.float32)
sa_sca = torch.ones((1,), device=device, dtype=torch.float32)
sb_sca = torch.ones((1,), device=device, dtype=torch.float32)

torch.cuda.synchronize()
print("PROBE_HEARTBEAT:ENTERING_TARGET", flush=True)

if mode == "default_stream_rowwise":
    for _ in range(iters):
        _ = torch._scaled_mm(a, b, scale_a=sa_row, scale_b=sb_row, out_dtype=torch.bfloat16)
    torch.cuda.synchronize()
elif mode == "side_stream_rowwise":
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(iters):
            _ = torch._scaled_mm(a, b, scale_a=sa_row, scale_b=sb_row, out_dtype=torch.bfloat16)
    s.synchronize()
elif mode == "cuda_graph_rowwise":
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = torch._scaled_mm(a, b, scale_a=sa_row, scale_b=sb_row, out_dtype=torch.bfloat16)
    s.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(4):
            _ = torch._scaled_mm(a, b, scale_a=sa_row, scale_b=sb_row, out_dtype=torch.bfloat16)
    for _ in range(8):
        g.replay()
    s.synchronize()
elif mode == "side_stream_per_tensor_control":
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(iters):
            _ = torch._scaled_mm(a, b, scale_a=sa_sca, scale_b=sb_sca, out_dtype=torch.bfloat16)
    s.synchronize()
else:
    raise ValueError(f"Unknown mode: {mode}")

print(json.dumps({"status": "PASS", "mode": mode}))
'''

    cell_results: dict[str, dict[str, Any]] = {}
    total_ms = 0.0
    for mode in cells_to_run:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(cell_script)
            script_path = tf.name
        try:
            outcome = run_isolated_probe(
                [sys.executable, "-u", script_path, mode],
                timeout_s=cell_timeout,
                grace_s=1.0,
            )
        finally:
            try:
                os.unlink(script_path)
            except OSError:
                pass
        total_ms += outcome.duration_ms
        if outcome.hang_detected:
            cell_results[mode] = {
                "status": "HANG_DETECTED",
                "duration_ms": outcome.duration_ms,
                "signal": outcome.termination_signal,
            }
        elif outcome.timed_out:
            cell_results[mode] = {
                "status": "TIMED_OUT",
                "duration_ms": outcome.duration_ms,
                "signal": outcome.termination_signal,
            }
        else:
            parsed = _extract_last_json_line(outcome.stdout)
            if parsed:
                cell_results[mode] = {**parsed, "duration_ms": outcome.duration_ms}
            else:
                cell_results[mode] = {
                    "status": "ERROR",
                    "returncode": outcome.returncode,
                    "stderr": outcome.stderr.strip()[-300:],
                    "duration_ms": outcome.duration_ms,
                }

    return _grade_sm89_payload(
        spec,
        {
            "shape": {"M": 128, "K": 2560, "N": 9216, "iters": 32},
            "cells": cell_results,
            "duration_ms": round(total_ms, 2),
        },
    )


def _grade_sm89_payload(spec: ProbeSpec, payload: dict[str, Any]) -> ProbeResult:
    duration_ms = float(payload.get("duration_ms", 0.0))
    cells = payload.get("cells") or {}
    hang_cells = [k for k, v in cells.items() if v.get("status") == "HANG_DETECTED"]
    timeout_cells = [k for k, v in cells.items() if v.get("status") == "TIMED_OUT"]
    pass_cells = [k for k, v in cells.items() if v.get("status") == "PASS"]
    scalar_passed = "side_stream_per_tensor_control" in pass_cells

    if "default_stream_rowwise" in hang_cells:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.HANG_DETECTED,
            summary="Rowwise torch._scaled_mm hung even on default stream.",
            duration_ms=duration_ms,
            metrics=payload,
            remediation="Disable rowwise torch._scaled_mm; upgrade PyTorch beyond 252bb4a398.",
        )

    if "default_stream_rowwise" in timeout_cells:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.TIMED_OUT,
            summary="Rowwise torch._scaled_mm timed out on default stream before target heartbeat.",
            duration_ms=duration_ms,
            metrics=payload,
        )

    if (hang_cells or timeout_cells) and "default_stream_rowwise" in pass_cells:
        stalled = hang_cells + timeout_cells
        control_note = (
            "and scalar control passed"
            if scalar_passed
            else "while per-tensor scalar control did not pass"
        )
        caveats = [f"Isolated hang/timeout at M=128,K=2560,N=9216 iters=32 on: {', '.join(stalled)}"]
        if scalar_passed:
            caveats.append("Per-tensor scalar _scaled_mm (cuBLASLt) and default-stream rowwise passed.")
        else:
            caveats.append("Default-stream rowwise passed; check per-tensor scalar control status.")
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED_WITH_CAVEATS,
            summary=(
                f"Rowwise torch._scaled_mm passed on default stream ({control_note}), "
                f"but stalled on {stalled} (CUTLASS 2.x Stream-K missing stream in gemm.initialize)."
            ),
            duration_ms=duration_ms,
            metrics=payload,
            caveats=caveats,
            remediation=(
                "Upgrade PyTorch to include commit 252bb4a398 (pass current CUDA stream to "
                "CUTLASS gemm.initialize), or restrict SM89 rowwise _scaled_mm to default stream / per-tensor scales."
            ),
        )

    if timeout_cells and not hang_cells:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.TIMED_OUT,
            summary=f"SM89 _scaled_mm probe timed out on {timeout_cells}.",
            duration_ms=duration_ms,
            metrics=payload,
        )

    if len(pass_cells) == len(cells) and cells:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED,
            summary="All SM89 rowwise _scaled_mm stream and CUDA Graph cells passed cleanly.",
            duration_ms=duration_ms,
            metrics=payload,
        )

    return ProbeResult(
        probe_id=spec.probe_id,
        probe_version=spec.probe_version,
        status=ProbeStatus.ERROR,
        summary="SM89 _scaled_mm probe encountered unexpected cell errors.",
        duration_ms=duration_ms,
        metrics=payload,
    )


def _probe_nvml_and_driver_health(
    spec: ProbeSpec,
    metadata: Mapping[str, Any],
    timeout_s: float,
    host_busy: bool,
    runner_override: Callable[..., dict[str, Any]] | None,
) -> ProbeResult:
    if runner_override is not None:
        raw = runner_override(spec.probe_id, metadata, timeout_s)
        return _grade_nvml_payload(spec, raw)

    edge: EdgePlatformProfile = metadata["edge_profile"]
    child_code = r'''
import ctypes, json, os, sys

nvml_ok = False
nvml_error = None
try:
    import pynvml  # type: ignore
    pynvml.nvmlInit()
    nvml_ok = True
    try:
        pynvml.nvmlShutdown()
    except Exception:
        pass
except Exception as exc:
    nvml_error = f"{type(exc).__name__}: {exc}"

if not nvml_ok and nvml_error and "No module named" in nvml_error:
    for libname in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
        try:
            lib = ctypes.CDLL(libname)
            rc = lib.nvmlInit_v2()
            if rc == 0:
                nvml_ok = True
                nvml_error = None
                try:
                    lib.nvmlShutdown()
                except Exception:
                    pass
            else:
                nvml_error = f"nvmlInit_v2_rc={rc}"
            break
        except OSError as exc:
            nvml_error = f"OSError:{exc}"

cuda_driver_ok = False
cuda_driver_error = None
for libname in ("libcuda.so.1", "libcuda.so"):
    try:
        clib = ctypes.CDLL(libname)
        rc = clib.cuInit(0)
        if rc == 0:
            cuda_driver_ok = True
            cuda_driver_error = None
        else:
            cuda_driver_error = f"cuInit_rc={rc}"
        break
    except OSError as exc:
        cuda_driver_error = f"OSError:{exc}"

if not cuda_driver_ok:
    try:
        import torch
        if torch.cuda.is_available():
            cuda_driver_ok = True
            cuda_driver_error = None
    except Exception as exc:
        if not cuda_driver_error:
            cuda_driver_error = f"{type(exc).__name__}: {exc}"

tegra = os.path.exists("/etc/nv_tegra_release") or os.path.exists("/sys/class/tegra-firmware")
print(json.dumps({
    "nvml_ok": nvml_ok,
    "nvml_error": nvml_error,
    "cuda_driver_ok": cuda_driver_ok,
    "cuda_driver_error": cuda_driver_error,
    "tegra_detected": tegra,
}))
'''
    outcome = run_isolated_probe(child_code, timeout_s=min(timeout_s, 8.0))
    payload = _extract_last_json_line(outcome.stdout) or {
        "nvml_ok": False,
        "nvml_error": outcome.stderr.strip() or "subprocess_failed",
        "cuda_driver_ok": False,
        "cuda_driver_error": "subprocess_failed",
        "tegra_detected": edge.is_edge_platform,
    }
    payload["duration_ms"] = outcome.duration_ms
    payload["edge_is_tegra"] = bool(payload.get("tegra_detected") or edge.is_edge_platform)
    return _grade_nvml_payload(spec, payload)


def _grade_nvml_payload(spec: ProbeSpec, payload: dict[str, Any]) -> ProbeResult:
    duration_ms = float(payload.get("duration_ms", 0.0))
    nvml_ok = bool(payload.get("nvml_ok"))
    cuda_ok = bool(payload.get("cuda_driver_ok"))
    tegra = bool(payload.get("edge_is_tegra") or payload.get("tegra_detected"))

    if nvml_ok and cuda_ok:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED,
            summary="Both NVML and CUDA driver initialized cleanly.",
            duration_ms=duration_ms,
            metrics=payload,
        )

    if not nvml_ok and (cuda_ok or tegra):
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.DEGRADED_FALLBACK,
            summary=(
                "NVML unavailable/mismatched while CUDA driver or Tegra edge fallback works "
                "(NonNvmlCudaPlatform active, vllm#72321)."
            ),
            duration_ms=duration_ms,
            metrics={**payload, "fallback_platform": "NonNvmlCudaPlatform"},
            caveats=[f"NVML init failed: {payload.get('nvml_error')}"],
            remediation="Use NonNvmlCudaPlatform (libcuda / torch.cuda / sysfs tegrastats) without failing startup.",
        )

    return ProbeResult(
        probe_id=spec.probe_id,
        probe_version=spec.probe_version,
        status=ProbeStatus.UNSUPPORTED,
        summary="Neither NVML nor CUDA driver initialized cleanly on host.",
        duration_ms=duration_ms,
        metrics=payload,
        caveats=[
            f"NVML error: {payload.get('nvml_error')}",
            f"CUDA driver error: {payload.get('cuda_driver_error')}",
        ],
        remediation="Check NVIDIA kernel module / driver library alignment (or run CPU-only mode).",
    )


def _probe_unified_memory_bounds(
    spec: ProbeSpec,
    metadata: Mapping[str, Any],
    timeout_s: float,
    host_busy: bool,
    runner_override: Callable[..., dict[str, Any]] | None,
) -> ProbeResult:
    if host_busy:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary="Skipped unified_memory_bounds GPU check because host GPUs are BUSY.",
            duration_ms=0.0,
            metrics={"reason": "BUSY"},
        )

    if runner_override is not None:
        raw = runner_override(spec.probe_id, metadata, timeout_s)
        return _grade_unified_memory_payload(spec, raw, metadata["edge_profile"])

    hw = metadata["hardware"]
    sw = metadata["software"]
    if sw.get("torch_version") == "not_installed" or int(hw.get("gpu_count", 0)) <= 0:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary="Skipped unified_memory_bounds (CUDA GPU or PyTorch unavailable).",
            duration_ms=0.0,
            metrics={"torch_version": sw.get("torch_version"), "gpu_count": hw.get("gpu_count", 0)},
        )

    child_code = r'''
import json, torch
free_b, total_b = torch.cuda.mem_get_info(0)
props = torch.cuda.get_device_properties(0)
print(json.dumps({
    "reported_available_bytes": int(free_b),
    "reported_total_bytes": int(total_b),
    "device_total_memory_bytes": int(props.total_memory),
    "is_integrated": bool(getattr(props, "is_integrated", False)),
}))
'''
    outcome = run_isolated_probe(child_code, timeout_s=min(timeout_s, 8.0))
    payload = _extract_last_json_line(outcome.stdout)
    if payload is None:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.ERROR,
            summary="unified_memory_bounds subprocess failed.",
            duration_ms=outcome.duration_ms,
            error={"stderr": outcome.stderr[-300:]},
        )
    payload["host_mem_available_bytes"] = hw.get("host_mem_available_bytes")
    payload["duration_ms"] = outcome.duration_ms
    return _grade_unified_memory_payload(spec, payload, metadata["edge_profile"])


def _grade_unified_memory_payload(
    spec: ProbeSpec,
    payload: dict[str, Any],
    edge: EdgePlatformProfile,
) -> ProbeResult:
    duration_ms = float(payload.get("duration_ms", 0.0))
    avail = int(payload.get("reported_available_bytes", 0))
    total_dev = int(payload.get("device_total_memory_bytes", 0))
    host_avail = payload.get("host_mem_available_bytes")
    is_integrated = bool(payload.get("is_integrated")) or edge.unified_memory_cap

    effective = min(avail, total_dev) if total_dev > 0 else avail
    if edge.unified_memory_cap and host_avail is not None:
        effective = min(effective, max(0, int(host_avail) - edge.memory_reserve_bytes))

    over_reported = total_dev > 0 and avail > total_dev
    metrics = {
        **payload,
        "effective_available_bytes": effective,
        "clamped": over_reported or (effective != avail),
        "unified_memory_cap_applied": edge.unified_memory_cap,
    }

    if over_reported or is_integrated:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.DEGRADED_FALLBACK if over_reported else ProbeStatus.SUPPORTED_WITH_CAVEATS,
            summary=(
                f"Unified/integrated memory clamping applied (sglang#47655): "
                f"reported_avail={avail} -> effective_avail={effective} (total={total_dev})."
            ),
            duration_ms=duration_ms,
            metrics=metrics,
            caveats=["Reported available CUDA memory exceeded device total or integrated unified DRAM active."],
            remediation="Clamp KV/memory budget to min(reported_available, total_device_memory) minus edge reserve.",
        )

    return ProbeResult(
        probe_id=spec.probe_id,
        probe_version=spec.probe_version,
        status=ProbeStatus.SUPPORTED,
        summary=f"Discrete GPU memory bounds consistent (available={avail} <= total={total_dev}).",
        duration_ms=duration_ms,
        metrics=metrics,
    )


def _probe_flash_attn_availability(
    spec: ProbeSpec,
    metadata: Mapping[str, Any],
    timeout_s: float,
    host_busy: bool,
    runner_override: Callable[..., dict[str, Any]] | None,
) -> ProbeResult:
    if runner_override is not None:
        raw = runner_override(spec.probe_id, metadata, timeout_s)
        return _grade_flash_attn_payload(spec, raw)

    sw = metadata["software"]
    if sw.get("torch_version") == "not_installed":
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary="Skipped flash_attn_availability (PyTorch not installed).",
            duration_ms=0.0,
            metrics={"torch_version": "not_installed"},
        )

    child_code = r'''
import importlib, json
modules = ("flash_attn", "vllm_flash_attn", "_vllm_fa2_C", "_vllm_fa3_C")
found = {}
errors = {}
for name in modules:
    try:
        mod = importlib.import_module(name)
        found[name] = str(getattr(mod, "__version__", "loaded"))
    except Exception as exc:
        errors[name] = f"{type(exc).__name__}: {exc}"
print(json.dumps({"found": found, "errors": errors}))
'''
    outcome = run_isolated_probe(child_code, timeout_s=min(timeout_s, 8.0))
    if outcome.timed_out:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.TIMED_OUT,
            summary="flash_attn import probe timed out in isolated subprocess.",
            duration_ms=outcome.duration_ms,
        )
    payload = _extract_last_json_line(outcome.stdout) or {"found": {}, "errors": {"subprocess": outcome.stderr[-300:]}}
    payload["duration_ms"] = outcome.duration_ms
    return _grade_flash_attn_payload(spec, payload)


def _grade_flash_attn_payload(spec: ProbeSpec, payload: dict[str, Any]) -> ProbeResult:
    duration_ms = float(payload.get("duration_ms", 0.0))
    found = payload.get("found") or {}
    if found:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED,
            summary=f"FlashAttention module(s) loaded cleanly: {', '.join(sorted(found))}.",
            duration_ms=duration_ms,
            metrics=payload,
        )
    return ProbeResult(
        probe_id=spec.probe_id,
        probe_version=spec.probe_version,
        status=ProbeStatus.DEGRADED_FALLBACK,
        summary="No FlashAttention compiled extension available (vllm#63267); fall back to TRITON_ATTN / TORCH_SDPA.",
        duration_ms=duration_ms,
        metrics={**payload, "fallback_backends": ["TRITON_ATTN", "TORCH_SDPA"]},
        caveats=["flash_attn / vllm_flash_attn / _vllm_fa*_C unavailable in isolated import."],
        remediation="Select TRITON_ATTN or TORCH_SDPA attention backend instead of crashing at startup.",
    )


def _probe_mps_backend_availability(
    spec: ProbeSpec,
    metadata: Mapping[str, Any],
    timeout_s: float,
    host_busy: bool,
    runner_override: Callable[..., dict[str, Any]] | None,
) -> ProbeResult:
    if runner_override is not None:
        raw = runner_override(spec.probe_id, metadata, timeout_s)
        return _grade_mps_payload(spec, raw)

    if platform.system() != "Darwin":
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary=f"MPS backend skipped on non-Darwin OS ({platform.system()}).",
            duration_ms=0.0,
            metrics={"os": platform.system()},
        )

    sw = metadata["software"]
    if sw.get("torch_version") == "not_installed":
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary="Skipped mps_backend_availability (PyTorch not installed on Darwin).",
            duration_ms=0.0,
            metrics={"os": platform.system(), "torch_version": "not_installed"},
        )

    child_code = r'''
import json
try:
    import torch
except ImportError as exc:
    print(json.dumps({"skipped": True, "reason": f"torch_not_installed: {exc}"}))
    raise SystemExit(0)

mps = getattr(torch.backends, "mps", None)
built = bool(mps and mps.is_built())
avail = bool(mps and mps.is_available())
op_ok = False
err = None
if avail:
    try:
        print("PROBE_HEARTBEAT:ENTERING_TARGET", flush=True)
        val = torch.ones(4, device="mps").sum().item()
        op_ok = abs(val - 4.0) < 1e-5
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
print(json.dumps({"built": built, "available": avail, "op_ok": op_ok, "error": err}))
'''
    outcome = run_isolated_probe(child_code, timeout_s=min(timeout_s, 8.0))
    if outcome.hang_detected:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.HANG_DETECTED,
            summary="MPS backend probe hung after entering MPS tensor op.",
            duration_ms=outcome.duration_ms,
            metrics={"termination_signal": outcome.termination_signal},
        )
    if outcome.timed_out:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.TIMED_OUT,
            summary="MPS backend probe timed out before target heartbeat.",
            duration_ms=outcome.duration_ms,
            metrics={"termination_signal": outcome.termination_signal},
        )
    payload = _extract_last_json_line(outcome.stdout) or {"built": False, "available": False, "op_ok": False}
    payload["duration_ms"] = outcome.duration_ms
    return _grade_mps_payload(spec, payload)


def _grade_mps_payload(spec: ProbeSpec, payload: dict[str, Any]) -> ProbeResult:
    duration_ms = float(payload.get("duration_ms", 0.0))
    if payload.get("skipped"):
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary=str(payload.get("reason", "MPS skipped.")),
            duration_ms=duration_ms,
            metrics=payload,
        )
    if payload.get("op_ok"):
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED,
            summary="Apple MPS backend built, available, and passed 1-shot tensor op.",
            duration_ms=duration_ms,
            metrics=payload,
        )
    return ProbeResult(
        probe_id=spec.probe_id,
        probe_version=spec.probe_version,
        status=ProbeStatus.UNSUPPORTED,
        summary="Apple MPS backend unavailable or failed 1-shot tensor op.",
        duration_ms=duration_ms,
        metrics=payload,
    )


def _probe_triton_toolchain_env(
    spec: ProbeSpec,
    metadata: Mapping[str, Any],
    timeout_s: float,
    host_busy: bool,
    runner_override: Callable[..., dict[str, Any]] | None,
) -> ProbeResult:
    if runner_override is not None:
        raw = runner_override(spec.probe_id, metadata, timeout_s)
        return _grade_triton_payload(spec, raw)

    sw = metadata["software"]
    hw = metadata["hardware"]
    is_ppu = (
        "PPU_SDK" in os.environ
        or "ali.10.ppu" in str(sw.get("torch_version", ""))
        or Path("/usr/local/PPU_SDK").is_dir()
    )
    required_ppu_vars = ("PPU_SDK", "TRITON_PTXAS_PATH", "CPATH", "LIBRARY_PATH")
    missing_ppu_vars = [v for v in required_ppu_vars if not os.environ.get(v)] if is_ppu else []

    if sw.get("triton_version") == "not_installed" and "triton_import_error" not in sw:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SKIPPED,
            summary="Skipped triton_toolchain_env (Triton not installed).",
            duration_ms=0.0,
            metrics={"triton_installed": False, "is_ppu": is_ppu},
        )

    skip_jit = host_busy or int(hw.get("gpu_count", 0)) <= 0
    skip_jit_reason = "BUSY" if host_busy else ("NO_CUDA_DEVICE" if int(hw.get("gpu_count", 0)) <= 0 else None)

    child_code = r'''
import json, os, sys

skip_jit = sys.argv[1] == "1"
import_ok = False
triton_ver = None
import_err = None
try:
    import triton
    import_ok = True
    triton_ver = str(getattr(triton, "__version__", "unknown"))
except Exception as exc:
    import_err = f"{type(exc).__name__}: {exc}"

jit_status = "SKIPPED" if skip_jit else "NOT_RUN"
jit_err = None
if import_ok and not skip_jit:
    try:
        import torch
        import triton.language as tl

        @triton.jit
        def _add_one_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n_elements
            x = tl.load(x_ptr + offs, mask=mask)
            tl.store(y_ptr + offs, x + 1.0, mask=mask)

        x = torch.ones((4,), device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        print("PROBE_HEARTBEAT:ENTERING_TARGET", flush=True)
        _add_one_kernel[(1,)](x, y, 4, BLOCK=4)
        torch.cuda.synchronize()
        jit_status = "PASS" if float(y[0].item()) == 2.0 else "FAIL"
    except Exception as exc:
        jit_status = "ERROR"
        jit_err = f"{type(exc).__name__}: {exc}"

print(json.dumps({
    "triton_import_ok": import_ok,
    "triton_version": triton_ver,
    "triton_import_error": import_err,
    "gpu_jit_status": jit_status,
    "gpu_jit_error": jit_err,
}))
'''
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(child_code)
        script_path = tf.name
    try:
        outcome = run_isolated_probe(
            [sys.executable, "-u", script_path, "1" if skip_jit else "0"],
            timeout_s=min(timeout_s, 10.0),
        )
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass

    if outcome.hang_detected:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.HANG_DETECTED,
            summary="Triton JIT probe hung after entering target kernel launch.",
            duration_ms=outcome.duration_ms,
            metrics={
                "is_ppu": is_ppu,
                "missing_ppu_vars": missing_ppu_vars,
                "termination_signal": outcome.termination_signal,
            },
        )
    if outcome.timed_out:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.TIMED_OUT,
            summary="Triton probe timed out before target heartbeat.",
            duration_ms=outcome.duration_ms,
            metrics={
                "is_ppu": is_ppu,
                "missing_ppu_vars": missing_ppu_vars,
                "termination_signal": outcome.termination_signal,
            },
        )

    payload = _extract_last_json_line(outcome.stdout) or {
        "triton_import_ok": False,
        "triton_import_error": outcome.stderr.strip()[-300:],
        "gpu_jit_status": "SKIPPED" if skip_jit else "ERROR",
    }
    payload["is_ppu"] = is_ppu
    payload["missing_ppu_vars"] = missing_ppu_vars
    if skip_jit_reason:
        payload["gpu_jit_reason"] = skip_jit_reason
    payload["duration_ms"] = outcome.duration_ms
    return _grade_triton_payload(spec, payload)


def _grade_triton_payload(spec: ProbeSpec, payload: dict[str, Any]) -> ProbeResult:
    duration_ms = float(payload.get("duration_ms", 0.0))
    import_ok = bool(payload.get("triton_import_ok"))
    missing_ppu = list(payload.get("missing_ppu_vars") or [])
    jit_status = str(payload.get("gpu_jit_status", "SKIPPED"))
    jit_reason = payload.get("gpu_jit_reason")

    if not import_ok:
        err_str = str(payload.get("triton_import_error", ""))
        if missing_ppu or "TypeError" in err_str:
            return ProbeResult(
                probe_id=spec.probe_id,
                probe_version=spec.probe_version,
                status=ProbeStatus.DEGRADED_FALLBACK,
                summary="Triton import failed due to missing PPU environment variables (triton/knobs.py).",
                duration_ms=duration_ms,
                metrics=payload,
                caveats=[f"Missing PPU env vars: {missing_ppu}", err_str],
                remediation="Export PPU_SDK, TRITON_PTXAS_PATH, CPATH, and LIBRARY_PATH before importing Triton.",
            )
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.UNSUPPORTED,
            summary=f"Triton import failed: {err_str}",
            duration_ms=duration_ms,
            metrics=payload,
        )

    if jit_status == "PASS" and not missing_ppu:
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED,
            summary=f"Triton {payload.get('triton_version')} imported and passed 1-element GPU JIT kernel.",
            duration_ms=duration_ms,
            metrics=payload,
        )

    if jit_status == "SKIPPED":
        caveats = [f"GPU JIT skipped (reason={jit_reason or 'UNSPECIFIED'})."]
        if missing_ppu:
            caveats.append(f"Missing PPU env vars: {missing_ppu}")
        return ProbeResult(
            probe_id=spec.probe_id,
            probe_version=spec.probe_version,
            status=ProbeStatus.SUPPORTED_WITH_CAVEATS,
            summary=(
                f"Triton {payload.get('triton_version')} imported & env checked; "
                f"GPU JIT sub-check SKIPPED (reason={jit_reason or 'UNSPECIFIED'})."
            ),
            duration_ms=duration_ms,
            metrics=payload,
            caveats=caveats,
            remediation=(
                "Export PPU_SDK, TRITON_PTXAS_PATH, CPATH, LIBRARY_PATH."
                if missing_ppu
                else None
            ),
        )

    return ProbeResult(
        probe_id=spec.probe_id,
        probe_version=spec.probe_version,
        status=ProbeStatus.DEGRADED_FALLBACK,
        summary=f"Triton imported but GPU JIT failed ({payload.get('gpu_jit_error')}); disable Triton JIT backends.",
        duration_ms=duration_ms,
        metrics=payload,
        caveats=[str(payload.get("gpu_jit_error") or "JIT failed")],
    )


_PROBE_HANDLERS: dict[str, Callable[..., ProbeResult]] = {
    "cuda_memcpy_batch_async": _probe_cuda_memcpy_batch_async,
    "cuda_header_version_macro": _probe_cuda_header_version_macro,
    "sm89_scaled_mm_rowwise_stream": _probe_sm89_scaled_mm_rowwise_stream,
    "nvml_and_driver_health": _probe_nvml_and_driver_health,
    "unified_memory_bounds": _probe_unified_memory_bounds,
    "flash_attn_availability": _probe_flash_attn_availability,
    "mps_backend_availability": _probe_mps_backend_availability,
    "triton_toolchain_env": _probe_triton_toolchain_env,
}


def run_probe(
    probe_id: str,
    *,
    timeout_s: float = 10.0,
    cache: ProbeCache | None = None,
    force: bool = False,
    host_busy: bool = False,
    metadata: Mapping[str, Any] | None = None,
    runner_override: Callable[..., dict[str, Any]] | None = None,
) -> ProbeResult:
    """Execute a single probe with graded caching."""
    if probe_id not in PROBE_SPEC_MAP:
        raise KeyError(f"Unknown probe_id: {probe_id!r}")
    spec = PROBE_SPEC_MAP[probe_id]
    meta = metadata if metadata is not None else collect_host_metadata(skip_gpu_init=host_busy)
    ctx = build_cache_context(spec, meta)
    cache_key = compute_cache_key(ctx)

    if cache is not None and not force and not host_busy:
        cached = cache.get(ctx)
        if cached is not None:
            return cached

    handler = _PROBE_HANDLERS[probe_id]
    result = handler(spec, meta, float(timeout_s), host_busy, runner_override)
    result.cache_key = cache_key

    if cache is not None and not host_busy:
        cache.put(ctx, result)

    return result


def run_all_probes(
    *,
    probe_ids: list[str] | tuple[str, ...] | None = None,
    host_alias: str = "local",
    timeout_s: float = 10.0,
    cache: ProbeCache | None = None,
    force: bool = False,
    host_busy: bool = False,
    skip_gpu_init: bool = False,
    occupancy: list[dict[str, Any]] | None = None,
    diagnostics: list[str] | None = None,
    runner_override: Callable[..., dict[str, Any]] | None = None,
) -> HostReport:
    """Run selected probes (or all 8) on the current host and return a HostReport."""
    selected = list(probe_ids) if probe_ids else list(PROBE_ORDER)
    metadata = collect_host_metadata(skip_gpu_init=(host_busy or skip_gpu_init))
    edge_profile: EdgePlatformProfile = metadata["edge_profile"]

    results: list[ProbeResult] = []
    for pid in selected:
        results.append(
            run_probe(
                pid,
                timeout_s=timeout_s,
                cache=cache,
                force=force,
                host_busy=host_busy,
                metadata=meta_or_default(metadata),
                runner_override=runner_override,
            )
        )

    hw = dict(metadata["hardware"])
    hw["edge_profile"] = edge_profile.to_dict()

    return HostReport(
        schema_version="1.0",
        timestamp_utc=utc_now_iso(),
        host_alias=host_alias,
        host_status="BUSY" if host_busy else "ONLINE",
        hardware=hw,
        software=dict(metadata["software"]),
        occupancy=list(occupancy or []),
        probes=results,
        diagnostics=list(diagnostics or []),
    )


def meta_or_default(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    return metadata
