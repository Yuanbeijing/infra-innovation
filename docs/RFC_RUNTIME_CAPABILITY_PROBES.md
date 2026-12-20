# RFC: Runtime Capability Probes for Heterogeneous AI Accelerators

- **Status**: Draft
- **Date**: 2026-12-19
- **Package**: `runtime_probe` (`python3 -m runtime_probe`)

---

## 1. Motivation: Why Version and Symbol Checks Fail

LLM serving engines and ML runtimes (`vLLM`, `SGLang`, `PyTorch`, `Triton`) routinely gate kernels, memory allocators, and attention backends on **static version strings or dynamic-library symbol existence** (for example, `torch.version.cuda >= "12.8"`, `hasattr(lib, "cudaMemcpyBatchAsync")`, `import pynvml`, or `#ifdef CUDA_VERSION`).

Across heterogeneous accelerators, CUDA-compatibility layers, and edge platforms, static checks systematically misclassify runtime reality:

1. **Present Symbol, Unimplemented Runtime Path (`PPU-ZW810E` SDK `2.1.0` / HGGC `13.0`)**:
   - `libcudart` exposes `cudaMemcpyBatchAsync` with the 8-argument CUDA 13.0 ABI, yet invoking it returns error `998` (`hggcErrorNotImplemented`) even on `stream=0`, emitting `[HGRT ERR]` diagnostics and leaving a sticky CUDA error if `cudaGetLastError()` is not called.
   - Conversely, on NVIDIA CUDA `12.8` (`yuan-ms-7a94`), `cudaMemcpyBatchAsync` uses the 9-argument signature (with `size_t *failIdx`) and rejects `stream=0` with `cudaErrorInvalidValue` (`1`) while succeeding on an explicit non-default stream.
2. **Header Macro Omission (`CUDA_SDK/include/cuda_runtime.h` vs Standard NVIDIA Header Split)**:
   - On PPU (`CUDA_SDK/include/cuda_runtime.h`), compiling `#include <cuda_runtime.h>` alone omits `CUDA_VERSION` unless `<cuda.h>` is included first.
   - Even on standard NVIDIA CUDA toolkits (`yuan-ms-7a94`), `<cuda_runtime.h>` defines `CUDART_VERSION` only while `CUDA_VERSION` lives in Driver API `<cuda.h>`. Any `#if CUDA_VERSION >= ...` guard silently evaluates to `0` if `#include <cuda.h>` is omitted. `runtime_probe` narrows compiler `-I` flags to the single active CUDA include root (never stacking conflicting toolkit versions) and distinguishes both cases cleanly.
3. **Architecture + Stream-Specific Kernel Hangs (`RTX 4090` SM89 + PyTorch `2.8.0+cu128`)**:
   - `torch._scaled_mm` with rowwise scales (`scale_a=[M,1], scale_b=[1,N]`) passes on the default stream (`stream=0`) and passes with per-tensor scalar scales (`cuBLASLt`) on side streams, yet **hangs indefinitely** on non-default streams at multi-CTA Stream-K shapes such as `M=128, K=2560, N=9216` because ATen's CUTLASS 2.x `gemm.initialize(...)` omitted the CUDA stream argument (fixed upstream in PyTorch commit `252bb4a398`). Tiny single-tile probes (`M=128, K=128, N=128`) yield false negatives.
4. **NVML Mismatch with Working CUDA Driver (`vllm#72321` / Edge Containers)**:
   - On hosts where `libnvidia-ml.so` fails initialization (`NVML_ERROR_DRIVER_MISMATCH` / `nvmlInit_v2_rc=18`, observed live on our local ThinkBook) or is absent (Jetson/Xavier Tegra), `libcuda.so` (`cuInit(0)`) can still succeed. Failing startup unconditionally on NVML blocks valid execution that can operate via `NonNvmlCudaPlatform`.
5. **Unified Memory Over-Reporting (`sglang#47655`) & Startup FA Crashes (`vllm#63267`)**:
   - Integrated/unified memory platforms can report `available > total_memory` unless clamped to `min(reported_available, total_device_memory)` minus OS reserve.
   - Importing missing/ABI-broken `flash_attn` / `_vllm_fa*_C` extensions in-process can crash startup instead of degrading cleanly to `TRITON_ATTN` / `TORCH_SDPA`.
6. **Toolchain Env & Shared-Host Safety (`ppu` Triton)**:
   - Importing `triton` on PPU requires `PPU_SDK`, `TRITON_PTXAS_PATH`, `CPATH`, and `LIBRARY_PATH` (catching `triton/knobs.py` `TypeError` when `PPU_SDK` is unset). Moreover, probing a shared 8-card host must check `nvidia-smi` occupancy before launching any GPU JIT kernel.

This RFC specifies a lightweight **1-shot runtime capability self-test framework** (`runtime_probe`) using graded caching, an isolated POSIX process-group watchdog, and edge fallback hooks.

---

## 2. Probe Model & Schema (`runtime_probe/schema.py`)

Each probe produces a structured `ProbeResult` rolled up into a `HostReport`:

| `ProbeStatus` | Semantics |
| --- | --- |
| `SUPPORTED` | Target capability passed cleanly with no caveats. |
| `SUPPORTED_WITH_CAVEATS` | Baseline path works, but specific configurations hang/fail (e.g., SM89 rowwise `_scaled_mm` on side stream; `<cuda_runtime.h>` without `<cuda.h>`; CUDA 12.8 `cudaMemcpyBatchAsync` rejecting `stream=0`). |
| `DEGRADED_FALLBACK` | Target feature unavailable or unimplemented at runtime (e.g., error `998` `hggcErrorNotImplemented`, NVML mismatch with working `libcuda`, missing `flash_attn`), and a deterministic fallback is active. |
| `UNSUPPORTED` | Hardware/driver cannot support the capability and no fallback exists. |
| `HANG_DETECTED` | Subprocess emitted `PROBE_HEARTBEAT:ENTERING_TARGET` before exceeding watchdog timeout and was killed via `os.killpg`. |
| `TIMED_OUT` | Subprocess timed out prior to reaching target heartbeat (e.g., stalled import/init). |
| `SKIPPED` | Host/GPU `BUSY`, OS/platform mismatch (e.g., MPS on Linux), or prerequisite absent. |
| `ERROR` | Unexpected probe/harness failure prior to grading. |

### The 8 Core Probes (`runtime_probe/probes.py`)

1. `cuda_memcpy_batch_async`: Detects `libcudart` runtime version, dispatches exact CUDA 12.8 9-arg vs CUDA 13.0 8-arg ABI, runs 1-shot copy on `stream=0` and a non-default stream in an isolated subprocess, clears sticky errors via `cudaGetLastError()`, and traps `998` (`hggcErrorNotImplemented`) + `[HGRT ERR]`.
2. `cuda_header_version_macro`: Compiles `#include <cuda_runtime.h>` alone vs `#include <cuda.h>` + `#include <cuda_runtime.h>` in a temporary directory, flagging missing `CUDA_VERSION`.
3. `sm89_scaled_mm_rowwise_stream`: Runs `M=128, K=2560, N=9216`, `iters=32` in isolated subprocesses (`timeout <= 8s` per cell) across `default_stream_rowwise`, `side_stream_rowwise`, `cuda_graph_rowwise`, and `side_stream_per_tensor_control`.
4. `nvml_and_driver_health`: Independently probes `pynvml`/`libnvidia-ml.so.1` vs `libcuda.so.1`/`torch.cuda` and Tegra sysfs markers (`vllm#72321`).
5. `unified_memory_bounds`: Audits `mem_get_info()` against `total_memory` and `/proc/meminfo` `MemAvailable`, computing clamped `effective_available_bytes` (`sglang#47655`).
6. `flash_attn_availability`: Imports `flash_attn`, `vllm_flash_attn`, `_vllm_fa2_C`, `_vllm_fa3_C` in an isolated subprocess (`vllm#63267`).
7. `mps_backend_availability`: Probes Apple MPS (`is_built()`, `is_available()`, tiny tensor op) on `Darwin`; `SKIPPED` elsewhere.
8. `triton_toolchain_env`: Checks `triton` import, validates PPU env vars (`PPU_SDK`, `TRITON_PTXAS_PATH`, `CPATH`, `LIBRARY_PATH`), and runs a 1-element JIT kernel only when an idle GPU is available (emitting `SKIPPED reason="BUSY"` for GPU JIT on busy hosts).

---

## 3. Graded Caching & Invalidation (`runtime_probe/cache.py`)

Probing every startup adds latency and risks re-triggering known hangs. `ProbeCache` computes a canonical SHA-256 fingerprint over `CacheKeyContext`:

```text
(probe_id, probe_version, arch, gpu_name, compute_capability,
 driver_version, sdk_version, torch_version, triton_version, relevant_env)
```

- **Device Normalization**: Keys normalize on `(gpu_name, compute_capability)` rather than raw `CUDA_VISIBLE_DEVICES` ordinals so homogeneous multi-GPU nodes (e.g., 8x `PPU-ZW810E`) share validated cache entries cleanly.
- **Graded TTL Policy**:
  - `SUPPORTED`, `SUPPORTED_WITH_CAVEATS`, `UNSUPPORTED`: **7 days (`604,800`s)**; invalidated immediately on any fingerprint change.
  - `DEGRADED_FALLBACK`: **24 hours (`86,400`s)** (allows periodic re-evaluation after driver/package updates).
  - `HANG_DETECTED`, `TIMED_OUT`: **1 hour (`3,600`s) quarantine**, preventing repeated startup hangs while allowing manual re-probing via `--no-cache` or `--force`.
  - `ERROR`, `SKIPPED`: **Never cached (`0`s)**.
- **Atomicity & Isolation**: Writes use `tempfile.NamedTemporaryFile` + `os.fsync()` + `os.replace()`. Corrupt JSON entries degrade gracefully to a cache miss. Remote runs pass `--cache-dir /tmp/runtime_probe_<uuid>/cache` (cleaned up in `finally`) rather than writing to `~/.cache`.

---

## 4. Process-Group Watchdog Semantics (`runtime_probe/watchdog.py`)

Hazardous GPU/FFI probes never execute inside the caller process:

1. `subprocess.Popen(..., start_new_session=True)` creates an isolated POSIX session/process group, with `PYTHONUNBUFFERED=1` and concurrent daemon pipe-reader threads (preventing pipe-buffer deadlocks).
2. Immediately prior to the target FFI/kernel call, the child emits `PROBE_HEARTBEAT:ENTERING_TARGET`.
3. On `TimeoutExpired`, the watchdog sends `SIGTERM` to `os.killpg(proc.pid, ...)`, waits `grace_s`, escalates to `SIGKILL` if any group member remains alive, and always calls `proc.wait()` to prevent zombie processes.
4. Timeouts after the heartbeat are classified as `HANG_DETECTED`; timeouts prior to the heartbeat are classified as `TIMED_OUT`.

---

## 5. Xavier / Jetson Edge Fallback Hooks (`runtime_probe/edge_hooks.py`)

`detect_edge_fallbacks(sys_info, env)` detects edge targets via `/etc/nv_tegra_release`, `/sys/class/tegra-firmware`, `aarch64` + `sm_72`, or `RUNTIME_PROBE_EDGE_PROFILE=xavier`, emitting deterministic policy overrides:

- `nvml_required = False` (use `libcuda` + sysfs `tegrastats`)
- `unified_memory_cap = True` (cap KV/workspace budget with 1 GiB OS/display reserve)
- `fp8_hw_supported = False` (disable FP8 `scaled_mm` on SM72)
- `preferred_attention_backends = ["TRITON_ATTN", "TORCH_SDPA"]`
- `cudagraph_max_batch = "conservative"`

---

## 6. Observed Multi-Host Evidence (2026-12-19)

Command executed:

```bash
python3 -m runtime_probe remote \
  --hosts local,yuan-ms-7a94,ppu,mac-mini,xavier \
  --timeout 15 \
  --out-dir reports/runtime_probe
```

### Summary Matrix

| Host | Status | OS / Arch | Python / Stack | Key Live Findings |
| --- | --- | --- | --- | --- |
| `local` (`yuan-ThinkBook`) | `ONLINE` | Ubuntu 24.04 (`Linux 7.0.0-44-generic` x86_64) | Python `3.12.3` (stdlib only, no `torch`) | `nvml_and_driver_health = DEGRADED_FALLBACK` (`nvmlInit_v2_rc=18`, `cuda_driver_ok=True` -> `NonNvmlCudaPlatform`). All GPU compute probes `SKIPPED`. |
| `yuan-ms-7a94` | `ONLINE` | Ubuntu 22.04 (`Linux 6.8.0-149-generic` x86_64) | `<venv>/bin/python` (`Python 3.12.13`, `PyTorch 2.8.0+cu128`, `Triton 3.4.0`, `RTX 4090` SM 8.9, driver `595.112.07`) | `cuda_memcpy_batch_async = SUPPORTED_WITH_CAVEATS` (9-arg `cuda_12_8_9arg` passed on `side_stream`, rejected `stream_0` with `cudaErrorInvalidValue`); `cuda_header_version_macro = SUPPORTED_WITH_CAVEATS` (single active include root `nvidia/cuda_runtime/include`: `<cuda_runtime.h>` defines `CUDART_VERSION` only, `CUDA_VERSION` requires `<cuda.h>`); `sm89_scaled_mm_rowwise_stream` confirmed race-sensitive at `iters=32` (`SUPPORTED_WITH_CAVEATS` with `side_stream_rowwise` `HANG_DETECTED` at `8115.52ms` killed via `SIGTERM` on initial run, `SUPPORTED` when `iters=32` completed before race in latest pass — motivating higher-iteration reliability bisection); `flash_attn_availability = DEGRADED_FALLBACK` (`TRITON_ATTN`/`TORCH_SDPA`); `nvml_and_driver_health`, `unified_memory_bounds`, `triton_toolchain_env` `SUPPORTED`. Remote `/tmp` cleanup verified. |
| `ppu` (`<redacted-ppu-host>`) | `ONLINE` (idle GPU card `6` pinned; previously `BUSY` when all 8 cards were 54–100% occupied) | Alibaba Linux 3 (`Linux 5.10.134-013.7.100.kangaroo.al8.x86_64` x86_64) | `/opt/ac2/bin/python3` (`Python 3.12.7+gc`, `torch 2.9.0+ali.10.ppu2.1.0.cu130`, `Triton 3.5.0`, `CUDA 13.0` compat, `PPU-SMI 1.28`, Driver `1.5.4-59b60e`, HGGC `13.0`) | **Live `cuda_memcpy_batch_async = DEGRADED_FALLBACK`**: 8-arg `cuda_13_8arg` (`libcudart.so.13`) returned **`998` (`hggcErrorNotImplemented`)** on both `stream=0` and `side_stream` with `[HGRT ERR]: hggcapiMemcpyBatchAsync: function not implemented`, clearing sticky error and latching `permanent_disable=True` -> `cudaMemcpyAsync`. `cuda_header_version_macro = SUPPORTED_WITH_CAVEATS` (`/usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/include`, `is_ppu_sdk=true`, `CUDA_VERSION` omitted unless `<cuda.h>` included first); `sm89_scaled_mm_rowwise_stream = UNSUPPORTED` (CC `8.0 < 8.9`); `unified_memory_bounds = SUPPORTED` (`97.6 GB <= 103.1 GB`); `flash_attn_availability = SUPPORTED` (`flash_attn 2.7.4.post1`); `nvml_and_driver_health = SUPPORTED`; `triton_toolchain_env = SUPPORTED` (`Triton 3.5.0`, all PPU env vars set, 1-element GPU JIT passed). Remote `/tmp` cleanup verified. |
| `mac-mini` | `AUTH_OR_HOSTKEY_ERROR` | macOS (Apple M4) | N/A | SSH `BatchMode=yes` rejected unknown host key (`Host key verification failed.`) without mutating `~/.ssh/known_hosts`. |
| `xavier` | `UNREACHABLE` | Jetson AGX Xavier (SM72, aarch64) | Offline | Fast-failed within `<= 5s` (`Connection closed by <redacted-lan-ip> port 22`). Edge fallback hooks verified via local unit tests (`RUNTIME_PROBE_EDGE_PROFILE=xavier`, `aarch64+sm_72`, Tegra markers). |

> **Disclosures**:
> - On `ppu`, an initial run observed all 8 `PPU-ZW810E` cards occupied (`BUSY`, safely skipping GPU probes and marking `triton_toolchain_env` GPU JIT as `SKIPPED reason="BUSY"`), and a subsequent run observed idle card availability (`Selected idle PPU GPU index=6`), enabling live verification of `cudaMemcpyBatchAsync` error `998` (`hggcErrorNotImplemented`) and Triton `3.5.0` GPU JIT.
> - All Python performance/capability observations on `yuan-ms-7a94` and `ppu` reflect Python 3.12 environments.
> - All remote temporary directories (`/tmp/runtime_probe_*` and `/tmp/m1_verify_*`) were deleted in `finally` and verified absent.

---

## 7. Adoption Path in Serving Engines (vLLM / SGLang)

1. **Startup Probe Registry**: Invoke `runtime_probe.run_all_probes` (with persistent graded `ProbeCache` on local nodes) once during worker bootstrap before allocating KV caches or capturing CUDA Graphs.
2. **Policy Wiring**:
   - Feed `nvml_and_driver_health` into platform selection (`NonNvmlCudaPlatform` on `DEGRADED_FALLBACK`).
   - Feed `unified_memory_bounds` and `EdgePlatformProfile` into `CacheConfig` / KV budget calculation to clamp unified-memory allocations.
   - Feed `sm89_scaled_mm_rowwise_stream` caveats into FP8 linear dispatch (fall back to per-tensor `cuBLASLt` or default-stream execution when `SUPPORTED_WITH_CAVEATS` / `HANG_DETECTED`).
   - Feed `cuda_memcpy_batch_async` (`DEGRADED_FALLBACK`) into KV transfer engines so `hggcErrorNotImplemented` (`998`) latches an atomic disable flag after clearing `cudaGetLastError()`, avoiding log storms and falling back cleanly to `cudaMemcpyAsync`.
   - Feed `flash_attn_availability` into attention backend selection (`TRITON_ATTN` / `TORCH_SDPA`).
