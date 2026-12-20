# Secondary Observability Note (`vllm#75277` / `#75279`): Stale `--cudagraph-metrics` Limit Sync

**Target Upstream Context**:
- RFC: [`vllm-project/vllm#75277`](https://github.com/vllm-project/vllm/issues/75277) (`[RFC]: Automatic calibration of the CUDA graph capture/replay threshold`)
- WIP PR: [`vllm-project/vllm#75279`](https://github.com/vllm-project/vllm/pull/75279) (core startup tuner by `yiz-liu`, updated `2026-12-19T13:29:20Z`)
- Bug Report: `vllm#75277` Comment #2 (`PRANAV16181`, `2026-12-19T08:24:32Z`)

> **Non-Duplication Boundary**: This note does **not** re-implement `#75279`'s startup crossover calibration loop. It isolates an unaddressed observability bug outside `#75279`'s current changed-file set (`tests/...`, `vllm/config/*`, `vllm/v1/worker/gpu/*`).

---

## 1. Observed Symptom (`#75277` Comment #2 on L4 SM89)

When `PRANAV16181` ran `Qwen3.5-4B` on `1x L4 (SM89)` with `--compilation-config '{"autotune_cudagraph_capture_sizes":true}'` and `--cudagraph-metrics`:
1. The worker-side calibrator logged: `Limiting piecewise CUDA graphs to 1 tokens` (dropping piecewise capture grids from `512` or `2048` down to `1` token, reclaiming `+3.7%` KV capacity).
2. However, `--cudagraph-metrics` continued printing:
   - `PIECEWISE prefill graphs up to 512 tokens`
   - `N of M eager steps had more tokens than max_prefill_cudagraph_capture_tokens=512.`
   blaming eager fallback steps on the **pre-calibration** config limit (`512`) instead of the actual calibrated limit (`1`).

---

## 2. Root-Cause Trace in Upstream vLLM V1

Inspecting `upstream-prs/vllm/vllm/v1/worker/gpu/cudagraph_utils.py`, `vllm/compilation/cuda_graph.py`, and `vllm/v1/metrics/loggers.py` (all read-only):

1. **Engine-Side Logger Captures Static Limit at `__init__`**:
   - In `vllm/v1/metrics/loggers.py` (lines 137–140), `LoggingStatLogger.__init__` constructs:
     ```python
     self.cudagraph_logging = CUDAGraphLogging(self.vllm_config.compilation_config)
     ```
   - In `vllm/compilation/cuda_graph.py` (lines 77–97), `CUDAGraphLogging.__init__` eagerly freezes `self.max_prefill_tokens = compilation_config.max_prefill_cudagraph_capture_tokens` and builds the pre-formatted `self.limits` string once during logger initialization.
   - `CUDAGraphLogging.summary()` (lines 128–140) subsequently compares `s.num_unpadded_tokens > self.max_prefill_tokens` and prints `self.limits` and `max_prefill_cudagraph_capture_tokens={self.max_prefill_tokens}` without ever re-reading a post-capture effective limit.

2. **Worker-Side Filtering Happens Later in a Separate Process**:
   - In `vllm/v1/worker/gpu/cudagraph_utils.py`:
     - `CudaGraphManager._init_candidates()` (lines 317–329) already drops sizes above `max_num_seqs * max_model_len` locally without updating `compilation_config.max_prefill_cudagraph_capture_tokens`.
     - Similarly, `#75279` calibrates and trims `prefill_cudagraph_capture_token_sizes` inside the worker (`vllm/v1/worker/gpu/cudagraph_utils.py`, `warmup.py`, `model_runner.py`).
     - Because `GPUModelRunner` executes in a worker process separate from `EngineCore` / `LoggingStatLogger` (and `#75279` does not touch `vllm/compilation/cuda_graph.py` or `vllm/v1/metrics/loggers.py`), the frontend/engine `CUDAGraphLogging` instance never learns the calibrated effective `max_prefill_tokens`.

---

## 3. Minimal, `AGENTS.md`-Aligned Remediation Design

Per `vllm/AGENTS.md` (*"Often the best place for the fix is a different component or layer than the one in which the bug materializes... zero CPU/GPU sync in steady-state"*):

1. **One-Time Startup Handshake (Not Steady-State)**:
   - After `CudaGraphManager.capture()` completes at startup (or when `initialize_kv_cache` / `compile_or_warm_up_model` returns worker metadata to `EngineCore`), compute the **effective** piecewise/prefill limit from `max((d.num_tokens for d in manager._capture_descs.get(CUDAGraphMode.PIECEWISE, [])), default=0)` (or `0` when only size-1/none remain, with explicit handling for `effective_max_prefill_tokens`).
2. **Add `CUDAGraphLogging.update_limits(...)` in `vllm/compilation/cuda_graph.py`**:
   - Extract the limit-string builder from `CUDAGraphLogging.__init__` into a clean helper `update_limits(max_prefill_tokens: int | None = None)` so both the `max_num_seqs * max_model_len` clamp (existing latent bug in `_init_candidates` line 322!) and `#75279`'s calibrated cutoff (`K`) update `self.max_prefill_tokens` and `self.limits` through one unified path.
3. **Zero Overlap & Low Complexity**:
   - `< 30` LOC across `vllm/compilation/cuda_graph.py`, `vllm/v1/metrics/loggers.py`, and worker startup summary propagation — addressing the general class of worker-side capture-grid trimming (both `max_num_tokens` clamping and `#75279` autotune calibration).

---

## 4. Python Version & Characterization Disclosure

- Note that `#75277`'s H100 diagnostics were run on `Python 3.12.14`, and our local `yuan-ms-7a94` RTX 4090 (SM89) environment runs `Python 3.12.13` (`PyTorch 2.8.0+cu128`).
- Per `vllm/AGENTS.md` and `.agents/skills/pr-checklist/SKILL.md` §4.3, **Python 3.12 results cannot support upstream vLLM performance claims** (Python `3.13.13+` or `3.14.4+` is required for throughput/latency claims). However, functional observability correctness (syncing `effective_max_prefill_tokens` into `CUDAGraphLogging`) is purely deterministic and unaffected by Python 3.12.
