# vLLM Upstream Entry Points — Non-Duplication Matrix

Verified via read-only `gh api` snapshots on `2026-12-19T14:55:11Z` (see `snapshots/exclusion_and_related_prs.json` and `snapshots/vllm_*.json`).

---

## 1. Explicit Exclusion List Verification (Zero Overlap Guarantee)

vLLM's `AGENTS.md` enforces a strict **No duplicates** policy (*"Before proposing a PR, check open issues and PRs for the same work... Fail closed."*). Direction 3 explicitly excludes the four PRs below and shares **zero** modified modules, algorithms, or problem statements with any of them:

| Excluded PR | Author & State | Upstream Files & Technical Scope | Direction 3 Boundary Proof (Zero Overlap) |
| --- | --- | --- | --- |
| **`vllm#73613`** | `Micdiane` (`OPEN`) | `csrc/core/cuda_compat.h`, `csrc/quantization/w8a8/fp8/common.cu`, `tests/kernels/quantization/test_fp8_quant.py` — Single-pass CUDA FP8 per-token quantization & SM89+ `cvt.e4m3x2` | Direction 3 modifies **zero** CUDA quantization kernels (`csrc/quantization/**`), does not touch `common.cu` or `cuda_compat.h`, and focuses on Hybrid KV cache eviction/page geometry (`vllm#73655`) and CUDA graph metrics logging (`vllm#75277`). |
| **`vllm#73619`** | `Micdiane` (`OPEN`) | `csrc/quantization/fused_kernels/fused_silu_mul_block_quant.cu`, `tests/kernels/core/test_fused_silu_mul_block_quant.py` — Zero-`CALL.REL` PTX SiLU + `cvt.e4m3x2` block quant | Direction 3 contains **zero** SiLU-mul or blockwise FP8 quantization CUDA kernels and does not overlap with Direction 2's standalone Triton/PTX FP8 verification harness either. |
| **`vllm#73623`** | `Micdiane` (`OPEN`) | `csrc/quantization/w8a8/fp8/per_token_group_quant.cu`, `tests/kernels/quantization/test_per_token_group_quant.py` — SM89+ `cvt.e4m3x2`, packed absmax, `G=64/32` register path | Direction 3 touches **zero** group-quant CUDA kernels or FP8 scale packing paths. |
| **`vllm#55173`** | `mikekg` (`OPEN`) | `vllm/v1/attention/ops/fp8e4nv*.py`, `fp8e4nv_helper.cu`, `fp8e4nv_helper_sm75.bc`, `vllm/triton_utils/importing.py` — Portable Triton FP8 E4M3 conversions on SM80/SM86/SM75 | Direction 3 touches **zero** Triton FP8 E4M3 cast/bitcode layers or `vllm/triton_utils/`. |

---

## 2. Candidate Evaluation Matrix

| Candidate | Upstream State (`2026-12-19`) | Competing / Claimed PRs | Overlap / Crowding Assessment | Final Selection |
| --- | --- | --- | --- | --- |
| **`vllm#73655`** (`[RFC]: Attention-Only Selective Vision KV Eviction for Hybrid (GDN/Mamba + FA) Multimodal Agents`) | `OPEN`, 1 comment (`cloudgpuapp`) | **0 PRs** referencing `#73655`. Broader RFC `#58537` covers general text-span KV Context Editing and does not address Hybrid `B=1,568` geometry or FA-only vision eviction. | **Greenfield (`0` competing PRs).** Author explicitly requested: (1) Option A vs Option B physical reclamation evaluation, (2) `@cloudgpuapp` prefix-cache key isolation, (3) sanitized offset-only fixture (`B=64/128/528/1568`), and (4) dense `-inf` reference + separated accounting validation. | **PRIMARY ENTRY POINT** |
| **`vllm#75277`** (`[RFC]: Automatic calibration of the CUDA graph capture/replay threshold`) | `OPEN`, 2 comments (`yiz-liu`, `PRANAV16181`) | Core startup calibration algorithm is **already claimed** in active WIP PR **`#75279`** (`yiz-liu`, updated `2026-12-19T13:29:20Z`). | **Do NOT duplicate `#75279`'s tuner.** However, `#75277` comment #2 (`PRANAV16181`, `2026-12-19T08:24:32Z`) identified an unaddressed observability bug outside `#75279`'s file diff: `--cudagraph-metrics` (`CUDAGraphLogging`) prints stale `max_prefill_cudagraph_capture_tokens`. | **SECONDARY OBSERVABILITY NOTE ONLY** (`cudagraph_metrics_sync_note.md`) |
| **`vllm#67834`** (`[Bug]: FlexAttention fails on recent hybrid models and SM89`) | `OPEN`, 3 comments (`hclsys`, `frank-suwen`) | **All 3 sub-parts claimed/merged**: Part 2 (`576` block size) merged in **`#67859`** (`2026-11-30`); Part 3 (`99 KiB` smem OOM) claimed by open PR **`#72760`** (`Parrotools`); Part 1 (recompile limit 16 / `mask_mod`) overlapped by open PR **`#57300`** (`hyerra`). | **High duplication risk.** Every sub-bug already has a merged or active PR. | **DEPRIORITIZED** |
| **`vllm#48613`** (`[Feature]: [Batch-Invariant-Kernels] GDN_ATTN does not support batch-invariant mode`) | `OPEN`, 7 comments | **Heavily crowded**: closed predecessors `#45819`, `#49827`, plus **3 active open PRs**: **`#60033`** (`cm2435`), **`#55868`** (`quanliu1991`), **`#75532`** (`sonjbin`). | **High duplication risk.** Core recurrent arithmetic, prefix caching, and MTP verification are all actively being worked by multiple contributors. | **DEPRIORITIZED** |

---

## 3. Why `vllm#73655` + Secondary `#75277` Metrics Note Is Optimal

1. **Zero Duplication**: `vllm#73655` has zero open or merged PRs and directly asks the community for the exact design decision (Option A vs Option B), prefix-cache isolation contract, sanitized offset-only fixture, and dense `-inf` reference test harness delivered in `vllm_entry_points/`.
2. **Non-Overlapping Secondary Value on `#75277`**: Rather than touching `#75279`'s calibration loop (`cudagraph_utils.py`, `warmup.py`, `model_runner.py`), `cudagraph_metrics_sync_note.md` pinpoints why `CUDAGraphLogging` (`vllm/compilation/cuda_graph.py` + `vllm/v1/metrics/loggers.py`) logs stale limits—a distinct, additive follow-up or complementary fix.
3. **Cleanly Respects `vllm/AGENTS.md`**: Both proposals avoid polluting core files (`v1/engine/core.py`, `v1/core/sched/scheduler.py`) and introduce zero steady-state CPU/GPU synchronization.
