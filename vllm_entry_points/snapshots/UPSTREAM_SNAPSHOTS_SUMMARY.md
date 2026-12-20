# Upstream `gh api` Read-Only Snapshots Summary

- **Snapshot Timestamp (UTC)**: `2026-12-19T14:55:11Z`
- **Collection Method**: Strictly read-only `gh api` `GET` queries against `repos/vllm-project/vllm/issues/<n>`, `repos/vllm-project/vllm/issues/<n>/comments`, `repos/vllm-project/vllm/pulls/<n>`, `repos/vllm-project/vllm/pulls/<n>/files`, and `search/issues`. Zero GitHub state mutations occurred.

---

## 1. Primary & Candidate Upstream Issues

### 1.1 `vllm#73655` — **PRIMARY SELECTED ENTRY POINT**
- **URL**: https://github.com/vllm-project/vllm/issues/73655
- **Snapshot File**: `vllm_entry_points/snapshots/vllm_73655.json`
- **Title**: `[RFC]: Attention-Only Selective Vision KV Eviction for Hybrid (GDN/Mamba + FA) Multimodal Agents`
- **State**: `OPEN` | **Author**: `chenchaoxu7575` | **Labels**: `multi-modality`
- **Created**: `2026-12-11T13:11:43Z` | **Updated**: `2026-12-11T19:06:47Z` | **Comments**: `1`
- **Core Problem & Evidence**:
  - Multi-turn multimodal agents on Hybrid GDN + Full-Attention (FA) models (e.g., `Qwen/Qwen3.8-27B-FP8`: 48 Gated DeltaNet layers + 16 FA layers) keep constant recurrent state in GDN layers while visual tokens accumulate in the 16 FA layers.
  - Keeping GDN states bitwise untouched at the edit instant while evicting expired visual KV only in FA layers achieves `0.00137` nats mean KL at `W=4` (`255/255` tool top-1 agreement) vs `3.2x–7.3x` higher drift for client-side image deletion + recompute.
  - **Critical vLLM Gap**: Under Hybrid aligned page size `B = 1,568`, real traces with `64`-token and `1,024`-token image-pad spans separated by text yield **`0 / 46,208 (0.0%)` whole-block reclamation**, compared to `48.0%` at `B=528`, `85.3%` at `B=128`, and `91.4%` at `B=64`.
- **Comment Summary**:
  - Comment #1 (`cloudgpuapp`, `2026-12-11T19:06:47Z`): Endorses Milestone 1 decoupling of FA sub-block granularity (`B=64` or `128`) from Hybrid GDN alignment and explicitly recommends **prefix-cache key isolation** (marking post-edit sequences non-shareable or keying FA block hashes on `(eviction_mask_id, block_tokens)`) to prevent mismatched GDN vs. FA state collisions.
- **Competing PRs**: GitHub PR search (`repo:vllm-project/vllm 73655 type:pr`) returned **`0` PRs**.

### 1.2 `vllm#75277` — **SECONDARY OBSERVABILITY NOTE ONLY**
- **URL**: https://github.com/vllm-project/vllm/issues/75277
- **Snapshot File**: `vllm_entry_points/snapshots/vllm_75277.json`
- **Title**: `[RFC]: Automatic calibration of the CUDA graph capture/replay threshold`
- **State**: `OPEN` | **Author**: `yiz-liu` | **Created**: `2026-12-17T13:48:01Z` | **Updated**: `2026-12-19T08:24:32Z` | **Comments**: `2`
- **Core Problem**: Startup calibration of piecewise CUDA graph replay-to-eager crossover via 3 probes (`A/4`, `A/2`, `A`) measuring host submission `H(n)` vs device replay span `W(n)` (`g(n) = H(n) - 1.05 W(n)`).
- **Comment Summary**:
  - Comment #1 (`yiz-liu`, `2026-12-17T13:58:49Z`): Requests A/B runs on `4x B300` and `L4` against prototype WIP PR `#75279`.
  - Comment #2 (`PRANAV16181`, `2026-12-19T08:24:32Z`): Reports L4 (SM89) A/B on `Qwen3.5-4B` (`d5fc57aebf`) where tuner drops piecewise graphs down to `1` token (`+3.7%` KV tokens), and surfaces an **unfixed observability bug**: `--cudagraph-metrics` continues printing `PIECEWISE prefill graphs up to 512 tokens` and blames eager steps on stale `max_prefill_cudagraph_capture_tokens=512` because `CUDAGraphLogging` in `cuda_graph.py` reads config at init and is never updated after worker calibration trims the grid.
- **Competing PR**: Core tuner already actively implemented in WIP PR `#75279` (`yiz-liu`, updated `2026-12-19T13:29:20Z`).

### 1.3 `vllm#67834` — **DEPRIORITIZED (CLAIMED / MERGED)**
- **URL**: https://github.com/vllm-project/vllm/issues/67834
- **Snapshot File**: `vllm_entry_points/snapshots/vllm_67834.json`
- **Title**: `[Bug]: FlexAttention fails on recent hybrid models and SM89 (recompile limit, 576 block size, shared memory)`
- **State**: `OPEN` | **Author**: `hokwangchoi` | **Labels**: `quantization`
- **Created**: `2026-11-16T02:58:22Z` | **Updated**: `2026-11-16T07:36:09Z` | **Comments**: `3`
- **Comment Summary**:
  - Comment #1 (`hclsys`, `2026-11-16T03:04:50Z`): Confirms Part 3 (`299008 B` required vs `101376 B` `99 KiB` hardware smem limit) also hits GB10 (`sm_121`).
  - Comments #2 & #3 (`frank-suwen`, `2026-11-16T06:08:40Z`, `07:36:09Z`): Notes PR `#67859` fixes Part 2 (`576` non-pow2 block size) and pauses duplicate work.
- **Competing PRs**: Part 2 merged in `#67859` (`2026-11-30T15:38:29Z`); Part 3 covered by open PR `#72760`; Part 1 covered/overlapped by open PR `#57300`.

### 1.4 `vllm#48613` — **DEPRIORITIZED (CROWDED BY 3 ACTIVE PRS)**
- **URL**: https://github.com/vllm-project/vllm/issues/48613
- **Snapshot File**: `vllm_entry_points/snapshots/vllm_48613.json`
- **Title**: `[Feature]: [Batch-Invariant-Kernels] GDN_ATTN does not support batch-invariant mode for Qwen3.5/Qwen3.6 GDN models`
- **State**: `OPEN` | **Author**: `cm2435` | **Labels**: `feature request`, `batch-invariance`
- **Created**: `2026-07-14T13:25:22Z` | **Updated**: `2026-11-02T21:30:16Z` | **Comments**: `7`
- **Comment Summary**:
  - Comments #1–#6 (`cm2435`, `yewentao256`, `2026-07-14` to `2026-07-25`): Shows `GDNAttentionBackend.supports_batch_invariance() -> True` alone fails `bs=1` vs `bs=N` bitwise checks due to mixed decode+prefill routing divergence; traces follow-on work through `#45819` and `#49827`.
  - Comment #7 (`o2moses`, `2026-09-16T16:01:13Z`): Reproduces `RuntimeError: VLLM batch_invariant mode is not supported for GDN_ATTN` on DGX Spark / GB10 (`sm_121`) with `Qwen3.5-9B`.
- **Competing PRs**: Three active open PRs (`#60033`, `#55868`, `#75532`) plus closed predecessors `#45819`, `#49827`.

---

## 2. Exclusion List & Related PRs (`exclusion_and_related_prs.json`)

| PR / Issue | State | Author | Created (UTC) | Updated (UTC) | Scope Summary |
| --- | --- | --- | --- | --- | --- |
| `#73613` | `OPEN` PR | `Micdiane` | `2026-12-11T09:30:50Z` | `2026-12-11T09:47:58Z` | Single-pass FP8 per-token quant & SM89+ `cvt.e4m3x2` (`csrc/quantization/w8a8/fp8/common.cu`) — **EXCLUDED** |
| `#73619` | `OPEN` PR | `Micdiane` | `2026-12-11T09:47:18Z` | `2026-12-11T09:49:05Z` | Optimize `silu_and_mul_per_block_quant` with zero-`CALL.REL` PTX SiLU & `cvt.e4m3x2` — **EXCLUDED** |
| `#73623` | `OPEN` PR | `Micdiane` | `2026-12-11T10:00:08Z` | `2026-12-11T10:00:53Z` | Optimize `per_token_group_quant` with SM89+ `cvt.e4m3x2` & packed absmax — **EXCLUDED** |
| `#55173` | `OPEN` PR | `mikekg` | `2026-09-03T16:09:19Z` | `2026-12-17T10:56:57Z` | Portable Triton FP8 E4M3 conversions (`vllm/v1/attention/ops/fp8e4nv*.py`) — **EXCLUDED** |
| `#75279` | `OPEN` PR (WIP) | `yiz-liu` | `2026-12-17T13:51:14Z` | `2026-12-19T13:29:20Z` | Calibrate piecewise CUDA graph replay threshold at startup (implements `#75277`) |
| `#67859` | `MERGED` PR | `ldkhang1201` | `2026-11-16T06:17:47Z` | `2026-11-30T15:38:29Z` | FlexAttention on hybrid models with large KV blocks (`#67834` Part 2) |
| `#72760` | `OPEN` PR | `Parrotools` | `2026-12-08T10:13:47Z` | `2026-12-08T12:22:00Z` | Bound FlexAttention direct-build `BLOCK_M` on low-smem GPUs (`#67834` Part 3) |
| `#57300` | `OPEN` PR | `hyerra` | `2026-09-17T05:49:07Z` | `2026-12-16T04:59:48Z` | Keep `mask_mod` stable across sliding window layers (`#67834` Part 1 area) |
| `#60033` | `OPEN` PR (WIP) | `cm2435` | `2026-10-05T09:11:55Z` | `2026-12-07T01:04:05Z` | Share recurrent arithmetic for Qwen GDN batch invariance (`#48613`) |
| `#55868` | `OPEN` PR (WIP) | `quanliu1991` | `2026-09-08T09:21:29Z` | `2026-12-08T10:11:05Z` | Enable GDN batch-invariant prefix caching (`#48613`) |
| `#75532` | `OPEN` PR | `sonjbin` | `2026-12-18T08:43:08Z` | `2026-12-18T09:36:41Z` | Enable batch-invariant greedy MTP verification for Qwen GDN on CUDA (`#48613`) |
| `#58537` | `OPEN` RFC | `yxkyong` | `2026-09-24T10:06:59Z` | `2026-12-11T13:11:56Z` | KV Context Editing — Relaxed Prefix Alignment (general text spans; notes Hybrid `B=1568` gap) |
| `#45819` | `CLOSED` PR | `yuvalluria` | `2026-06-16T12:59:48Z` | `2026-12-09T17:34:51Z` | Unmerged predecessor for `GDN_ATTN` batch invariance |
| `#49827` | `CLOSED` PR | `cm2435` | `2026-07-25T20:24:36Z` | `2026-10-13T21:51:40Z` | Unmerged predecessor for mixed decode+prefill Qwen GDN BIC |
