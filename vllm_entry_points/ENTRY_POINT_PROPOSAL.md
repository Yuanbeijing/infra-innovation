# PR-Prep Design Proposal: `vllm#73655` — Attention-Only Selective Vision KV Eviction for Hybrid (GDN/Mamba + FA) Multimodal Agents

**Target Upstream Issue**: [`vllm-project/vllm#73655`](https://github.com/vllm-project/vllm/issues/73655) (`OPEN`, `0` competing PRs)  
**Secondary Related Note**: `cudagraph_metrics_sync_note.md` (for `vllm#75277` / `#75279`)  
**Prototype & Fixtures**: `vllm_entry_points/hybrid_vision_eviction.py`, `vllm_entry_points/fixtures/sanitized_multimodal_traces.py`

---

## 1. Root Cause & Architectural Need (per `vllm/AGENTS.md` Workflow)

1. **Problem**: Multi-turn multimodal agents on Hybrid architectures (e.g., `Qwen/Qwen3.8-27B-FP8`: 48 Gated DeltaNet `linear_attention` layers + 16 `full_attention` layers) retain constant-size recurrent state in GDN layers while accumulating `64`-token and `1,024`-token image-pad spans in Full-Attention (FA) KV pages.
2. **Why Existing Mechanisms Fail (`B = 1,568` Counterexample)**:
   - Client-side prompt image deletion breaks prefix hashes, triggers suffix recomputation, and degrades quality (`3.2×–7.3×` higher mean KL on `W=4..1`).
   - Naive vLLM whole-block eviction/skipping yields **`0 / 46,208 (0.0%)` reclamation** because Hybrid recurrent-state alignment inflates FA allocator `block_size` to `B = 1,568` (or `1,600` / `1,648`), which is strictly larger than every uninterrupted `64`-token or `1,024`-token image span separated by retained text.
3. **Design Constraint (`vllm/AGENTS.md` Core Files & Async Rule)**:
   - **Zero/minimal churn** in `vllm/v1/engine/core.py` and `vllm/v1/core/sched/scheduler.py`.
   - **Zero CPU/GPU synchronization** on the steady-state model execution path (no host reads of GPU tensors, no blocking `.item()` / `.nonzero()` / boolean-tensor indexing in forward execution).
   - **Bitwise untouched GDN/Mamba state** at the FA eviction instant, with **separate logical, physical storage, and 3D M-RoPE rotary coordinates** (zero K re-rotation; subsequent tokens advance via `original_token_index + mrope_delta`).

---

## 2. Minimal-Invasion vLLM V1 Placement (`AGENTS.md` Alignment)

| vLLM V1 Layer | Proposed Responsibility | Core-File Churn |
| --- | --- | --- |
| `vllm/v1/core/kv_cache_coordinator.py` / `kv_cache_interface.py` (or dedicated `HybridFAEvictionPlanner` helper) | Decouples FA KV group `block_size` (Option A) or manages observation-boundary compaction plan (Option B); tracks `protected_prefix_end`, observation groups, and refcount-safe page release via existing `BlockPool`. | **Zero** changes to `v1/engine/core.py`; **zero or thin hook** in `v1/core/sched/scheduler.py` (policy trigger only at observation boundary). |
| `vllm/v1/core/kv_cache_utils.py` (`BlockHashType` / prefix cache key builder) | Implements `@cloudgpuapp` prefix-cache key isolation: keys blocks/sequences by `(prefix_tokens, eviction_signature)` and marks post-edit blocks session-private (`shareable=False`) after the first active edit. | Isolated to KV block hash / coordinator; ordinary non-edited requests take unchanged fast path. |
| `vllm/v1/worker/gpu/block_table.py` & FA backend metadata (`vllm/v1/attention/backends/*.py`) | Option A: replaces evicted whole-page slots in worker block table with `null_block` + explicit interior block visibility mask in one initial FA backend (e.g. `FLASH_ATTN` / `TRITON_ATTN`) before page reuse. Option B: launches one async observation-boundary Triton/CUDA compaction kernel on the current stream and updates `seq_lens` + tail page release without any kernel mask changes. | Encapsulated behind `AttentionBackend` / `ModelState` hook; **zero CPU/GPU sync** in steady state. |

---

## 3. Option A vs. Option B Tradeoff Analysis (Milestone 1)

| Dimension | **Option A: Decoupled Smaller FA Pages + Interior Visibility** | **Option B: Cross-Page Physical Slot Compaction on FA Layers** |
| --- | --- | --- |
| **FA Allocator `block_size`** | Decoupled from Hybrid GDN alignment (`B_fa = 64` or `128`). | Keeps Hybrid `B = 1,568` (or `1,600/1,648`) unchanged. |
| **Reclamation on Sanitized Multimodal Traces** | **Real RFC `#73655` HF trace (`46,208` expired tok)**: `85.3%` (`B=128`, `308` pg) – `91.4%` (`B=64`, `660` pg). **Synthetic offset fixture (`sanitized_multimodal_traces.py`)**: **`87.53%`** (`B=128`, `316` pg) – **`94.32%`** (`B=64`, `681` pg) (see §5 reconciliation); `>= 82%` on 22-turn dual-view & 24-turn tool-harness traces (vs **`0.0%` at `B=1,568`**). | **`100.0%`** of expired visual slots regardless of `B` (mixed text+image boundary pages also pack tightly). |
| **FA Kernel Changes** | Requires explicit interior block/range visibility mask in at least one initial FA backend (`null_block` is **not** a portable mask across FlashAttention/FlashInfer/Triton). | **Zero FA kernel mask changes** — ordinary contiguous `seq_lens` works across all FA backends (`FLASH_ATTN`, `FLASHINFER`, `TRITON_ATTN`, `FLEX_ATTENTION`). |
| **Observation-Boundary Compute Cost** | Zero K/V data movement (metadata + `null_block` slot update only). | Lightweight async on-device compaction copy on FA layers only at observation boundaries (no CPU/GPU sync). |
| **CUDA Graph & MRV2 Compatibility** | Must guard interior-mask metadata shape for `ModelCudaGraphManager` (`v1/worker/gpu/cudagraph_utils.py`). | Fully compatible with existing MRV2 `BatchExecutionDescriptor` / `seq_lens` buffers since compacted KV is contiguous. |
| **Numerical Equivalence vs. Dense `-inf` Mask** | `< 1e-5` (exact when skipping dead pages & masking boundary pages). | `< 1e-5` (identical surviving K/V values + preserved M-RoPE coordinates). |

### Recommendation for Milestone 1
1. **Land the shared, falsifiable contract first**:
   - `@cloudgpuapp` prefix-cache key isolation (`PrefixCacheRegistry` with `(prefix_tokens, eviction_signature)`),
   - Strict observation-boundary activation & GDN state preservation,
   - Sanitized offset-only fixture (`fixtures/sanitized_multimodal_traces.py`),
   - Separated accounting (`masked_rows`, `fa_read_rows`, `reusable_pages`, `total_pool_pages`) and dense `-inf` reference test suite.
2. **Backend Execution Choice**:
   - **Option A (`B_fa = 64`)** is lowest-copy when `Hybrid` allocator decoupling is accepted in `kv_cache_coordinator` and one FA backend supports interior block masking (`TRITON_ATTN` is easiest to prototype cleanly).
   - **Option B (Compaction)** avoids touching every FA attention kernel and achieves `100%` reclamation at `B = 1,568`, making it attractive if `kv_cache_coordinator` retains unified Hybrid `block_size`. Our prototype (`hybrid_vision_eviction.py`) verifies **both** options identically against `dense_time_aware_attention_ref`.

---

## 4. Prefix-Cache Key Isolation & Preemption Contract (`@cloudgpuapp`)

Per `vllm#73655` Comment #1 (`cloudgpuapp`) and RFC §1.4:
1. **Protected Static Prefix (`[0, protected_prefix_end)`)**: System prompt, tool schemas, and ICL examples remain ordinarily hashable and shareable across requests (`eviction_signature = ("unedited",)`).
2. **Post-Edit Private Isolation**: Once a session activates its first FA-only vision eviction, its effective state `(retained GDN recurrent state, evicted FA K/V)` diverges from both an unedited full-history session and a client-trimmed session. Moreover, two sessions ending with identical tokens and identical final dead-masks can have **different GDN states** if eviction activated at different turns.
   - Therefore, post-edit blocks are keyed by `(prefix_tokens, eviction_signature)` where `eviction_signature` includes `(active_edit=True, edit_schedule_digest, session_id)` (marking edited suffixes non-shareable across distinct sessions).
3. **Last-Reference Physical Release**: Shared static prefix pages (`refcount > 1`) are **never** returned to `BlockPool.reusable_pages` until `refcount` drops to `0`.

---

## 5. Falsifiable Verification Summary (Local CPU + Standalone RTX 4090 GPU POC)

### 5.1 Local CPU Prototype & Reclamation Reconciliation (`85.3%/91.4%` vs `87.53%/94.32%`)

- **`vllm_entry_points/fixtures/sanitized_multimodal_traces.py`** matches the RFC `#73655` expired span multiset (`18×64 + 44×1,024 = 46,208`), `B=1,568 -> 0.0%`, `B=528 -> 42` pages (`47.99%` vs RFC `48.0%`), and `Option B -> 100.0%`. However, it intentionally differs from the **real HF trace** at `B=64` and `B=128` due to periodic alignment in its synthetic text strides (`1,424 ≡ 16 mod 64/128` for turns `0..17`, `1,312 ≡ 32 mod 64/128` for turns `18..43`):
  - **`B=128`**: Real RFC `#73655` = `308` pages (`44×7`, `39,424/46,208 = 85.3%`); Synthetic fixture = **`316` pages** (`40,448/46,208 = 87.5346%`, **`+8` pages** from `8/44` aligned `1,024`-tok starts).
  - **`B=64`**: Real RFC `#73655` = `660` pages (`44×15`, `42,240/46,208 = 91.4%`); Synthetic fixture = **`681` pages** (`43,584/46,208 = 94.3213%`, **`+21` pages**: `4/18` aligned `64`-tok starts + `17/44` aligned `1,024`-tok starts).
  - `dual_view_robotics_22t` (`19,584` expired): `B=64 -> 89.54%`, `B=128 -> 83.01%`, `B=1,568 -> 0.0%`.
  - `tool_harness_icl_24t` (`21,760` expired): `B=64 -> 94.12%`, `B=128 -> 82.35%`, `B=1,568 -> 0.0%`.
- `vllm_entry_points/hybrid_vision_eviction.py` verifies `< 1e-5` max absolute error against `dense_time_aware_attention_ref` for **both** Option A and Option B across:
  - Disjoint visual holes,
  - Mixed `text + image_pad` boundary pages,
  - Single-token decode and multi-token append,
  - M-RoPE rotary position preservation,
  - Last-reference `BlockPool` page release (`refcount > 1` safety),
  - Separated accounting (`masked_rows`, `fa_read_rows`, `reusable_pages`, `total_pool_pages`).

### 5.2 Standalone RTX 4090 Triton + PyTorch POC Summary (Non-Official Perf Disclaimer)

> **Disclaimer**: Measured on a standalone **RTX 4090 (SM89)** using **Python `3.12.13` / PyTorch `2.8.0+cu128` / Triton `3.4.0`** (`infra-ideas/hybrid_kv_gpu/REPORT.md`). These are standalone POC kernel results, **NOT** upstream vLLM Python `3.13.13+` serving claims.

- **Correctness, Zero-Sync & CUDA Graphs**:
  - `fp32`/`bf16`/`fp16` parity vs dense FP32 `-inf` reference: `<= 1.49e-8` (`fp32`), `<= 1.20e-4` (`bf16`), `<= 1.50e-5` (`fp16`), zero NaN/Inf (including `6/8` all-dead split-K slices).
  - Bitwise `torch.equal` preservation on surviving `K` (zero K re-rotation), 3D M-RoPE `(t, h, w)`, logical token positions, and GDN state; `refcount 2 -> 1 -> 0` last-reference release verified on GPU.
  - Both Option A and Option B pass `torch.cuda.set_sync_debug_mode("error")` (negative control `.item()` caught) and end-to-end `torch.cuda.CUDAGraph()` capture/replay (`0.0` max diff vs eager).
- **Pooled RFC Geometry (`L=65,376`, `19,168` surviving, `16` FA layers, `bf16`, `H_q=32, H_kv=4, D=128`, CUDA-Graph-timed)**:
  - Baseline / Whole-Block (`B=1,568`): `2,058.0 MiB` (`0` freed), `388.8 µs/layer` decode.
  - Option A (`B_fa=64`): `682.0 MiB` (`-66.9%` total KV, `94.32%` of expired freed, **`1.1228 MiB`** 16-layer metadata, `0` scratch), `190.5 µs/layer` (`bn=32`) / `150.5 µs/layer` (`bn=64`).
  - Option B (`B=1,568`, compacted): `637.0 MiB` retained (`-69.0%` total KV, `100.0%` expired slots freed, `0` masked rows, `+128.0 MiB` 1-layer reusable staging scratch -> `765.0 MiB` peak), **`115.7 µs/layer` decode (`3.36×` faster vs baseline)**; real 16-layer staging compaction = `2.327 ms` (`147.1 µs/layer` single-layer; `ping_pong` = `55.9 µs/layer`).
  - Measured break-even: **`2.0` decode steps** (`staging`) / **`0.7` steps** (`ping_pong`) vs Option A `B=64 bn=32`, or **`4.2` / `1.6` steps** vs `bn=64` (expected `~6–13` steps on a `~3×` faster tuned FlashDecoding kernel).
- **Option A Production Caveat (`Freed_ring_ptr` Backpressure)**: The POC device freelist ring uses `slot % RING_CAP` without producer/consumer backpressure; an upstream vLLM implementation must drain/size the ring atomically between scheduler steps (or bound concurrent evictions per drain cycle) to prevent wraparound overwrite.
