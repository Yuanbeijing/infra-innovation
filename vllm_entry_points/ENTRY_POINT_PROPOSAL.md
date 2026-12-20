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
| **Reclamation on Sanitized Multimodal Traces** | **`85.3%` (`B=128`) – `91.4%` (`B=64`)** on pooled `46,208` expired tokens; `>= 80%` on 22-turn dual-view & 24-turn tool-harness traces (vs **`0.0%` at `B=1,568`**). | **`100.0%`** of expired visual slots regardless of `B` (mixed text+image boundary pages also pack tightly). |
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

## 5. Falsifiable Verification Summary (Implemented Locally)

- `vllm_entry_points/fixtures/sanitized_multimodal_traces.py` reproduces `B=1568 -> 0.0%` vs `B=64 -> >=80%` (`91.4%` on RFC pooled trace) and `100.0%` Option B slot reclamation.
- `vllm_entry_points/hybrid_vision_eviction.py` verifies `< 1e-5` max absolute error against `dense_time_aware_attention_ref` for **both** Option A and Option B across:
  - Disjoint visual holes,
  - Mixed `text + image_pad` boundary pages,
  - Single-token decode and multi-token append,
  - M-RoPE rotary position preservation,
  - Last-reference `BlockPool` page release (`refcount > 1` safety),
  - Separated accounting (`masked_rows`, `fa_read_rows`, `reusable_pages`, `total_pool_pages`).
