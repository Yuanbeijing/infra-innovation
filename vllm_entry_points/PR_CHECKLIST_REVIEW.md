# vLLM PR Checklist Review (`vllm#73655` Proposal + `vllm#75277` Metrics Sync Note)

Audited against:
- `upstream-prs/vllm/AGENTS.md`
- `.agents/skills/pr-checklist/SKILL.md` (fetched via read-only `gh api repos/vllm-project/vllm/contents/.agents/skills/pr-checklist/SKILL.md`)
- `upstream-prs/vllm/tests/AGENTS.md`
- `.buildkite/test_areas/{attention,engine,models_multimodal,compile}.yaml` (fetched via read-only `gh api`)

---

## 1. Contribution Policy & Non-Duplication Gate (`vllm/AGENTS.md`)

| Policy Rule | Status | Audit Evidence |
| --- | --- | --- |
| **No duplicates** | **PASS** | `NON_DUPLICATION_MATRIX.md` + `snapshots/exclusion_and_related_prs.json` confirm `0` PRs reference `vllm#73655`, zero overlap with `#73613`, `#73619`, `#73623`, `#55173`, and explicit avoidance of `#75279`'s tuner, `#67834` (`#67859`/`#72760`/`#57300`), and `#48613` (`#60033`/`#55868`/`#75532`). |
| **No busywork** | **PASS** | `vllm#73655` addresses a concrete `0% -> 91.4% / 100%` KV reclamation failure on Hybrid multimodal agents; `#75277` note addresses a user-facing `--cudagraph-metrics` misattribution bug (`#75277` Comment #2). |
| **Fail closed** | **PASS** | Prototype/proposal explicitly rejects unsupported backends, speculative decoding, stateless suffix reuse, and unsafe cross-session prefix sharing for edited sequences in Milestone 1. |
| **Human accountability** | **PASS (Prep Stage)** | No external PRs/branches/comments were opened or pushed; all artifacts live locally in `infra-innovation/vllm_entry_points/` for human review. |

---

## 2. Design Fit (`pr-checklist` §1.1 – §1.6)

| Check | Requirement | Assessment & Action |
| --- | --- | --- |
| **§1.1 Impact on Core Components** | Minimize or eliminate changes in `v1/engine/core.py`, `v1/core/sched/scheduler.py`, `v1/worker/gpu/model_runner.py`. | **PASS.** `ENTRY_POINT_PROPOSAL.md` encapsulates Option A/B planning in a standalone `HybridFAEvictionPlanner` + `PrefixCacheRegistry` helper and FA attention backend metadata, leaving `v1/engine/core.py` untouched. |
| **§1.2 Replication** | Reuse existing `BlockPool` refcounting & prefix-cache hashing contracts. | **PASS.** Prototype models explicit `BlockPool` last-reference release (`refcount == 0`) and `(prefix_tokens, eviction_signature)` hashing rather than inventing a separate memory allocator. |
| **§1.3 Complexity** | Keep diff focused; justify any new config/flag; avoid unnecessary abstractions. | **PASS (Scoped to M1).** Milestone 1 uses one opt-in policy descriptor (`hybrid_fa_only_vision_fifo`) compatible with `#58537`'s `kv_edit` naming rather than proliferating flags. |
| **§1.4 Correctness & Compatibility** | Trace all affected paths (decode, multi-token append, mixed text+image pages, concurrent shared-prefix requests). | **PASS.** Verified `< 1e-5` equivalence against `dense_time_aware_attention_ref` across all four scenarios + M-RoPE index preservation + GDN state invariance. |
| **§1.5 Tradeoffs & Steady-State Sync** | Zero CPU/GPU synchronization on steady-state execution (`VLLM_GPU_SYNC_CHECK=error`). | **PASS.** Proposal enforces zero host reads of GPU tensors during decode/prefill; `#75277` metrics sync runs once at startup after `capture()` finishes. |
| **§1.6 Model Runner V1 Deprecation** | Target MRV2 (`vllm/v1/worker/gpu/`) for GPU model-runner work. | **PASS.** Both `ENTRY_POINT_PROPOSAL.md` and `cudagraph_metrics_sync_note.md` target MRV2 (`vllm/v1/worker/gpu/block_table.py`, `cudagraph_utils.py`). |

---

## 3. Testing, Validation & `tests/AGENTS.md` Audit (`pr-checklist` §2.1 – §2.3)

| Check | Requirement | Assessment & Local Verification |
| --- | --- | --- |
| **`tests/AGENTS.md`: Real objects, no fragile mocks** | Construct real planner, block pool, and registry objects; avoid `SimpleNamespace` / `MagicMock` coupled to internals. | **PASS.** All tests in `tests/vllm_entry_points/` exercise real `OptionAPagedFAPlanner`, `OptionBCompactionFAPlanner`, `BlockPool`, `PrefixCacheRegistry`, and `dense_time_aware_attention_ref`. |
| **`tests/AGENTS.md`: Tight tolerances & deterministic** | Exact equality where exact (`0%` vs `>=80%` vs `100%`, prefix cache hits/misses), tight `< 1e-5` tolerance vs dense `-inf` reference; deterministic seeded inputs. | **PASS.** Deterministic LCG / seeded test vectors; `< 1e-5` max abs diff asserted across both pure-Python and PyTorch paths. |
| **`tests/AGENTS.md`: Show failure before fix** | Demonstrate the `B=1,568` `0%` whole-block reclamation failure on sanitized traces alongside Option A (`>=80%`) and Option B (`100%`) fixes. | **PASS.** `test_hybrid_vision_eviction.py` explicitly asserts `B=1568 -> 0.0%` baseline failure before asserting Option A/B reclamation. |
| **`pr-checklist` §2.3: Buildkite `.buildkite/test_areas/*.yaml` Mapping** | Ensure upstream PR tests map to active Buildkite steps & `source_file_dependencies`, using `>-` multi-line commands. | **Mapped Steps for Upstream PR**:<br>- `attention.yaml`: `v1-attention-h100-mi300` / `v1-attention-b200` (`source_file_dependencies`: `vllm/v1/attention`, `tests/v1/attention`)<br>- `engine.yaml`: `e2e-core-1-gpu`, `e2e-core-large-memory` (`vllm/v1/`, `tests/v1/e2e/general/`), `v1-e2e-hybrid-chunked-prefill-b200` (`vllm/v1/core/`, `vllm/v1/attention/backends/utils.py`)<br>- `models_multimodal.yaml`: `multi-modal-processor-cpu` & `multi-modal-accuracy-eval-small-models` (`vllm/multimodal/`, `vllm/v1/core/`)<br>- `compile.yaml` (for `#75277` metrics sync): `fusion-and-compile-unit-tests-2xb200` / `engine.yaml` (`vllm/compilation/`, `tests/v1/worker/`) |

---

## 4. Code Quality, Style & PR Contents (`pr-checklist` §3 & §4)

| Check | Requirement | Assessment |
| --- | --- | --- |
| **§3.1 Comments & Docstrings** | Concise comments/docstrings; 88-char line awareness; no dev-history chatter in code. | **PASS.** Prototype modules are clean, concise, and free of OSS-copied snippets (`Integrity mode: demo`). |
| **§3.2 Docs** | Document user-visible `kv_edit` / `hybrid_fa_only_vision_fifo` policy & `--cudagraph-metrics` behavior in same PR. | **NOTED.** Required before opening upstream PR. |
| **§4.1–4.2 Motivation & Root Cause** | Open with Motivation / Root-Cause Analysis, Modifications, Result, and Details. | **PASS.** Captured in `ENTRY_POINT_PROPOSAL.md` and `cudagraph_metrics_sync_note.md`. |
| **§4.3 Python 3.12 Performance-Claim Disclosure** | *"Results measured on Python 3.12 or older, 3.13 before 3.13.13, or 3.14 before 3.14.4 do not support performance claims."* | **DISCLOSED EXPLICITLY.** Local ThinkBook runs `Python 3.12.3` and remote `yuan-ms-7a94` (RTX 4090 SM89) runs `Python 3.12.13` (`PyTorch 2.8.0+cu128`). Accordingly, **no throughput/latency performance claims are made**; all local/remote checks validate functional semantics, block-geometry reclamation bounds, prefix-cache isolation, and `< 1e-5` numerical equivalence. Upstream PR benchmarks must be collected on `Python 3.13.13+` or `3.14.4+`. |
