"""Clean reference prototype for vLLM #73655:
Attention-Only Selective Vision KV Eviction for Hybrid (GDN/Mamba + FA) Agents.

Dual-backend implementation:
- Pure Python stdlib path (runs on CPU-only hosts without PyTorch).
- Optional PyTorch tensor path (imported lazily when torch.Tensor inputs are used).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

NULL_BLOCK_ID = -1


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch") and hasattr(obj, "dtype")


def _to_2d_py(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[float(x) for x in r] for r in rows]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True)
class AccountingMetrics:
    """Separated FA KV accounting metrics per RFC #73655 §4.2."""

    masked_rows: int
    fa_read_rows: int
    reusable_pages: int
    total_pool_pages: int
    evicted_logical_rows: int
    surviving_rows: int
    logical_seq_len: int


class BlockPool:
    """Physical KV page pool with strict last-reference release."""

    def __init__(self, total_pages: int) -> None:
        if total_pages <= 0:
            raise ValueError("total_pages must be positive")
        self.total_pages = int(total_pages)
        self._free_pages: list[int] = list(range(total_pages - 1, -1, -1))
        self._refcounts: dict[int, int] = {i: 0 for i in range(total_pages)}

    @property
    def reusable_pages(self) -> int:
        return len(self._free_pages)

    @property
    def in_use_pages(self) -> int:
        return self.total_pages - len(self._free_pages)

    def refcount(self, page_id: int) -> int:
        return self._refcounts.get(page_id, 0)

    def allocate(self) -> int:
        if not self._free_pages:
            raise RuntimeError("BlockPool exhausted: no reusable pages available")
        pid = self._free_pages.pop()
        self._refcounts[pid] = 1
        return pid

    def incref(self, page_id: int) -> None:
        if page_id == NULL_BLOCK_ID:
            return
        if self._refcounts.get(page_id, 0) <= 0:
            raise ValueError(f"Cannot incref unallocated page {page_id}")
        self._refcounts[page_id] += 1

    def decref_and_maybe_free(self, page_id: int) -> bool:
        if page_id == NULL_BLOCK_ID:
            return False
        rc = self._refcounts.get(page_id, 0)
        if rc <= 0:
            raise ValueError(f"Double free or unallocated page {page_id}")
        rc -= 1
        self._refcounts[page_id] = rc
        if rc == 0:
            self._free_pages.append(page_id)
            return True
        return False


def _attention_with_positions_py(
    q: list[list[float]],
    k: list[list[float]],
    v: list[list[float]],
    dead_mask: Sequence[bool],
    k_positions: Sequence[int],
    q_positions: Sequence[int],
    causal: bool = True,
) -> list[list[float]]:
    if not q:
        return []
    head_dim = len(q[0])
    scale = 1.0 / math.sqrt(head_dim)
    outputs: list[list[float]] = []

    for qi, q_vec in enumerate(q):
        q_pos = q_positions[qi]
        logits: list[float] = []
        valid_indices: list[int] = []
        for ki, k_vec in enumerate(k):
            if dead_mask[ki]:
                logits.append(-math.inf)
                continue
            if causal and k_positions[ki] > q_pos:
                logits.append(-math.inf)
                continue
            logits.append(_dot(q_vec, k_vec) * scale)
            valid_indices.append(ki)

        if not valid_indices:
            outputs.append([0.0] * head_dim)
            continue

        max_logit = max(logits[i] for i in valid_indices)
        exps = [0.0] * len(k)
        denom = 0.0
        for i in valid_indices:
            w = math.exp(logits[i] - max_logit)
            exps[i] = w
            denom += w

        out_vec = [0.0] * head_dim
        if denom > 0.0:
            inv = 1.0 / denom
            for i in valid_indices:
                prob = exps[i] * inv
                v_row = v[i]
                for d in range(head_dim):
                    out_vec[d] += prob * v_row[d]
        outputs.append(out_vec)

    return outputs


def _attention_with_positions_torch(
    q: Any,
    k: Any,
    v: Any,
    dead_mask: Sequence[bool],
    k_positions: Sequence[int],
    q_positions: Sequence[int],
    causal: bool = True,
) -> Any:
    import torch

    orig_dtype = q.dtype
    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)

    if qf.shape[0] == 0:
        return q.new_empty(qf.shape)
    if kf.shape[0] == 0:
        return torch.zeros_like(q)

    head_dim = qf.shape[-1]
    scores = (qf @ kf.transpose(-1, -2)) / math.sqrt(head_dim)

    dead_t = torch.tensor(list(dead_mask), dtype=torch.bool, device=q.device)
    invalid = dead_t.unsqueeze(0).expand(qf.shape[0], kf.shape[0])
    if causal:
        q_pos_t = torch.tensor(list(q_positions), dtype=torch.long, device=q.device)
        k_pos_t = torch.tensor(list(k_positions), dtype=torch.long, device=q.device)
        invalid = invalid | (k_pos_t.unsqueeze(0) > q_pos_t.unsqueeze(1))

    scores = scores.masked_fill(invalid, float("-inf"))
    all_masked = invalid.all(dim=-1, keepdim=True)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(all_masked, torch.zeros_like(probs), probs)
    out = probs @ vf
    return out.to(orig_dtype)


def dense_time_aware_attention_ref(
    q: Any,
    k: Any,
    v: Any,
    dead_mask: Sequence[bool],
    *,
    causal: bool = True,
    q_positions: Sequence[int] | None = None,
) -> Any:
    """Ground-truth dense attention with -inf masking on dead_mask & future keys."""
    if _is_torch_tensor(q):
        l_q = q.shape[0]
        l_kv = k.shape[0]
        if len(dead_mask) != l_kv:
            raise ValueError("dead_mask length must match k sequence length")
        k_pos = list(range(l_kv))
        q_pos = (
            list(q_positions)
            if q_positions is not None
            else list(range(l_kv - l_q, l_kv))
        )
        return _attention_with_positions_torch(
            q, k, v, dead_mask, k_pos, q_pos, causal=causal
        )

    q_py = _to_2d_py(q)
    k_py = _to_2d_py(k)
    v_py = _to_2d_py(v)
    l_q = len(q_py)
    l_kv = len(k_py)
    if len(dead_mask) != l_kv:
        raise ValueError("dead_mask length must match k sequence length")
    k_pos = list(range(l_kv))
    q_pos = (
        list(q_positions)
        if q_positions is not None
        else list(range(l_kv - l_q, l_kv))
    )
    return _attention_with_positions_py(
        q_py, k_py, v_py, dead_mask, k_pos, q_pos, causal=causal
    )


@dataclass
class _OptionASeqState:
    page_table: list[int] = field(default_factory=list)
    span_kinds: list[str] = field(default_factory=list)
    obs_group_ids: list[int | None] = field(default_factory=list)
    dead_mask: list[bool] = field(default_factory=list)
    rotary_positions: list[int] = field(default_factory=list)
    gdn_state_epoch: int = 0
    gdn_state_digest: str = "gdn_init"
    active_edits: int = 0


class OptionAPagedFAPlanner:
    """Option A: Decoupled smaller FA pages + interior block visibility + BlockPool release."""

    def __init__(self, pool: BlockPool, block_size: int = 64) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.pool = pool
        self.block_size = int(block_size)
        self._page_k: dict[int, Any] = {}
        self._page_v: dict[int, Any] = {}
        self._seqs: dict[str, _OptionASeqState] = {}
        self._use_torch: bool | None = None

    def init_sequence(self, seq_id: str, gdn_state_digest: str = "gdn_init") -> None:
        if seq_id in self._seqs:
            raise ValueError(f"Sequence {seq_id!r} already exists")
        self._seqs[seq_id] = _OptionASeqState(gdn_state_digest=gdn_state_digest)

    def get_sequence_state(self, seq_id: str) -> _OptionASeqState:
        return self._seqs[seq_id]

    def append_tokens(
        self,
        seq_id: str,
        k_rows: Any,
        v_rows: Any,
        span_kinds: Sequence[str],
        obs_group_ids: Sequence[int | None] | None = None,
        rotary_positions: Sequence[int] | None = None,
    ) -> None:
        seq = self._seqs[seq_id]
        is_t = _is_torch_tensor(k_rows)
        if self._use_torch is None:
            self._use_torch = is_t
        elif self._use_torch != is_t:
            raise TypeError("Cannot mix torch.Tensor and pure-Python rows in one planner")

        n_tok = k_rows.shape[0] if is_t else len(k_rows)
        if len(span_kinds) != n_tok:
            raise ValueError("span_kinds length mismatch")
        if obs_group_ids is None:
            obs_group_ids = [None] * n_tok
        if rotary_positions is None:
            base = len(seq.rotary_positions)
            rotary_positions = list(range(base, base + n_tok))

        for i in range(n_tok):
            logical_idx = len(seq.dead_mask)
            page_idx, slot_idx = divmod(logical_idx, self.block_size)
            if slot_idx == 0:
                pid = self.pool.allocate()
                seq.page_table.append(pid)
                if is_t:
                    head_dim = k_rows.shape[-1]
                    self._page_k[pid] = k_rows.new_zeros((self.block_size, head_dim))
                    self._page_v[pid] = v_rows.new_zeros((self.block_size, head_dim))
                else:
                    head_dim = len(k_rows[0])
                    self._page_k[pid] = [[0.0] * head_dim for _ in range(self.block_size)]
                    self._page_v[pid] = [[0.0] * head_dim for _ in range(self.block_size)]
            else:
                pid = seq.page_table[page_idx]
                if pid == NULL_BLOCK_ID:
                    raise RuntimeError("Cannot append into a released NULL_BLOCK_ID page")

            if is_t:
                self._page_k[pid][slot_idx] = k_rows[i]
                self._page_v[pid][slot_idx] = v_rows[i]
            else:
                self._page_k[pid][slot_idx] = [float(x) for x in k_rows[i]]
                self._page_v[pid][slot_idx] = [float(x) for x in v_rows[i]]

            seq.span_kinds.append(span_kinds[i])
            seq.obs_group_ids.append(obs_group_ids[i])
            seq.dead_mask.append(False)
            seq.rotary_positions.append(int(rotary_positions[i]))

    def share_prefix_pages(
        self, src_seq_id: str, dst_seq_id: str, num_prefix_pages: int
    ) -> None:
        """Clone prefix page references into a concurrent sequence (increments refcounts)."""
        src = self._seqs[src_seq_id]
        if dst_seq_id in self._seqs:
            raise ValueError(f"Sequence {dst_seq_id!r} already exists")
        prefix_tokens = num_prefix_pages * self.block_size
        if prefix_tokens > len(src.dead_mask):
            raise ValueError("num_prefix_pages exceeds source sequence length")
        dst = _OptionASeqState(gdn_state_digest=src.gdn_state_digest)
        for p in range(num_prefix_pages):
            pid = src.page_table[p]
            self.pool.incref(pid)
            dst.page_table.append(pid)
        dst.span_kinds = list(src.span_kinds[:prefix_tokens])
        dst.obs_group_ids = list(src.obs_group_ids[:prefix_tokens])
        dst.dead_mask = list(src.dead_mask[:prefix_tokens])
        dst.rotary_positions = list(src.rotary_positions[:prefix_tokens])
        self._seqs[dst_seq_id] = dst

    def evict_expired_observations(
        self,
        seq_id: str,
        *,
        keep_recent_observations: int,
        protected_prefix_end: int = 0,
    ) -> dict[str, int]:
        """Evict expired image_pad tokens on FA pages while keeping GDN state untouched."""
        seq = self._seqs[seq_id]
        obs_ids = [o for o in seq.obs_group_ids if o is not None]
        if not obs_ids:
            return {"newly_masked": 0, "pages_unmapped": 0, "pages_freed": 0}
        max_obs = max(obs_ids)
        cutoff_obs = max_obs - keep_recent_observations + 1

        newly_masked = 0
        for t in range(protected_prefix_end, len(seq.dead_mask)):
            if (
                not seq.dead_mask[t]
                and seq.span_kinds[t] == "image_pad"
                and seq.obs_group_ids[t] is not None
                and seq.obs_group_ids[t] < cutoff_obs
            ):
                seq.dead_mask[t] = True
                newly_masked += 1

        if newly_masked > 0:
            seq.active_edits += 1

        pages_unmapped = 0
        pages_freed = 0
        total_len = len(seq.dead_mask)
        for p, pid in enumerate(seq.page_table):
            if pid == NULL_BLOCK_ID:
                continue
            start = p * self.block_size
            end = min((p + 1) * self.block_size, total_len)
            # Only release full pages whose every token is dead (tail partial page
            # may still receive subsequent appends).
            if end - start == self.block_size and all(
                seq.dead_mask[t] for t in range(start, end)
            ):
                seq.page_table[p] = NULL_BLOCK_ID
                pages_unmapped += 1
                if self.pool.decref_and_maybe_free(pid):
                    self._page_k.pop(pid, None)
                    self._page_v.pop(pid, None)
                    pages_freed += 1

        return {
            "newly_masked": newly_masked,
            "pages_unmapped": pages_unmapped,
            "pages_freed": pages_freed,
        }

    def attend(
        self,
        seq_id: str,
        q: Any,
        *,
        causal: bool = True,
        q_positions: Sequence[int] | None = None,
    ) -> tuple[Any, AccountingMetrics]:
        seq = self._seqs[seq_id]
        total_len = len(seq.dead_mask)
        is_t = _is_torch_tensor(q)

        active_k_chunks: list[Any] = []
        active_v_chunks: list[Any] = []
        active_dead: list[bool] = []
        active_k_pos: list[int] = []

        for p, pid in enumerate(seq.page_table):
            if pid == NULL_BLOCK_ID:
                continue
            start = p * self.block_size
            end = min((p + 1) * self.block_size, total_len)
            count = end - start
            if count <= 0:
                continue
            if is_t:
                active_k_chunks.append(self._page_k[pid][:count])
                active_v_chunks.append(self._page_v[pid][:count])
            else:
                active_k_chunks.extend(self._page_k[pid][:count])
                active_v_chunks.extend(self._page_v[pid][:count])
            active_dead.extend(seq.dead_mask[start:end])
            active_k_pos.extend(seq.rotary_positions[start:end])

        fa_read_rows = len(active_dead)
        masked_rows = sum(1 for d in active_dead if d)
        evicted_logical_rows = sum(1 for d in seq.dead_mask if d)
        surviving_rows = total_len - evicted_logical_rows

        l_q = q.shape[0] if is_t else len(q)
        q_pos = (
            list(q_positions)
            if q_positions is not None
            else list(range(total_len - l_q, total_len))
        )

        if is_t:
            import torch

            if active_k_chunks:
                k_cat = torch.cat(active_k_chunks, dim=0)
                v_cat = torch.cat(active_v_chunks, dim=0)
            else:
                k_cat = q.new_empty((0, q.shape[-1]))
                v_cat = q.new_empty((0, q.shape[-1]))
            out = _attention_with_positions_torch(
                q, k_cat, v_cat, active_dead, active_k_pos, q_pos, causal=causal
            )
        else:
            out = _attention_with_positions_py(
                _to_2d_py(q),
                active_k_chunks,
                active_v_chunks,
                active_dead,
                active_k_pos,
                q_pos,
                causal=causal,
            )

        metrics = AccountingMetrics(
            masked_rows=masked_rows,
            fa_read_rows=fa_read_rows,
            reusable_pages=self.pool.reusable_pages,
            total_pool_pages=self.pool.total_pages,
            evicted_logical_rows=evicted_logical_rows,
            surviving_rows=surviving_rows,
            logical_seq_len=total_len,
        )
        return out, metrics

    def release_sequence(self, seq_id: str) -> None:
        seq = self._seqs.pop(seq_id)
        for p, pid in enumerate(seq.page_table):
            if pid != NULL_BLOCK_ID:
                seq.page_table[p] = NULL_BLOCK_ID
                if self.pool.decref_and_maybe_free(pid):
                    self._page_k.pop(pid, None)
                    self._page_v.pop(pid, None)


@dataclass
class _OptionBSeqState:
    page_table: list[int] = field(default_factory=list)
    surviving_rows: int = 0
    logical_seq_len: int = 0
    evicted_logical_rows: int = 0
    span_kinds: list[str] = field(default_factory=list)
    obs_group_ids: list[int | None] = field(default_factory=list)
    rotary_positions: list[int] = field(default_factory=list)
    logical_starts: list[int] = field(default_factory=list)
    gdn_state_digest: str = "gdn_init"
    active_edits: int = 0


class OptionBCompactionFAPlanner:
    """Option B: Retain Hybrid block_size B and compact surviving FA slots across pages."""

    def __init__(self, pool: BlockPool, block_size: int = 1568) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.pool = pool
        self.block_size = int(block_size)
        self._page_k: dict[int, Any] = {}
        self._page_v: dict[int, Any] = {}
        self._seqs: dict[str, _OptionBSeqState] = {}
        self._use_torch: bool | None = None

    def init_sequence(self, seq_id: str, gdn_state_digest: str = "gdn_init") -> None:
        if seq_id in self._seqs:
            raise ValueError(f"Sequence {seq_id!r} already exists")
        self._seqs[seq_id] = _OptionBSeqState(gdn_state_digest=gdn_state_digest)

    def get_sequence_state(self, seq_id: str) -> _OptionBSeqState:
        return self._seqs[seq_id]

    def append_tokens(
        self,
        seq_id: str,
        k_rows: Any,
        v_rows: Any,
        span_kinds: Sequence[str],
        obs_group_ids: Sequence[int | None] | None = None,
        rotary_positions: Sequence[int] | None = None,
    ) -> None:
        seq = self._seqs[seq_id]
        is_t = _is_torch_tensor(k_rows)
        if self._use_torch is None:
            self._use_torch = is_t
        elif self._use_torch != is_t:
            raise TypeError("Cannot mix torch.Tensor and pure-Python rows in one planner")

        n_tok = k_rows.shape[0] if is_t else len(k_rows)
        if len(span_kinds) != n_tok:
            raise ValueError("span_kinds length mismatch")
        if obs_group_ids is None:
            obs_group_ids = [None] * n_tok
        if rotary_positions is None:
            base = seq.logical_seq_len
            rotary_positions = list(range(base, base + n_tok))

        for i in range(n_tok):
            phys_idx = seq.surviving_rows
            page_idx, slot_idx = divmod(phys_idx, self.block_size)
            if slot_idx == 0:
                pid = self.pool.allocate()
                seq.page_table.append(pid)
                if is_t:
                    head_dim = k_rows.shape[-1]
                    self._page_k[pid] = k_rows.new_zeros((self.block_size, head_dim))
                    self._page_v[pid] = v_rows.new_zeros((self.block_size, head_dim))
                else:
                    head_dim = len(k_rows[0])
                    self._page_k[pid] = [[0.0] * head_dim for _ in range(self.block_size)]
                    self._page_v[pid] = [[0.0] * head_dim for _ in range(self.block_size)]
            else:
                pid = seq.page_table[page_idx]
                if self.pool.refcount(pid) > 1:
                    # Copy-on-write before mutating a shared tail page.
                    new_pid = self.pool.allocate()
                    if is_t:
                        self._page_k[new_pid] = self._page_k[pid].clone()
                        self._page_v[new_pid] = self._page_v[pid].clone()
                    else:
                        self._page_k[new_pid] = [list(r) for r in self._page_k[pid]]
                        self._page_v[new_pid] = [list(r) for r in self._page_v[pid]]
                    self.pool.decref_and_maybe_free(pid)
                    seq.page_table[page_idx] = new_pid
                    pid = new_pid

            if is_t:
                self._page_k[pid][slot_idx] = k_rows[i]
                self._page_v[pid][slot_idx] = v_rows[i]
            else:
                self._page_k[pid][slot_idx] = [float(x) for x in k_rows[i]]
                self._page_v[pid][slot_idx] = [float(x) for x in v_rows[i]]

            seq.span_kinds.append(span_kinds[i])
            seq.obs_group_ids.append(obs_group_ids[i])
            seq.rotary_positions.append(int(rotary_positions[i]))
            seq.logical_starts.append(seq.logical_seq_len)
            seq.surviving_rows += 1
            seq.logical_seq_len += 1

    def evict_expired_observations(
        self,
        seq_id: str,
        *,
        keep_recent_observations: int,
        protected_prefix_end: int = 0,
    ) -> dict[str, int]:
        """Compact surviving FA slots across pages and free emptied tail pages."""
        seq = self._seqs[seq_id]
        obs_ids = [o for o in seq.obs_group_ids if o is not None]
        if not obs_ids or seq.surviving_rows == 0:
            return {"compacted_out": 0, "pages_freed": 0}
        max_obs = max(obs_ids)
        cutoff_obs = max_obs - keep_recent_observations + 1

        keep_indices: list[int] = []
        for idx in range(seq.surviving_rows):
            logical_pos = seq.logical_starts[idx]
            is_expired = (
                logical_pos >= protected_prefix_end
                and seq.span_kinds[idx] == "image_pad"
                and seq.obs_group_ids[idx] is not None
                and seq.obs_group_ids[idx] < cutoff_obs
            )
            if not is_expired:
                keep_indices.append(idx)

        compacted_out = seq.surviving_rows - len(keep_indices)
        if compacted_out == 0:
            return {"compacted_out": 0, "pages_freed": 0}

        seq.active_edits += 1
        seq.evicted_logical_rows += compacted_out

        # Gather surviving rows into contiguous buffers, then rewrite pages safely.
        kept_k: list[Any] = []
        kept_v: list[Any] = []
        for idx in keep_indices:
            p, s = divmod(idx, self.block_size)
            pid = seq.page_table[p]
            kept_k.append(
                self._page_k[pid][s].clone()
                if self._use_torch
                else list(self._page_k[pid][s])
            )
            kept_v.append(
                self._page_v[pid][s].clone()
                if self._use_torch
                else list(self._page_v[pid][s])
            )

        needed_pages = (len(keep_indices) + self.block_size - 1) // self.block_size
        new_page_table: list[int] = []
        for p in range(needed_pages):
            old_pid = seq.page_table[p]
            if self.pool.refcount(old_pid) > 1:
                # Never overwrite a page still referenced by another session.
                new_pid = self.pool.allocate()
                if self._use_torch:
                    self._page_k[new_pid] = self._page_k[old_pid].clone()
                    self._page_v[new_pid] = self._page_v[old_pid].clone()
                else:
                    self._page_k[new_pid] = [list(r) for r in self._page_k[old_pid]]
                    self._page_v[new_pid] = [list(r) for r in self._page_v[old_pid]]
                self.pool.decref_and_maybe_free(old_pid)
                new_page_table.append(new_pid)
            else:
                new_page_table.append(old_pid)

        for dst_idx in range(len(keep_indices)):
            p, s = divmod(dst_idx, self.block_size)
            pid = new_page_table[p]
            self._page_k[pid][s] = kept_k[dst_idx]
            self._page_v[pid][s] = kept_v[dst_idx]

        # Zero out unused tail slots on the last retained page (cleanliness)
        if needed_pages > 0:
            rem = len(keep_indices) % self.block_size
            if rem != 0:
                last_pid = new_page_table[-1]
                for s in range(rem, self.block_size):
                    if self._use_torch:
                        self._page_k[last_pid][s].zero_()
                        self._page_v[last_pid][s].zero_()
                    else:
                        self._page_k[last_pid][s] = [0.0] * len(
                            self._page_k[last_pid][s]
                        )
                        self._page_v[last_pid][s] = [0.0] * len(
                            self._page_v[last_pid][s]
                        )

        pages_freed = 0
        for tail_pid in seq.page_table[needed_pages:]:
            if self.pool.decref_and_maybe_free(tail_pid):
                self._page_k.pop(tail_pid, None)
                self._page_v.pop(tail_pid, None)
                pages_freed += 1

        seq.page_table = new_page_table
        seq.surviving_rows = len(keep_indices)
        seq.span_kinds = [seq.span_kinds[i] for i in keep_indices]
        seq.obs_group_ids = [seq.obs_group_ids[i] for i in keep_indices]
        seq.rotary_positions = [seq.rotary_positions[i] for i in keep_indices]
        seq.logical_starts = [seq.logical_starts[i] for i in keep_indices]

        return {"compacted_out": compacted_out, "pages_freed": pages_freed}

    def attend(
        self,
        seq_id: str,
        q: Any,
        *,
        causal: bool = True,
        q_positions: Sequence[int] | None = None,
    ) -> tuple[Any, AccountingMetrics]:
        seq = self._seqs[seq_id]
        is_t = _is_torch_tensor(q)

        k_chunks: list[Any] = []
        v_chunks: list[Any] = []
        remaining = seq.surviving_rows
        for pid in seq.page_table:
            take = min(self.block_size, remaining)
            if take <= 0:
                break
            if is_t:
                k_chunks.append(self._page_k[pid][:take])
                v_chunks.append(self._page_v[pid][:take])
            else:
                k_chunks.extend(self._page_k[pid][:take])
                v_chunks.extend(self._page_v[pid][:take])
            remaining -= take

        l_q = q.shape[0] if is_t else len(q)
        q_pos = (
            list(q_positions)
            if q_positions is not None
            else list(range(seq.logical_seq_len - l_q, seq.logical_seq_len))
        )
        dead_false = [False] * seq.surviving_rows

        if is_t:
            import torch

            if k_chunks:
                k_cat = torch.cat(k_chunks, dim=0)
                v_cat = torch.cat(v_chunks, dim=0)
            else:
                k_cat = q.new_empty((0, q.shape[-1]))
                v_cat = q.new_empty((0, q.shape[-1]))
            out = _attention_with_positions_torch(
                q, k_cat, v_cat, dead_false, seq.rotary_positions, q_pos, causal=causal
            )
        else:
            out = _attention_with_positions_py(
                _to_2d_py(q),
                k_chunks,
                v_chunks,
                dead_false,
                seq.rotary_positions,
                q_pos,
                causal=causal,
            )

        metrics = AccountingMetrics(
            masked_rows=0,  # Contiguous compacted storage needs zero interior hole masking
            fa_read_rows=seq.surviving_rows,
            reusable_pages=self.pool.reusable_pages,
            total_pool_pages=self.pool.total_pages,
            evicted_logical_rows=seq.evicted_logical_rows,
            surviving_rows=seq.surviving_rows,
            logical_seq_len=seq.logical_seq_len,
        )
        return out, metrics

    def release_sequence(self, seq_id: str) -> None:
        seq = self._seqs.pop(seq_id)
        for pid in seq.page_table:
            if self.pool.decref_and_maybe_free(pid):
                self._page_k.pop(pid, None)
                self._page_v.pop(pid, None)
        seq.page_table.clear()


@dataclass(frozen=True)
class EvictionEvent:
    """Records an exact observation-boundary eviction event for prefix isolation."""

    block_index: int
    cutoff_obs_id: int
    logical_pos_at_edit: int
    eviction_policy: str = "hybrid_fa_only_vision_fifo"


@dataclass(frozen=True)
class CachedBlockEntry:
    block_hash: str
    block_index: int
    physical_page_id: int
    shareable: bool
    owner_session_id: str | None
    eviction_signature: tuple[Any, ...]


class PrefixCacheRegistry:
    """Prefix-cache registry enforcing @cloudgpuapp eviction key isolation.

    - Unedited protected static prefix blocks (`active_edit=False`) use
      `eviction_signature = ("unedited",)` and are globally shareable.
    - Once a sequence triggers FA-only vision eviction, all blocks at/after the
      first active edit include `(active_edit=True, edit_schedule, session_id)`
      and are marked `shareable=False` (session-private).
    """

    def __init__(self) -> None:
        self._entries: dict[str, CachedBlockEntry] = {}

    @staticmethod
    def build_eviction_signature(
        *,
        active_edit: bool,
        edit_schedule: Sequence[EvictionEvent],
        session_id: str | None,
    ) -> tuple[Any, ...]:
        if not active_edit:
            return ("unedited",)
        sched_tuple = tuple(
            (e.block_index, e.cutoff_obs_id, e.logical_pos_at_edit, e.eviction_policy)
            for e in edit_schedule
        )
        return ("edited", sched_tuple, session_id or "")

    @staticmethod
    def compute_block_hash(
        parent_hash: str,
        block_tokens: Sequence[int],
        eviction_signature: tuple[Any, ...],
    ) -> str:
        payload = json.dumps(
            {
                "parent": parent_hash,
                "tokens": list(block_tokens),
                "eviction_signature": eviction_signature,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def publish_sequence(
        self,
        session_id: str,
        token_ids: Sequence[int],
        block_size: int,
        physical_pages: Sequence[int],
        *,
        protected_prefix_end: int = 0,
        eviction_events: Sequence[EvictionEvent] = (),
    ) -> list[CachedBlockEntry]:
        num_full_blocks = len(token_ids) // block_size
        if len(physical_pages) < num_full_blocks:
            raise ValueError("Not enough physical_pages for full blocks")

        events_sorted = sorted(eviction_events, key=lambda e: e.block_index)
        first_edit_block = events_sorted[0].block_index if events_sorted else None
        protected_blocks = protected_prefix_end // block_size

        parent_hash = "GENESIS"
        published: list[CachedBlockEntry] = []
        for b_idx in range(num_full_blocks):
            start = b_idx * block_size
            end = start + block_size
            block_tokens = token_ids[start:end]

            active_here = (
                first_edit_block is not None
                and b_idx >= max(first_edit_block, protected_blocks)
            )
            applied = [e for e in events_sorted if e.block_index <= b_idx]
            sig = self.build_eviction_signature(
                active_edit=active_here,
                edit_schedule=applied,
                session_id=session_id if active_here else None,
            )
            b_hash = self.compute_block_hash(parent_hash, block_tokens, sig)
            entry = CachedBlockEntry(
                block_hash=b_hash,
                block_index=b_idx,
                physical_page_id=physical_pages[b_idx],
                shareable=not active_here,
                owner_session_id=session_id if active_here else None,
                eviction_signature=sig,
            )
            self._entries[b_hash] = entry
            published.append(entry)
            parent_hash = b_hash

        return published

    def lookup_prefix(
        self,
        session_id: str,
        token_ids: Sequence[int],
        block_size: int,
        *,
        protected_prefix_end: int = 0,
        eviction_events: Sequence[EvictionEvent] = (),
    ) -> list[CachedBlockEntry]:
        num_full_blocks = len(token_ids) // block_size
        events_sorted = sorted(eviction_events, key=lambda e: e.block_index)
        first_edit_block = events_sorted[0].block_index if events_sorted else None
        protected_blocks = protected_prefix_end // block_size

        parent_hash = "GENESIS"
        hits: list[CachedBlockEntry] = []
        for b_idx in range(num_full_blocks):
            start = b_idx * block_size
            end = start + block_size
            block_tokens = token_ids[start:end]

            active_here = (
                first_edit_block is not None
                and b_idx >= max(first_edit_block, protected_blocks)
            )
            applied = [e for e in events_sorted if e.block_index <= b_idx]
            sig = self.build_eviction_signature(
                active_edit=active_here,
                edit_schedule=applied,
                session_id=session_id if active_here else None,
            )
            b_hash = self.compute_block_hash(parent_hash, block_tokens, sig)
            entry = self._entries.get(b_hash)
            if entry is None:
                break
            if not entry.shareable and entry.owner_session_id != session_id:
                break
            hits.append(entry)
            parent_hash = b_hash

        return hits
