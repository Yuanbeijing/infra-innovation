"""Sanitized offset-only multimodal trace fixtures and block-reclamation sweep.

Contains zero proprietary prompts or conversation text: only token-offset spans,
span kinds ("protected_prefix", "text", "image_pad"), and observation group IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

SpanKind = Literal["protected_prefix", "text", "image_pad"]


@dataclass(frozen=True)
class TokenSpan:
    start: int
    end: int
    kind: SpanKind
    obs_group_id: int | None = None
    view_id: str | None = None

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class SanitizedMultimodalTrace:
    name: str
    description: str
    num_observations: int
    protected_prefix_end: int
    total_tokens: int
    spans: tuple[TokenSpan, ...]

    def expired_image_spans(self, keep_recent_observations: int) -> list[TokenSpan]:
        if keep_recent_observations < 0:
            raise ValueError("keep_recent_observations must be non-negative")
        cutoff_obs = max(0, self.num_observations - keep_recent_observations)
        return [
            s
            for s in self.spans
            if s.kind == "image_pad"
            and s.start >= self.protected_prefix_end
            and s.obs_group_id is not None
            and s.obs_group_id < cutoff_obs
        ]

    def total_image_tokens(self) -> int:
        return sum(s.length for s in self.spans if s.kind == "image_pad")


@dataclass(frozen=True)
class BlockReclamationRow:
    block_size: int
    eligible_pages: int
    eligible_tokens: int
    total_expired_tokens: int
    reclamation_pct: float


def compute_whole_block_reclamation(
    expired_spans: Sequence[TokenSpan | tuple[int, int]],
    block_sizes: Sequence[int] = (64, 128, 528, 1568),
) -> list[BlockReclamationRow]:
    """Compute exact whole-page reclamation upper bounds across block sizes B.

    For each uninterrupted expired image span [a, b), the number of fully
    covered pages of size B is max(0, floor(b / B) - ceil(a / B)).
    """
    intervals: list[tuple[int, int]] = []
    for item in expired_spans:
        if isinstance(item, TokenSpan):
            intervals.append((item.start, item.end))
        else:
            intervals.append((int(item[0]), int(item[1])))

    total_expired = sum(b - a for a, b in intervals)
    rows: list[BlockReclamationRow] = []
    for block_size in block_sizes:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        eligible_pages = 0
        for a, b in intervals:
            first_full = (a + block_size - 1) // block_size
            last_full = b // block_size
            if last_full > first_full:
                eligible_pages += last_full - first_full
        eligible_tokens = eligible_pages * block_size
        pct = (100.0 * eligible_tokens / total_expired) if total_expired > 0 else 0.0
        rows.append(
            BlockReclamationRow(
                block_size=block_size,
                eligible_pages=eligible_pages,
                eligible_tokens=eligible_tokens,
                total_expired_tokens=total_expired,
                reclamation_pct=pct,
            )
        )
    return rows


def compute_option_b_slot_reclamation(
    expired_spans: Sequence[TokenSpan | tuple[int, int]],
    block_size: int = 1568,
) -> dict[str, int | float]:
    """Compute Option B cross-page compaction slot reclamation at any B."""
    total_expired = sum(
        (s.length if isinstance(s, TokenSpan) else int(s[1]) - int(s[0]))
        for s in expired_spans
    )
    freed_pages = total_expired // block_size
    return {
        "block_size": block_size,
        "reclaimed_slots": total_expired,
        "total_expired_tokens": total_expired,
        "slot_reclamation_pct": 100.0 if total_expired > 0 else 0.0,
        "full_tail_pages_freed_floor": freed_pages,
    }


def _append_span(
    spans: list[TokenSpan],
    cursor: int,
    length: int,
    kind: SpanKind,
    obs_group_id: int | None = None,
    view_id: str | None = None,
) -> int:
    spans.append(
        TokenSpan(
            start=cursor,
            end=cursor + length,
            kind=kind,
            obs_group_id=obs_group_id,
            view_id=view_id,
        )
    )
    return cursor + length


def generate_dual_view_robotics_trace(num_turns: int = 22) -> SanitizedMultimodalTrace:
    """22-turn dual-view robotics trace (44 camera frames, 64 + 1024 tok/turn)."""
    spans: list[TokenSpan] = []
    protected_end = _append_span(spans, 0, 512, "protected_prefix")
    cursor = protected_end
    for turn in range(num_turns):
        cursor = _append_span(spans, cursor, 48, "text", obs_group_id=turn)
        cursor = _append_span(
            spans, cursor, 64, "image_pad", obs_group_id=turn, view_id="wrist"
        )
        cursor = _append_span(spans, cursor, 24, "text", obs_group_id=turn)
        cursor = _append_span(
            spans, cursor, 1024, "image_pad", obs_group_id=turn, view_id="overhead"
        )
        cursor = _append_span(spans, cursor, 96, "text", obs_group_id=turn)
    return SanitizedMultimodalTrace(
        name="dual_view_robotics_22t",
        description="Sanitized 22-turn dual-camera robotics trace (44 frames).",
        num_observations=num_turns,
        protected_prefix_end=protected_end,
        total_tokens=cursor,
        spans=tuple(spans),
    )


def generate_tool_harness_trace(num_turns: int = 24) -> SanitizedMultimodalTrace:
    """24-turn GUI/tool-harness trace with protected ICL prefix + interleaved frames."""
    spans: list[TokenSpan] = []
    protected_end = _append_span(spans, 0, 2048, "protected_prefix")
    cursor = protected_end
    for turn in range(num_turns):
        cursor = _append_span(spans, cursor, 96, "text", obs_group_id=turn)
        cursor = _append_span(
            spans, cursor, 1024, "image_pad", obs_group_id=turn, view_id="screen"
        )
        cursor = _append_span(spans, cursor, 32, "text", obs_group_id=turn)
        cursor = _append_span(
            spans, cursor, 64, "image_pad", obs_group_id=turn, view_id="crop"
        )
        cursor = _append_span(spans, cursor, 192, "text", obs_group_id=turn)
    return SanitizedMultimodalTrace(
        name="tool_harness_icl_24t",
        description="Sanitized 24-turn GUI/tool-harness trace with static ICL prefix.",
        num_observations=num_turns,
        protected_prefix_end=protected_end,
        total_tokens=cursor,
        spans=tuple(spans),
    )


def generate_pooled_rfc_trace() -> SanitizedMultimodalTrace:
    """Pooled 62-frame expired geometry matching RFC #73655 (18x64 + 44x1024 = 46,208)."""
    spans: list[TokenSpan] = []
    protected_end = _append_span(spans, 0, 1024, "protected_prefix")
    cursor = protected_end
    obs_id = 0
    for idx in range(44):
        cursor = _append_span(spans, cursor, 160, "text", obs_group_id=obs_id)
        cursor = _append_span(
            spans, cursor, 1024, "image_pad", obs_group_id=obs_id, view_id="main"
        )
        if idx < 18:
            cursor = _append_span(spans, cursor, 48, "text", obs_group_id=obs_id)
            cursor = _append_span(
                spans, cursor, 64, "image_pad", obs_group_id=obs_id, view_id="aux"
            )
        cursor = _append_span(spans, cursor, 128, "text", obs_group_id=obs_id)
        obs_id += 1
    # Append 4 recent retained observations (W=4)
    for _ in range(4):
        cursor = _append_span(spans, cursor, 64, "text", obs_group_id=obs_id)
        cursor = _append_span(
            spans, cursor, 1024, "image_pad", obs_group_id=obs_id, view_id="main"
        )
        cursor = _append_span(spans, cursor, 64, "text", obs_group_id=obs_id)
        obs_id += 1
    return SanitizedMultimodalTrace(
        name="pooled_rfc_73655",
        description="Pooled 46,208 expired image-pad tokens (18x64 + 44x1024) at W=4.",
        num_observations=obs_id,
        protected_prefix_end=protected_end,
        total_tokens=cursor,
        spans=tuple(spans),
    )
