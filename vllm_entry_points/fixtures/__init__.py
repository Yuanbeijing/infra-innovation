"""Sanitized offset-only multimodal trace fixtures for vLLM #73655."""

from vllm_entry_points.fixtures.sanitized_multimodal_traces import (
    BlockReclamationRow,
    SanitizedMultimodalTrace,
    TokenSpan,
    compute_option_b_slot_reclamation,
    compute_whole_block_reclamation,
    generate_dual_view_robotics_trace,
    generate_pooled_rfc_trace,
    generate_tool_harness_trace,
)

__all__ = [
    "BlockReclamationRow",
    "SanitizedMultimodalTrace",
    "TokenSpan",
    "compute_option_b_slot_reclamation",
    "compute_whole_block_reclamation",
    "generate_dual_view_robotics_trace",
    "generate_pooled_rfc_trace",
    "generate_tool_harness_trace",
]
