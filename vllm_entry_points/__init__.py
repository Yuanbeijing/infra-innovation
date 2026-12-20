"""Direction 3: Innovative, non-duplicative vLLM upstream entry points."""

from vllm_entry_points.hybrid_vision_eviction import (
    NULL_BLOCK_ID,
    AccountingMetrics,
    BlockPool,
    OptionAPagedFAPlanner,
    OptionBCompactionFAPlanner,
    PrefixCacheRegistry,
    dense_time_aware_attention_ref,
)

__all__ = [
    "NULL_BLOCK_ID",
    "AccountingMetrics",
    "BlockPool",
    "OptionAPagedFAPlanner",
    "OptionBCompactionFAPlanner",
    "PrefixCacheRegistry",
    "dense_time_aware_attention_ref",
]
