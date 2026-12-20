"""Tests for @cloudgpuapp prefix-cache key isolation in hybrid FA-only eviction."""

from __future__ import annotations

import unittest

from vllm_entry_points.hybrid_vision_eviction import (
    EvictionEvent,
    PrefixCacheRegistry,
)


class TestPrefixCacheIsolation(unittest.TestCase):
    def test_static_prefix_shared_while_post_edit_blocks_isolated(self) -> None:
        reg = PrefixCacheRegistry()
        # 4 blocks of size 4 = 16 tokens; protected prefix is first 2 blocks (8 tokens)
        tokens = list(range(100, 116))
        pages_unedited = [10, 11, 12, 13]
        pages_edited_a = [10, 11, 22, 23]

        # Session "unedited" publishes full unedited blocks
        reg.publish_sequence(
            "sess_full",
            tokens,
            block_size=4,
            physical_pages=pages_unedited,
            protected_prefix_end=8,
            eviction_events=[],
        )

        # Session "edited_a" activates eviction at block 2
        ev_a = [EvictionEvent(block_index=2, cutoff_obs_id=1, logical_pos_at_edit=8)]
        reg.publish_sequence(
            "sess_edited_a",
            tokens,
            block_size=4,
            physical_pages=pages_edited_a,
            protected_prefix_end=8,
            eviction_events=ev_a,
        )

        # Another fresh unedited session hits ALL 4 unedited blocks
        hits_full = reg.lookup_prefix(
            "sess_other_full",
            tokens,
            block_size=4,
            protected_prefix_end=8,
            eviction_events=[],
        )
        self.assertEqual([h.physical_page_id for h in hits_full], [10, 11, 12, 13])

        # Another edited session hits ONLY the 2 protected static prefix blocks [10, 11],
        # NEVER colliding with sess_full OR sess_edited_a on post-edit blocks!
        hits_other_edited = reg.lookup_prefix(
            "sess_edited_b",
            tokens,
            block_size=4,
            protected_prefix_end=8,
            eviction_events=ev_a,
        )
        self.assertEqual([h.physical_page_id for h in hits_other_edited], [10, 11])
        self.assertTrue(all(h.shareable for h in hits_other_edited))

        # Same session_id with same eviction schedule CAN recover its private blocks
        hits_same_session = reg.lookup_prefix(
            "sess_edited_a",
            tokens,
            block_size=4,
            protected_prefix_end=8,
            eviction_events=ev_a,
        )
        self.assertEqual([h.physical_page_id for h in hits_same_session], [10, 11, 22, 23])

    def test_divergent_edit_schedules_never_collide_even_same_session_id(self) -> None:
        reg = PrefixCacheRegistry()
        tokens = list(range(200, 216))
        ev_turn1 = [EvictionEvent(block_index=2, cutoff_obs_id=1, logical_pos_at_edit=8)]
        ev_turn2 = [EvictionEvent(block_index=3, cutoff_obs_id=1, logical_pos_at_edit=12)]

        reg.publish_sequence(
            "sess_x",
            tokens,
            block_size=4,
            physical_pages=[1, 2, 3, 4],
            protected_prefix_end=8,
            eviction_events=ev_turn1,
        )

        # Lookup with a different edit schedule (activated at block 3 instead of 2)
        # must stop before post-edit blocks (hitting only static prefix [1, 2])
        hits = reg.lookup_prefix(
            "sess_x",
            tokens,
            block_size=4,
            protected_prefix_end=8,
            eviction_events=ev_turn2,
        )
        self.assertEqual([h.physical_page_id for h in hits], [1, 2])


if __name__ == "__main__":
    unittest.main()
