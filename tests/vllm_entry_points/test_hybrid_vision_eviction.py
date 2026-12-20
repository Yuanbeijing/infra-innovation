"""Tests for sanitized multimodal traces and Option A/B hybrid vision eviction."""

from __future__ import annotations

import unittest

from vllm_entry_points.fixtures.sanitized_multimodal_traces import (
    compute_option_b_slot_reclamation,
    compute_whole_block_reclamation,
    generate_dual_view_robotics_trace,
    generate_pooled_rfc_trace,
    generate_tool_harness_trace,
)
from vllm_entry_points.hybrid_vision_eviction import (
    NULL_BLOCK_ID,
    BlockPool,
    OptionAPagedFAPlanner,
    OptionBCompactionFAPlanner,
    dense_time_aware_attention_ref,
)

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False


def _det_matrix(rows: int, cols: int, seed: int) -> list[list[float]]:
    state = seed & 0xFFFFFFFF
    out: list[list[float]] = []
    for _ in range(rows):
        vec: list[float] = []
        for _ in range(cols):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            val = ((state / 0xFFFFFFFF) - 0.5) * 1.4
            vec.append(val)
        out.append(vec)
    return out


def _max_abs_diff(a: list[list[float]], b: list[list[float]]) -> float:
    self_max = 0.0
    for ra, rb in zip(a, b):
        for xa, xb in zip(ra, rb):
            d = abs(xa - xb)
            if d > self_max:
                self_max = d
    return self_max


class TestSanitizedMultimodalTraces(unittest.TestCase):
    def test_block_reclamation_sweep_reproduces_b1568_zero_and_b64_high(self) -> None:
        traces = [
            generate_dual_view_robotics_trace(num_turns=22),
            generate_tool_harness_trace(num_turns=24),
            generate_pooled_rfc_trace(),
        ]
        for trace in traces:
            expired = trace.expired_image_spans(keep_recent_observations=4)
            self.assertGreater(len(expired), 0)
            sweep = {
                row.block_size: row
                for row in compute_whole_block_reclamation(
                    expired, block_sizes=(64, 128, 528, 1568)
                )
            }
            # B = 1568 yields 0% whole-block reclamation
            self.assertEqual(sweep[1568].eligible_pages, 0)
            self.assertEqual(sweep[1568].reclamation_pct, 0.0)
            # B = 64 recovers >= 80%
            self.assertGreaterEqual(sweep[64].reclamation_pct, 80.0)
            # Monotonic across B = 64 >= 128 >= 528 >= 1568
            self.assertGreaterEqual(
                sweep[64].reclamation_pct, sweep[128].reclamation_pct
            )
            self.assertGreaterEqual(
                sweep[128].reclamation_pct, sweep[528].reclamation_pct
            )
            self.assertGreaterEqual(
                sweep[528].reclamation_pct, sweep[1568].reclamation_pct
            )
            # Option B compaction achieves 100% slot reclamation even at B=1568
            opt_b = compute_option_b_slot_reclamation(expired, block_size=1568)
            self.assertEqual(opt_b["slot_reclamation_pct"], 100.0)
            self.assertEqual(
                opt_b["reclaimed_slots"], opt_b["total_expired_tokens"]
            )

    def test_pooled_rfc_trace_matches_46208_expired_tokens(self) -> None:
        pooled = generate_pooled_rfc_trace()
        expired = pooled.expired_image_spans(keep_recent_observations=4)
        self.assertEqual(sum(s.length for s in expired), 46208)


class TestHybridVisionEvictionPurePython(unittest.TestCase):
    def _build_mixed_sequence(self):
        # Construct sequence with protected prefix, 3 observations (disjoint visual
        # holes + mixed text+image boundary pages), and multi-token tail.
        # Tokens:
        # [0..4): protected_prefix (4)
        # [4..6): obs 0 text (2)
        # [6..14): obs 0 image_pad (8) -> spans pages 1,2,3 in B=4! Page 2 ([8..12)) is 100% dead!
        # [14..17): obs 0 text (3) -> mixed boundary on page 3 ([12..16))
        # [17..23): obs 1 image_pad (6) -> mixed on page 4 & 5
        # [23..26): obs 1 text (3)
        # [26..30): obs 2 image_pad (4) -> kept at W=1
        # [30..34): obs 2 text (4) -> kept at W=1
        span_kinds = (
            ["protected_prefix"] * 4
            + ["text"] * 2
            + ["image_pad"] * 8
            + ["text"] * 3
            + ["image_pad"] * 6
            + ["text"] * 3
            + ["image_pad"] * 4
            + ["text"] * 4
        )
        obs_ids = (
            [None] * 4
            + [0] * 13
            + [1] * 9
            + [2] * 8
        )
        total = len(span_kinds)
        k_rows = _det_matrix(total, 8, seed=101)
        v_rows = _det_matrix(total, 8, seed=202)
        return total, span_kinds, obs_ids, k_rows, v_rows

    def test_option_a_and_b_match_dense_ref_decode_and_append(self) -> None:
        total, span_kinds, obs_ids, k_rows, v_rows = self._build_mixed_sequence()
        expected_dead = [
            (i >= 4 and span_kinds[i] == "image_pad" and obs_ids[i] in (0, 1))
            for i in range(total)
        ]

        pool_a = BlockPool(total_pages=32)
        planner_a = OptionAPagedFAPlanner(pool_a, block_size=4)
        planner_a.init_sequence("req1", gdn_state_digest="gdn_hash_v1")
        planner_a.append_tokens("req1", k_rows, v_rows, span_kinds, obs_ids)
        evict_a = planner_a.evict_expired_observations(
            "req1", keep_recent_observations=1, protected_prefix_end=4
        )

        # Page 2 ([8..12)) is 100% expired image_pad -> unmapped & freed!
        self.assertGreaterEqual(evict_a["pages_freed"], 1)
        seq_a = planner_a.get_sequence_state("req1")
        self.assertEqual(seq_a.page_table[2], NULL_BLOCK_ID)
        # GDN state untouched
        self.assertEqual(seq_a.gdn_state_digest, "gdn_hash_v1")

        pool_b = BlockPool(total_pages=16)
        planner_b = OptionBCompactionFAPlanner(pool_b, block_size=8)
        planner_b.init_sequence("req1", gdn_state_digest="gdn_hash_v1")
        planner_b.append_tokens("req1", k_rows, v_rows, span_kinds, obs_ids)
        evict_b = planner_b.evict_expired_observations(
            "req1", keep_recent_observations=1, protected_prefix_end=4
        )
        # 14 expired image_pad rows compacted out; from 5 pages (34 tok @ B=8) -> 3 pages (20 tok)
        self.assertEqual(evict_b["compacted_out"], 14)
        self.assertEqual(evict_b["pages_freed"], 2)

        # Multi-token append (3 new text tokens with M-RoPE positions 34, 35, 36)
        new_k = _det_matrix(3, 8, seed=303)
        new_v = _det_matrix(3, 8, seed=404)
        new_kinds = ["text"] * 3
        new_obs = [3] * 3

        planner_a.append_tokens("req1", new_k, new_v, new_kinds, new_obs)
        planner_b.append_tokens("req1", new_k, new_v, new_kinds, new_obs)

        # Verify M-RoPE rotary positions stayed monotonically anchored (34, 35, 36)
        self.assertEqual(planner_a.get_sequence_state("req1").rotary_positions[-3:], [34, 35, 36])
        self.assertEqual(planner_b.get_sequence_state("req1").rotary_positions[-3:], [34, 35, 36])

        full_k = k_rows + new_k
        full_v = v_rows + new_v
        full_dead = expected_dead + [False] * 3

        # 1) Decode (1 query at final position)
        q_decode = _det_matrix(1, 8, seed=505)
        ref_dec = dense_time_aware_attention_ref(q_decode, full_k, full_v, full_dead)
        out_a_dec, met_a = planner_a.attend("req1", q_decode)
        out_b_dec, met_b = planner_b.attend("req1", q_decode)

        self.assertLess(_max_abs_diff(out_a_dec, ref_dec), 1e-5)
        self.assertLess(_max_abs_diff(out_b_dec, ref_dec), 1e-5)

        # Separated accounting checks
        self.assertEqual(met_a.evicted_logical_rows, 14)
        self.assertLess(met_a.fa_read_rows, total + 3)
        self.assertGreater(met_a.masked_rows, 0)  # Mixed boundary pages still masked
        self.assertEqual(met_b.evicted_logical_rows, 14)
        self.assertEqual(met_b.masked_rows, 0)  # Compaction eliminates interior masks
        self.assertEqual(met_b.fa_read_rows, met_b.surviving_rows)

        # 2) Multi-token append (3 queries at positions 34, 35, 36)
        q_append = _det_matrix(3, 8, seed=606)
        ref_app = dense_time_aware_attention_ref(q_append, full_k, full_v, full_dead)
        out_a_app, _ = planner_a.attend("req1", q_append)
        out_b_app, _ = planner_b.attend("req1", q_append)

        self.assertLess(_max_abs_diff(out_a_app, ref_app), 1e-5)
        self.assertLess(_max_abs_diff(out_b_app, ref_app), 1e-5)

    def test_last_reference_page_release_safety(self) -> None:
        pool = BlockPool(total_pages=16)
        planner = OptionAPagedFAPlanner(pool, block_size=4)
        planner.init_sequence("s1")
        # 2 pages = 8 tokens: page 0 is protected prefix, page 1 is image_pad
        k_rows = _det_matrix(8, 4, seed=11)
        v_rows = _det_matrix(8, 4, seed=22)
        planner.append_tokens(
            "s1",
            k_rows,
            v_rows,
            ["protected_prefix"] * 4 + ["image_pad"] * 4,
            [None] * 4 + [0] * 4,
        )
        # Concurrent session s2 shares both prefix pages (refcount == 2)
        planner.share_prefix_pages("s1", "s2", num_prefix_pages=2)
        reusable_before = pool.reusable_pages

        # Evict s1's page 1 -> refcount drops 2 -> 1, MUST NOT free physical page yet
        planner.append_tokens(
            "s1",
            _det_matrix(4, 4, seed=33),
            _det_matrix(4, 4, seed=44),
            ["text"] * 4,
            [1] * 4,
        )
        res_s1 = planner.evict_expired_observations(
            "s1", keep_recent_observations=1, protected_prefix_end=4
        )
        self.assertEqual(res_s1["pages_unmapped"], 1)
        self.assertEqual(res_s1["pages_freed"], 0)
        self.assertEqual(pool.refcount(1), 1)
        self.assertEqual(pool.reusable_pages, reusable_before - 1)

        # Now release s2 (which also drops last ref to page 1) -> page 1 MUST be freed!
        planner.release_sequence("s2")
        self.assertEqual(pool.refcount(1), 0)
        self.assertGreaterEqual(pool.reusable_pages, reusable_before)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestHybridVisionEvictionTorch(unittest.TestCase):
    def test_torch_float32_equivalence_against_dense_ref(self) -> None:
        torch.manual_seed(42)
        span_kinds = (
            ["protected_prefix"] * 4
            + ["image_pad"] * 8
            + ["text"] * 4
            + ["image_pad"] * 4
            + ["text"] * 4
        )
        obs_ids = [None] * 4 + [0] * 8 + [0] * 4 + [1] * 4 + [1] * 4
        n = len(span_kinds)
        d = 16
        k_t = torch.randn(n, d, dtype=torch.float32)
        v_t = torch.randn(n, d, dtype=torch.float32)
        dead_t = [
            (i >= 4 and span_kinds[i] == "image_pad" and obs_ids[i] == 0)
            for i in range(n)
        ]

        pool_a = BlockPool(total_pages=16)
        pa = OptionAPagedFAPlanner(pool_a, block_size=4)
        pa.init_sequence("t1")
        pa.append_tokens("t1", k_t, v_t, span_kinds, obs_ids)
        pa.evict_expired_observations("t1", keep_recent_observations=1, protected_prefix_end=4)

        pool_b = BlockPool(total_pages=16)
        pb = OptionBCompactionFAPlanner(pool_b, block_size=8)
        pb.init_sequence("t1")
        pb.append_tokens("t1", k_t, v_t, span_kinds, obs_ids)
        pb.evict_expired_observations("t1", keep_recent_observations=1, protected_prefix_end=4)

        q_t = torch.randn(3, d, dtype=torch.float32)
        ref = dense_time_aware_attention_ref(q_t, k_t, v_t, dead_t)
        out_a, met_a = pa.attend("t1", q_t)
        out_b, met_b = pb.attend("t1", q_t)

        self.assertLess((out_a - ref).abs().max().item(), 1e-5)
        self.assertLess((out_b - ref).abs().max().item(), 1e-5)
        self.assertEqual(met_b.masked_rows, 0)
        self.assertEqual(met_a.evicted_logical_rows, 8)


if __name__ == "__main__":
    unittest.main()
