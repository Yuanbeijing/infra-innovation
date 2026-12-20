"""Verification tests for read-only gh api snapshots and non-duplication matrix."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2] / "vllm_entry_points"
SNAP_DIR = BASE_DIR / "snapshots"


class TestSnapshotsAndMatrix(unittest.TestCase):
    def test_candidate_issue_snapshots_include_payload_and_comments(self) -> None:
        expected = {
            73655: ("open", "chenchaoxu7575", 1),
            75277: ("open", "yiz-liu", 2),
            67834: ("open", "hokwangchoi", 3),
            48613: ("open", "cm2435", 7),
        }
        for num, (state, author, min_comments) in expected.items():
            path = SNAP_DIR / f"vllm_{num}.json"
            self.assertTrue(path.is_file(), f"Missing snapshot {path}")
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("fetched_at_utc", data)
            self.assertIn("issue", data)
            self.assertIn("comments", data)
            self.assertEqual(data["issue"]["number"], num)
            self.assertEqual(data["issue"]["state"], state)
            self.assertEqual(data["issue"]["user"], author)
            self.assertGreaterEqual(len(data["comments"]), min_comments)
            for comment in data["comments"]:
                self.assertIn("user", comment)
                self.assertIn("created_at", comment)
                self.assertIn("body", comment)

    def test_73655_comment_mentions_prefix_isolation(self) -> None:
        data = json.loads((SNAP_DIR / "vllm_73655.json").read_text(encoding="utf-8"))
        self.assertEqual(data["comments"][0]["user"], "cloudgpuapp")
        self.assertIn("prefix-cache key isolation", data["comments"][0]["body"].lower())

    def test_exclusion_and_related_prs_snapshot(self) -> None:
        path = SNAP_DIR / "exclusion_and_related_prs.json"
        self.assertTrue(path.is_file(), f"Missing {path}")
        bundle = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(bundle["search_prs_referencing_73655"]["total_count"], 0)
        required_ids = [
            "73613",
            "73619",
            "73623",
            "55173",
            "75279",
            "67859",
            "72760",
            "57300",
            "60033",
            "55868",
            "75532",
        ]
        for pr_id in required_ids:
            self.assertIn(pr_id, bundle["items"])
            item = bundle["items"][pr_id]
            self.assertIn("state", item)
            self.assertIn("title", item)
            self.assertIn("created_at", item)
        self.assertTrue(bundle["items"]["67859"]["pr_details"]["merged"])

    def test_required_docs_and_matrix_completeness(self) -> None:
        summary = (SNAP_DIR / "UPSTREAM_SNAPSHOTS_SUMMARY.md").read_text(encoding="utf-8")
        matrix = (BASE_DIR / "NON_DUPLICATION_MATRIX.md").read_text(encoding="utf-8")
        proposal = (BASE_DIR / "ENTRY_POINT_PROPOSAL.md").read_text(encoding="utf-8")
        sync_note = (BASE_DIR / "cudagraph_metrics_sync_note.md").read_text(
            encoding="utf-8"
        )
        checklist = (BASE_DIR / "PR_CHECKLIST_REVIEW.md").read_text(encoding="utf-8")

        for ref in ("#73655", "#75277", "#67834", "#48613"):
            self.assertIn(ref, summary)
            self.assertIn(ref, matrix)

        for excl in ("#73613", "#73619", "#73623", "#55173"):
            self.assertIn(excl, matrix)
            self.assertIn(excl, checklist)

        self.assertIn("Option A", proposal)
        self.assertIn("Option B", proposal)
        self.assertIn("cloudgpuapp", proposal)
        self.assertIn("max_prefill_cudagraph_capture_tokens", sync_note)
        self.assertIn("CUDAGraphLogging", sync_note)
        self.assertIn("Python 3.12", checklist)
        self.assertIn("Buildkite", checklist)


if __name__ == "__main__":
    unittest.main()
