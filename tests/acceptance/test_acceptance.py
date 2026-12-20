"""Black-box acceptance tests for infra-innovation (Directions 1, 2, 3, and Integrity).

Compatible with both:
  - python3 -m unittest discover -s tests/acceptance -t . -p "test_*.py" -v
  - pytest -v tests/
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_PRS_ROOT = Path(os.environ.get("UPSTREAM_PRS_ROOT", str(REPO_ROOT.parent / "upstream-prs")))

PROBE_IDS = (
    "cuda_memcpy_batch_async",
    "cuda_header_version_macro",
    "sm89_scaled_mm_rowwise_stream",
    "nvml_and_driver_health",
    "unified_memory_bounds",
    "flash_attn_availability",
    "mps_backend_availability",
    "triton_toolchain_env",
)

VALID_PROBE_STATUSES = {
    "SUPPORTED",
    "SUPPORTED_WITH_CAVEATS",
    "DEGRADED_FALLBACK",
    "UNSUPPORTED",
    "HANG_DETECTED",
    "TIMED_OUT",
    "SKIPPED",
    "ERROR",
}

CACHEABLE_PROBE_STATUSES = {
    "SUPPORTED",
    "SUPPORTED_WITH_CAVEATS",
    "UNSUPPORTED",
    "DEGRADED_FALLBACK",
    "HANG_DETECTED",
    "TIMED_OUT",
}

NON_CACHEABLE_PROBE_STATUSES = {"SKIPPED", "ERROR"}

VALID_HOST_STATUSES = {
    "ONLINE",
    "BUSY",
    "UNREACHABLE",
    "AUTH_OR_HOSTKEY_ERROR",
    "ERROR",
}

HARNESS_CHECK_IDS = (
    "cudagraph_uaf",
    "cross_stream_hang",
    "fp8_exactness",
    "p2p_batch_memcpy",
)

VALID_CHECK_STATUSES = {
    "PASS",
    "FAIL",
    "FINDING",
    "SKIPPED",
    "TIMED_OUT",
    "ERROR",
}

EXPECTED_PROBE_HOSTS = ("local", "yuan-ms-7a94", "ppu", "mac-mini", "xavier")
EXPECTED_HARNESS_HOSTS = ("yuan-ms-7a94", "ppu")


def _run_cli(args: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _assert_host_report_schema(
    tc: unittest.TestCase,
    report: dict[str, Any],
    *,
    require_all_probes_when_online: bool = True,
) -> None:
    required_top = {
        "schema_version",
        "timestamp_utc",
        "host_alias",
        "host_status",
        "hardware",
        "software",
        "occupancy",
        "probes",
        "diagnostics",
    }
    missing = required_top - set(report.keys())
    tc.assertFalse(missing, f"HostReport missing keys: {sorted(missing)}")
    tc.assertEqual(report["schema_version"], "1.0")
    tc.assertIsInstance(report["timestamp_utc"], str)
    tc.assertTrue(report["timestamp_utc"].strip())
    tc.assertIsInstance(report["host_alias"], str)
    tc.assertIn(report["host_status"], VALID_HOST_STATUSES)
    tc.assertIsInstance(report["hardware"], dict)
    tc.assertIsInstance(report["software"], dict)
    tc.assertIsInstance(report["occupancy"], list)
    tc.assertIsInstance(report["probes"], list)
    tc.assertIsInstance(report["diagnostics"], list)

    seen_ids: list[str] = []
    required_probe_keys = {
        "probe_id",
        "probe_version",
        "status",
        "summary",
        "duration_ms",
        "cached",
        "cache_key",
        "metrics",
        "caveats",
        "remediation",
        "error",
    }
    for probe in report["probes"]:
        tc.assertIsInstance(probe, dict)
        pmissing = required_probe_keys - set(probe.keys())
        tc.assertFalse(pmissing, f"ProbeResult missing keys: {sorted(pmissing)}")
        tc.assertIn(probe["status"], VALID_PROBE_STATUSES)
        tc.assertIsInstance(probe["probe_id"], str)
        tc.assertIsInstance(probe["probe_version"], str)
        tc.assertIsInstance(probe["summary"], str)
        tc.assertIsInstance(probe["duration_ms"], (int, float))
        tc.assertIsInstance(probe["cached"], bool)
        tc.assertIsInstance(probe["cache_key"], str)
        tc.assertIsInstance(probe["metrics"], dict)
        tc.assertIsInstance(probe["caveats"], list)
        seen_ids.append(probe["probe_id"])

    if require_all_probes_when_online and report["host_status"] == "ONLINE":
        tc.assertEqual(set(seen_ids), set(PROBE_IDS))


def _assert_harness_report_schema(
    tc: unittest.TestCase,
    report: dict[str, Any],
    *,
    require_all_checks_when_online: bool = True,
) -> None:
    required_top = {
        "schema_version",
        "timestamp_utc",
        "host",
        "host_status",
        "environment",
        "occupancy",
        "checks",
        "diagnostics",
    }
    missing = required_top - set(report.keys())
    tc.assertFalse(missing, f"HarnessReport missing keys: {sorted(missing)}")
    tc.assertEqual(report["schema_version"], "1.0")
    tc.assertIsInstance(report["timestamp_utc"], str)
    tc.assertTrue(report["timestamp_utc"].strip())
    tc.assertIsInstance(report["host"], str)
    tc.assertIn(report["host_status"], VALID_HOST_STATUSES)
    tc.assertIsInstance(report["environment"], dict)
    tc.assertIsInstance(report["occupancy"], list)
    tc.assertIsInstance(report["checks"], dict)
    tc.assertIsInstance(report["diagnostics"], list)

    required_check_keys = {
        "check_id",
        "status",
        "duration_ms",
        "summary",
        "metrics",
        "cases",
        "findings",
        "remediation",
    }
    for check_key, check_val in report["checks"].items():
        tc.assertIsInstance(check_val, dict)
        cmissing = required_check_keys - set(check_val.keys())
        tc.assertFalse(
            cmissing,
            f"CheckResult({check_key}) missing keys: {sorted(cmissing)}",
        )
        tc.assertEqual(check_val["check_id"], check_key)
        tc.assertIn(check_val["status"], VALID_CHECK_STATUSES)
        tc.assertIsInstance(check_val["duration_ms"], (int, float))
        tc.assertIsInstance(check_val["summary"], str)
        tc.assertIsInstance(check_val["metrics"], dict)
        tc.assertIsInstance(check_val["cases"], list)
        tc.assertIsInstance(check_val["findings"], list)

    if require_all_checks_when_online and report["host_status"] == "ONLINE":
        tc.assertEqual(set(report["checks"].keys()), set(HARNESS_CHECK_IDS))


def _collect_json_reports(directory: Path, host_field: str) -> dict[str, dict[str, Any]]:
    by_host: dict[str, dict[str, Any]] = {}
    if not directory.exists():
        return by_host
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and host_field in payload:
            by_host[str(payload[host_field])] = payload
        elif isinstance(payload, dict):
            # Support multi-host summary mapping if present alongside per-host files.
            for key, value in payload.items():
                if isinstance(value, dict) and host_field in value:
                    by_host.setdefault(str(value[host_field]), value)
                elif isinstance(value, dict) and key in EXPECTED_PROBE_HOSTS + EXPECTED_HARNESS_HOSTS:
                    by_host.setdefault(str(key), value)
    return by_host


def _has_comments_payload(obj: Any) -> bool:
    if isinstance(obj, dict):
        if "comments" in obj and isinstance(obj["comments"], list):
            return True
        if "issue_comments" in obj and isinstance(obj["issue_comments"], list):
            return True
        return any(_has_comments_payload(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_comments_payload(item) for item in obj)
    return False


class TestDirection1RuntimeProbeAcceptance(unittest.TestCase):
    """Direction 1: Runtime Capability Probe CLI, caching, RFC, and host reports."""

    def test_cli_run_no_cache_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cache_dir = tmp_path / "empty_cache"
            json_out = tmp_path / "probe_report.json"

            proc = _run_cli(
                [
                    "-m",
                    "runtime_probe",
                    "run",
                    "--no-cache",
                    "--cache-dir",
                    str(cache_dir),
                    "--timeout",
                    "10",
                    "--json-out",
                    str(json_out),
                ],
                timeout=90,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"runtime_probe run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertTrue(json_out.exists(), "Expected --json-out report file")
            report = json.loads(json_out.read_text(encoding="utf-8"))
            _assert_host_report_schema(self, report, require_all_probes_when_online=True)
            for probe in report["probes"]:
                self.assertFalse(
                    probe["cached"],
                    f"Probe {probe['probe_id']} unexpectedly marked cached under --no-cache",
                )
            if cache_dir.exists():
                self.assertEqual(
                    list(cache_dir.glob("*.json")),
                    [],
                    "--no-cache must not persist cache JSON files",
                )

    def test_cli_graded_caching_status_clear_and_corrupt_resilience(self) -> None:
        fast_probes = (
            "nvml_and_driver_health",
            "unified_memory_bounds",
            "mps_backend_availability",
        )
        probes_arg = ",".join(fast_probes)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            cache_dir = tmp_path / "cache"
            out1 = tmp_path / "run1.json"
            out2 = tmp_path / "run2.json"
            out3 = tmp_path / "run3.json"
            out4 = tmp_path / "run4.json"

            # Run 1: populate cache (subset of fast probes; full 8-probe suite is
            # covered by test_cli_run_no_cache_and_schema)
            p1 = _run_cli(
                [
                    "-m",
                    "runtime_probe",
                    "run",
                    "--probes",
                    probes_arg,
                    "--cache-dir",
                    str(cache_dir),
                    "--timeout",
                    "10",
                    "--json-out",
                    str(out1),
                ],
                timeout=60,
            )
            self.assertEqual(p1.returncode, 0, p1.stderr)
            r1 = json.loads(out1.read_text(encoding="utf-8"))
            _assert_host_report_schema(self, r1, require_all_probes_when_online=False)
            for probe in r1["probes"]:
                self.assertFalse(probe["cached"])

            # cache status must succeed
            p_status = _run_cli(
                ["-m", "runtime_probe", "cache", "status", "--cache-dir", str(cache_dir)],
                timeout=30,
            )
            self.assertEqual(p_status.returncode, 0, p_status.stderr)

            # Run 2: cacheable statuses hit cache, SKIPPED/ERROR never cached
            p2 = _run_cli(
                [
                    "-m",
                    "runtime_probe",
                    "run",
                    "--probes",
                    probes_arg,
                    "--cache-dir",
                    str(cache_dir),
                    "--timeout",
                    "10",
                    "--json-out",
                    str(out2),
                ],
                timeout=60,
            )
            self.assertEqual(p2.returncode, 0, p2.stderr)
            r2 = json.loads(out2.read_text(encoding="utf-8"))
            _assert_host_report_schema(self, r2, require_all_probes_when_online=False)

            r1_by_id = {p["probe_id"]: p for p in r1["probes"]}
            r2_by_id = {p["probe_id"]: p for p in r2["probes"]}
            self.assertEqual(set(r1_by_id.keys()), set(fast_probes))
            self.assertEqual(set(r2_by_id.keys()), set(fast_probes))
            for pid in fast_probes:
                prev_status = r1_by_id[pid]["status"]
                if prev_status in CACHEABLE_PROBE_STATUSES:
                    self.assertTrue(
                        r2_by_id[pid]["cached"],
                        f"Expected cache hit for {pid} (status={prev_status})",
                    )
                elif prev_status in NON_CACHEABLE_PROBE_STATUSES:
                    self.assertFalse(
                        r2_by_id[pid]["cached"],
                        f"{pid} with {prev_status} must NEVER be cached",
                    )

            # Corrupt every cache file and verify graceful recovery without crash
            cache_files = list(cache_dir.rglob("*"))
            corrupted_any = False
            for cf in cache_files:
                if cf.is_file():
                    cf.write_text("{not-valid-json", encoding="utf-8")
                    corrupted_any = True
            if any(p["status"] in CACHEABLE_PROBE_STATUSES for p in r1["probes"]):
                self.assertTrue(corrupted_any, "Expected cache files on disk for cacheable probes")

            p3 = _run_cli(
                [
                    "-m",
                    "runtime_probe",
                    "run",
                    "--probes",
                    probes_arg,
                    "--cache-dir",
                    str(cache_dir),
                    "--timeout",
                    "10",
                    "--json-out",
                    str(out3),
                ],
                timeout=60,
            )
            self.assertEqual(p3.returncode, 0, p3.stderr)
            r3 = json.loads(out3.read_text(encoding="utf-8"))
            _assert_host_report_schema(self, r3, require_all_probes_when_online=False)
            for probe in r3["probes"]:
                self.assertFalse(
                    probe["cached"],
                    f"Corrupt cache entry for {probe['probe_id']} must trigger miss/regeneration",
                )

            # cache clear must wipe cache and force fresh run
            p_clear = _run_cli(
                ["-m", "runtime_probe", "cache", "clear", "--cache-dir", str(cache_dir)],
                timeout=30,
            )
            self.assertEqual(p_clear.returncode, 0, p_clear.stderr)

            p4 = _run_cli(
                [
                    "-m",
                    "runtime_probe",
                    "run",
                    "--probes",
                    probes_arg,
                    "--cache-dir",
                    str(cache_dir),
                    "--timeout",
                    "10",
                    "--json-out",
                    str(out4),
                ],
                timeout=60,
            )
            self.assertEqual(p4.returncode, 0, p4.stderr)
            r4 = json.loads(out4.read_text(encoding="utf-8"))
            _assert_host_report_schema(self, r4, require_all_probes_when_online=False)
            for probe in r4["probes"]:
                self.assertFalse(probe["cached"], f"Post-clear {probe['probe_id']} should not be cached")

    def test_rfc_document_presence_and_required_sections(self) -> None:
        rfc_path = REPO_ROOT / "docs" / "RFC_RUNTIME_CAPABILITY_PROBES.md"
        self.assertTrue(rfc_path.is_file(), f"Missing RFC draft: {rfc_path}")
        content = rfc_path.read_text(encoding="utf-8")
        lower = content.lower()
        self.assertGreater(len(content), 1500, "RFC document appears unexpectedly short")

        required_topics = [
            ("probe model / schema", ("probe", "schema", "probestatus")),
            ("caching / grading / ttl", ("cache", "ttl", "sha")),
            ("watchdog", ("watchdog", "killpg")),
            ("xavier / jetson hooks", ("xavier", "jetson")),
            ("multi-host evidence", ("yuan-ms-7a94", "ppu", "mac-mini")),
            ("known failure modes", ("998", "cuda_version", "_scaled_mm")),
        ]
        for label, keywords in required_topics:
            for kw in keywords:
                self.assertIn(
                    kw,
                    lower,
                    f"RFC missing expected {label} term '{kw}'",
                )

    def test_live_host_probe_reports_present_and_valid(self) -> None:
        reports_dir = REPO_ROOT / "reports" / "runtime_probe"
        self.assertTrue(reports_dir.is_dir(), f"Missing reports directory: {reports_dir}")
        reports = _collect_json_reports(reports_dir, "host_alias")
        for host in EXPECTED_PROBE_HOSTS:
            self.assertIn(
                host,
                reports,
                f"Missing HostReport for '{host}' in {reports_dir} (found: {sorted(reports.keys())})",
            )
            _assert_host_report_schema(
                self, reports[host], require_all_probes_when_online=True
            )


class TestDirection2ReliabilityHarnessAcceptance(unittest.TestCase):
    """Direction 2: Serving Reliability & Determinism Harness CLI and host reports."""

    def test_cli_all_checks_schema_and_host_graceful_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_out = Path(tmpdir) / "harness_report.json"
            proc = _run_cli(
                [
                    "-m",
                    "reliability_harness",
                    "--checks",
                    "all",
                    "--timeout",
                    "15",
                    "--json-out",
                    str(json_out),
                ],
                timeout=90,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"reliability_harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertTrue(json_out.exists(), "Expected --json-out harness report")
            report = json.loads(json_out.read_text(encoding="utf-8"))
            _assert_harness_report_schema(self, report, require_all_checks_when_online=True)

            env_info = report["environment"]
            cuda_available = bool(
                env_info.get("cuda_available")
                or env_info.get("gpu_name")
                or env_info.get("cuda_version")
            )
            # On CPU-only hosts without a working CUDA runtime, CUDA-only checks
            # must degrade gracefully to SKIPPED while deterministic state-machine
            # checks run cleanly.
            checks = report["checks"]
            if not cuda_available:
                for cuda_check_id in ("cudagraph_uaf", "cross_stream_hang", "fp8_exactness"):
                    self.assertEqual(
                        checks[cuda_check_id]["status"],
                        "SKIPPED",
                        f"Expected SKIPPED on CPU-only host for {cuda_check_id}, got {checks[cuda_check_id]}",
                    )
            else:
                for cid in HARNESS_CHECK_IDS:
                    self.assertIn(
                        checks[cid]["status"],
                        {"PASS", "FINDING", "SKIPPED"},
                        f"Unexpected failure/error status for {cid}: {checks[cid]}",
                    )

            self.assertIn(
                checks["p2p_batch_memcpy"]["status"],
                {"PASS", "FINDING"},
                f"Deterministic p2p_batch_memcpy state-machine check should run cleanly: {checks['p2p_batch_memcpy']}",
            )

    def test_live_host_harness_reports_present_and_valid(self) -> None:
        reports_dir = REPO_ROOT / "reports" / "reliability_harness"
        self.assertTrue(reports_dir.is_dir(), f"Missing reports directory: {reports_dir}")
        reports = _collect_json_reports(reports_dir, "host")
        for host in EXPECTED_HARNESS_HOSTS:
            self.assertIn(
                host,
                reports,
                f"Missing HarnessReport for '{host}' in {reports_dir} (found: {sorted(reports.keys())})",
            )
            _assert_harness_report_schema(
                self, reports[host], require_all_checks_when_online=True
            )


class TestDirection3VllmEntryPointsAcceptance(unittest.TestCase):
    """Direction 3: Snapshots, non-duplication matrix, proposal, checklist, and prototype invariants."""

    def test_snapshots_exist_parse_and_include_comments(self) -> None:
        snapshots_dir = REPO_ROOT / "vllm_entry_points" / "snapshots"
        self.assertTrue(snapshots_dir.is_dir(), f"Missing snapshots dir: {snapshots_dir}")

        issue_files = (
            "vllm_73655.json",
            "vllm_75277.json",
            "vllm_67834.json",
            "vllm_48613.json",
        )
        for fname in issue_files:
            fpath = snapshots_dir / fname
            self.assertTrue(fpath.is_file(), f"Missing snapshot file: {fpath}")
            data = json.loads(fpath.read_text(encoding="utf-8"))
            self.assertIsInstance(data, dict, f"{fname} should parse to a JSON object")
            self.assertTrue(
                _has_comments_payload(data),
                f"{fname} must include issue/PR comments data",
            )

        excl_path = snapshots_dir / "exclusion_and_related_prs.json"
        self.assertTrue(excl_path.is_file(), f"Missing {excl_path}")
        excl_data = json.loads(excl_path.read_text(encoding="utf-8"))
        excl_text = json.dumps(excl_data)
        for pr_num in ("73613", "73619", "73623", "55173", "75279"):
            self.assertIn(pr_num, excl_text, f"Missing #{pr_num} in {excl_path.name}")

        summary_md = snapshots_dir / "UPSTREAM_SNAPSHOTS_SUMMARY.md"
        self.assertTrue(summary_md.is_file(), f"Missing {summary_md}")

    def test_docs_and_non_duplication_matrix(self) -> None:
        base = REPO_ROOT / "vllm_entry_points"
        matrix_path = base / "NON_DUPLICATION_MATRIX.md"
        self.assertTrue(matrix_path.is_file(), f"Missing {matrix_path}")
        matrix_text = matrix_path.read_text(encoding="utf-8")
        for ref in ("#73613", "#73619", "#73623", "#55173", "#73655"):
            self.assertIn(
                ref,
                matrix_text,
                f"NON_DUPLICATION_MATRIX.md must explicitly address {ref}",
            )

        for doc_name in (
            "ENTRY_POINT_PROPOSAL.md",
            "PR_CHECKLIST_REVIEW.md",
            "cudagraph_metrics_sync_note.md",
        ):
            doc_path = base / doc_name
            self.assertTrue(doc_path.is_file(), f"Missing {doc_path}")
            self.assertGreater(
                len(doc_path.read_text(encoding="utf-8").strip()),
                100,
                f"{doc_name} appears empty or stubbed",
            )

        checklist_text = (base / "PR_CHECKLIST_REVIEW.md").read_text(encoding="utf-8")
        self.assertIn("AGENTS.md", checklist_text)

    def test_prototype_and_fixtures_import_and_core_invariants(self) -> None:
        base = REPO_ROOT / "vllm_entry_points"
        proto_path = base / "hybrid_vision_eviction.py"
        fixtures_path = base / "fixtures" / "sanitized_multimodal_traces.py"
        self.assertTrue(proto_path.is_file(), f"Missing {proto_path}")
        self.assertTrue(fixtures_path.is_file(), f"Missing {fixtures_path}")

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))

        import importlib

        evict_mod = importlib.import_module("vllm_entry_points.hybrid_vision_eviction")
        traces_mod = importlib.import_module(
            "vllm_entry_points.fixtures.sanitized_multimodal_traces"
        )

        for symbol in (
            "dense_time_aware_attention_ref",
            "OptionAPagedFAPlanner",
            "OptionBCompactionFAPlanner",
            "PrefixCacheRegistry",
        ):
            self.assertTrue(
                hasattr(evict_mod, symbol),
                f"hybrid_vision_eviction missing required symbol '{symbol}'",
            )

        # Black-box check on dense_time_aware_attention_ref:
        # Masked (dead) tokens must contribute zero weight to attention output.
        ref_fn = evict_mod.dense_time_aware_attention_ref
        sig = inspect.signature(ref_fn)
        self.assertGreaterEqual(len(sig.parameters), 4)

        q = [[1.0, 0.0, 0.5, -0.5]]
        k = [
            [1.0, 0.0, 0.5, -0.5],   # live token 0
            [0.2, 2.0, -1.0, 3.0],   # dead token 1 (large magnitude if unmasked)
            [0.5, 0.5, 0.0, 0.0],    # live token 2
        ]
        v = [
            [1.0, 2.0, 3.0, 4.0],
            [999.0, -999.0, 500.0, -500.0],
            [-1.0, 0.0, 1.0, 2.0],
        ]
        dead_mask = [False, True, False]
        out_full = ref_fn(q, k, v, dead_mask)
        out_compact = ref_fn(q, [k[0], k[2]], [v[0], v[2]], [False, False])

        # Normalize potential [1, D] vs [D] or tensor-like return to flat floats
        def _flatten(val: Any) -> list[float]:
            if hasattr(val, "tolist"):
                val = val.tolist()
            if isinstance(val, (list, tuple)) and val and isinstance(val[0], (list, tuple)):
                return [float(x) for row in val for x in row]
            return [float(x) for x in val]

        f_full = _flatten(out_full)
        f_compact = _flatten(out_compact)
        self.assertEqual(len(f_full), len(f_compact))
        max_diff = max(abs(a - b) for a, b in zip(f_full, f_compact))
        self.assertLess(
            max_diff,
            1e-5,
            f"dense_time_aware_attention_ref leaked dead-mask values (diff={max_diff})",
        )

        # Verify trace fixture module contains sanitized offset-only sweep logic
        traces_src = fixtures_path.read_text(encoding="utf-8")
        for block_sz in ("64", "128", "528", "1568"):
            self.assertIn(block_sz, traces_src)
        self.assertTrue(
            hasattr(traces_mod, "__file__"),
            "sanitized_multimodal_traces module should import cleanly",
        )


class TestIntegrityAndNonDestructiveBoundaries(unittest.TestCase):
    """Integrity: upstream repos untouched and no tests/__init__.py or tests/conftest.py."""

    def test_no_root_tests_init_or_conftest(self) -> None:
        self.assertFalse(
            (REPO_ROOT / "tests" / "__init__.py").exists(),
            "tests/__init__.py must NOT exist (disjoint M1/M2/M3/QA ownership)",
        )
        self.assertFalse(
            (REPO_ROOT / "tests" / "conftest.py").exists(),
            "tests/conftest.py must NOT exist (disjoint M1/M2/M3/QA ownership)",
        )

    def test_upstream_repos_unmodified(self) -> None:
        if not UPSTREAM_PRS_ROOT.is_dir():
            self.skipTest("Running outside local ThinkBook workspace (no upstream-prs dir)")

        for repo_name in ("vllm", "sglang"):
            repo_dir = UPSTREAM_PRS_ROOT / repo_name
            if not (repo_dir / ".git").exists():
                self.skipTest(f"Missing git checkout: {repo_dir}")
            proc = subprocess.run(
                ["git", "-C", str(repo_dir), "status", "--short"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                proc.stdout.strip(),
                "",
                f"Upstream checkout {repo_dir} was unexpectedly modified:\n{proc.stdout}",
            )


if __name__ == "__main__":
    unittest.main()
