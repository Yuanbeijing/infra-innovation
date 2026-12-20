"""Command-line interface for runtime_probe."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from runtime_probe.cache import ProbeCache
from runtime_probe.probes import PROBE_ORDER, run_all_probes
from runtime_probe.ssh_runner import run_remote_hosts


def _parse_probes_arg(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(PROBE_ORDER)
    items = [p.strip() for p in raw.split(",") if p.strip()]
    unknown = [p for p in items if p not in PROBE_ORDER]
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown probe(s): {', '.join(unknown)}")
    return items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="runtime_probe",
        description="Cross-platform 1-shot runtime capability probe CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run capability probes on the current host")
    run_p.add_argument(
        "--probes",
        default=list(PROBE_ORDER),
        type=_parse_probes_arg,
        help="Comma-separated probe IDs or 'all'",
    )
    run_p.add_argument("--timeout", type=float, default=10.0, help="Per-probe watchdog timeout (s)")
    run_p.add_argument("--cache-dir", default=None, help="Cache directory path")
    run_p.add_argument("--no-cache", action="store_true", help="Disable capability cache")
    run_p.add_argument("--force", action="store_true", help="Bypass cache read and re-run probes")
    run_p.add_argument("--host-alias", default="local", help="Host alias recorded in report")
    run_p.add_argument("--host-busy", action="store_true", help="Skip GPU probes when host GPUs are busy")
    run_p.add_argument("--json-out", default=None, help="Optional output JSON report path")

    rem_p = sub.add_parser("remote", help="Run capability probes across local and SSH hosts")
    rem_p.add_argument(
        "--hosts",
        default="local,yuan-ms-7a94,ppu,mac-mini,xavier",
        help="Comma-separated host aliases",
    )
    rem_p.add_argument(
        "--probes",
        default=list(PROBE_ORDER),
        type=_parse_probes_arg,
        help="Comma-separated probe IDs or 'all'",
    )
    rem_p.add_argument("--timeout", type=float, default=15.0, help="Per-probe timeout (s)")
    rem_p.add_argument("--out-dir", default=None, help="Directory for per-host and summary JSON reports")
    rem_p.add_argument("--no-cache", action="store_true", help="Disable capability cache")

    cache_p = sub.add_parser("cache", help="Inspect or clear the capability probe cache")
    cache_p.add_argument("action", choices=["status", "clear"], help="Cache action")
    cache_p.add_argument("--cache-dir", default=None, help="Cache directory path")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "run":
        probe_ids = list(args.probes)
        cache = None if args.no_cache else ProbeCache(cache_dir=args.cache_dir)
        report = run_all_probes(
            probe_ids=probe_ids,
            host_alias=args.host_alias,
            timeout_s=args.timeout,
            cache=cache,
            force=args.force,
            host_busy=args.host_busy,
        )
        payload = report.to_json(indent=2)
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return 0

    if args.command == "remote":
        probe_ids = list(args.probes)
        hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
        reports = run_remote_hosts(
            hosts=hosts,
            probe_ids=probe_ids,
            timeout_s=args.timeout,
            out_dir=args.out_dir,
            no_cache=args.no_cache,
        )
        summary = {
            h: {
                "host_status": r.host_status,
                "probes": {p.probe_id: p.status.value for p in r.probes},
                "diagnostics": r.diagnostics,
            }
            for h, r in reports.items()
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "cache":
        cache = ProbeCache(cache_dir=args.cache_dir)
        if args.action == "status":
            print(json.dumps(cache.status(), indent=2))
        else:
            removed = cache.clear()
            print(json.dumps({"cleared": removed, "cache_dir": str(cache.cache_dir)}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
