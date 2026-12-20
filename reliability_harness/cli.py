"""CLI entrypoint for reliability_harness."""

from __future__ import annotations

import argparse
import json
import os
import sys

from reliability_harness.remote import run_remote_hosts
from reliability_harness.runner import run_checks
from reliability_harness.schema import HostStatus


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m reliability_harness",
        description="Serving Reliability & Determinism Harness (Direction 2).",
    )
    sub = parser.add_subparsers(dest="subcommand")

    # Local `run` subcommand (also mirrors top-level flags when no subcommand is given)
    run_p = sub.add_parser("run", help="Run checks on the current host.")
    _add_local_run_args(run_p)

    rem_p = sub.add_parser(
        "remote", help="Run checks across remote SSH hosts with occupancy & /tmp guards."
    )
    rem_p.add_argument(
        "--hosts",
        default="yuan-ms-7a94,ppu",
        help="Comma-separated host aliases (default: yuan-ms-7a94,ppu).",
    )
    rem_p.add_argument(
        "--checks",
        default="all",
        help="Comma-separated check IDs or 'all' (default: all).",
    )
    rem_p.add_argument(
        "--timeout",
        type=float,
        default=35.0,
        help="Per-check timeout in seconds (default: 35.0).",
    )
    rem_p.add_argument(
        "--out-dir",
        default=None,
        help="Directory to write per-host JSON reports and summary.json.",
    )

    # Top-level flags so `python -m reliability_harness --checks all --timeout 30 --json-out report.json` works directly
    _add_local_run_args(parser)
    return parser


def _add_local_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--checks",
        default="all",
        help="Comma-separated check IDs or 'all' (default: all).",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-check timeout in seconds (default: 30.0).",
    )
    p.add_argument(
        "--json-out",
        default=None,
        help="Optional output path for JSON report.",
    )
    p.add_argument(
        "--host-alias",
        default=None,
        help="Override host label in report.",
    )
    p.add_argument(
        "--host-status",
        default="ONLINE",
        choices=["ONLINE", "BUSY", "UNREACHABLE", "AUTH_OR_HOSTKEY_ERROR", "ERROR"],
        help="Host status label (default: ONLINE).",
    )
    p.add_argument(
        "--skip-gpu-reason",
        default=None,
        help="Skip GPU sub-checks with explicit reason (e.g. BUSY).",
    )
    p.add_argument(
        "--dry-run-bisector",
        action="store_true",
        help="Run cross_stream_hang bisector in deterministic dry-run mode.",
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "remote":
        hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
        try:
            reports = run_remote_hosts(
                hosts,
                checks=args.checks,
                timeout_s=args.timeout,
                out_dir=args.out_dir,
            )
        except ValueError as exc:
            parser.error(str(exc))
        payload = {
            "schema_version": "1.0",
            "hosts": {h: r.to_dict() for h, r in reports.items()},
        }
        print(json.dumps(payload, indent=2))
        return 0

    host_status: HostStatus = args.host_status
    check_kwargs = (
        {"cross_stream_hang": {"dry_run_bisector": True}}
        if args.dry_run_bisector
        else None
    )
    try:
        report = run_checks(
            args.checks,
            timeout_s=args.timeout,
            host_alias=args.host_alias,
            host_status=host_status,
            skip_gpu_reason=args.skip_gpu_reason,
            check_kwargs=check_kwargs,
        )
    except ValueError as exc:
        parser.error(str(exc))
    rendered = report.to_json()
    if args.json_out:
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
