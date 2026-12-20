"""Isolated subprocess watchdog and check orchestration for reliability_harness."""

from __future__ import annotations

from dataclasses import dataclass
import os
import signal
import subprocess
import threading
import time
from typing import Any, Callable

from reliability_harness.schema import (
    CheckResult,
    CheckStatus,
    HarnessReport,
    HostStatus,
    collect_environment,
)


DEFAULT_HEARTBEAT_MARKER = "HARNESS_HEARTBEAT:ENTERING_TARGET"


@dataclass
class WatchdogOutcome:
    """Result from executing a command under process-group watchdog control."""

    timed_out: bool
    returncode: int | None
    stdout: str
    stderr: str
    duration_ms: float
    killed_pg: bool
    heartbeat_seen: bool


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _kill_pg_safe(pgid: int, sig: signal.Signals) -> bool:
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _pg_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def run_isolated_command(
    cmd: list[str],
    *,
    timeout_s: float,
    grace_s: float = 1.0,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    heartbeat_marker: str = DEFAULT_HEARTBEAT_MARKER,
) -> WatchdogOutcome:
    """Run `cmd` in an isolated POSIX session/process group with SIGTERM->SIGKILL watchdog.

    Guarantees entire process-group teardown (`SIGKILL`) on timeout, exception,
    KeyboardInterrupt, SIGTERM/SIGHUP (when invoked on the main thread), and
    normal exit if any grandchild remains alive in the group.
    """
    merged_env = os.environ.copy()
    merged_env["PYTHONUNBUFFERED"] = "1"
    merged_env["HARNESS_PARENT_PID"] = str(os.getpid())
    if env:
        merged_env.update(env)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env=merged_env,
        cwd=cwd,
    )
    pgid = proc.pid

    prev_handlers: dict[int, Any] = {}
    is_main = threading.current_thread() is threading.main_thread()
    if is_main:
        def _on_term_signal(signum: int, _frame: Any) -> None:
            _kill_pg_safe(pgid, signal.SIGKILL)
            raise SystemExit(128 + signum)

        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is None:
                continue
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_term_signal)
            except (OSError, ValueError):
                pass

    timed_out = False
    killed_pg = False
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []

    try:
        try:
            out, err = proc.communicate(timeout=timeout_s)
            stdout_parts.append(_coerce_text(out))
            stderr_parts.append(_coerce_text(err))
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            stdout_parts.append(_coerce_text(exc.stdout))
            stderr_parts.append(_coerce_text(exc.stderr))
            if _kill_pg_safe(pgid, signal.SIGTERM):
                killed_pg = True

            deadline = time.monotonic() + max(0.05, grace_s)
            child_drained = False
            try:
                out_after, err_after = proc.communicate(timeout=max(0.05, grace_s))
                stdout_parts.append(_coerce_text(out_after))
                stderr_parts.append(_coerce_text(err_after))
                child_drained = True
            except subprocess.TimeoutExpired as exc2:
                stdout_parts.append(_coerce_text(exc2.stdout))
                stderr_parts.append(_coerce_text(exc2.stderr))

            # Wait up to remaining grace_s if direct child exited early while a
            # grandchild in the same process group (e.g. with DEVNULL stdio) lives on.
            if child_drained:
                while time.monotonic() < deadline:
                    if not _pg_alive(pgid):
                        break
                    time.sleep(0.02)

            # Always escalate to SIGKILL on the entire process group so no
            # SIGTERM-ignoring grandchild survives even after direct child exit.
            if _kill_pg_safe(pgid, signal.SIGKILL):
                killed_pg = True

            if not child_drained:
                try:
                    out_kill, err_kill = proc.communicate(timeout=2.0)
                    stdout_parts.append(_coerce_text(out_kill))
                    stderr_parts.append(_coerce_text(err_kill))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.poll() is None:
                proc.wait()
        except BaseException:
            if _kill_pg_safe(pgid, signal.SIGKILL):
                killed_pg = True
            if proc.poll() is None:
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise
    finally:
        # Even after normal direct-child exit, ensure no lingering grandchild
        # escaped inside the isolated process group.
        if _pg_alive(pgid):
            if _kill_pg_safe(pgid, signal.SIGKILL):
                killed_pg = True
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError):
                pass

    duration_ms = (time.perf_counter() - t0) * 1000.0
    stdout_text = "".join(stdout_parts)
    stderr_text = "".join(stderr_parts)
    heartbeat_seen = (
        heartbeat_marker in stdout_text or heartbeat_marker in stderr_text
    )

    return WatchdogOutcome(
        timed_out=timed_out,
        returncode=proc.returncode,
        stdout=stdout_text,
        stderr=stderr_text,
        duration_ms=round(duration_ms, 2),
        killed_pg=killed_pg,
        heartbeat_seen=heartbeat_seen,
    )


def get_check_registry() -> dict[str, Callable[..., CheckResult]]:
    """Lazily assemble check registry without importing GPU libraries."""
    from reliability_harness.checks.cross_stream_hang import run_check as run_hang
    from reliability_harness.checks.cudagraph_uaf import run_check as run_uaf
    from reliability_harness.checks.fp8_exactness import run_check as run_fp8
    from reliability_harness.checks.p2p_batch_memcpy import run_check as run_p2p

    return {
        "cudagraph_uaf": run_uaf,
        "cross_stream_hang": run_hang,
        "fp8_exactness": run_fp8,
        "p2p_batch_memcpy": run_p2p,
    }


def resolve_check_ids(checks_arg: str | list[str] | None) -> list[str]:
    """Parse check selection string/list into canonical ordered check IDs."""
    registry = get_check_registry()
    all_ids = list(registry.keys())
    if checks_arg is None or checks_arg == "all":
        return all_ids
    if isinstance(checks_arg, str):
        requested = [part.strip() for part in checks_arg.split(",") if part.strip()]
    else:
        requested = [str(part).strip() for part in checks_arg if str(part).strip()]

    if not requested or requested == ["all"]:
        return all_ids

    unknown = [cid for cid in requested if cid not in registry]
    if unknown:
        raise ValueError(
            f"Unknown check(s): {', '.join(unknown)}. Valid checks: {', '.join(all_ids)}"
        )
    # Preserve user order without duplicates
    seen: set[str] = set()
    deduped: list[str] = []
    for cid in requested:
        if cid not in seen:
            seen.add(cid)
            deduped.append(cid)
    return deduped


def run_checks(
    check_ids: str | list[str] | None = "all",
    *,
    timeout_s: float = 30.0,
    host_alias: str | None = None,
    host_status: HostStatus = "ONLINE",
    skip_gpu_reason: str | None = None,
    check_kwargs: dict[str, dict[str, Any]] | None = None,
) -> HarnessReport:
    """Execute selected reliability checks and build a HarnessReport."""
    selected = resolve_check_ids(check_ids)
    registry = get_check_registry()
    allow_gpu_query = skip_gpu_reason is None
    env_info = collect_environment(allow_gpu_query=allow_gpu_query)
    host_label = host_alias or str(env_info.get("hostname") or "local")

    diagnostics: list[str] = []
    if skip_gpu_reason:
        diagnostics.append(f"GPU sub-checks skipped: {skip_gpu_reason}")

    results: dict[str, CheckResult] = {}
    for cid in selected:
        fn = registry[cid]
        extra = dict((check_kwargs or {}).get(cid, {}))
        t0 = time.perf_counter()
        try:
            res = fn(
                timeout_s=timeout_s,
                skip_gpu_reason=skip_gpu_reason,
                **extra,
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            res = CheckResult(
                check_id=cid,
                status=CheckStatus.ERROR,
                duration_ms=elapsed,
                summary=f"Unhandled check exception: {type(exc).__name__}: {exc}",
                metrics={"error_type": type(exc).__name__, "error": str(exc)},
                findings=[f"{cid} raised {type(exc).__name__}: {exc}"],
            )
        results[cid] = res

    return HarnessReport(
        host=host_label,
        host_status=host_status,
        environment=env_info,
        checks=results,
        diagnostics=diagnostics,
    )
