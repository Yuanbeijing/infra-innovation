"""Process-group watchdog for isolated capability probe execution."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

HEARTBEAT_MARKER = "PROBE_HEARTBEAT:ENTERING_TARGET"


@dataclass(slots=True)
class WatchdogOutcome:
    """Result of executing a command or callable inside an isolated process group."""

    timed_out: bool
    hang_detected: bool
    heartbeat_seen: bool
    returncode: int | None
    stdout: str
    stderr: str
    duration_ms: float
    termination_signal: str | None = None


def _build_command(cmd_or_callable: Sequence[str] | str | Callable[[], object]) -> list[str]:
    if isinstance(cmd_or_callable, str):
        return [sys.executable, "-u", "-c", cmd_or_callable]
    if isinstance(cmd_or_callable, Sequence):
        return [str(x) for x in cmd_or_callable]
    if callable(cmd_or_callable):
        mod = getattr(cmd_or_callable, "__module__", None)
        qual = getattr(cmd_or_callable, "__qualname__", None)
        if not mod or not qual or "<locals>" in qual:
            raise ValueError(
                "Callable passed to run_isolated_probe must be a top-level importable function."
            )
        snippet = (
            f"import importlib; "
            f"m = importlib.import_module({mod!r}); "
            f"fn = m; "
            f"[fn := getattr(fn, p) for p in {qual.split('.')!r}]; "
            f"fn()"
        )
        return [sys.executable, "-u", "-c", snippet]
    raise TypeError(f"Unsupported cmd_or_callable type: {type(cmd_or_callable)!r}")


def _drain_stream(stream: object, chunks: list[str]) -> None:
    if stream is None:
        return
    try:
        while True:
            chunk = stream.readline()  # type: ignore[attr-defined]
            if not chunk:
                break
            chunks.append(chunk)
    except (OSError, ValueError):
        pass
    finally:
        try:
            stream.close()  # type: ignore[attr-defined]
        except OSError:
            pass


def _kill_process_group(pgid: int, sig: signal.Signals) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        pass


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def run_isolated_probe(
    cmd_or_callable: Sequence[str] | str | Callable[[], object],
    timeout_s: float = 10.0,
    grace_s: float = 1.0,
    *,
    env: Mapping[str, str] | None = None,
    cwd: str | None = None,
) -> WatchdogOutcome:
    """Run a probe inside an isolated POSIX session/process group with SIGTERM->SIGKILL watchdog.

    Uses ``start_new_session=True`` and ``PYTHONUNBUFFERED=1``. Reads stdout/stderr
    concurrently on daemon threads to guarantee zero pipe-buffer deadlocks.
    Distinguishes ``HANG_DETECTED`` (``PROBE_HEARTBEAT:ENTERING_TARGET`` observed before
    timeout) from ``TIMED_OUT`` (timed out prior to target heartbeat).
    """
    cmd = _build_command(cmd_or_callable)
    child_env = dict(os.environ)
    if env:
        child_env.update({str(k): str(v) for k, v in env.items()})
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["PROBE_PARENT_PID"] = str(os.getpid())

    start = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=child_env,
        cwd=cwd,
        start_new_session=True,
    )
    pgid = proc.pid

    prev_handlers: dict[int, object] = {}
    if threading.current_thread() is threading.main_thread():
        def _on_term_signal(signum: int, _frame: object) -> None:
            _kill_process_group(pgid, signal.SIGKILL)
            raise SystemExit(128 + signum)

        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is None:
                continue
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _on_term_signal)
            except (OSError, ValueError):
                pass

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    t_out = threading.Thread(target=_drain_stream, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain_stream, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    timed_out = False
    termination_signal: str | None = None
    returncode: int | None = None

    try:
        try:
            returncode = proc.wait(timeout=max(0.05, float(timeout_s)))
        except subprocess.TimeoutExpired:
            timed_out = True
            termination_signal = "SIGTERM"
            _kill_process_group(pgid, signal.SIGTERM)
            deadline = time.monotonic() + max(0.05, float(grace_s))
            try:
                returncode = proc.wait(timeout=max(0.05, float(grace_s)))
            except subprocess.TimeoutExpired:
                returncode = None

            # Even if the direct child exited on SIGTERM, grandchildren in pgid may survive
            # and ignore SIGTERM; poll pgid until exit or grace_s expires, then escalate SIGKILL.
            while _pgid_alive(pgid):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    termination_signal = "SIGKILL"
                    _kill_process_group(pgid, signal.SIGKILL)
                    break
                time.sleep(min(0.02, remaining))

            if returncode is None:
                try:
                    returncode = proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    _kill_process_group(pgid, signal.SIGKILL)
                    returncode = proc.wait()
        except BaseException:
            _kill_process_group(pgid, signal.SIGKILL)
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            raise
    finally:
        if _pgid_alive(pgid):
            _kill_process_group(pgid, signal.SIGKILL)
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)  # type: ignore[arg-type]
            except (OSError, ValueError):
                pass

    t_out.join(timeout=1.5)
    t_err.join(timeout=1.5)

    duration_ms = round((time.monotonic() - start) * 1000.0, 2)
    stdout = "".join(stdout_chunks)
    stderr = "".join(stderr_chunks)
    heartbeat_seen = (HEARTBEAT_MARKER in stdout) or (HEARTBEAT_MARKER in stderr)
    hang_detected = timed_out and heartbeat_seen

    return WatchdogOutcome(
        timed_out=timed_out,
        hang_detected=hang_detected,
        heartbeat_seen=heartbeat_seen,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        duration_ms=duration_ms,
        termination_signal=termination_signal,
    )
