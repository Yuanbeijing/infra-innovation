"""Check 2: Cross-stream hang bisector with process-group watchdog."""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import json
import os
import signal
import sys
import time
from typing import Any, Callable

from reliability_harness.runner import DEFAULT_HEARTBEAT_MARKER, run_isolated_command
from reliability_harness.schema import CheckResult, CheckStatus


DEFAULT_M = 128
DEFAULT_K = 2560
DEFAULT_N = 9216
DEFAULT_ITERS = 32
DEFAULT_CELL_TIMEOUT_S = 7.0
BISECTOR_PROBE_TIMEOUT_S = 6.0


@dataclass
class CellSpec:
    """Specification for a single isolated cross-stream matrix or bisector cell."""

    cell_id: str
    kind: str
    m: int = DEFAULT_M
    k: int = DEFAULT_K
    n: int = DEFAULT_N
    iters: int = DEFAULT_ITERS
    side_stream: bool = False
    launch_blocking: bool = False
    timeout_s: float = DEFAULT_CELL_TIMEOUT_S


CellRunner = Callable[[CellSpec], dict[str, Any]]


def _default_matrix_cells(cell_timeout_s: float) -> list[CellSpec]:
    return [
        CellSpec(
            cell_id="default_stream_rowwise_scaled_mm",
            kind="rowwise_scaled_mm",
            side_stream=False,
            iters=DEFAULT_ITERS,
            timeout_s=cell_timeout_s,
        ),
        CellSpec(
            cell_id="side_stream_rowwise_scaled_mm",
            kind="rowwise_scaled_mm",
            side_stream=True,
            iters=DEFAULT_ITERS,
            timeout_s=cell_timeout_s,
        ),
        CellSpec(
            cell_id="side_stream_per_tensor_scaled_mm",
            kind="per_tensor_scaled_mm",
            side_stream=True,
            iters=DEFAULT_ITERS,
            timeout_s=cell_timeout_s,
        ),
        CellSpec(
            cell_id="side_stream_bf16_matmul_triton_control",
            kind="bf16_matmul_triton_control",
            side_stream=True,
            iters=DEFAULT_ITERS,
            timeout_s=cell_timeout_s,
        ),
    ]


def _bisector_cells() -> list[CellSpec]:
    return [
        CellSpec(
            cell_id="bisect_iters_1",
            kind="rowwise_scaled_mm",
            side_stream=True,
            iters=1,
            launch_blocking=False,
            timeout_s=BISECTOR_PROBE_TIMEOUT_S,
        ),
        CellSpec(
            cell_id="bisect_iters_16",
            kind="rowwise_scaled_mm",
            side_stream=True,
            iters=16,
            launch_blocking=False,
            timeout_s=BISECTOR_PROBE_TIMEOUT_S,
        ),
        CellSpec(
            cell_id="bisect_launch_blocking",
            kind="rowwise_scaled_mm",
            side_stream=True,
            iters=DEFAULT_ITERS,
            launch_blocking=True,
            timeout_s=BISECTOR_PROBE_TIMEOUT_S,
        ),
    ]


def _run_cell_subprocess(spec: CellSpec) -> dict[str, Any]:
    """Execute one cell in an isolated child process under SIGTERM/SIGKILL watchdog."""
    cmd = [
        sys.executable,
        "-m",
        "reliability_harness.checks.cross_stream_hang",
        "--worker",
        "--kind",
        spec.kind,
        "--M",
        str(spec.m),
        "--K",
        str(spec.k),
        "--N",
        str(spec.n),
        "--iters",
        str(spec.iters),
    ]
    if spec.side_stream:
        cmd.append("--side-stream")
    env = {"CUDA_LAUNCH_BLOCKING": "1"} if spec.launch_blocking else None

    outcome = run_isolated_command(
        cmd,
        timeout_s=spec.timeout_s,
        grace_s=1.0,
        env=env,
    )

    if outcome.timed_out:
        status = "HANG_TIMEOUT" if outcome.heartbeat_seen else "TIMED_OUT"
        return {
            "cell_id": spec.cell_id,
            "kind": spec.kind,
            "M": spec.m,
            "K": spec.k,
            "N": spec.n,
            "iters": spec.iters,
            "side_stream": spec.side_stream,
            "launch_blocking": spec.launch_blocking,
            "status": status,
            "duration_ms": outcome.duration_ms,
            "killed_pg": outcome.killed_pg,
            "heartbeat_seen": outcome.heartbeat_seen,
        }

    # Parse final JSON line from worker stdout if present
    payload: dict[str, Any] = {}
    for line in reversed(outcome.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                payload = json.loads(stripped)
                break
            except Exception:
                pass

    if outcome.returncode == 0 and payload.get("status"):
        return {
            "cell_id": spec.cell_id,
            "kind": spec.kind,
            "M": spec.m,
            "K": spec.k,
            "N": spec.n,
            "iters": spec.iters,
            "side_stream": spec.side_stream,
            "launch_blocking": spec.launch_blocking,
            "status": payload["status"],
            "duration_ms": outcome.duration_ms,
            "worker_ms": payload.get("elapsed_ms"),
            "detail": payload.get("detail"),
        }

    return {
        "cell_id": spec.cell_id,
        "kind": spec.kind,
        "M": spec.m,
        "K": spec.k,
        "N": spec.n,
        "iters": spec.iters,
        "side_stream": spec.side_stream,
        "launch_blocking": spec.launch_blocking,
        "status": payload.get("status", "ERROR"),
        "duration_ms": outcome.duration_ms,
        "returncode": outcome.returncode,
        "detail": payload.get("detail") or outcome.stderr.strip()[-400:],
    }


def _dry_run_cell_runner(spec: CellSpec) -> dict[str, Any]:
    """Deterministic simulated runner demonstrating SM89 Stream-K hang bisection."""
    hangs = (
        spec.kind == "rowwise_scaled_mm"
        and spec.side_stream
        and not spec.launch_blocking
        and spec.iters >= 16
    )
    status = "HANG_TIMEOUT" if hangs else "PASS"
    return {
        "cell_id": spec.cell_id,
        "kind": spec.kind,
        "M": spec.m,
        "K": spec.k,
        "N": spec.n,
        "iters": spec.iters,
        "side_stream": spec.side_stream,
        "launch_blocking": spec.launch_blocking,
        "status": status,
        "duration_ms": 12.5 if not hangs else spec.timeout_s * 1000.0,
        "simulated": True,
    }


def _cuda_available_for_check() -> tuple[bool, str | None]:
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "CUDA unavailable"
        return True, None
    except Exception as exc:
        return False, f"PyTorch unavailable: {type(exc).__name__}"


def run_check(
    *,
    timeout_s: float = 30.0,
    skip_gpu_reason: str | None = None,
    cell_timeout_s: float | None = None,
    dry_run_bisector: bool = False,
    cell_runner: CellRunner | None = None,
    **_: Any,
) -> CheckResult:
    """Execute Check 2: isolated cross-stream hang matrix + bounded bisector."""
    t0 = time.perf_counter()
    effective_cell_timeout = (
        float(cell_timeout_s)
        if cell_timeout_s is not None
        else min(DEFAULT_CELL_TIMEOUT_S, max(6.0, float(timeout_s) / 4.0))
    )

    if cell_runner is None and not dry_run_bisector:
        if skip_gpu_reason is not None:
            return CheckResult(
                check_id="cross_stream_hang",
                status=CheckStatus.SKIPPED,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                summary=f"Cross-stream hang matrix skipped ({skip_gpu_reason})",
                metrics={"skip_reason": skip_gpu_reason},
            )
        cuda_ok, reason = _cuda_available_for_check()
        if not cuda_ok:
            return CheckResult(
                check_id="cross_stream_hang",
                status=CheckStatus.SKIPPED,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                summary=f"Cross-stream hang matrix skipped ({reason})",
                metrics={"skip_reason": reason},
            )

    runner_fn: CellRunner
    if cell_runner is not None:
        runner_fn = cell_runner
    elif dry_run_bisector:
        runner_fn = _dry_run_cell_runner
    else:
        runner_fn = _run_cell_subprocess

    matrix_specs = _default_matrix_cells(effective_cell_timeout)
    matrix_results: dict[str, dict[str, Any]] = {}
    cases: list[dict[str, Any]] = []
    for spec in matrix_specs:
        res = runner_fn(spec)
        matrix_results[spec.cell_id] = res
        cases.append(res)

    cell_a = matrix_results["default_stream_rowwise_scaled_mm"]
    cell_b = matrix_results["side_stream_rowwise_scaled_mm"]
    cell_c = matrix_results["side_stream_per_tensor_scaled_mm"]
    cell_d = matrix_results["side_stream_bf16_matmul_triton_control"]

    # Check if torch._scaled_mm is unsupported on this device (e.g. non-FP8 arch)
    scaled_mm_statuses = {cell_a["status"], cell_b["status"], cell_c["status"]}
    if "SKIPPED" in scaled_mm_statuses and cell_d["status"] == "PASS":
        return CheckResult(
            check_id="cross_stream_hang",
            status=CheckStatus.SKIPPED,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary="torch._scaled_mm FP8 unsupported on device; BF16/Triton control passed",
            metrics={
                "dry_run": dry_run_bisector,
                "cell_statuses": {k: v["status"] for k, v in matrix_results.items()},
            },
            cases=cases,
        )

    bisector_ran = False
    bisector_results: list[dict[str, Any]] = []
    if (
        cell_b["status"] == "HANG_TIMEOUT"
        and cell_a["status"] == "PASS"
        and cell_c["status"] == "PASS"
        and cell_d["status"] == "PASS"
    ):
        bisector_ran = True
        for bspec in _bisector_cells()[:3]:
            bres = runner_fn(bspec)
            bisector_results.append(bres)
            cases.append(bres)

    metrics: dict[str, Any] = {
        "shape": {"M": DEFAULT_M, "K": DEFAULT_K, "N": DEFAULT_N, "iters": DEFAULT_ITERS},
        "cell_timeout_s": effective_cell_timeout,
        "dry_run_bisector": dry_run_bisector,
        "bisector_ran": bisector_ran,
        "cell_statuses": {c["cell_id"]: c["status"] for c in cases},
    }

    if bisector_ran:
        bisect_map = {b["cell_id"]: b["status"] for b in bisector_results}
        isolated_stream_k = (
            bisect_map.get("bisect_iters_1") == "PASS"
            and bisect_map.get("bisect_iters_16") == "HANG_TIMEOUT"
            and bisect_map.get("bisect_launch_blocking") == "PASS"
        )
        metrics["isolated_stream_k_race"] = isolated_stream_k
        finding_msg = "SM89/CUTLASS rowwise torch._scaled_mm side-stream hang isolated"
        if not isolated_stream_k:
            finding_msg += f" (bisector states: {bisect_map})"
        return CheckResult(
            check_id="cross_stream_hang",
            status=CheckStatus.FINDING,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=finding_msg,
            metrics=metrics,
            cases=cases,
            findings=[finding_msg],
            remediation=(
                "Upgrade PyTorch to include commit 252bb4a398 (passes current CUDA "
                "stream to CUTLASS 2.x Stream-K gemm.initialize), or avoid rowwise "
                "torch._scaled_mm on non-default streams/CUDA graphs (fall back to "
                "default stream or per-tensor cuBLASLt)."
            ),
        )

    all_pass = all(c["status"] == "PASS" for c in matrix_results.values())
    if all_pass:
        return CheckResult(
            check_id="cross_stream_hang",
            status=CheckStatus.PASS,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary="All 4 cross-stream matrix cells completed without hanging",
            metrics=metrics,
            cases=cases,
        )

    any_hang = any(
        c["status"] in ("HANG_TIMEOUT", "TIMED_OUT") for c in matrix_results.values()
    )
    return CheckResult(
        check_id="cross_stream_hang",
        status=CheckStatus.TIMED_OUT if any_hang else CheckStatus.FAIL,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        summary=f"Unexpected matrix outcome: {metrics['cell_statuses']}",
        metrics=metrics,
        cases=cases,
        findings=[f"Non-passing cell(s): {metrics['cell_statuses']}"],
    )


def _install_linux_parent_death_signal(env_var: str = "HARNESS_PARENT_PID") -> bool:
    """Bind worker lifetime to parent process on Linux via PR_SET_PDEATHSIG(SIGKILL).

    Closes the race where the parent is SIGKILLed or SSH tears down before
    run_isolated_command() can deliver os.killpg(pgid, SIGKILL).
    """
    if sys.platform != "linux":
        return False
    pr_set_pdeathsig = 1
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        rc = libc.prctl(pr_set_pdeathsig, signal.SIGKILL, 0, 0, 0)
        if rc != 0:
            return False
    except (AttributeError, OSError):
        return False

    expected_raw = os.environ.get(env_var)
    if expected_raw:
        try:
            expected_ppid = int(expected_raw)
        except ValueError:
            expected_ppid = -1
        if expected_ppid > 0 and os.getppid() != expected_ppid:
            os._exit(137)
    return True


def _worker_main(args: argparse.Namespace) -> int:
    """Isolated GPU worker executed inside a fresh subprocess."""
    _install_linux_parent_death_signal()
    import torch

    if not torch.cuda.is_available():
        print(json.dumps({"status": "SKIPPED", "detail": "CUDA unavailable"}))
        return 0

    m, k, n, iters = args.M, args.K, args.N, args.iters
    device = torch.device("cuda:0")
    torch.manual_seed(0)

    if args.kind in ("rowwise_scaled_mm", "per_tensor_scaled_mm"):
        # Check capability / FP8 support cleanly before entering target loop
        major, minor = torch.cuda.get_device_capability(device)
        if (major, minor) < (8, 9) or not hasattr(torch, "float8_e4m3fn"):
            print(
                json.dumps(
                    {
                        "status": "SKIPPED",
                        "detail": f"SM {major}.{minor} lacks native FP8 _scaled_mm",
                    }
                )
            )
            return 0

        a = (torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.1).to(
            torch.float8_e4m3fn
        )
        b = (torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.1).to(
            torch.float8_e4m3fn
        )
        b_col = b.t()
        out = torch.empty(m, n, device=device, dtype=torch.bfloat16)

        if args.kind == "rowwise_scaled_mm":
            sa = torch.full((m, 1), 0.01, device=device, dtype=torch.float32)
            sb = torch.full((1, n), 0.01, device=device, dtype=torch.float32)
        else:
            sa = torch.tensor(0.01, device=device, dtype=torch.float32)
            sb = torch.tensor(0.01, device=device, dtype=torch.float32)

        stream = torch.cuda.Stream() if args.side_stream else torch.cuda.current_stream()
        torch.cuda.synchronize()
        print(DEFAULT_HEARTBEAT_MARKER, flush=True)
        t0 = time.perf_counter()
        try:
            with torch.cuda.stream(stream):
                for _ in range(iters):
                    torch._scaled_mm(
                        a,
                        b_col,
                        scale_a=sa,
                        scale_b=sb,
                        out_dtype=torch.bfloat16,
                        use_fast_accum=True,
                        out=out,
                    )
            stream.synchronize()
        except RuntimeError as exc:
            msg = str(exc)
            status = (
                "SKIPPED"
                if ("not implemented" in msg.lower() or "supported" in msg.lower())
                else "ERROR"
            )
            print(json.dumps({"status": status, "detail": msg}))
            return 0 if status == "SKIPPED" else 2
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        print(json.dumps({"status": "PASS", "elapsed_ms": elapsed_ms}))
        return 0

    if args.kind == "bf16_matmul_triton_control":
        a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=device, dtype=torch.bfloat16)
        triton_used = False
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _scale_bias_kernel(x_ptr, y_ptr, numel, BLOCK: tl.constexpr):
                pid = tl.program_id(0)
                offs = pid * BLOCK + tl.arange(0, BLOCK)
                mask = offs < numel
                val = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(
                    y_ptr + offs,
                    (val * 1.0).to(y_ptr.dtype.element_ty),
                    mask=mask,
                )

            a_tmp = torch.empty_like(a)
            grid = (triton.cdiv(a.numel(), 1024),)
            _scale_bias_kernel[grid](a, a_tmp, a.numel(), BLOCK=1024)
            torch.cuda.synchronize()
            triton_used = True
        except Exception:
            a_tmp = a

        stream = torch.cuda.Stream() if args.side_stream else torch.cuda.current_stream()
        torch.cuda.synchronize()
        print(DEFAULT_HEARTBEAT_MARKER, flush=True)
        t0 = time.perf_counter()
        with torch.cuda.stream(stream):
            for _ in range(iters):
                if triton_used:
                    _scale_bias_kernel[grid](a, a_tmp, a.numel(), BLOCK=1024)
                _ = torch.matmul(a_tmp, b)
        stream.synchronize()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "elapsed_ms": elapsed_ms,
                    "detail": f"triton_used={triton_used}",
                }
            )
        )
        return 0

    print(json.dumps({"status": "ERROR", "detail": f"Unknown kind: {args.kind}"}))
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cross-stream hang bisector check / isolated worker."
    )
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--dry-run-bisector", action="store_true")
    parser.add_argument("--kind", default="rowwise_scaled_mm")
    parser.add_argument("--M", type=int, default=DEFAULT_M)
    parser.add_argument("--K", type=int, default=DEFAULT_K)
    parser.add_argument("--N", type=int, default=DEFAULT_N)
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    parser.add_argument("--side-stream", action="store_true")
    parser.add_argument("--cell-timeout", type=float, default=DEFAULT_CELL_TIMEOUT_S)
    args = parser.parse_args(argv)

    if args.worker:
        return _worker_main(args)

    res = run_check(
        cell_timeout_s=args.cell_timeout,
        dry_run_bisector=args.dry_run_bisector,
    )
    print(json.dumps(res.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
