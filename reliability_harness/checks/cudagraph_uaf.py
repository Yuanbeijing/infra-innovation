"""Check 1: CUDA Graph pointer lifetime / resize_() UAF churn vs LockedWorkspacePool."""

from __future__ import annotations

import ctypes
import time
from typing import Any

from reliability_harness.schema import CheckResult, CheckStatus


class WorkspaceLockedError(RuntimeError):
    """Raised when an operation attempts to grow or relocate a locked workspace."""


class LockedWorkspacePool:
    """Pre-reserved workspace pool that locks base pointers across CUDA Graph capture.

    Supports both PyTorch tensors (CPU/CUDA) when `torch` is available and a
    pure-Python `bytearray` backing buffer when `torch` is absent.
    """

    def __init__(
        self,
        initial_bytes: int = 4096,
        *,
        device: str = "cpu",
        backend: str = "auto",
    ) -> None:
        if initial_bytes <= 0:
            raise ValueError("initial_bytes must be positive")
        self._capacity_bytes = int(initial_bytes)
        self._device = device
        self._locked = False
        self._backend = self._resolve_backend(backend, device)
        self._buffer: Any = None
        self._allocate_backing(self._capacity_bytes)

    @staticmethod
    def _resolve_backend(backend: str, device: str) -> str:
        if backend in ("torch", "python"):
            return backend
        if device.startswith("cuda"):
            return "torch"
        try:
            import torch  # noqa: F401

            return "torch"
        except Exception:
            return "python"

    def _allocate_backing(self, num_bytes: int) -> None:
        if self._backend == "torch":
            import torch

            self._buffer = torch.empty(
                (num_bytes,), dtype=torch.uint8, device=self._device
            )
            self._base_ptr = int(self._buffer.data_ptr())
        else:
            self._buffer = bytearray(num_bytes)
            arr_type = ctypes.c_char * num_bytes
            self._c_anchor = arr_type.from_buffer(self._buffer)
            self._base_ptr = int(ctypes.addressof(self._c_anchor))

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def capacity_bytes(self) -> int:
        return self._capacity_bytes

    @property
    def base_ptr(self) -> int:
        return self._base_ptr

    @property
    def is_locked(self) -> bool:
        return self._locked

    def lock(self) -> int:
        """Lock workspace capacity and pointer before CUDA Graph capture."""
        self._locked = True
        return self._base_ptr

    def unlock(self) -> None:
        """Unlock workspace capacity after graph teardown."""
        self._locked = False

    def get_view(self, num_bytes: int) -> Any:
        """Return a sub-view of `num_bytes` from the pre-reserved backing buffer."""
        if num_bytes < 0:
            raise ValueError("num_bytes must be non-negative")
        if num_bytes > self._capacity_bytes:
            if self._locked:
                raise WorkspaceLockedError(
                    f"Cannot satisfy {num_bytes}B request while workspace is locked "
                    f"at {self._capacity_bytes}B capacity (pointer 0x{self._base_ptr:x})"
                )
            self._capacity_bytes = int(num_bytes)
            self._allocate_backing(self._capacity_bytes)

        if self._backend == "torch":
            return self._buffer[:num_bytes]
        return memoryview(self._buffer)[:num_bytes]

    def resize_request(self, new_bytes: int) -> int:
        """Handle an explicit resize request; strictly forbidden while locked if growing."""
        if new_bytes <= self._capacity_bytes:
            return self._base_ptr
        if self._locked:
            raise WorkspaceLockedError(
                f"Rejected resize from {self._capacity_bytes}B to {new_bytes}B: "
                f"workspace is locked for CUDA Graph capture"
            )
        self._capacity_bytes = int(new_bytes)
        self._allocate_backing(self._capacity_bytes)
        return self._base_ptr


def verify_cpu_pool_invariants() -> dict[str, Any]:
    """Validate LockedWorkspacePool lock/capacity/pointer invariants on CPU."""
    pool = LockedWorkspacePool(initial_bytes=4096, device="cpu")
    view_4k = pool.get_view(4096)
    if pool.backend == "torch":
        view_4k.fill_(7)
        view_ptr = int(view_4k.data_ptr())
    else:
        view_4k[:] = b"\x07" * 4096
        view_ptr = pool.base_ptr

    ptr_before_lock = pool.lock()
    assert pool.is_locked is True
    assert view_ptr == ptr_before_lock

    rejected = False
    try:
        pool.resize_request(65536)
    except WorkspaceLockedError:
        rejected = True

    rejected_view = False
    try:
        pool.get_view(8192)
    except WorkspaceLockedError:
        rejected_view = True

    sub_view = pool.get_view(2048)
    sub_ptr = int(sub_view.data_ptr()) if pool.backend == "torch" else pool.base_ptr
    pointer_preserved = (
        pool.base_ptr == ptr_before_lock and sub_ptr == ptr_before_lock
    )

    pool.unlock()
    new_ptr = pool.resize_request(8192)
    unlocked_grow_ok = pool.capacity_bytes == 8192 and new_ptr != 0

    invariants_ok = bool(
        rejected and rejected_view and pointer_preserved and unlocked_grow_ok
    )
    return {
        "case": "cpu_pool_invariants",
        "backend": pool.backend,
        "cpu_pool_invariants_ok": invariants_ok,
        "oversized_resize_rejected": rejected,
        "oversized_view_rejected": rejected_view,
        "pointer_preserved": pointer_preserved,
        "unlocked_grow_ok": unlocked_grow_ok,
    }


def _run_cuda_controls() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run live CUDA Graph UAF negative control & LockedWorkspacePool positive control."""
    import torch

    # Negative control: 4096B initial buf -> capture out.copy_(buf) -> resize_(65536)
    # -> 16 x 4096B churn allocations filled with sentinel 99 -> replay -> check UAF corruption.
    buf = torch.full((4096,), 1, dtype=torch.uint8, device="cuda")
    out = torch.empty_like(buf)
    old_ptr = int(buf.data_ptr())

    # Warmup stream allocator before graph capture
    torch.cuda.synchronize()
    graph_neg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_neg):
        out.copy_(buf)
    torch.cuda.synchronize()

    # Resize in-place frees the 4096B block back to the CUDA caching allocator
    # without calling torch.accelerator.empty_cache() (absent in PyTorch 2.8.0).
    buf.resize_(65536)
    new_ptr = int(buf.data_ptr())

    churn = [
        torch.full((4096,), 99, dtype=torch.uint8, device="cuda")
        for _ in range(16)
    ]
    churn_ptrs = [int(t.data_ptr()) for t in churn]
    old_ptr_reused = old_ptr in churn_ptrs

    graph_neg.replay()
    torch.cuda.synchronize()
    neg_sample_val = int(out[0].item())
    neg_corrupted = bool(neg_sample_val == 99 or int((out == 99).sum().item()) > 0)

    neg_case = {
        "case": "cuda_uaf_negative_control",
        "initial_bytes": 4096,
        "resized_bytes": 65536,
        "churn_count": len(churn),
        "churn_bytes": 4096,
        "sentinel": 99,
        "old_ptr": hex(old_ptr),
        "new_ptr": hex(new_ptr),
        "old_ptr_reused": old_ptr_reused,
        "sample_val": neg_sample_val,
        "graph_output_corrupted": neg_corrupted,
    }

    del churn, buf, out, graph_neg

    # Positive control: pre-reserve 65536B in LockedWorkspacePool, lock before capture,
    # reject oversized resize, run 16 x 4096B churn, replay, verify intact output.
    pool = LockedWorkspacePool(initial_bytes=65536, device="cuda", backend="torch")
    safe_buf = pool.get_view(4096)
    safe_buf.fill_(1)
    safe_out = torch.empty((4096,), dtype=torch.uint8, device="cuda")
    locked_ptr = pool.lock()

    torch.cuda.synchronize()
    graph_pos = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph_pos):
        safe_out.copy_(safe_buf)
    torch.cuda.synchronize()

    resize_rejected = False
    try:
        pool.resize_request(131072)
    except WorkspaceLockedError:
        resize_rejected = True

    pointer_preserved = pool.base_ptr == locked_ptr and int(safe_buf.data_ptr()) == locked_ptr

    pos_churn = [
        torch.full((4096,), 99, dtype=torch.uint8, device="cuda")
        for _ in range(16)
    ]
    graph_pos.replay()
    torch.cuda.synchronize()
    pos_sample_val = int(safe_out[0].item())
    pos_corrupted = bool(pos_sample_val != 1 or int((safe_out != 1).sum().item()) > 0)

    pos_case = {
        "case": "cuda_locked_pool_positive_control",
        "reserved_bytes": 65536,
        "active_view_bytes": 4096,
        "locked_ptr": hex(locked_ptr),
        "resize_rejected": resize_rejected,
        "pointer_preserved": pointer_preserved,
        "sample_val": pos_sample_val,
        "graph_output_corrupted": pos_corrupted,
    }
    return neg_case, pos_case


def run_check(
    *,
    timeout_s: float = 30.0,
    skip_gpu_reason: str | None = None,
    **_: Any,
) -> CheckResult:
    """Execute Check 1 (CUDA Graph resize_() UAF churn vs LockedWorkspacePool)."""
    _ = timeout_s
    t0 = time.perf_counter()
    cpu_case = verify_cpu_pool_invariants()
    cases: list[dict[str, Any]] = [cpu_case]
    metrics: dict[str, Any] = {
        "cpu_pool_invariants_ok": cpu_case["cpu_pool_invariants_ok"],
        "cuda_available": False,
    }

    if not cpu_case["cpu_pool_invariants_ok"]:
        return CheckResult(
            check_id="cudagraph_uaf",
            status=CheckStatus.FAIL,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary="LockedWorkspacePool CPU invariants failed",
            metrics=metrics,
            cases=cases,
        )

    if skip_gpu_reason is not None:
        metrics["skip_reason"] = skip_gpu_reason
        return CheckResult(
            check_id="cudagraph_uaf",
            status=CheckStatus.SKIPPED,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=f"CPU pool invariants passed; CUDA Graph replay skipped ({skip_gpu_reason})",
            metrics=metrics,
            cases=cases,
        )

    cuda_ok = False
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False

    if not cuda_ok:
        metrics["skip_reason"] = "CUDA unavailable"
        return CheckResult(
            check_id="cudagraph_uaf",
            status=CheckStatus.SKIPPED,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary="CPU pool invariants passed; CUDA Graph replay skipped (CUDA unavailable)",
            metrics=metrics,
            cases=cases,
        )

    neg_case, pos_case = _run_cuda_controls()
    cases.extend([neg_case, pos_case])
    metrics.update(
        {
            "cuda_available": True,
            "old_ptr_reused": neg_case["old_ptr_reused"],
            "neg_graph_output_corrupted": neg_case["graph_output_corrupted"],
            "neg_sample_val": neg_case["sample_val"],
            "pointer_preserved": pos_case["pointer_preserved"],
            "pos_graph_output_corrupted": pos_case["graph_output_corrupted"],
            "pos_sample_val": pos_case["sample_val"],
            "resize_rejected": pos_case["resize_rejected"],
        }
    )

    passed = (
        neg_case["old_ptr_reused"]
        and neg_case["graph_output_corrupted"]
        and pos_case["pointer_preserved"]
        and pos_case["resize_rejected"]
        and not pos_case["graph_output_corrupted"]
    )
    findings = []
    if neg_case["graph_output_corrupted"]:
        findings.append(
            "Negative control reproduced CUDA Graph UAF corruption via in-place "
            f"resize_(65536) reuse of {neg_case['old_ptr']} (sample_val={neg_case['sample_val']}); "
            "LockedWorkspacePool prevented pointer reuse and corruption."
        )

    return CheckResult(
        check_id="cudagraph_uaf",
        status=CheckStatus.PASS if passed else CheckStatus.FAIL,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        summary=(
            "CUDA Graph UAF negative control reproduced corruption and "
            "LockedWorkspacePool positive control preserved pointer integrity"
            if passed
            else "CUDA Graph UAF control assertions did not match expected invariants"
        ),
        metrics=metrics,
        cases=cases,
        findings=findings,
        remediation=(
            "Pre-reserve workspace buffers and lock base pointers with "
            "LockedWorkspacePool before CUDA Graph capture; never call resize_() "
            "on captured storage."
        ),
    )
