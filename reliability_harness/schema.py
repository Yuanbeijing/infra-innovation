"""Structured schema and environment metadata helpers for reliability_harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
import os
import platform
import socket
import sys
from typing import Any, Literal


HostStatus = Literal[
    "ONLINE",
    "BUSY",
    "UNREACHABLE",
    "AUTH_OR_HOSTKEY_ERROR",
    "ERROR",
]


class CheckStatus(str, Enum):
    """Outcome status for a reliability harness check."""

    PASS = "PASS"
    FAIL = "FAIL"
    FINDING = "FINDING"
    SKIPPED = "SKIPPED"
    TIMED_OUT = "TIMED_OUT"
    ERROR = "ERROR"


@dataclass
class CheckResult:
    """Structured result for one reliability harness check."""

    check_id: str
    status: CheckStatus
    duration_ms: float
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    cases: list[dict[str, Any]] = field(default_factory=list)
    findings: list[str] = field(default_factory=list)
    remediation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckResult:
        return cls(
            check_id=str(data["check_id"]),
            status=CheckStatus(data["status"]),
            duration_ms=float(data["duration_ms"]),
            summary=str(data["summary"]),
            metrics=dict(data.get("metrics", {})),
            cases=list(data.get("cases", [])),
            findings=list(data.get("findings", [])),
            remediation=data.get("remediation"),
        )


@dataclass
class HarnessReport:
    """Top-level structured report emitted by reliability_harness."""

    host: str
    host_status: HostStatus
    environment: dict[str, Any]
    occupancy: list[dict[str, Any]] = field(default_factory=list)
    checks: dict[str, CheckResult] = field(default_factory=dict)
    diagnostics: list[str] = field(default_factory=list)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    schema_version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "host": self.host,
            "host_status": self.host_status,
            "environment": self.environment,
            "occupancy": self.occupancy,
            "checks": {k: v.to_dict() for k, v in self.checks.items()},
            "diagnostics": self.diagnostics,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HarnessReport:
        checks_raw = data.get("checks", {})
        checks = {
            k: CheckResult.from_dict(v) for k, v in checks_raw.items()
        }
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            timestamp_utc=str(data.get("timestamp_utc", "")),
            host=str(data["host"]),
            host_status=data["host_status"],
            environment=dict(data.get("environment", {})),
            occupancy=list(data.get("occupancy", [])),
            checks=checks,
            diagnostics=list(data.get("diagnostics", [])),
        )


def collect_environment(*, allow_gpu_query: bool = True) -> dict[str, Any]:
    """Collect OS, Python, and lazy-imported ML stack versions.

    Pure stdlib at module import time; `torch` and `triton` are imported lazily
    inside this function only. When `allow_gpu_query` is False (e.g., on a
    BUSY shared host), GPU driver/device queries are skipped cleanly.
    """
    env: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "torch_version": None,
        "cuda_or_hggc_version": None,
        "triton_version": None,
        "cuda_available": False,
        "device_count": 0,
        "gpu_name": None,
        "compute_capability": None,
        "driver_version": None,
        "ppu_sdk": os.environ.get("PPU_SDK"),
    }

    try:
        import torch  # type: ignore[import-not-found]

        env["torch_version"] = getattr(torch, "__version__", None)
        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
        hip_ver = getattr(getattr(torch, "version", None), "hip", None)
        env["cuda_or_hggc_version"] = cuda_ver or hip_ver
        if allow_gpu_query:
            try:
                avail = bool(torch.cuda.is_available())
                env["cuda_available"] = avail
                if avail:
                    count = int(torch.cuda.device_count())
                    env["device_count"] = count
                    if count > 0:
                        props = torch.cuda.get_device_properties(0)
                        env["gpu_name"] = str(props.name)
                        env["compute_capability"] = [int(props.major), int(props.minor)]
            except Exception as exc:
                env["cuda_query_error"] = f"{type(exc).__name__}: {exc}"
    except Exception:
        pass

    try:
        import triton  # type: ignore[import-not-found]

        env["triton_version"] = getattr(triton, "__version__", None)
    except Exception:
        pass

    if allow_gpu_query:
        env["driver_version"] = _query_driver_version_safe()

    return env


def _query_driver_version_safe() -> str | None:
    """Query CUDA/HGGC driver version via ctypes without touching NVML."""
    import ctypes

    for lib_name in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(lib_name)
            fn = getattr(lib, "cuDriverGetVersion", None)
            if fn is None:
                continue
            ver = ctypes.c_int(0)
            rc = fn(ctypes.byref(ver))
            if rc == 0 and ver.value > 0:
                major = ver.value // 1000
                minor = (ver.value % 1000) // 10
                return f"{major}.{minor} ({ver.value})"
        except Exception:
            continue
    return None
