"""Schema definitions and JSON serialization for runtime capability probes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal


class ProbeStatus(str, Enum):
    """Outcome grade for a 1-shot runtime capability self-test probe."""

    SUPPORTED = "SUPPORTED"
    SUPPORTED_WITH_CAVEATS = "SUPPORTED_WITH_CAVEATS"
    DEGRADED_FALLBACK = "DEGRADED_FALLBACK"
    UNSUPPORTED = "UNSUPPORTED"
    HANG_DETECTED = "HANG_DETECTED"
    TIMED_OUT = "TIMED_OUT"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"


HostStatusLiteral = Literal[
    "ONLINE",
    "BUSY",
    "UNREACHABLE",
    "AUTH_OR_HOSTKEY_ERROR",
    "ERROR",
]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(slots=True)
class CacheKeyContext:
    """Canonical fingerprint inputs for graded capability probe caching.

    Note: Device identity normalizes on (gpu_name, compute_capability) rather
    than raw CUDA_VISIBLE_DEVICES ordinal so identical GPUs share cache entries.
    """

    probe_id: str
    probe_version: str
    arch: str
    gpu_name: str
    compute_capability: str
    driver_version: str
    sdk_version: str
    torch_version: str
    triton_version: str
    relevant_env: dict[str, str] = field(default_factory=dict)

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "probe_version": self.probe_version,
            "arch": self.arch,
            "gpu_name": self.gpu_name,
            "compute_capability": self.compute_capability,
            "driver_version": self.driver_version,
            "sdk_version": self.sdk_version,
            "torch_version": self.torch_version,
            "triton_version": self.triton_version,
            "relevant_env": {k: self.relevant_env[k] for k in sorted(self.relevant_env)},
        }

    def to_canonical_json(self) -> str:
        return json.dumps(self.to_canonical_dict(), sort_keys=True, separators=(",", ":"))


@dataclass(slots=True)
class ProbeResult:
    """Structured result for a single runtime capability probe."""

    probe_id: str
    probe_version: str
    status: ProbeStatus
    summary: str
    duration_ms: float
    cached: bool = False
    cache_key: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    caveats: list[str] = field(default_factory=list)
    remediation: str | None = None
    error: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProbeResult":
        return cls(
            probe_id=str(data["probe_id"]),
            probe_version=str(data["probe_version"]),
            status=ProbeStatus(data["status"]),
            summary=str(data["summary"]),
            duration_ms=float(data["duration_ms"]),
            cached=bool(data.get("cached", False)),
            cache_key=str(data.get("cache_key", "")),
            metrics=dict(data.get("metrics") or {}),
            caveats=[str(c) for c in (data.get("caveats") or [])],
            remediation=data.get("remediation"),
            error=dict(data["error"]) if data.get("error") is not None else None,
        )


@dataclass(slots=True)
class HostReport:
    """Structured host-level capability report."""

    host_alias: str
    host_status: HostStatusLiteral
    timestamp_utc: str = field(default_factory=utc_now_iso)
    schema_version: str = "1.0"
    hardware: dict[str, Any] = field(default_factory=dict)
    software: dict[str, Any] = field(default_factory=dict)
    occupancy: list[dict[str, Any]] = field(default_factory=list)
    probes: list[ProbeResult] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "timestamp_utc": self.timestamp_utc,
            "host_alias": self.host_alias,
            "host_status": self.host_status,
            "hardware": self.hardware,
            "software": self.software,
            "occupancy": self.occupancy,
            "probes": [p.to_dict() for p in self.probes],
            "diagnostics": self.diagnostics,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HostReport":
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            timestamp_utc=str(data.get("timestamp_utc", utc_now_iso())),
            host_alias=str(data["host_alias"]),
            host_status=data["host_status"],
            hardware=dict(data.get("hardware") or {}),
            software=dict(data.get("software") or {}),
            occupancy=[dict(item) for item in (data.get("occupancy") or [])],
            probes=[ProbeResult.from_dict(p) for p in (data.get("probes") or [])],
            diagnostics=[str(d) for d in (data.get("diagnostics") or [])],
        )

    @classmethod
    def from_json(cls, payload: str) -> "HostReport":
        return cls.from_dict(json.loads(payload))
