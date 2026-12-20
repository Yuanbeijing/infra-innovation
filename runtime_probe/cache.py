"""Graded, fingerprint-keyed atomic JSON cache for runtime capability probes."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from runtime_probe.schema import CacheKeyContext, ProbeResult, ProbeStatus

HEARTBEAT_DEFAULT_TTL_SECONDS: dict[ProbeStatus, int] = {
    ProbeStatus.SUPPORTED: 604_800,               # 7 days
    ProbeStatus.SUPPORTED_WITH_CAVEATS: 604_800,  # 7 days
    ProbeStatus.UNSUPPORTED: 604_800,             # 7 days
    ProbeStatus.DEGRADED_FALLBACK: 86_400,        # 24 hours
    ProbeStatus.HANG_DETECTED: 3_600,             # 1 hour quarantine
    ProbeStatus.TIMED_OUT: 3_600,                 # 1 hour quarantine
    ProbeStatus.ERROR: 0,                         # Never cached
    ProbeStatus.SKIPPED: 0,                       # Never cached
}

DEFAULT_CACHE_DIR = Path(
    os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
) / "runtime_probe"


def compute_cache_key(ctx: CacheKeyContext) -> str:
    """Compute canonical SHA-256 fingerprint for a CacheKeyContext."""
    canonical = ctx.to_canonical_json().encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def ttl_for_status(
    status: ProbeStatus,
    ttl_overrides: dict[ProbeStatus, int] | None = None,
) -> int:
    """Return TTL in seconds for a ProbeStatus (0 means do not cache)."""
    if ttl_overrides and status in ttl_overrides:
        return max(0, int(ttl_overrides[status]))
    return HEARTBEAT_DEFAULT_TTL_SECONDS.get(status, 0)


class ProbeCache:
    """Disk-backed graded capability cache with atomic writes and corrupt fallback."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        enabled: bool = True,
        ttl_overrides: dict[ProbeStatus, int] | None = None,
    ) -> None:
        self.enabled = enabled
        self.cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
        self.ttl_overrides = ttl_overrides or {}

    def _entry_path(self, probe_id: str, cache_key: str) -> Path:
        safe_probe = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in probe_id)
        return self.cache_dir / f"{safe_probe}_{cache_key[:16]}.json"

    def get(
        self,
        ctx: CacheKeyContext,
        *,
        now: float | None = None,
    ) -> ProbeResult | None:
        """Return cached ProbeResult on valid hit, or None on miss/expiry/corruption."""
        if not self.enabled:
            return None

        cache_key = compute_cache_key(ctx)
        path = self._entry_path(ctx.probe_id, cache_key)
        if not path.is_file():
            return None

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            return None

        if not isinstance(raw, dict):
            return None

        if raw.get("cache_key") != cache_key:
            return None

        try:
            expires_at = float(raw["expires_at"])
            result_dict = raw["result"]
            if not isinstance(result_dict, dict):
                return None
            result = ProbeResult.from_dict(result_dict)
        except (KeyError, TypeError, ValueError):
            return None

        if result.status in (ProbeStatus.ERROR, ProbeStatus.SKIPPED):
            return None

        current_ts = time.time() if now is None else now
        if current_ts >= expires_at:
            return None

        result.cached = True
        result.cache_key = cache_key
        return result

    def put(
        self,
        ctx: CacheKeyContext,
        result: ProbeResult,
        *,
        now: float | None = None,
    ) -> bool:
        """Atomically persist a cacheable ProbeResult. Returns True if written."""
        cache_key = compute_cache_key(ctx)
        result.cache_key = cache_key

        if not self.enabled:
            return False

        ttl = ttl_for_status(result.status, self.ttl_overrides)
        if ttl <= 0:
            return False

        current_ts = time.time() if now is None else now
        payload: dict[str, Any] = {
            "schema_version": "1.0",
            "cache_key": cache_key,
            "context": ctx.to_canonical_dict(),
            "created_at": current_ts,
            "ttl_seconds": ttl,
            "expires_at": current_ts + ttl,
            "result": {**result.to_dict(), "cached": False, "cache_key": cache_key},
        }

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target_path = self._entry_path(ctx.probe_id, cache_key)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_dir,
                prefix=f".{target_path.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                json.dump(payload, tmp, indent=2, sort_keys=True)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, target_path)
            tmp_path = None
            return True
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def status(self, *, now: float | None = None) -> dict[str, Any]:
        """Inspect cache directory entries without mutating state."""
        current_ts = time.time() if now is None else now
        if not self.cache_dir.exists():
            return {
                "cache_dir": str(self.cache_dir),
                "exists": False,
                "total_entries": 0,
                "active_entries": 0,
                "expired_entries": 0,
                "corrupt_entries": 0,
                "entries": [],
            }

        entries: list[dict[str, Any]] = []
        active = 0
        expired = 0
        corrupt = 0

        for path in sorted(self.cache_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                expires_at = float(raw["expires_at"])
                res = raw["result"]
                is_expired = current_ts >= expires_at
                if is_expired:
                    expired += 1
                else:
                    active += 1
                entries.append(
                    {
                        "file": path.name,
                        "probe_id": res.get("probe_id"),
                        "status": res.get("status"),
                        "cache_key": raw.get("cache_key"),
                        "ttl_seconds": raw.get("ttl_seconds"),
                        "expired": is_expired,
                    }
                )
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                corrupt += 1
                entries.append({"file": path.name, "corrupt": True})

        return {
            "cache_dir": str(self.cache_dir),
            "exists": True,
            "total_entries": len(entries),
            "active_entries": active,
            "expired_entries": expired,
            "corrupt_entries": corrupt,
            "entries": entries,
        }

    def clear(self) -> int:
        """Delete all JSON cache files in cache_dir. Returns removed count."""
        if not self.cache_dir.exists():
            return 0
        removed = 0
        for path in list(self.cache_dir.glob("*.json")):
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
        return removed
