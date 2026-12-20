"""Remote SSH capability probe orchestrator with PPU occupancy guard & /tmp cleanup."""

from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import tarfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from runtime_probe.cache import ProbeCache
from runtime_probe.probes import PROBE_ORDER, run_all_probes
from runtime_probe.schema import HostReport, HostStatusLiteral, utc_now_iso

SSH_BASE_FLAGS: tuple[str, ...] = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=5",
    "-o",
    "ServerAliveInterval=3",
    "-o",
    "ServerAliveCountMax=1",
)


@dataclass(frozen=True, slots=True)
class HostTargetConfig:
    """Target SSH host interpreter and environment configuration."""

    alias: str
    python_executable: str = "python3"
    source_script: str | None = None
    env_vars: dict[str, str] = field(default_factory=dict)
    is_ppu: bool = False


DEFAULT_HOST_CONFIGS: dict[str, HostTargetConfig] = {
    "yuan-ms-7a94": HostTargetConfig(
        alias="yuan-ms-7a94",
        python_executable=os.environ.get("INFRA_REMOTE_PYTHON_4090", "python3"),
    ),
    "ppu": HostTargetConfig(
        alias="ppu",
        python_executable="/opt/ac2/bin/python3",
        source_script="/usr/local/PPU_SDK/envsetup.sh",
        env_vars={
            "PPU_SDK": "/usr/local/PPU_SDK",
            "TRITON_PTXAS_PATH": "/usr/local/PPU_SDK/CUDA_SDK/bin/ptxas",
            "CPATH": "/usr/local/PPU_SDK/CUDA_SDK/include",
            "LIBRARY_PATH": "/usr/local/PPU_SDK/CUDA_SDK/lib64",
        },
        is_ppu=True,
    ),
    "mac-mini": HostTargetConfig(
        alias="mac-mini",
        python_executable="python3",
    ),
    "xavier": HostTargetConfig(
        alias="xavier",
        python_executable="python3",
    ),
}


@dataclass(slots=True)
class SshCommandResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


SshExecutor = Callable[[list[str], bytes | None, float], SshCommandResult]


def default_ssh_executor(
    cmd: list[str],
    stdin_bytes: bytes | None,
    timeout_s: float,
) -> SshCommandResult:
    """Execute a subprocess SSH command guarded by Python timeout."""
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_bytes,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        return SshCommandResult(
            returncode=proc.returncode,
            stdout=proc.stdout.decode("utf-8", errors="replace"),
            stderr=proc.stderr.decode("utf-8", errors="replace"),
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return SshCommandResult(
            returncode=255,
            stdout=out,
            stderr=f"{err}\nSSH command timed out after {timeout_s}s".strip(),
            timed_out=True,
        )


def build_ssh_command(host_alias: str, remote_cmd: str) -> list[str]:
    """Build SSH command with mandatory BatchMode/ConnectTimeout/ServerAlive flags."""
    return ["ssh", *SSH_BASE_FLAGS, host_alias, remote_cmd]


def classify_ssh_failure(stderr: str, timed_out: bool) -> HostStatusLiteral:
    """Classify SSH connection/auth error without mutating known_hosts."""
    lower = stderr.lower()
    if (
        "host key verification failed" in lower
        or "permission denied" in lower
        or "remote host identification has changed" in lower
        or "authentication failed" in lower
    ):
        return "AUTH_OR_HOSTKEY_ERROR"
    if (
        timed_out
        or "connection timed out" in lower
        or "connection closed" in lower
        or "connection refused" in lower
        or "could not resolve hostname" in lower
        or "no route to host" in lower
        or "operation timed out" in lower
    ):
        return "UNREACHABLE"
    return "ERROR"


def parse_nvidia_smi_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free --format=csv,noheader,nounits`."""
    rows: list[dict[str, Any]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            util = float(parts[2].rstrip("%").strip())
            used_mib = float(parts[3])
            total_mib = float(parts[4])
            free_mib = float(parts[5])
        except ValueError:
            continue
        rows.append(
            {
                "index": idx,
                "name": name,
                "utilization_pct": util,
                "memory_used_mib": used_mib,
                "memory_total_mib": total_mib,
                "memory_free_mib": free_mib,
            }
        )
    return rows


def select_idle_gpu(
    occupancy: Sequence[Mapping[str, Any]],
    *,
    max_util_pct: float = 10.0,
    min_free_mib: float = 4096.0,
) -> int | None:
    """Select the least-utilized GPU meeting occupancy thresholds, or None if all busy."""
    candidates = [
        row
        for row in occupancy
        if float(row.get("utilization_pct", 100.0)) <= max_util_pct
        and float(row.get("memory_free_mib", 0.0)) >= min_free_mib
    ]
    if not candidates:
        return None
    best = min(
        candidates,
        key=lambda r: (float(r.get("utilization_pct", 100.0)), -float(r.get("memory_free_mib", 0.0))),
    )
    return int(best["index"])


def create_runtime_probe_bundle_tar() -> bytes:
    """Create a compressed tar archive of the self-contained runtime_probe package."""
    pkg_dir = Path(__file__).resolve().parent
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for py_file in sorted(pkg_dir.glob("*.py")):
            tar.add(py_file, arcname=f"runtime_probe/{py_file.name}")
    return buf.getvalue()


def _wrap_remote_shell(cfg: HostTargetConfig, body: str) -> str:
    prefix_parts: list[str] = []
    if cfg.source_script:
        prefix_parts.append(f"source {shlex.quote(cfg.source_script)} >/dev/null 2>&1 || true")
    for k, v in cfg.env_vars.items():
        prefix_parts.append(f"export {k}={shlex.quote(v)}")
    prefix_parts.append(body)
    joined = "; ".join(prefix_parts)
    return f"bash -lc {shlex.quote(joined)}"


def _check_ppu_occupancy(
    cfg: HostTargetConfig,
    ssh_exec: SshExecutor,
    ssh_timeout_s: float,
) -> tuple[list[dict[str, Any]], str, str | None]:
    """Query nvidia-smi occupancy on PPU after sourcing PPU_SDK/envsetup.sh."""
    query_cmd = (
        "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,memory.free "
        "--format=csv,noheader,nounits && echo '---TABLE---' && nvidia-smi"
    )
    cmd = build_ssh_command(cfg.alias, _wrap_remote_shell(cfg, query_cmd))
    res = ssh_exec(cmd, None, ssh_timeout_s)
    if res.returncode != 0 and not res.stdout.strip():
        return [], "", res.stderr.strip() or f"nvidia-smi exited with {res.returncode}"
    csv_part, _, table_part = res.stdout.partition("---TABLE---")
    occupancy = parse_nvidia_smi_csv(csv_part)
    return occupancy, table_part.strip(), None


def probe_remote_host(
    host_alias: str,
    *,
    probe_ids: Sequence[str] | None = None,
    timeout_s: float = 15.0,
    host_configs: Mapping[str, HostTargetConfig] | None = None,
    ssh_exec: SshExecutor = default_ssh_executor,
    local_cache_dir: str | Path | None = None,
    no_cache: bool = False,
) -> HostReport:
    """Probe a single host (local or remote via SSH) safely and cleanly."""
    if host_alias == "local":
        cache = None if no_cache else ProbeCache(cache_dir=local_cache_dir)
        return run_all_probes(
            probe_ids=list(probe_ids) if probe_ids else None,
            host_alias="local",
            timeout_s=timeout_s,
            cache=cache,
            skip_gpu_init=True,
            diagnostics=["Local ThinkBook: NVML mismatch known; GPU compute probes skipped safely."],
        )

    configs = host_configs or DEFAULT_HOST_CONFIGS
    cfg = configs.get(host_alias) or HostTargetConfig(alias=host_alias)

    # Fast pre-flight connectivity check (ConnectTimeout=5); allow 1 retry on transient banner timeout
    preflight_cmd = build_ssh_command(cfg.alias, "uname -a")
    preflight = ssh_exec(preflight_cmd, None, min(10.0, float(timeout_s) + 3.0))
    if preflight.returncode != 0 and "banner exchange" in preflight.stderr.lower():
        preflight = ssh_exec(preflight_cmd, None, min(10.0, float(timeout_s) + 3.0))
    if preflight.returncode != 0:
        status = classify_ssh_failure(preflight.stderr, preflight.timed_out)
        return HostReport(
            host_alias=host_alias,
            host_status=status,
            timestamp_utc=utc_now_iso(),
            diagnostics=[
                f"SSH preflight failed (rc={preflight.returncode}, timed_out={preflight.timed_out}): "
                f"{preflight.stderr.strip() or 'no stderr'}"
            ],
        )

    occupancy: list[dict[str, Any]] = []
    host_busy = False
    selected_gpu: int | None = None
    diagnostics: list[str] = [f"SSH preflight ok: {preflight.stdout.strip()}"]

    if cfg.is_ppu:
        occ, table_txt, occ_err = _check_ppu_occupancy(cfg, ssh_exec, min(12.0, float(timeout_s)))
        occupancy = occ
        if occ_err:
            diagnostics.append(f"PPU nvidia-smi warning: {occ_err}")
        if table_txt:
            diagnostics.append(f"PPU nvidia-smi table:\n{table_txt}")
        if occ_err or not occupancy:
            # Fail closed when PPU occupancy cannot be verified reliably
            host_busy = True
            diagnostics.append(
                "PPU occupancy query failed or returned 0 GPUs; failing closed and skipping GPU compute probes."
            )
        else:
            selected_gpu = select_idle_gpu(occupancy)
            if selected_gpu is None:
                host_busy = True
                diagnostics.append(
                    "All PPU cards exceeded occupancy guard (util > 10% or free < 4096 MiB); "
                    "skipping GPU compute probes and marking host BUSY."
                )
            else:
                diagnostics.append(f"Selected idle PPU GPU index={selected_gpu}.")

    remote_dir = f"/tmp/runtime_probe_{uuid.uuid4().hex[:12]}"
    bundle_tar = create_runtime_probe_bundle_tar()
    report: HostReport | None = None

    try:
        upload_cmd = build_ssh_command(
            cfg.alias,
            f"mkdir -p {shlex.quote(remote_dir)} && tar -xzf - -C {shlex.quote(remote_dir)}",
        )
        up_res = ssh_exec(upload_cmd, bundle_tar, 15.0)
        if up_res.returncode != 0:
            report = HostReport(
                host_alias=host_alias,
                host_status="ERROR",
                timestamp_utc=utc_now_iso(),
                occupancy=occupancy,
                diagnostics=[*diagnostics, f"Bundle upload failed: {up_res.stderr.strip()}"],
            )
        else:
            selected_probes = ",".join(probe_ids) if probe_ids else ",".join(PROBE_ORDER)
            cache_dir_arg = f"{remote_dir}/cache"
            probe_flags = (
                f"--probes {shlex.quote(selected_probes)} "
                f"--host-alias {shlex.quote(host_alias)} "
                f"--timeout {float(timeout_s):.2f} "
                f"--cache-dir {shlex.quote(cache_dir_arg)}"
            )
            if no_cache:
                probe_flags += " --no-cache"
            if host_busy:
                probe_flags += " --host-busy"

            cuda_prefix = f"CUDA_VISIBLE_DEVICES={selected_gpu} " if selected_gpu is not None else ""
            run_body = (
                f"PYTHONPATH={shlex.quote(remote_dir)} {cuda_prefix}"
                f"{shlex.quote(cfg.python_executable)} -m runtime_probe run {probe_flags}"
            )
            exec_cmd = build_ssh_command(cfg.alias, _wrap_remote_shell(cfg, run_body))
            outer_timeout = max(30.0, float(timeout_s) * 4.5 + 15.0)
            run_res = ssh_exec(exec_cmd, None, outer_timeout)
            if (
                run_res.returncode == 255
                and not run_res.timed_out
                and any(tok in run_res.stderr.lower() for tok in ("connection closed", "banner exchange"))
            ):
                run_res = ssh_exec(exec_cmd, None, outer_timeout)
            if run_res.returncode != 0 or not run_res.stdout.strip():
                report = HostReport(
                    host_alias=host_alias,
                    host_status="ERROR",
                    timestamp_utc=utc_now_iso(),
                    occupancy=occupancy,
                    diagnostics=[
                        *diagnostics,
                        f"Remote execution failed (rc={run_res.returncode}): {run_res.stderr.strip()[-600:]}",
                    ],
                )
            else:
                raw_out = run_res.stdout
                first_brace = raw_out.find("{")
                last_brace = raw_out.rfind("}")
                if first_brace == -1 or last_brace <= first_brace:
                    raise ValueError(f"Invalid JSON payload from remote host: {raw_out[:200]}")
                report = HostReport.from_json(raw_out[first_brace : last_brace + 1])
                if occupancy and not report.occupancy:
                    report.occupancy = occupancy
                if host_busy:
                    report.host_status = "BUSY"
                report.diagnostics = [*diagnostics, *report.diagnostics]
    finally:
        cleanup_cmd = build_ssh_command(
            cfg.alias,
            f"rm -rf {shlex.quote(remote_dir)} && test ! -e {shlex.quote(remote_dir)}",
        )
        clean_res = ssh_exec(cleanup_cmd, None, 10.0)
        cleanup_verified = clean_res.returncode == 0
        if report is not None:
            report.diagnostics.append(f"Remote /tmp cleanup verified={cleanup_verified}")

    assert report is not None
    return report


def run_remote_hosts(
    hosts: Sequence[str],
    *,
    probe_ids: Sequence[str] | None = None,
    timeout_s: float = 15.0,
    out_dir: str | Path | None = None,
    host_configs: Mapping[str, HostTargetConfig] | None = None,
    ssh_exec: SshExecutor = default_ssh_executor,
    no_cache: bool = False,
) -> dict[str, HostReport]:
    """Run probes across multiple hosts and optionally write per-host + summary JSON reports."""
    reports: dict[str, HostReport] = {}
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    for host in hosts:
        report = probe_remote_host(
            host,
            probe_ids=probe_ids,
            timeout_s=timeout_s,
            host_configs=host_configs,
            ssh_exec=ssh_exec,
            no_cache=no_cache,
        )
        reports[host] = report
        if out_path is not None:
            (out_path / f"{host}_report.json").write_text(
                report.to_json(indent=2) + "\n",
                encoding="utf-8",
            )

    if out_path is not None:
        summary = {
            "schema_version": "1.0",
            "timestamp_utc": utc_now_iso(),
            "hosts": {
                h: {
                    "host_status": r.host_status,
                    "probes": {p.probe_id: p.status.value for p in r.probes},
                    "diagnostics_count": len(r.diagnostics),
                }
                for h, r in reports.items()
            },
        }
        (out_path / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )

    return reports
