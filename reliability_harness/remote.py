"""Remote SSH execution for reliability_harness with occupancy guard and /tmp cleanup."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from typing import Any, Callable
import uuid

from reliability_harness.runner import resolve_check_ids, run_checks
from reliability_harness.schema import HarnessReport, HostStatus, collect_environment


SSH_BASE_FLAGS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=5",
    "-o",
    "ServerAliveInterval=3",
    "-o",
    "ServerAliveCountMax=1",
]


@dataclass(frozen=True)
class HostProfile:
    """Remote host execution configuration."""

    alias: str
    python_bin: str
    pre_commands: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    check_nvidia_smi: bool = False


HOST_PROFILES: dict[str, HostProfile] = {
    "yuan-ms-7a94": HostProfile(
        alias="yuan-ms-7a94",
        python_bin=os.environ.get("INFRA_REMOTE_PYTHON_4090", "python3"),
        pre_commands=(),
        env=(),
        check_nvidia_smi=False,
    ),
    "ppu": HostProfile(
        alias="ppu",
        python_bin="/opt/ac2/bin/python3",
        pre_commands=("source /usr/local/PPU_SDK/envsetup.sh",),
        env=(
            ("PPU_SDK", "/usr/local/PPU_SDK"),
            ("TRITON_PTXAS_PATH", "/usr/local/PPU_SDK/CUDA_SDK/bin/ptxas"),
            ("CPATH", "/usr/local/PPU_SDK/CUDA_SDK/include"),
            ("LIBRARY_PATH", "/usr/local/PPU_SDK/CUDA_SDK/lib64"),
        ),
        check_nvidia_smi=True,
    ),
}


@dataclass
class SshCommandResult:
    """Outcome of a single SSH subprocess invocation."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


SshExecutor = Callable[..., SshCommandResult]


def default_ssh_executor(
    host: str,
    remote_cmd: str,
    *,
    timeout_s: float = 15.0,
    stdin_bytes: bytes | None = None,
) -> SshCommandResult:
    """Run a shell command over SSH with strict non-interactive BatchMode flags."""
    cmd = ["ssh", *SSH_BASE_FLAGS, host, remote_cmd]
    try:
        proc = subprocess.run(
            cmd,
            input=stdin_bytes,
            capture_output=True,
            timeout=timeout_s,
        )
        return SshCommandResult(
            returncode=proc.returncode,
            stdout=proc.stdout.decode("utf-8", errors="replace"),
            stderr=proc.stderr.decode("utf-8", errors="replace"),
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        out_b = exc.stdout or b""
        err_b = exc.stderr or b""
        return SshCommandResult(
            returncode=124,
            stdout=out_b.decode("utf-8", errors="replace") if isinstance(out_b, bytes) else str(out_b),
            stderr=err_b.decode("utf-8", errors="replace") if isinstance(err_b, bytes) else str(err_b),
            timed_out=True,
        )


def classify_ssh_failure(res: SshCommandResult) -> HostStatus:
    """Classify SSH transport error into canonical HostStatus."""
    text = (res.stderr + "\n" + res.stdout).lower()
    if (
        "host key verification failed" in text
        or "permission denied" in text
        or "authentication failed" in text
        or "publickey" in text
    ):
        return "AUTH_OR_HOSTKEY_ERROR"
    if (
        res.timed_out
        or "connection timed out" in text
        or "connection refused" in text
        or "connection closed" in text
        or "could not resolve hostname" in text
        or "no route to host" in text
        or "operation timed out" in text
    ):
        return "UNREACHABLE"
    return "ERROR"


def parse_nvidia_smi_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total`."""
    rows: list[dict[str, Any]] = []
    for raw in csv_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            idx = int(parts[0])
            name = parts[1]
            util = int(float(parts[2]))
            mem_used = int(float(parts[3]))
            mem_total = int(float(parts[4]))
        except ValueError:
            continue
        rows.append(
            {
                "index": idx,
                "name": name,
                "utilization_gpu_pct": util,
                "memory_used_mib": mem_used,
                "memory_total_mib": mem_total,
                "memory_free_mib": max(0, mem_total - mem_used),
            }
        )
    return rows


def select_idle_gpu(
    occupancy: list[dict[str, Any]],
    *,
    max_util_pct: int = 10,
    min_free_mib: int = 4096,
    max_mem_used_pct: float = 50.0,
) -> int | None:
    """Pick the least-utilized GPU meeting idle thresholds, or None if all are busy."""
    candidates = [
        card
        for card in occupancy
        if card["utilization_gpu_pct"] <= max_util_pct
        and card["memory_free_mib"] >= min_free_mib
        and (
            card["memory_total_mib"] <= 0
            or (card["memory_used_mib"] * 100.0 / card["memory_total_mib"])
            <= max_mem_used_pct
        )
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda c: (c["utilization_gpu_pct"], c["memory_used_mib"], c["index"]))
    return int(candidates[0]["index"])


def _build_package_tarball() -> bytes:
    """Archive `reliability_harness/` Python package cleanly in memory."""
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for root, dirs, files in os.walk(pkg_dir):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for fname in sorted(files):
                if not fname.endswith(".py"):
                    continue
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, os.path.dirname(pkg_dir))
                tf.add(full, arcname=rel)
    return buf.getvalue()


def _parse_report_json(stdout: str) -> dict[str, Any] | None:
    stripped = stdout.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            return json.loads(stripped)
        except Exception:
            pass
    # Fallback: find last JSON object block starting with '{'
    idx = stdout.find("{")
    while idx != -1:
        candidate = stdout[idx:].strip()
        try:
            return json.loads(candidate)
        except Exception:
            idx = stdout.find("{", idx + 1)
    return None


def _build_shell_script(
    profile: HostProfile,
    extra_env: dict[str, str],
    cmd_part: str,
) -> str:
    parts: list[str] = ["set -e"]
    parts.extend(profile.pre_commands)
    merged_env = dict(profile.env)
    merged_env.update(extra_env)
    exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in merged_env.items())
    if exports:
        parts.append(f"{exports} {cmd_part}")
    else:
        parts.append(cmd_part)
    return "bash -lc " + shlex.quote(" && ".join(parts))


def run_remote_host(
    host_alias: str,
    *,
    checks: str | list[str] = "all",
    timeout_s: float = 35.0,
    ssh_executor: SshExecutor = default_ssh_executor,
) -> HarnessReport:
    """Run reliability_harness on a single local or remote host with /tmp cleanup."""
    check_list = resolve_check_ids(checks)
    checks_csv = ",".join(check_list)

    if host_alias == "local":
        return run_checks(check_list, timeout_s=timeout_s, host_alias="local")

    profile = HOST_PROFILES.get(
        host_alias,
        HostProfile(alias=host_alias, python_bin="python3"),
    )
    diagnostics: list[str] = []
    occupancy: list[dict[str, Any]] = []
    host_status: HostStatus = "ONLINE"
    selected_gpu: int | None = None
    skip_gpu_reason: str | None = None

    # 1. Pre-flight SSH reachability (+ nvidia-smi occupancy check on PPU)
    if profile.check_nvidia_smi:
        smi_cmd = _build_shell_script(
            profile,
            {},
            "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits",
        )
        smi_res = ssh_executor(host_alias, smi_cmd, timeout_s=15.0)
        if smi_res.returncode != 0:
            status = classify_ssh_failure(smi_res)
            diagnostics.append(
                f"SSH/nvidia-smi preflight failed ({smi_res.returncode}): "
                f"{(smi_res.stderr or smi_res.stdout).strip()[:400]}"
            )
            return HarnessReport(
                host=host_alias,
                host_status=status,
                environment={},
                occupancy=[],
                checks={},
                diagnostics=diagnostics,
            )
        occupancy = parse_nvidia_smi_csv(smi_res.stdout)
        selected_gpu = select_idle_gpu(occupancy)
        if selected_gpu is None:
            host_status = "BUSY"
            skip_gpu_reason = "BUSY: all GPUs above occupancy threshold"
            diagnostics.append(
                f"All {len(occupancy)} GPUs on {host_alias} are busy; "
                "GPU checks skipped and only pure-CPU policy checks executed."
            )
        else:
            diagnostics.append(f"Pinned idle GPU index {selected_gpu} on {host_alias}.")
    else:
        probe_res = ssh_executor(host_alias, "echo OK", timeout_s=10.0)
        if probe_res.returncode != 0:
            status = classify_ssh_failure(probe_res)
            diagnostics.append(
                f"SSH preflight failed ({probe_res.returncode}): "
                f"{(probe_res.stderr or probe_res.stdout).strip()[:400]}"
            )
            return HarnessReport(
                host=host_alias,
                host_status=status,
                environment={},
                occupancy=[],
                checks={},
                diagnostics=diagnostics,
            )

    remote_tmp = f"/tmp/reliability_harness_{uuid.uuid4().hex[:12]}"
    tar_bytes = _build_package_tarball()
    report_obj: HarnessReport | None = None

    try:
        # 2. Upload package into isolated /tmp/reliability_harness_<uuid>
        upload_cmd = (
            f"mkdir -p {shlex.quote(remote_tmp)} && "
            f"tar -xzf - -C {shlex.quote(remote_tmp)}"
        )
        up_res = ssh_executor(
            host_alias,
            upload_cmd,
            timeout_s=20.0,
            stdin_bytes=tar_bytes,
        )
        if up_res.returncode != 0:
            diagnostics.append(
                f"Remote upload failed ({up_res.returncode}): {up_res.stderr.strip()[:400]}"
            )
            report_obj = HarnessReport(
                host=host_alias,
                host_status="ERROR",
                environment={},
                occupancy=occupancy,
                checks={},
                diagnostics=list(diagnostics),
            )
        else:
            # 3. Execute harness inside remote /tmp dir
            extra_env: dict[str, str] = {"PYTHONPATH": remote_tmp}
            if selected_gpu is not None:
                extra_env["CUDA_VISIBLE_DEVICES"] = str(selected_gpu)
            elif skip_gpu_reason is not None:
                extra_env["CUDA_VISIBLE_DEVICES"] = ""

            py_args = [
                shlex.quote(profile.python_bin),
                "-m",
                "reliability_harness",
                "--checks",
                shlex.quote(checks_csv),
                "--timeout",
                shlex.quote(str(timeout_s)),
                "--host-alias",
                shlex.quote(host_alias),
                "--host-status",
                shlex.quote(host_status),
            ]
            if skip_gpu_reason is not None:
                py_args.extend(["--skip-gpu-reason", shlex.quote(skip_gpu_reason)])

            # Bound remote execution with GNU timeout (-k 2) so SSH drops never
            # leave remote harness/worker trees running indefinitely.
            inner_remote_timeout = max(20, int(round(float(timeout_s) * 2.5 + 5.0)))
            py_cmd = " ".join(py_args)
            bounded_cmd = (
                f"if command -v timeout >/dev/null 2>&1; then "
                f"timeout -k 2 {inner_remote_timeout} {py_cmd}; "
                f"else {py_cmd}; fi"
            )
            run_cmd = _build_shell_script(profile, extra_env, bounded_cmd)
            # Give outer SSH wrapper margin beyond inner check timeouts
            ssh_timeout = max(45.0, float(timeout_s) * 2.5 + 15.0)
            run_res = ssh_executor(host_alias, run_cmd, timeout_s=ssh_timeout)
            parsed = _parse_report_json(run_res.stdout)
            if parsed is None:
                diagnostics.append(
                    f"Remote execution returned rc={run_res.returncode} without valid JSON: "
                    f"stderr={run_res.stderr.strip()[:400]}"
                )
                report_obj = HarnessReport(
                    host=host_alias,
                    host_status="ERROR",
                    environment={},
                    occupancy=occupancy,
                    checks={},
                    diagnostics=list(diagnostics),
                )
            else:
                report_obj = HarnessReport.from_dict(parsed)
                report_obj.host_status = host_status
                report_obj.occupancy = occupancy
                report_obj.diagnostics = list(diagnostics) + report_obj.diagnostics
    finally:
        # 4. Always remove /tmp/reliability_harness_<uuid> and verify absence
        cleanup_cmd = (
            f"rm -rf {shlex.quote(remote_tmp)} && "
            f"test ! -e {shlex.quote(remote_tmp)} && echo CLEAN"
        )
        cln = ssh_executor(host_alias, cleanup_cmd, timeout_s=10.0)
        clean_ok = cln.returncode == 0 and "CLEAN" in cln.stdout
        msg = (
            f"Remote temp cleanup verified clean: {remote_tmp}"
            if clean_ok
            else f"WARNING: remote temp cleanup verification failed for {remote_tmp}: {cln.stderr.strip()[:200]}"
        )
        if report_obj is not None:
            report_obj.diagnostics.append(msg)
        else:
            diagnostics.append(msg)

    assert report_obj is not None
    return report_obj


def run_remote_hosts(
    hosts: list[str],
    *,
    checks: str | list[str] = "all",
    timeout_s: float = 35.0,
    out_dir: str | None = None,
    ssh_executor: SshExecutor = default_ssh_executor,
) -> dict[str, HarnessReport]:
    """Run harness across multiple hosts and optionally write JSON reports to out_dir."""
    reports: dict[str, HarnessReport] = {}
    for host in hosts:
        rep = run_remote_host(
            host,
            checks=checks,
            timeout_s=timeout_s,
            ssh_executor=ssh_executor,
        )
        reports[host] = rep

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for host, rep in reports.items():
            safe_name = host.replace("/", "_")
            with open(os.path.join(out_dir, f"{safe_name}.json"), "w", encoding="utf-8") as fh:
                fh.write(rep.to_json() + "\n")
        summary = {
            "schema_version": "1.0",
            "hosts": {h: r.to_dict() for h, r in reports.items()},
        }
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, indent=2) + "\n")

    return reports
