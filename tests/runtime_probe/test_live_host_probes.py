"""Local and live-host capability probe verification tests (unittest + pytest safe)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from runtime_probe.cli import main as cli_main
from runtime_probe.probes import PROBE_ORDER, run_all_probes
from runtime_probe.schema import HostReport, ProbeStatus


def _cuda_available() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class TestLiveHostProbes(unittest.TestCase):
    def test_local_cli_non_gpu_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "local_report.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli_main(
                    [
                        "run",
                        "--probes",
                        "cuda_header_version_macro,nvml_and_driver_health,flash_attn_availability,mps_backend_availability",
                        "--host-alias",
                        "local-test",
                        "--no-cache",
                        "--json-out",
                        str(out_json),
                    ]
                )
            self.assertEqual(rc, 0)
            rep = HostReport.from_json(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep.host_alias, "local-test")
            self.assertEqual(len(rep.probes), 4)

    @unittest.skipUnless(_cuda_available(), "CUDA GPU not available on this host")
    def test_live_cuda_isolated_probes_on_gpu_host(self) -> None:
        # All hazardous GPU probes execute inside isolated subprocesses with watchdog
        with tempfile.TemporaryDirectory() as tmpdir:
            rep = run_all_probes(
                probe_ids=list(PROBE_ORDER),
                host_alias="live-gpu-test",
                timeout_s=10.0,
                cache=None,
            )
            self.assertEqual(len(rep.probes), 8)
            by_id = {p.probe_id: p for p in rep.probes}

            # Verify no probe crashed unexpectedly with ERROR
            for pid, res in by_id.items():
                self.assertNotEqual(
                    res.status,
                    ProbeStatus.ERROR,
                    msg=f"Probe {pid} errored: {res.error}",
                )

            # On SM89 PyTorch 2.8.0+cu128, verify isolated detection works cleanly
            cc = str(rep.hardware.get("compute_capability", ""))
            torch_ver = str(rep.software.get("torch_version", ""))
            if cc == "8.9" and torch_ver.startswith("2.8.0"):
                self.assertIn(
                    by_id["sm89_scaled_mm_rowwise_stream"].status,
                    (ProbeStatus.SUPPORTED_WITH_CAVEATS, ProbeStatus.SUPPORTED),
                )


if __name__ == "__main__":
    unittest.main()
