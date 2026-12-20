# infra-innovation

Cross-platform infrastructure reliability tooling, runtime capability probing, and upstream vLLM design prototypes.

All modules in this repository are authored cleanly from scratch with Python 3.12+ standard library cores and lazy optional imports (`torch`, `triton`, `ctypes` CUDA/NVML libraries) so non-GPU unit tests run in any pure-Python environment.

## Repository Layout

- `runtime_probe/` — **Direction 1**: Cross-platform 1-shot runtime capability probe CLI, graded atomic cache, POSIX process-group watchdog, Xavier/Jetson edge hooks, and remote SSH runner.
- `docs/RFC_RUNTIME_CAPABILITY_PROBES.md` — **Direction 1 RFC**: Probe taxonomy, graded caching, watchdog semantics, edge hooks, and multi-host live evidence.
- `reliability_harness/` — **Direction 2**: Serving reliability & determinism harness (CUDA Graph UAF/workspace lifetime, cross-stream hang bisector, FP8 byte-exactness, P2P & `cudaMemcpyBatchAsync` fallback).
- `vllm_entry_points/` — **Direction 3**: Read-only upstream vLLM snapshots, non-duplication matrix, `vllm#73655` selective vision KV eviction prototype & fixtures, and `vllm#75277` metrics sync note.
- `tests/` — Unit, mock, and live-host verification suites (`unittest` and `pytest` compatible).

## Quickstart

### Direction 1: Runtime Capability Probe CLI

Run all 8 capability probes on the local host:

```bash
python3 -m runtime_probe run --probes all --timeout 10 --no-cache
```

Inspect or clear the graded capability cache:

```bash
python3 -m runtime_probe cache status
python3 -m runtime_probe cache clear
```

Run across local and remote SSH hosts (with `ppu` occupancy guard and automatic remote `/tmp` cleanup):

```bash
python3 -m runtime_probe remote \
  --hosts local,yuan-ms-7a94,ppu,mac-mini,xavier \
  --timeout 15 \
  --out-dir reports/runtime_probe
```

### Direction 2: Serving Reliability & Determinism Harness

```bash
python3 -m reliability_harness --checks all --timeout 30 --json-out reports/harness_local.json
python3 -m reliability_harness remote --hosts yuan-ms-7a94,ppu --checks all --timeout 35 --out-dir reports/reliability_harness
```

### Running Tests

Local pure-stdlib unit tests:

```bash
python3 -m unittest discover -s tests/runtime_probe -t . -p "test_*.py" -v
python3 -m unittest discover -s tests/reliability_harness -t . -p "test_*.py" -v
python3 -m unittest discover -s tests/vllm_entry_points -t . -p "test_*.py" -v
```

Full `pytest` suite (on a host with `pytest` / PyTorch / CUDA):

```bash
pytest -v tests/
```

### Configuration & License

- Remote Python interpreter overrides can be supplied via environment variables (e.g. `INFRA_REMOTE_PYTHON_4090`) rather than editing host defaults; saved reports under `reports/` redact private LAN IPs, pod hostnames, and local home paths.
- Licensed under [Apache-2.0](LICENSE).
