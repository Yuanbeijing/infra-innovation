"""M3 tests for vLLM upstream entry points."""

from pathlib import Path

if __name__ == "vllm_entry_points":
    _real_pkg = Path(__file__).resolve().parents[2] / "vllm_entry_points"
    if str(_real_pkg) not in __path__:
        __path__.append(str(_real_pkg))
