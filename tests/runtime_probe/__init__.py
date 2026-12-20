"""Unit and live-host tests for runtime_probe."""

if __name__ == "runtime_probe":
    from pathlib import Path as _Path

    _real_pkg = str(_Path(__file__).resolve().parents[2] / "runtime_probe")
    if _real_pkg not in __path__:
        __path__.insert(0, _real_pkg)
