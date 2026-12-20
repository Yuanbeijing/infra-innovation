"""Unit and integration tests for reliability_harness."""

from __future__ import annotations

if __name__ == "reliability_harness":
    # When pytest runs without `tests/__init__.py`, it treats `tests/reliability_harness`
    # as top-level package `reliability_harness`. Delegate cleanly to the real package.
    import os as _os

    _repo_root = _os.path.dirname(_os.path.dirname(_os.path.dirname(__file__)))
    _real_pkg_dir = _os.path.join(_repo_root, "reliability_harness")
    _real_init = _os.path.join(_real_pkg_dir, "__init__.py")
    if _os.path.isfile(_real_init):
        __path__ = [_real_pkg_dir, _os.path.dirname(__file__)]  # type: ignore[name-defined]
        __file__ = _real_init
        with open(_real_init, "r", encoding="utf-8") as _fh:
            exec(compile(_fh.read(), _real_init, "exec"), globals())
