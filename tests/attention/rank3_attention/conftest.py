"""Local conftest for rank-3 attention tests.

Stubs out ``f9columnar.ml.sources`` so the package's transitive imports
resolve in test environments where that submodule is missing from the
installed wheel. Real test runs that exercise the full data pipeline
should use a venv with a complete ``f9columnar`` install — this stub
only kicks in when the module would otherwise be missing.
"""

from __future__ import annotations

import sys
import types


def _install_f9columnar_stub() -> None:
    try:
        import f9columnar.ml.sources  # noqa: F401

        return
    except ModuleNotFoundError:
        pass

    fake = types.ModuleType("f9columnar.ml.sources")

    class _Stub:
        def __init__(self, *_a, **_kw) -> None: ...

    fake.SourcesConfig = _Stub  # type: ignore[attr-defined]
    fake.SourceConfig = _Stub  # type: ignore[attr-defined]
    fake.parse_sources_config = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    fake.StaticCombinedSourcesBuilder = _Stub  # type: ignore[attr-defined]
    sys.modules["f9columnar.ml.sources"] = fake


_install_f9columnar_stub()
