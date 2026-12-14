"""The lazy runtime propagates cycles without caching partial exports.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

import flext_infra

from tests import lazy, tm

if TYPE_CHECKING:
    from pathlib import Path


def _write_package(root: Path, name: str, sources: dict[str, str]) -> None:
    """Write a real package tree under ``root``."""
    package = root / name
    package.mkdir()
    for module, source in sources.items():
        (package / module).write_text(source, encoding="utf-8")


def _drop_modules(prefix: str) -> None:
    """Remove every imported module of ``prefix`` from the interpreter."""
    for name in [n for n in sys.modules if n == prefix or n.startswith(f"{prefix}.")]:
        sys.modules.pop(name, None)


class TestsFlextCoreLazyCycle:
    """Circular imports preserve their cause and cannot publish placeholders."""

    @staticmethod
    def test_permanent_failure_propagates(tmp_path: Path) -> None:
        """A broken import that is not in flight raises the real error."""
        _write_package(
            tmp_path,
            "cycle_permanent",
            {
                "a.py": "from cycle_permanent import b\n",
                "b.py": "from cycle_permanent.a import missing_name\n",
            },
        )
        sys.path.insert(0, str(tmp_path))
        try:
            with flext_infra.FlextInfraTestRunner.nodes.raises(ImportError):
                lazy.load("cycle_permanent.a")
        finally:
            sys.path.remove(str(tmp_path))
            _drop_modules("cycle_permanent")

    @staticmethod
    def test_protocol_use_during_initialization_fails_loud(tmp_path: Path) -> None:
        """A premature export read fails before a value can be consumed."""
        _write_package(
            tmp_path,
            "cycle_protocol",
            {
                "provider.py": (
                    "import cycle_protocol\n"
                    "class Flag:\n"
                    "    def __bool__(self):\n"
                    "        return False\n"
                    "DURING = cycle_protocol.Export\n"
                    "TRUTH = bool(DURING)\n"
                    "Export = Flag()\n"
                ),
                "__init__.py": (
                    "from flext_core import install_lazy_exports\n"
                    "install_lazy_exports(__name__, globals(), "
                    "{'Export': '.provider'})\n"
                ),
            },
        )
        sys.path.insert(0, str(tmp_path))
        try:
            package = importlib.import_module("cycle_protocol")
            with flext_infra.FlextInfraTestRunner.nodes.raises(
                ImportError, match="lazy import of 'cycle_protocol.provider'"
            ) as failure:
                pending = package.Export
                del pending
            tm.ok(isinstance(failure.value.__cause__, AttributeError))
            tm.that(str(failure.value.__cause__), has="Export")
            tm.ok("Export" not in vars(package))
        finally:
            sys.path.remove(str(tmp_path))
            _drop_modules("cycle_protocol")

    @staticmethod
    def test_failed_cycle_never_caches_partial_exports(tmp_path: Path) -> None:
        """A repaired provider resolves after its earlier circular import failed."""
        _write_package(
            tmp_path,
            "cycle_cache",
            {
                "provider.py": (
                    "import cycle_cache\n"
                    "class Flag: ...\n"
                    "DURING = cycle_cache.Export\n"
                    "Export = Flag()\n"
                ),
                "__init__.py": (
                    "from flext_core import install_lazy_exports\n"
                    "install_lazy_exports(__name__, globals(), "
                    "{'Export': '.provider'})\n"
                ),
            },
        )
        sys.path.insert(0, str(tmp_path))
        try:
            package = importlib.import_module("cycle_cache")
            with flext_infra.FlextInfraTestRunner.nodes.raises(
                ImportError, match="lazy import of 'cycle_cache.provider'"
            ):
                pending = package.Export
                del pending
            tm.ok("Export" not in vars(package))
            tm.ok("cycle_cache.provider" not in lazy.module_cache)
            (tmp_path / "cycle_cache" / "provider.py").write_text(
                "class Flag: ...\nExport = Flag()\n", encoding="utf-8"
            )
            importlib.invalidate_caches()
            resolved = package.Export
            provider = sys.modules["cycle_cache.provider"]
            tm.ok(resolved is provider.Export)
            tm.ok(vars(package)["Export"] is provider.Export)
            tm.ok(lazy.module_cache["cycle_cache.provider"] is provider)
        finally:
            sys.path.remove(str(tmp_path))
            _drop_modules("cycle_cache")
