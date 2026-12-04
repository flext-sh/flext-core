"""Lazy namespaces over PEP 695 parts and members added after declaration.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from flext_core.lazy import FlextLazyNamespaceMeta, lazy_namespace
from tests import tm

if TYPE_CHECKING:
    from tests import p


class TestsFlextCoreLazyNamespaceParts:
    """``lazy_namespace`` resolves PEP 695 parts and late-added members."""

    @staticmethod
    def test_pep695_part_resolves_method_and_alias(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A generic part with a ``type`` alias resolves, with or without fallback."""
        package = f"lazy_pep695_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        module_path = f"{package}.pep695_part"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over one PEP 695 part."""

            parts = [(module_path, "Pep695Part")]
            lazy_namespace(Namespace, parts)
            loader = FlextLazyNamespaceMeta.loader
            tm.that(loader is not None, eq=True)
            if loader is not None:
                tm.that(loader.class_linearization(parts), eq=tuple(parts))
            tm.that(Namespace.Alias is not None, eq=True)
            loaded = {name for name in sys.modules if name.startswith(f"{package}.")}
            tm.that(loaded, eq={module_path})
            real = importlib.import_module(module_path).Pep695Part
            tm.that(Namespace.double, eq=real.double)
            tm.that(Namespace.Alias, eq=real.Alias)

    @staticmethod
    def test_member_added_before_first_access_resolves(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A public member appended after declaration resolves without regeneration."""
        package = f"lazy_late_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        module_path = f"{package}.pep695_late"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over a module edited after declaration."""

            lazy_namespace(Namespace, [(module_path, "LatePart")])
            module_file = tmp_path / package / "pep695_late.py"
            module_file.write_text(
                module_file.read_text(encoding="utf-8") + '    LATE = "late"\n',
                encoding="utf-8",
            )
            importlib.invalidate_caches()
            tm.that(Namespace.LATE, eq="late")
            tm.that(Namespace.EARLY, eq="early")


__all__: list[str] = ["TestsFlextCoreLazyNamespaceParts"]
