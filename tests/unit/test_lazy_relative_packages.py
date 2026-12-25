"""Lazy import paths follow Python's package-relative import contract.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_infra import FlextInfraTestRunner

from tests import lazy, tm

if TYPE_CHECKING:
    from types import ModuleType


class TestsFlextCoreLazyRelativePackages:
    """Resolve real standard-library modules through the public lazy mapping API."""

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.parametrize(
        ("package", "relative", "absolute"),
        [
            ("xml.etree", "..dom", "xml.dom"),
            ("xml.dom", ".minidom", "xml.dom.minidom"),
            ("xml.dom", ".", "xml.dom"),
            ("xml.dom", "..", "xml"),
        ],
    )
    def test_string_targets_resolve_to_the_real_module(
        package: str,
        relative: str,
        absolute: str,
    ) -> None:
        """Both sibling and current-package paths identify importable modules."""
        normalized = lazy.normalize_map(package, {"module": relative})
        target = normalized["module"]
        tm.that(target, is_=str)
        if isinstance(target, str):
            absolute_module = lazy.load(absolute)

            def resolves_absolute(module: ModuleType) -> bool:
                return module is absolute_module

            tm.that(lazy.load(target), where=resolves_absolute)

    @staticmethod
    def test_symbol_target_resolves_parent_package() -> None:
        """A symbol mapping preserves its attribute while resolving its module."""
        normalized = lazy.normalize_map("xml.etree", {"Node": ("..dom", "Node")})
        target = normalized["Node"]
        tm.that(target, is_=tuple)
        module_name, attribute = target[0], target[1]
        module = lazy.load(module_name)
        expected = lazy.load("xml.dom")
        tm.that(getattr(module, attribute) is expected.Node, truth=True)

    @staticmethod
    def test_relative_path_cannot_escape_the_top_level_package() -> None:
        """An invalid parent traversal fails instead of manufacturing a module name."""
        with FlextInfraTestRunner.nodes.raises(ImportError):
            lazy.normalize_map("xml", {"module": "..dom"})
