"""Behavior contract for flext_core.lazy normalization and resolution helpers.

All assertions target the OBSERVABLE PUBLIC surface of the lazy helpers:
- ``lazy.normalize_map`` return values.
- The PEP 562 ``__getattr__`` that ``install_lazy_exports`` publishes into
  module globals (the caller-visible attribute-resolution contract).

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import flext_infra

from tests import install_lazy_exports, lazy, m, t, tm, u

if TYPE_CHECKING:
    from pathlib import Path


class TestsFlextCoreLazyExportsMerge:
    """Behavior contract for normalization and resolution."""

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.slow
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("raw_literal", "accepted"),
        [
            ("{'Alpha': 'pkg.alpha'}", True),
            ("{'Alpha': ('pkg.alpha', 'Alpha')}", True),
            ("{'Alpha': ['pkg.alpha', 'Alpha']}", False),
            ("None", True),
            ("{'Alpha': ('pkg.alpha',)}", False),
            ("{'Alpha': ('pkg.alpha', 'Alpha', 'extra')}", False),
            ("{'Alpha': 123}", False),
            ("{123: 'pkg.alpha'}", False),
        ],
    )
    def test_fresh_normalizer_validates_the_public_lazy_entry_shape(
        tmp_path: Path,
        raw_literal: str,
        *,
        accepted: bool,
    ) -> None:
        """The entry contract accepts strings/pairs and rejects malformed maps."""
        script = (
            "from flext_core import lazy\n"
            "try:\n"
            f"    normalized = lazy.normalize_map('pkg', {raw_literal})\n"
            "except TypeError as exc:\n"
            "    print('rejected', type(exc).__name__ == 'TypeError')\n"
            "else:\n"
            "    print('accepted', not normalized or normalized['Alpha'] in "
            "('pkg.alpha', ('pkg.alpha', 'Alpha')))\n"
        )
        result = u.Cli.run(
            [sys.executable, "-c", script], m.Cli.RunRequest(cwd=tmp_path, check=False)
        )
        tm.that(result.success, truth=True, msg=result.error)
        tm.that(result.value.outcome.raw_return_code, eq=0, msg=result.value.stderr)
        tm.that(
            result.value.stdout.strip(),
            eq="accepted True" if accepted else "rejected True",
        )
        tm.that(result.value.stderr, eq="")

    @staticmethod
    def test_relative_entry_without_module_name_raises_value_error() -> None:
        """A relative entry with no parent module is an invalid request."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(
            ValueError, match="relative lazy-import paths"
        ):
            lazy.normalize_map("", {"Alpha": (".alpha", "Alpha")})

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("module_path", "raw", "expected"),
        [
            flext_infra.FlextInfraTestRunner.nodes.param(
                "pkg.parent",
                {"Alpha": (".alpha", "Alpha")},
                {"Alpha": ("pkg.parent.alpha", "Alpha")},
                id="relative-pair-resolves-against-module",
            ),
            flext_infra.FlextInfraTestRunner.nodes.param(
                "pkg.parent",
                {"Alpha": ("other.pkg.mod", "Alpha")},
                {"Alpha": ("other.pkg.mod", "Alpha")},
                id="absolute-pair-unchanged",
            ),
            flext_infra.FlextInfraTestRunner.nodes.param(
                "pkg.parent",
                {"Alpha": ".alpha"},
                {"Alpha": "pkg.parent.alpha"},
                id="relative-string-resolves-against-module",
            ),
            flext_infra.FlextInfraTestRunner.nodes.param(
                "pkg.parent",
                {"Alpha": "other.pkg.mod"},
                {"Alpha": "other.pkg.mod"},
                id="absolute-string-unchanged",
            ),
        ],
    )
    def test_normalize_map_resolves_relative_and_preserves_absolute(
        module_path: str,
        raw: t.LazyImportMap,
        expected: t.LazyImportMap,
    ) -> None:
        """Relative targets bind to the module; absolute targets pass through."""
        tm.that(lazy.normalize_map(module_path, raw), eq=expected)

    @staticmethod
    def test_missing_export_never_substitutes_the_submodule() -> None:
        """A submodule with the requested name cannot replace a missing binding."""
        namespace: t.ModuleGlobals = {}
        resolve, _ = install_lazy_exports(
            "consumer", namespace, {"collections": "collections"}
        )
        with flext_infra.FlextInfraTestRunner.nodes.raises(
            AttributeError, match="collections"
        ):
            resolve("collections")
        tm.fail("collections" in namespace)
