"""A lazy class namespace imports a part only when one of its members is read.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, override

from flext_core.lazy import FlextLazyNamespaceMeta, lazy_namespace
from tests import r, s, tm, u

if TYPE_CHECKING:
    from tests import p


class TestsFlextCoreLazyNamespace:
    """``lazy_namespace`` defers each part until a member it declares is read."""

    @staticmethod
    def test_members_load_only_their_declaring_part(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Composition loads nothing; a member loads its part; a miss loads none."""
        package = f"lazy_namespace_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        part_a, part_b = f"{package}.part_a", f"{package}.part_b"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace composed from the two fixture parts."""

            lazy_namespace(Namespace, [(part_a, "PartA"), (part_b, "PartB")])
            tm.fail(part_a in sys.modules)
            tm.fail(part_b in sys.modules)
            with u.Tests.raises(AttributeError, match="ABSENT"):
                _ = Namespace.ABSENT
            tm.fail(part_a in sys.modules)
            tm.fail(part_b in sys.modules)
            tm.that(Namespace.BETA, eq="beta")
            tm.ok(part_b in sys.modules)
            tm.fail(part_a in sys.modules)

            class Service(s[bool], Namespace):
                """Real service whose class namespace extends the lazy parts."""

                flag: bool = True

                @override
                def execute(self) -> p.Result[bool]:
                    return r[bool].ok(self.flag)

            tm.that(list(Service.model_fields), has="flag")
            tm.that(Service.ALPHA, eq="alpha")
            tm.ok(Service().execute().value)


__all__: list[str] = ["TestsFlextCoreLazyNamespace"]
