"""A lazy class namespace imports a part only when one of its members is read.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING, override

from tests import FlextLazyNamespaceMeta, FlextUtilities, lazy_namespace, r, s, tm, u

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
            tm.that(Namespace.BETA, eq="beta")
            for _ in range(2):
                with u.Tests.raises(AttributeError, match="MISSING"):
                    _ = Namespace.MISSING
            tm.ok(part_b in sys.modules)
            tm.fail(part_a in sys.modules)

            class Service(s[bool], Namespace):
                """Real service whose class namespace extends the lazy parts."""

                flag: bool = True

                @override
                def execute(self) -> p.Result[bool]:
                    return r[bool].ok(self.flag)

            tm.fail(part_a in sys.modules)
            tm.that(list(Service.model_fields), has="flag")
            tm.that(Service.ALPHA, eq="alpha")
            tm.ok(Service().execute().value)

    @staticmethod
    def test_members_resolve_in_c3_order_of_the_parts(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Overlapping and inherited members match a real ``class X(*parts)``."""
        package = f"lazy_mro_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        module_path = f"{package}.mro_parts"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over two parts sharing one base."""

            lazy_namespace(
                Namespace, [(module_path, "MroOne"), (module_path, "MroTwo")]
            )
            parts = importlib.import_module(module_path)

            class Real(parts.MroOne, parts.MroTwo):
                """The composition the lazy namespace stands for."""

            for name in ("SHARED", "FIRST", "INHERITED_ONLY"):
                tm.that(getattr(Namespace, name), eq=getattr(Real, name))

    @staticmethod
    def test_inherited_utility_member_resolves() -> None:
        """An inherited public utility resolves and executes through the namespace."""

        class Namespace(metaclass=FlextLazyNamespaceMeta):
            """Class namespace over the public utilities facade."""

        lazy_namespace(
            Namespace,
            [(FlextUtilities.__module__, FlextUtilities.__qualname__)],
        )
        member = "extract"
        resolved = getattr(Namespace, member)
        tm.that(resolved, eq=FlextUtilities.extract)
        result = resolved({"profile": {"name": "Ada"}}, "profile.name")
        tm.that(result.unwrap(), eq="Ada")


__all__: list[str] = ["TestsFlextCoreLazyNamespace"]
