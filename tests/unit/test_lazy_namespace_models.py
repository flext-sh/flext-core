"""A lazy class namespace works on FLEXT models without importing parts early.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from tests import FlextLazyNamespaceMeta, lazy_namespace, m, tm, u

if TYPE_CHECKING:
    from tests import p


class TestsFlextCoreLazyNamespaceModels:
    """Models keep pydantic behaviour over a lazy class namespace."""

    @staticmethod
    def test_instance_reads_public_member_importing_only_owner(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """An instance resolves a public member; a private name does not."""
        package = f"lazy_models_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        owner, other = f"{package}.models_owner", f"{package}.models_other"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over the two model fixture parts."""

            lazy_namespace(Namespace, [(owner, "ModelsOwner"), (other, "ModelsOther")])

            class Model(m.BaseModel, Namespace):
                """Model whose class namespace is lazy."""

                name: str = "x"

            instance = Model()
            tm.fail(owner in sys.modules)
            tm.fail(other in sys.modules)
            member, private = "GAMMA", "_hidden"
            tm.that(getattr(instance, member), eq="gamma")
            tm.ok(owner in sys.modules)
            tm.fail(other in sys.modules)
            with u.Tests.raises(AttributeError, match="_hidden"):
                _ = getattr(instance, private)

    @staticmethod
    def test_instance_resolves_when_a_descendant_declares_parts(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """An instance reads a member left unbound on its namespace.

        ``Narrowed`` only has to exist: a descendant with its own parts keeps
        ``Namespace`` from caching the value, which is the case under test.
        """
        package = f"lazy_models_sub_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        owner, other = f"{package}.models_owner", f"{package}.models_other"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over the owner part."""

            lazy_namespace(Namespace, [(owner, "ModelsOwner")])

            class Narrowed(Namespace):
                """Subclass declaring its own parts."""

            lazy_namespace(Narrowed, [(other, "ModelsOther")])

            class Model(m.BaseModel, Namespace):
                """Model whose class namespace is lazy."""

            member = "GAMMA"
            tm.that(getattr(Model(), member), eq="gamma")

    @staticmethod
    def test_instance_miss_keeps_pydantic_error_and_broken_part_propagates(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A plain miss stays distinct from a part broken after model construction."""
        package = f"lazy_models_err_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        with tm.scope(python_paths=[str(tmp_path)]):

            class Plain(m.BaseModel):
                """Model without lazy parts."""

            missing = "nope"
            with u.Tests.raises(AttributeError, match="object has no attribute"):
                _ = getattr(Plain(), missing)

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over a part that names no class."""

            class Broken(m.BaseModel, Namespace):
                """Model whose namespace becomes broken before the first read."""

            lazy_namespace(Namespace, [(f"{package}.models_owner", "NoSuchClass")])

            for target in (Broken, Broken()):
                with u.Tests.raises(ImportError, match="NoSuchClass") as raised:
                    _ = hasattr(target, missing)
                tm.ok(isinstance(raised.value.__cause__, AttributeError))
                with u.Tests.raises(ImportError, match="NoSuchClass") as raised:
                    _ = getattr(target, missing, None)
                tm.ok(isinstance(raised.value.__cause__, AttributeError))

    @staticmethod
    def test_local_models_referencing_each_other_are_fully_defined() -> None:
        """A model declared in a function resolves a sibling local model."""

        class Inner(m.BaseModel):
            port: int = 389

        class Outer(m.BaseModel):
            entries: list[Inner]

        built = Outer.model_validate({"entries": [{"port": 1}]})
        tm.that(built.entries[0].port, eq=1)

    @staticmethod
    def test_nested_and_generic_models_build_without_importing_parts(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Nested and generic models validate and keep fields; no part loads."""
        package = f"lazy_models_gen_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        owner, other = f"{package}.models_owner", f"{package}.models_other"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over the two model fixture parts."""

            lazy_namespace(Namespace, [(owner, "ModelsOwner"), (other, "ModelsOther")])

            class Inner(m.BaseModel, Namespace):
                """Inner model."""

                value: int

            class Outer(m.BaseModel, Namespace):
                """Model with a model field."""

                inner: Inner

            class Box[T](m.BaseModel, Namespace):
                """Generic model."""

                item: T

            tm.that(list(Outer.model_fields), eq=["inner"])
            tm.that(Outer.model_validate({"inner": {"value": 3}}).inner.value, eq=3)
            int_box = Box[int](item=5)
            tm.that(list(Box[int].model_fields), eq=["item"])
            tm.that(int_box.item, eq=5)
            with u.Tests.raises(ValueError, match="item"):
                Box[int].model_validate({"item": "not-an-int"})
            tm.fail(owner in sys.modules)
            tm.fail(other in sys.modules)


__all__: list[str] = ["TestsFlextCoreLazyNamespaceModels"]
