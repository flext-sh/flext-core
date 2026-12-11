"""Lazy namespaces over PEP 695 parts and members added after declaration.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from flext_core import lazy
from flext_core.lazy import FlextLazyNamespaceMeta, lazy_namespace
from tests import m, tm, u

if TYPE_CHECKING:
    from tests import p


class TestsFlextCoreLazyNamespaceParts:
    """``lazy_namespace`` resolves PEP 695 parts and late-added members."""

    @staticmethod
    def test_pep695_part_resolves_method_and_alias(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A generic part with a ``type`` alias is decoded, then imported on read."""
        package = f"lazy_pep695_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        module_path = f"{package}.pep695_part"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over one PEP 695 part."""

            parts = [(module_path, "Pep695Part")]
            lazy_namespace(Namespace, parts)
            tm.that(lazy.class_linearization(parts), eq=tuple(parts))
            tm.fail(module_path in sys.modules)
            tm.that(Namespace.Alias is not None, eq=True)
            loaded = {name for name in sys.modules if name.startswith(f"{package}.")}
            tm.that(loaded, eq={module_path})
            real = importlib.import_module(module_path).Pep695Part
            tm.that(Namespace.double, eq=real.double)
            tm.that(Namespace.Alias, eq=real.Alias)

    @staticmethod
    def test_pep695_part_with_explicit_base_resolves_inherited_member(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A generic part with an explicit base decodes its base without import."""
        package = f"lazy_pep695_base_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        module_path = f"{package}.pep695_part"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over one generic part with a base."""

            parts = [(module_path, "Pep695Child")]
            lazy_namespace(Namespace, parts)
            tm.that(
                lazy.class_linearization(parts),
                eq=((module_path, "Pep695Child"), (module_path, "Pep695Base")),
            )
            tm.that(Namespace.OWN, eq="own")
            tm.that(Namespace.INHERITED, eq="inherited")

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

    @staticmethod
    def _package(fixture_tree: p.Tests.FixtureTree, tmp_path: Path, tag: str) -> str:
        package = f"lazy_{tag}_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-namespace-parts", destination=tmp_path / package)
        return package

    @staticmethod
    def test_diamond_hierarchy_matches_real_class(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A multi-level diamond resolves in the order a real class does."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "diamond"
        )
        module_path = f"{package}.diamond_parts"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over the diamond top."""

            lazy_namespace(Namespace, [(module_path, "DiamondTop")])
            tm.that(
                lazy.class_linearization([(module_path, "DiamondTop")]),
                eq=tuple(
                    (module_path, name)
                    for name in (
                        "DiamondTop",
                        "DiamondLeft",
                        "DiamondRight",
                        "DiamondRoot",
                    )
                ),
            )
            top = importlib.import_module(module_path).DiamondTop
            for name in ("TOP", "LEFT", "RIGHT", "ROOT", "BOTH"):
                tm.that(getattr(Namespace, name), eq=getattr(top, name))

    @staticmethod
    def test_undecodable_base_falls_back_to_real_mro(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A part with a metaclass keyword has no decoded order but still resolves."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "undecodable"
        )
        module_path = f"{package}.undecodable_parts"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over an undecodable and a plain part."""

            parts = [(module_path, "MetaPart"), (module_path, "SecondPart")]
            lazy_namespace(Namespace, parts)
            tm.that(lazy.class_linearization(parts), eq=None)
            tm.that(Namespace.META_VALUE, eq="meta")
            tm.that(Namespace.SECOND, eq="second")

    @staticmethod
    def test_declaring_parts_clears_earlier_miss(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A name read before the parts exist resolves once they are declared."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "late_decl"
        )
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace read before and after its declaration."""

            with u.Tests.raises(AttributeError, match="ALPHA"):
                _ = Namespace.ALPHA
            lazy_namespace(Namespace, [(f"{package}.part_a", "PartA")])
            tm.that(Namespace.ALPHA, eq="alpha")

    @staticmethod
    def test_subclass_parts_win_over_base_parts(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Reading the base first never hides the subclass's own parts."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "override"
        )
        module_path = f"{package}.override_parts"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Base(metaclass=FlextLazyNamespaceMeta):
                """Base namespace over part A."""

            class Sub(Base):
                """Subclass namespace over part B."""

            lazy_namespace(Base, [(module_path, "OverrideA")])
            lazy_namespace(Sub, [(module_path, "OverrideB")])
            tm.that(Base.NAME, eq="a")
            tm.that(Sub.NAME, eq="b")

            class LateSub(Base):
                """Subclass declared after the base cached its member."""

            lazy_namespace(LateSub, [(module_path, "OverrideB")])
            tm.that(LateSub.NAME, eq="b")
            tm.that(Base.NAME, eq="a")

    @staticmethod
    def test_body_name_missing_from_live_class_falls_to_next_node(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A decoded name the live class dropped resolves from its base."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "factory"
        )
        module_path = f"{package}.factory_part"
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over a dataclass part."""

            lazy_namespace(Namespace, [(module_path, "FactoryPart")])
            tm.that(Namespace.ITEMS, eq="base")
            tm.that(Namespace.OTHER, eq="other")
            with u.Tests.raises(AttributeError, match="NOPE"):
                _ = Namespace.NOPE

    @staticmethod
    def test_part_named_like_its_base_terminates(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """``from x import Foo`` then ``class Foo(Foo)`` decodes to the origin."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "selfbase"
        )
        module_path = f"{package}.self_base"
        parts = [(module_path, "Foo")]
        with tm.scope(python_paths=[str(tmp_path)]):
            tm.that(
                lazy.class_linearization(parts),
                eq=((module_path, "Foo"), (f"{package}.self_base_origin", "Foo")),
            )

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over the self-named part."""

            lazy_namespace(Namespace, parts)
            tm.that(Namespace.ORIGIN, eq="origin")
            tm.that(Namespace.OWN, eq="own")

    @staticmethod
    def test_cyclic_reexport_chain_is_undecodable(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A from-re-export cycle ends in ``None`` instead of looping."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "cycle"
        )
        with tm.scope(python_paths=[str(tmp_path)]):
            parts = [(f"{package}.cycle_a", "CyclePart")]
            tm.that(lazy.class_linearization(parts), eq=None)

    @staticmethod
    def test_module_alias_base_matches_real_inheritance(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A base bound by ``Base = Other`` decodes without import and resolves."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "alias"
        )
        module_path = f"{package}.alias_part"
        parts = [(module_path, "AliasPart")]
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over a part with an aliased base."""

            lazy_namespace(Namespace, parts)
            tm.that(
                lazy.class_linearization(parts),
                eq=(
                    (module_path, "AliasPart"),
                    (f"{package}.alias_base", "AliasBase"),
                ),
            )
            tm.fail(module_path in sys.modules)
            real = importlib.import_module(module_path).AliasPart
            for name in ("OWN", "SHARED", "BASE"):
                tm.that(getattr(Namespace, name), eq=getattr(real, name))
            tm.that(Namespace.SHARED, eq="part")

    LAZY_PACKAGE_PROBE = """
import json
import sys

root, package = sys.argv[1:]
sys.path.insert(0, root)
from flext_core.lazy import FlextLazyNamespaceMeta, lazy, lazy_namespace

part = f"{package}.pkg_lazy_part"


class Namespace(metaclass=FlextLazyNamespaceMeta):
    pass


parts = [(part, "PkgPart")]
lazy_namespace(Namespace, parts)
order = lazy.class_linearization(parts)


def imported():
    return sorted(n for n in sys.modules if n.split(".")[0] == package)


before = imported()
own = [Namespace.OWN, Namespace.SHARED]
after_own = imported()
base = Namespace.BASE
real = lazy.load(part).PkgPart
print(json.dumps({
    "order": order,
    "before": before,
    "after_own": after_own,
    "own": own,
    "base": base,
    "real": [real.OWN, real.SHARED, real.BASE],
}))
"""

    @staticmethod
    def test_lazy_export_map_base_imports_only_owner(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Decoding a lazily re-exported base loads package inits, not its module."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "lazymap"
        )
        output: p.Cli.CommandOutput = tm.ok(
            u.Cli.run_raw(
                [
                    sys.executable,
                    "-c",
                    TestsFlextCoreLazyNamespaceParts.LAZY_PACKAGE_PROBE,
                    str(tmp_path),
                    package,
                ],
                cwd=Path(__file__).resolve().parents[2],
                options=m.Cli.ProcessOptions(remove_env_keys=("PYTHONPATH",)),
            ),
        )
        tm.that(u.Cli.process_succeeded(output.outcome), eq=True, msg=output.stderr)
        record = json.loads(output.stdout)
        part = f"{package}.pkg_lazy_part"
        tm.that(
            record["order"],
            eq=[[part, "PkgPart"], [f"{package}.pkg_lazy.pkg_base", "PkgBase"]],
        )
        # Decoding the order loads only the package inits.
        tm.that(record["before"], eq=[package, f"{package}.pkg_lazy"])
        # Importing the part binds its base, so only then is the owner loaded.
        tm.that(
            record["after_own"],
            eq=[
                package,
                f"{package}.pkg_lazy",
                f"{package}.pkg_lazy.pkg_base",
                part,
            ],
        )
        tm.that([*record["own"], record["base"]], eq=record["real"])
        tm.that(record["real"], eq=["own", "part", "base"])

    @staticmethod
    def test_relative_import_in_package_init_resolves_base(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A base a package ``__init__`` binds by ``from .mod import X`` decodes."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "relinit"
        )
        module_path = f"{package}.rel_part"
        parts = [(module_path, "RelPart")]
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over a part whose base a package init binds."""

            lazy_namespace(Namespace, parts)
            tm.that(
                lazy.class_linearization(parts),
                eq=(
                    (module_path, "RelPart"),
                    (f"{package}.rel_pkg.rel_base", "RelBase"),
                ),
            )
            tm.that(Namespace.OWN, eq="own")
            tm.that(Namespace.BASE, eq="base")

    @staticmethod
    def test_subscripted_service_base_resolves_part_member(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A part over ``FlextService[bool]`` still resolves its own members."""
        package = TestsFlextCoreLazyNamespaceParts._package(
            fixture_tree, tmp_path, "servicesub"
        )
        parts = [(f"{package}.service_sub_part", "PartSub")]
        with tm.scope(python_paths=[str(tmp_path)]):

            class Namespace(metaclass=FlextLazyNamespaceMeta):
                """Class namespace over a part with a subscripted service base."""

            lazy_namespace(Namespace, parts)
            tm.that(getattr(Namespace, "OWN", "<missing>"), eq="own")


__all__: list[str] = ["TestsFlextCoreLazyNamespaceParts"]
