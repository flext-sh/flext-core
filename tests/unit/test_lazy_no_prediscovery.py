"""The lazy runtime never pre-discovers: a name resolves on its first real access.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
from typing import TYPE_CHECKING, cast

from tests import c, install_lazy_exports, lazy, tm, u

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest

    from tests import t


class TestsFlextCoreLazyNoPrediscovery:
    """Install reads and imports nothing; the first access imports the owner."""

    REMOVED_MODULE_NAMES = (
        "FlextLazyMember",
        "FlextLazyInstance",
        "FlextLazyNamespaceMeta",
        "FlextModelMeta",
        "FlextLazyDecodeError",
        "lazy_member",
        "lazy_namespace",
        "merge_lazy_imports",
        "lazy_getattr",
        "cleanup_submodule_namespace",
        "normalize_lazy_imports",
    )
    REMOVED_RUNTIME_NAMES = (
        "class_linearization",
        "class_operations",
        "class_members",
        "c3_merge",
        "count_decode",
        "miss",
        "code_cache",
        "class_cache",
        "import_cache",
        "normalized_map_cache",
        "install_cache",
        "decode_calls",
        "decode_calls_outside_miss",
        "defer_instances",
        "defer_bases",
        "_module_code",
        "_module_classes",
        "_import_route",
        "_class_node",
        "_class_bases",
        "_class_statement",
        "_units",
        "_norm_map",
    )
    REMOVED_SPECS = (
        "flext_core.flextlazy_member",
        "flext_core.flextlazy_instance",
        "flext_core.flextlazy_namespace",
    )

    @staticmethod
    def _package(tmp_path: Path, tag: str) -> str:
        package = f"lazy_{tag}_{tmp_path.name.replace('-', '_')}"
        root = tmp_path / package
        root.mkdir()
        (root / "__init__.py").write_text("", encoding="utf-8")
        (root / "part_a.py").write_text(
            "class PartA:\n    ALPHA = 'alpha'\n", encoding="utf-8"
        )
        (root / "part_b.py").write_text(
            "class PartB:\n    BETA = 'beta'\n", encoding="utf-8"
        )
        (root / "broken_import.py").write_text(
            "import lazy_missing_dependency_for_test\n", encoding="utf-8"
        )
        (root / "broken_attribute.py").write_text(
            "msg = 'owner body failed'\nraise AttributeError(msg)\n",
            encoding="utf-8",
        )
        importlib.invalidate_caches()
        return package

    @c.Tests.MARK.xfail(
        reason=(
            "stand-in removal target pending flext-qhekj.1: the fleet "
            "initializers still declare deferred_members until the generator "
            "regenerates every member (ADR-018 no-pre-discovery)"
        ),
        strict=False,
    )
    @staticmethod
    def test_removed_machinery_no_longer_exists() -> None:
        """No stand-in, class-level lazy logic, decoder or compat alias remains."""
        lazy_module = importlib.import_module("flext_core.lazy")
        for name in TestsFlextCoreLazyNoPrediscovery.REMOVED_MODULE_NAMES:
            tm.fail(hasattr(lazy_module, name), msg=name)
        for name in TestsFlextCoreLazyNoPrediscovery.REMOVED_RUNTIME_NAMES:
            tm.fail(hasattr(lazy, name), msg=name)
        for spec in TestsFlextCoreLazyNoPrediscovery.REMOVED_SPECS:
            tm.that(importlib.util.find_spec(spec), none=True, msg=spec)
        tm.that(dict(lazy.discovery_stats), has="standins")
        tm.that(lazy.discovery_stats["standins"], eq=0)
        for name in ("decode_calls", "decode_calls_outside_miss", "code_cache"):
            tm.fail(name in lazy.discovery_stats, msg=name)

    @staticmethod
    @c.Tests.MARK.xfail(
        reason=(
            "stand-in removal target pending flext-qhekj.1: the fleet "
            "initializers still declare deferred_members until the generator "
            "regenerates every member (ADR-018 no-pre-discovery)"
        ),
        strict=False,
    )
    def test_runtime_modules_read_no_code_objects() -> None:
        """The lazy modules bind no bytecode, finder or loader-code reader."""
        for module_name in (
            "flext_core.flextlazy_bootstrap",
            "flext_core.flextlazy_exports",
            "flext_core.lazy",
        ):
            namespace = vars(importlib.import_module(module_name))
            for name in ("dis", "CodeType", "PathFinder", "InspectLoader", "RootModel"):
                tm.fail(name in namespace, msg=f"{module_name}.{name}")

    @staticmethod
    @c.Tests.MARK.xfail(
        reason=(
            "stand-in removal target pending flext-qhekj.1: the fleet "
            "initializers still declare deferred_members until the generator "
            "regenerates every member (ADR-018 no-pre-discovery)"
        ),
        strict=False,
    )
    def test_install_rejects_the_removed_deferred_members_parameter() -> None:
        """``install_lazy_exports`` takes a pure export map and nothing else."""
        package_globals: t.ModuleGlobals = {}
        install = cast("Callable[..., object]", install_lazy_exports)
        with u.Tests.raises(TypeError, match="deferred_members"):
            install(
                "lazy_no_deferred",
                package_globals,
                {"Part": ("json", "JSONDecoder")},
                deferred_members=("Part",),
            )

    def test_install_imports_nothing_beyond_itself(self, tmp_path: Path) -> None:
        """Facade install leaves every part unimported and every counter unchanged."""
        package = self._package(tmp_path, "install")
        part_a, part_b = f"{package}.part_a", f"{package}.part_b"
        with tm.scope(python_paths=[str(tmp_path)]):
            before = dict(lazy.discovery_stats)
            package_globals: t.ModuleGlobals = {}
            install_lazy_exports(
                f"{package}_consumer",
                package_globals,
                {"PartA": (part_a, "PartA"), "PartB": (part_b, "PartB")},
            )
            tm.that(dict(lazy.discovery_stats), eq=before)
            tm.fail(part_a in sys.modules)
            tm.fail(part_b in sys.modules)

    @c.Tests.MARK.xfail(
        reason=(
            "stand-in removal target pending flext-qhekj.1: the fleet "
            "initializers still declare deferred_members until the generator "
            "regenerates every member (ADR-018 no-pre-discovery)"
        ),
        strict=False,
    )
    def test_first_access_imports_exactly_the_owner_part(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The first access imports its owner module and reads no other code."""
        package = self._package(tmp_path, "owner")
        part_a, part_b = f"{package}.part_a", f"{package}.part_b"
        read: list[str] = []
        original = importlib.machinery.SourceFileLoader.get_code

        def spy(loader: importlib.machinery.SourceFileLoader, fullname: str) -> object:
            read.append(fullname)
            return original(loader, fullname)

        monkeypatch.setattr(importlib.machinery.SourceFileLoader, "get_code", spy)
        with tm.scope(python_paths=[str(tmp_path)]):
            package_globals: t.ModuleGlobals = {}
            hooks = install_lazy_exports(
                f"{package}_consumer",
                package_globals,
                {"PartA": (part_a, "PartA"), "PartB": (part_b, "PartB")},
            )
            before = dict(lazy.discovery_stats)
            read.clear()
            resolved = hooks[0]("PartB")
            tm.that(resolved, attr_eq={"BETA": "beta"})
            tm.that(
                lazy.discovery_stats["parts_imported"] - before["parts_imported"],
                eq=1,
            )
            tm.that(lazy.discovery_stats["standins"], eq=0)
            tm.that(read, eq=[part_b])
            tm.ok(part_b in sys.modules)
            tm.fail(part_a in sys.modules)

    def test_missing_owner_raises_its_own_import_error(self, tmp_path: Path) -> None:
        """A failing owner import propagates unchanged: no mask, no fallback."""
        package = self._package(tmp_path, "missing")
        part_a = f"{package}.part_a"
        with tm.scope(python_paths=[str(tmp_path)]):
            package_globals: t.ModuleGlobals = {}
            hooks = install_lazy_exports(
                f"{package}_consumer",
                package_globals,
                {
                    "Broken": (f"{package}.broken_import", "Broken"),
                    "Absent": (f"{package}.no_such_part", "Absent"),
                    "PartA": (part_a, "PartA"),
                },
            )
            with u.Tests.raises(
                ModuleNotFoundError, match="lazy_missing_dependency_for_test"
            ):
                hooks[0]("Broken")
            with u.Tests.raises(ModuleNotFoundError, match="no_such_part"):
                hooks[0]("Absent")
            tm.fail(part_a in sys.modules)

    def test_owner_attribute_error_and_absent_name(self, tmp_path: Path) -> None:
        """An owner body failure is an ImportError with cause; an absent name is not."""
        package = self._package(tmp_path, "attribute")
        with tm.scope(python_paths=[str(tmp_path)]):
            package_globals: t.ModuleGlobals = {}
            hooks = install_lazy_exports(
                f"{package}_consumer",
                package_globals,
                {
                    "Failing": (f"{package}.broken_attribute", "Failing"),
                    "Wrong": (f"{package}.part_a", "NotThere"),
                },
            )
            with u.Tests.raises(ImportError, match="lazy import of") as caught:
                hooks[0]("Failing")
            tm.that(isinstance(caught.value.__cause__, AttributeError), truth=True)
            with u.Tests.raises(AttributeError, match="NotThere"):
                hooks[0]("Wrong")
            with u.Tests.raises(AttributeError, match="Unknown"):
                hooks[0]("Unknown")


__all__: list[str] = ["TestsFlextCoreLazyNoPrediscovery"]
