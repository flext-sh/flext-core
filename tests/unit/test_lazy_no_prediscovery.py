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

from flext_infra import FlextInfraTestRunner

from tests import install_lazy_exports, lazy, tm

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest

    from tests import t


class TestsFlextCoreLazyNoPrediscovery:
    """Install reads and imports nothing; the first access imports the owner."""

    PUBLICATION_ROUTES = (
        "flext_core",
        "flext_core.lazy",
        "flext_core.flextlazy_exports",
        "flext_core.flextlazy_bootstrap",
    )
    REMOVED_MODULE_NAMES = (
        "FlextLazyMember",
        "FlextLazyInstance",
        "FlextLazyDecoder",
        "FlextLazyNamespace",
        "FlextLazyNamespaceMeta",
        "FlextModelMeta",
        "FlextLazyDecodeError",
        "defer_lazy_bases",
        "defer_lazy_instances",
        "lazy_member",
        "lazy_namespace",
        "merge_lazy_imports",
        "resolve_lazy_members",
        "build_lazy_import_map",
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
        "flext_core.flextlazy_decoder",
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

    @staticmethod
    def test_removed_machinery_no_longer_exists() -> None:
        """No stand-in, class-level lazy logic, decoder or compat alias remains."""
        owners = tuple(
            importlib.import_module(route)
            for route in TestsFlextCoreLazyNoPrediscovery.PUBLICATION_ROUTES
        )
        for name in TestsFlextCoreLazyNoPrediscovery.REMOVED_MODULE_NAMES:
            for owner in owners:
                tm.fail(hasattr(owner, name), msg=f"{owner.__name__}.{name}")
        for name in TestsFlextCoreLazyNoPrediscovery.REMOVED_RUNTIME_NAMES:
            tm.fail(hasattr(lazy, name), msg=name)
        for spec in TestsFlextCoreLazyNoPrediscovery.REMOVED_SPECS:
            tm.that(importlib.util.find_spec(spec), none=True, msg=spec)

    @staticmethod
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
    def test_install_rejects_the_retired_deferred_members_parameter() -> None:
        """An obsolete caller must fail before publishing any bindings."""
        package_globals: t.ModuleGlobals = {}
        install = cast("Callable[..., object]", install_lazy_exports)
        with FlextInfraTestRunner.nodes.raises(TypeError, match="deferred_members"):
            install("lazy_no_deferred", package_globals, {}, deferred_members=("Part",))
        tm.that(package_globals, eq={})

    def test_install_imports_nothing_beyond_itself(self, tmp_path: Path) -> None:
        """Facade install leaves every part unimported and every counter unchanged."""
        package = self._package(tmp_path, "install")
        part_a, part_b = f"{package}.part_a", f"{package}.part_b"
        with tm.scope(python_paths=[str(tmp_path)]):
            before = set(lazy.module_cache)
            package_globals: t.ModuleGlobals = {}
            install_lazy_exports(
                f"{package}_consumer",
                package_globals,
                {"PartA": (part_a, "PartA"), "PartB": (part_b, "PartB")},
            )
            tm.that(set(lazy.module_cache), eq=before)
            tm.fail(part_a in sys.modules)
            tm.fail(part_b in sys.modules)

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
            before = set(lazy.module_cache)
            read.clear()
            resolved = hooks[0]("PartB")
            tm.that(resolved, attr_eq={"BETA": "beta"})
            tm.ok(package_globals["PartB"] is resolved)
            tm.ok(hooks[0]("PartB") is resolved)
            tm.that(set(lazy.module_cache) - before, eq={part_b})
            tm.ok(lazy.module_cache[part_b] is sys.modules[part_b])

            # The owning package root is imported by Python for any dotted
            # submodule; no other part is read.
            tm.that([name for name in read if name != package], eq=[part_b])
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
            for _attempt in range(2):
                with FlextInfraTestRunner.nodes.raises(
                    ModuleNotFoundError, match="lazy_missing_dependency_for_test"
                ):
                    hooks[0]("Broken")
                tm.fail("Broken" in package_globals)
            with FlextInfraTestRunner.nodes.raises(
                ModuleNotFoundError, match="no_such_part"
            ):
                hooks[0]("Absent")
            tm.fail(part_a in sys.modules)
            tm.that(hooks[0]("PartA"), attr_eq={"ALPHA": "alpha"})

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
            with FlextInfraTestRunner.nodes.raises(
                ImportError, match="lazy import of"
            ) as caught:
                hooks[0]("Failing")
            tm.that(isinstance(caught.value.__cause__, AttributeError), truth=True)
            with FlextInfraTestRunner.nodes.raises(AttributeError, match="NotThere"):
                hooks[0]("Wrong")
            with FlextInfraTestRunner.nodes.raises(AttributeError, match="Unknown"):
                hooks[0]("Unknown")


__all__: list[str] = ["TestsFlextCoreLazyNoPrediscovery"]
