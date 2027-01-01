"""Behavioral contract for flext_core.lazy — public PEP 562 lazy export surface.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

from flext_infra import FlextInfraTestRunner

from tests import c, install_lazy_exports, lazy, m, t, tm, u


class TestsFlextCoreLazyExports:
    """Exercise the public hooks against real module and filesystem state."""

    @staticmethod
    def _probe(cwd: Path, *args: str) -> str:
        """Run an isolated interpreter and reject errors on either channel.

        Returns:
            The complete standard output.

        """
        observed = tm.ok(
            u.Cli.run([sys.executable, *args], m.Cli.RunRequest(cwd=cwd, check=False))
        )
        tm.that(observed.outcome.raw_return_code, eq=0, msg=observed.stderr)
        tm.that(observed.stderr, eq="")
        return observed.stdout

    @FlextInfraTestRunner.nodes.fixture
    @staticmethod
    def registered_alpha_module() -> Iterator[tuple[str, type]]:
        """Register a real child export for one test.

        Yields:
            The module name and exported type.

        """
        lazy.module_cache.clear()
        child = ModuleType("test_lazy_pkg.alpha")

        class Alpha:
            """The exported class must retain its identity."""

        vars(child)["Alpha"] = Alpha
        sys.modules["test_lazy_pkg"] = ModuleType("test_lazy_pkg")
        sys.modules[child.__name__] = child
        try:
            yield child.__name__, Alpha
        finally:
            sys.modules.pop("test_lazy_pkg", None)
            sys.modules.pop(child.__name__, None)
            lazy.module_cache.clear()

    @FlextInfraTestRunner.nodes.fixture
    @staticmethod
    def lazy_package(tmp_path: Path) -> Iterator[Path]:
        """Keep imported test packages isolated.

        Yields:
            The package directory on a temporary import path.

        """
        lazy.module_cache.clear()
        package = tmp_path / "flext_lazy_probe"
        package.mkdir()
        sys.path.insert(0, str(tmp_path))
        try:
            yield package
        finally:
            sys.path.remove(str(tmp_path))
            for name in tuple(sys.modules):
                if name == package.name or name.startswith(f"{package.name}."):
                    sys.modules.pop(name)
            lazy.module_cache.clear()

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.parametrize(
        ("module_name", "facade_name", "alias_name"),
        [
            ("flext_core.constants", "FlextConstants", "c"),
            ("flext_core.exceptions", "FlextExceptions", "e"),
            ("flext_core.models", "FlextModels", "m"),
            ("flext_core.protocols", "FlextProtocols", "p"),
            ("flext_core.typings", "FlextTypes", "t"),
            ("flext_core.utilities", "FlextUtilities", "u"),
        ],
    )
    def test_thin_facade_modules_export_facade_and_short_alias(
        module_name: str,
        facade_name: str,
        alias_name: str,
    ) -> None:
        # Arrange / Act
        """Test thin facade modules export facade and short alias."""
        module = lazy.load(module_name)

        # Assert — public contract: facade + alias resolve to the same object
        facade = getattr(module, facade_name)
        alias = getattr(module, alias_name)
        tm.ok(alias is facade)

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.slow
    def test_cold_loader_does_not_execute_generated_child_initializer(
        tmp_path: Path,
    ) -> None:
        """The bootstrap loader works before child projections are recoverable."""
        source = Path(__file__).resolve().parents[2] / "src" / "flext_core"
        candidate = tmp_path / "flext_core"
        shutil.copytree(source, candidate, ignore=shutil.ignore_patterns("__pycache__"))
        child = candidate / "_lazy_parts"
        child.mkdir(exist_ok=True)
        (child / "__init__.py").write_text(
            "raise RuntimeError('generated child initializer is not ready')\n",
            encoding="utf-8",
        )
        script = (
            "import sys\n"
            f"sys.path.insert(0, {str(tmp_path)!r})\n"
            "from flext_core import install_lazy_exports\n"
            "namespace = {}\n"
            "install_lazy_exports('bootstrap_probe', namespace, {}, "
            "public_exports=())\n"
            "print(namespace['__all__'] == (), namespace['__dir__']() == [], "
            "'flext_core._lazy_parts' not in sys.modules)\n"
        )
        tm.that(
            TestsFlextCoreLazyExports._probe(tmp_path, "-c", script),
            eq="True True True\n",
        )

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.slow
    @FlextInfraTestRunner.nodes.mark.parametrize(
        ("scenario", "expected"),
        [
            ("lazy-root-import", "True []\nPackageVersion True\n"),
            (
                "lazy-settings-boundary",
                (
                    "False False\n1 False False False\nTrue False\nTrue False\n"
                    "True False\nTrue True FlextSettingsConfig\nTrue True\n"
                ),
            ),
        ],
    )
    def test_fresh_import_boundaries(
        tmp_path: Path, scenario: str, expected: str
    ) -> None:
        """Verify each import boundary in its own fresh interpreter."""
        probe = Path(__file__).resolve().parents[1] / "fixtures" / scenario / "probe.py"
        tm.that(TestsFlextCoreLazyExports._probe(tmp_path, str(probe)), eq=expected)

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.slow
    def test_fresh_root_supports_bootstrap_public_facade_dependency(
        tmp_path: Path,
    ) -> None:
        """Fresh public imports survive a facade-dependent bootstrap cutover."""
        source = Path(__file__).resolve().parents[2] / "src" / "flext_core"
        candidate = tmp_path / "flext_core"
        shutil.copytree(source, candidate, ignore=shutil.ignore_patterns("__pycache__"))
        bootstrap = candidate / "__init__.py"
        bootstrap.write_text(
            bootstrap.read_text(encoding="utf-8") + "\nfrom flext_core import c\n",
            encoding="utf-8",
        )
        script = (
            "import sys\n"
            f"sys.path.insert(0, {str(tmp_path)!r})\n"
            "import flext_core\n"
            f"print(flext_core.__file__ == {str(candidate / '__init__.py')!r})\n"
            "from flext_core import c, p, t, m, u\n"
            "print(c is flext_core.FlextConstants, t is flext_core.FlextTypes, "
            "m is flext_core.FlextModels, u is flext_core.FlextUtilities)\n"
            "from flext_cli import FlextCli\n"
            "print(bool(FlextCli))\n"
        )
        tm.that(
            TestsFlextCoreLazyExports._probe(tmp_path, "-c", script),
            eq="True\nTrue True True True\nTrue\n",
        )

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.slow
    @FlextInfraTestRunner.nodes.mark.parametrize(
        "first_import",
        [
            "from flext_core import t, p, m",
            "from flext_cli import t, p, m",
            "from flext_infra import t, p, m",
        ],
    )
    def test_cold_public_declarations_resolve_from_live_sources(
        first_import: str,
    ) -> None:
        """Public consumers resolve declarations without warming constants first.

        The check is independent of install topology: CI installs the
        workspace members noneditable while local setups may be editable.
        """
        script = (
            f"{first_import}\n"
            "from typing import get_args\n"
            "import flext_core, flext_cli, flext_infra\n"
            "from flext_core import FlextSettings, c, m, p, t\n"
            "for package in (flext_core, flext_cli, flext_infra):\n"
            "    print(issubclass(package.t, t), issubclass(package.p, p), "
            "issubclass(package.m, m))\n"
            "print(isinstance(FlextSettings, p.SettingsType))\n"
            "for operation in ('register_plugin', 'unregister_plugin', "
            "'fetch_plugin', 'list_plugins'):\n"
            "    method = getattr(p.Registry, operation)\n"
            "    print(method.__kwdefaults__['scope'] is "
            "c.RegistrationScope.INSTANCE)\n"
            "options = m.RuntimeBootstrapOptions(settings_type=FlextSettings)\n"
            "print(options.settings_type is FlextSettings)\n"
            "dump = options.model_dump()\n"
            "print('settings_type' not in dump "
            "and dump['settings_overrides'] is None)\n"
        )
        tm.that(
            TestsFlextCoreLazyExports._probe(Path.cwd(), "-c", script),
            eq="True True True\n" * 3 + "True\n" * 7,
        )

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.slow
    @FlextInfraTestRunner.nodes.mark.parametrize(
        "letter", ("d", "h", "m", "s", "x", "u")
    )
    def test_runtime_facades_defer_settings_and_stay_under_import_budget(
        letter: str,
    ) -> None:
        """Opening a facade stays in budget and defers settings and logging."""
        letter_check = {
            "m": (
                "assert m.StrictModel\n"
                "assert not {'asyncio', 'dotenv', 'fastapi'} & sys.modules.keys()\n"
            ),
            "u": (
                "assert not {'asyncio', 'flext_core.exceptions', 'flext_core.models', "
                "'rich', 'ssl', 'structlog'} & sys.modules.keys()\n"
            ),
        }.get(letter, "")
        script = (
            "import sys\n"
            f"from flext_core import {letter}\n"
            f"{letter_check}"
            "core_modules = sum(name == 'flext_core' or "
            "name.startswith('flext_core.') for name in sys.modules)\n"
            "print(core_modules < 200, 'pydantic_settings' in sys.modules)\n"
        )
        tm.that(
            TestsFlextCoreLazyExports._probe(Path.cwd(), "-c", script),
            eq="True False\n",
        )

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.parametrize(
        "mode", ["default", "declared", "filtered"]
    )
    def test_published_exports(
        registered_alpha_module: tuple[str, type], mode: str
    ) -> None:
        """The public list controls discovery independently of resolution."""
        module_name, alpha = registered_alpha_module
        package_name = module_name.rpartition(".")[0]
        package = sys.modules[package_name]
        namespace: t.ModuleGlobals = vars(package)
        exports = {"Alpha": (module_name, "Alpha")}
        expected = (
            ("Alpha", "install_lazy_exports") if mode == "declared" else ("Alpha",)
        )
        if mode == "declared":
            namespace["__all__"] = expected
        if mode == "filtered":
            exports["InternalAlpha"] = (module_name, "Alpha")
        getter, listing = install_lazy_exports(
            package_name,
            namespace,
            exports,
            public_exports=expected if mode == "filtered" else None,
        )
        tm.that(namespace["__all__"], eq=expected)
        tm.ok(namespace["__dir__"] is listing)
        tm.that(listing(), eq=list(expected))
        tm.ok(package.Alpha is alpha)
        tm.ok(getter("Alpha") is alpha)

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.parametrize("relative", [False, True])
    def test_export_resolution(
        registered_alpha_module: tuple[str, type], *, relative: bool
    ) -> None:
        """Absolute and relative entries cache the same class object."""
        module_name, alpha = registered_alpha_module
        namespace: t.ModuleGlobals = {}
        getter, _ = install_lazy_exports(
            "test_lazy_pkg",
            namespace,
            {"Alpha": (".alpha" if relative else module_name, "Alpha")},
        )
        tm.ok(namespace["__getattr__"] is getter)
        tm.ok(getter("Alpha") is alpha)
        tm.ok(namespace["Alpha"] is alpha)
        with FlextInfraTestRunner.nodes.raises(AttributeError, match="Missing"):
            getter("Missing")

    @staticmethod
    def test_installed_getattr_resolves_bare_string_module_entry() -> None:
        # Arrange — a bare-string entry names a module whose same-named attr is used;
        # resolution must succeed without any '<pkg>.alias' child module existing.
        """Test installed getattr resolves bare string module entry."""
        lazy.module_cache.clear()
        target_name = "test_lazy_alias_target"
        target = ModuleType(target_name)
        target.__dict__["alias"] = "resolved"
        package_name = "test_lazy_alias_pkg"
        package = ModuleType(package_name)
        sys.modules[target_name] = target
        sys.modules[package_name] = package
        try:
            module_globals: t.ModuleGlobals = vars(package)
            getter, _ = install_lazy_exports(
                package_name, module_globals, {"alias": target_name}
            )
            tm.that(getter("alias"), eq="resolved")
            tm.fail("test_lazy_alias_pkg.alias" in sys.modules)
        finally:
            sys.modules.pop(target_name, None)
            sys.modules.pop(package_name, None)

    @staticmethod
    def test_declared_export_is_not_shadowed_by_its_loaded_submodule(
        lazy_package: Path,
    ) -> None:
        """A sibling loading a submodule must not shadow its exported value."""
        (lazy_package / "__init__.py").write_text(
            "from flext_core import install_lazy_exports\n"
            "install_lazy_exports(__name__, globals(), "
            "{'shadow': '.shadow', 'title': '.shadow'})\n",
            encoding=c.DEFAULT_ENCODING,
        )
        (lazy_package / "shadow.py").write_text(
            'shadow = "declared-shadow"\ntitle = "declared-title"\n',
            encoding=c.DEFAULT_ENCODING,
        )
        package = lazy.load(lazy_package.name)
        tm.that(package.title, eq="declared-title")
        tm.that(package.shadow, eq="declared-shadow")

    @staticmethod
    def test_install_is_idempotent_and_keeps_getattr_working(
        registered_alpha_module: tuple[str, type],
    ) -> None:
        # Arrange
        """Test install is idempotent and keeps getattr working."""
        module_name, alpha_cls = registered_alpha_module
        module_globals: t.ModuleGlobals = {}
        lazy_map = {"Alpha": (module_name, "Alpha")}

        # Act — installing twice with identical inputs must not break resolution
        getattr_hook, dir_hook = install_lazy_exports(
            "test_lazy_pkg", module_globals, lazy_map
        )
        repeated_getattr, repeated_dir = install_lazy_exports(
            "test_lazy_pkg", module_globals, lazy_map
        )

        tm.ok(repeated_getattr("Alpha") is alpha_cls)
        tm.that(module_globals["__all__"], eq=("Alpha",))
        tm.ok(callable(getattr_hook) and callable(repeated_getattr))
        tm.ok(module_globals["__getattr__"] is repeated_getattr)
        tm.ok(module_globals["__dir__"] is repeated_dir)
        tm.that(dir_hook(), eq=["Alpha"])

    @staticmethod
    def test_get_resolves_symbol_and_caches_into_module_globals(
        registered_alpha_module: tuple[str, type],
    ) -> None:
        # Arrange
        """Test get resolves symbol and caches into module globals."""
        module_name, alpha_cls = registered_alpha_module
        module_globals: t.ModuleGlobals = {}

        # Act
        resolved = lazy.get(
            "Alpha",
            {"Alpha": (module_name, "Alpha")},
            module_globals,
            "test_lazy_pkg",
        )

        tm.ok(resolved is alpha_cls)
        tm.ok(module_globals["Alpha"] is alpha_cls)

    @staticmethod
    def test_explicit_module_export_preserves_native_identity() -> None:
        """An explicit empty attribute exports and caches the real module."""
        namespace: t.ModuleGlobals = {}
        getter, _ = install_lazy_exports(
            "test_lazy_module_export", namespace, {"runtime": ("sys", "")}
        )
        tm.ok(getter("runtime") is sys)
        tm.ok(namespace["runtime"] is sys)

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.slow
    def test_cold_class_export_retains_identity_while_provider_initializes(
        tmp_path: Path,
    ) -> None:
        """A real recursive public import returns its declared class, not a module."""
        package = tmp_path / "lazy_class_identity_probe"
        package.mkdir()
        (package / "__init__.py").write_text(
            "from flext_core import install_lazy_exports\n"
            "install_lazy_exports(__name__, globals(), {'Export': '.provider'})\n",
            encoding=c.DEFAULT_ENCODING,
        )
        (package / "provider.py").write_text(
            "class Export: pass\n"
            "import lazy_class_identity_probe\n"
            "DURING = lazy_class_identity_probe.Export\n"
            "CACHED = 'Export' in vars(lazy_class_identity_probe)\n",
            encoding=c.DEFAULT_ENCODING,
        )
        result = u.Cli.run(
            [
                sys.executable,
                "-c",
                (
                    "import lazy_class_identity_probe as package\n"
                    "from flext_core import lazy\n"
                    "export = package.Export\n"
                    "provider = lazy.load('lazy_class_identity_probe.provider')\n"
                    "assert export is provider.Export is provider.DURING\n"
                    "assert not provider.CACHED\n"
                    "assert package.Export is export\n"
                    "print('class identity preserved')\n"
                ),
            ],
            m.Cli.RunRequest(cwd=tmp_path, check=False),
        )
        observed = tm.ok(result)
        tm.that(observed.outcome.raw_return_code, eq=0, msg=observed.stderr)
        tm.that(observed.stdout, eq="class identity preserved\n")

    @FlextInfraTestRunner.nodes.fixture
    @staticmethod
    def rebinding_package(lazy_package: Path) -> str:
        """Rebind an export while its provider is still initializing.

        Returns:
            The package name for either import order.

        """
        package_name = lazy_package.name
        package_dir = lazy_package
        (package_dir / "__init__.py").write_text(
            "from flext_core import install_lazy_exports\n"
            "install_lazy_exports(__name__, globals(), {'u': '.child'})\n",
            encoding="utf-8",
        )
        (package_dir / "child.py").write_text(
            "class FirstAlias: ...\n"
            "u = FirstAlias\n"
            f"import {package_name}\n"
            f"RESOLVED_DURING_INIT = {package_name}.u\n"
            f"CACHED_DURING_INIT = 'u' in vars({package_name})\n"
            "class FinalAlias: ...\n"
            "u = FinalAlias\n",
            encoding="utf-8",
        )
        return package_name

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.parametrize("child_first", [False, True])
    def test_only_completed_exports_are_cached(
        rebinding_package: str, *, child_first: bool
    ) -> None:
        """Neither import order may cache a provider's provisional symbol."""
        if child_first:
            lazy.load(f"{rebinding_package}.child")
        package = lazy.load(rebinding_package)
        first_access = package.u
        child = lazy.load(f"{rebinding_package}.child")

        tm.ok(child.RESOLVED_DURING_INIT is child.FirstAlias)
        tm.that(child.CACHED_DURING_INIT, is_=bool, eq=False)
        tm.ok(first_access is child.FinalAlias)
        tm.ok(vars(package)["u"] is child.FinalAlias)
        tm.ok(package.u is child.FinalAlias)

    @staticmethod
    def test_get_raises_attribute_error_for_name_absent_from_map() -> None:
        # Arrange
        """Test get raises attribute error for name absent from map."""
        module_globals: t.ModuleGlobals = {}

        # Act / Assert
        with FlextInfraTestRunner.nodes.raises(AttributeError, match="Missing"):
            lazy.get("Missing", {}, module_globals, "test_pkg")

    @staticmethod
    def test_normalize_map_resolves_relative_paths_against_module() -> None:
        # Act
        """Test normalize map resolves relative paths against module."""
        normalized = lazy.normalize_map(
            "pkg.sub",
            {"Rel": (".child", "Rel"), "Abs": "other.mod"},
        )

        # Assert
        tm.that(normalized["Rel"], eq=("pkg.sub.child", "Rel"))
        tm.that(normalized["Abs"], eq="other.mod")
