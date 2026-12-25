"""Packaged config defaults + namespace-scoped user preference overlay.

Every FLEXT package ships immutable defaults under its own import namespace
(``<pkg>/config/*.yaml``, force-included into the wheel). An operator may
override declared values from the platform config root scoped by the package
namespace (``$XDG_CONFIG_HOME/<pkg-namespace>/*.yaml``). Neither layer depends
on a source checkout or on the process CWD, so a ``pip``/``uv``/``uvx``/
``pipx`` install is fully functional with no repository present.

These tests build a synthetic installed package on ``sys.path`` — no fixture
mirrors flext-core's own config, so the contract is proven generically rather
than for one project.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import flext_infra

from tests import FlextStrictYamlConfigSource, lazy, m, tm, u

if TYPE_CHECKING:
    from types import ModuleType


_SUBCLASS_SOURCE = '''
from __future__ import annotations

from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    MutableSequence,
    Sequence,
)

from collections.abc import (
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    MutableSequence,
    Sequence,
)

from flext_core import FlextConfig


class SynthConfig(FlextConfig):
    """Synthetic consumer of the packaged-config contract."""

    greeting: str = "unset"
    level: int = 0
'''


def _install_package(root: Path, package: str, defaults: str) -> ModuleType:
    """Create and import a synthetic installed package rooted at ``root``.

    Returns:
        The resulting ``ModuleType``.

    """
    package_dir = root / package
    (package_dir / "config").mkdir(parents=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "_config.py").write_text(_SUBCLASS_SOURCE, encoding="utf-8")
    (package_dir / "config" / "defaults.yaml").write_text(defaults, encoding="utf-8")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return lazy.load(f"{package}._config")


@flext_infra.FlextInfraTestRunner.nodes.fixture
def isolate_import_state() -> Iterator[None]:
    """Drop synthetic packages from the import cache between tests."""
    original_path = list(sys.path)
    original_modules = set(sys.modules)
    yield
    sys.path[:] = original_path
    for name in set(sys.modules) - original_modules:
        del sys.modules[name]
    # The lazy loader caches every module it imports: drop the synthetic ones
    # with the import state so a reused package name loads its new content.
    lazy.module_cache.clear()


class TestPackagedConfigWithUserPreferences:
    """Packaged defaults plus optional user overlay, keyed by package namespace."""

    pytestmark = flext_infra.FlextInfraTestRunner.nodes.mark.usefixtures(
        "isolate_import_state"
    )

    @staticmethod
    def _install_packaged(
        tmp_path: Path,
        package: str,
        packaged_yaml: str,
        xdg_root: Path,
    ) -> ModuleType:
        """Install one synthetic package under an isolated XDG root.

        Returns:
            The synthetic package module carrying ``SynthConfig``.

        """
        with u.Tests.env_vars_context(env_vars={"XDG_CONFIG_HOME": str(xdg_root)}):
            return _install_package(tmp_path / "site-packages", package, packaged_yaml)

    @staticmethod
    def _seed_user_preferences(
        xdg_root: Path,
        package_namespace: str,
        preferences_yaml: str,
    ) -> None:
        """Write one user preferences overlay under the XDG package namespace."""
        user_dir = xdg_root / package_namespace
        user_dir.mkdir(parents=True)
        (user_dir / "preferences.yaml").write_text(
            preferences_yaml,
            encoding="utf-8",
        )

    @staticmethod
    def test_packaged_defaults_load_without_a_source_checkout(
        tmp_path: Path,
    ) -> None:
        """Given an installed package, When loaded, Then packaged YAML applies."""
        with u.Tests.env_vars_context(
            env_vars={"XDG_CONFIG_HOME": str(tmp_path / "xdg")},
        ):
            module = TestPackagedConfigWithUserPreferences._install_packaged(
                tmp_path,
                "synthpkg_alpha",
                "greeting: packaged\nlevel: 1\n",
                tmp_path / "xdg",
            )

            config = module.SynthConfig.fetch_global()

            tm.that(config.greeting, eq="packaged")
            tm.that(config.level, eq=1)

    @staticmethod
    def test_user_preferences_override_only_declared_keys(tmp_path: Path) -> None:
        """Given a user YAML, When loaded, Then it wins and leaves the rest."""
        xdg = tmp_path / "xdg"
        with u.Tests.env_vars_context(env_vars={"XDG_CONFIG_HOME": str(xdg)}):
            TestPackagedConfigWithUserPreferences._seed_user_preferences(
                xdg,
                "synthpkg-beta",
                "greeting: operator\n",
            )
            module = _install_package(
                tmp_path / "site-packages",
                "synthpkg_beta",
                "greeting: packaged\nlevel: 7\n",
            )

            config = module.SynthConfig.fetch_global()

            tm.that(config.greeting, eq="operator")
            tm.that(config.level, eq=7)

    @staticmethod
    def test_absent_user_config_keeps_packaged_defaults(tmp_path: Path) -> None:
        """Given no user directory, When loaded, Then defaults still apply."""
        with u.Tests.env_vars_context(
            env_vars={"XDG_CONFIG_HOME": str(tmp_path / "empty-xdg")},
        ):
            module = TestPackagedConfigWithUserPreferences._install_packaged(
                tmp_path,
                "synthpkg_gamma",
                "greeting: packaged\nlevel: 3\n",
                tmp_path / "empty-xdg",
            )

            config = module.SynthConfig.fetch_global()

            tm.that(config.greeting, eq="packaged")
            tm.that(config.level, eq=3)

    @staticmethod
    def test_namespaces_stay_isolated(tmp_path: Path) -> None:
        """Given two packages, When both load, Then neither reads the other."""
        xdg = tmp_path / "xdg"
        with u.Tests.env_vars_context(env_vars={"XDG_CONFIG_HOME": str(xdg)}):
            TestPackagedConfigWithUserPreferences._seed_user_preferences(
                xdg,
                "synthpkg-delta",
                "greeting: delta\n",
            )
            site = tmp_path / "site-packages"
            delta = _install_package(site, "synthpkg_delta", "greeting: packaged\n")
            epsilon = _install_package(site, "synthpkg_epsilon", "greeting: packaged\n")

            tm.that(delta.SynthConfig.fetch_global().greeting, eq="delta")
            tm.that(epsilon.SynthConfig.fetch_global().greeting, eq="packaged")

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "layout", ["site-packages", "src", "member/src"]
    )
    def test_nested_mro_declaration_uses_its_package_resource(
        tmp_path: Path,
        layout: str,
    ) -> None:
        """Declaration depth and source layout cannot select repository defaults."""
        with u.Tests.env_vars_context(
            env_vars={"XDG_CONFIG_HOME": str(tmp_path / "xdg")},
        ):
            root = tmp_path / layout
            parent = _install_package(root, "synthpkg_parent", "greeting: parent\n")
            child = _install_package(root, "synthpkg_nested", "greeting: packaged\n")
            nested = root / "synthpkg_nested" / "declarations"
            nested.mkdir()
            (nested / "__init__.py").write_text("", encoding="utf-8")
            (nested / "owner.py").write_text(
                "from synthpkg_parent._config import SynthConfig\n"
                "class NestedConfig(SynthConfig):\n"
                "    pass\n",
                encoding="utf-8",
            )
            for directory in (nested / "config", tmp_path / "config"):
                directory.mkdir()
                (directory / "defaults.yaml").write_text(
                    "greeting: foreign\n", encoding="utf-8"
                )
            module = lazy.load("synthpkg_nested.declarations.owner")
            config = module.NestedConfig.fetch_global()
            tm.that(config.greeting, eq=child.SynthConfig.fetch_global().greeting)
            tm.that(config.greeting, ne=parent.SynthConfig.fetch_global().greeting)
            tm.that(module.NestedConfig.fetch_global() is config, truth=True)
            tm.that(config is not parent.SynthConfig.fetch_global(), truth=True)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "layout", ["site-packages", "src", "member/src"]
    )
    def test_inherited_yaml_and_child_overrides_share_one_source_chain(
        tmp_path: Path,
        layout: str,
    ) -> None:
        """Required inherited values and child overrides come from their own YAML."""
        with u.Tests.env_vars_context(
            env_vars={"XDG_CONFIG_HOME": str(tmp_path / "xdg")},
        ):
            root = tmp_path / layout
            _install_package(
                root,
                "synthpkg_base_chain",
                "greeting: base\nlevel: 7\nparent_value: inherited\nentries: [base]\n",
            )
            _install_package(
                root,
                "synthpkg_child_chain",
                "greeting: child\nchild_value: declared\nentries: [child]\n",
            )
            package = root / "synthpkg_child_chain"
            (package / "owner.py").write_text(
                "from synthpkg_base_chain._config import SynthConfig\n"
                "class ChildConfig(SynthConfig):\n"
                "    parent_value: str\n"
                "    child_value: str\n"
                "    entries: list[str]\n"
                "class GrandchildConfig(ChildConfig):\n"
                "    pass\n",
                encoding="utf-8",
            )
            module = lazy.load("synthpkg_child_chain.owner")
            inherited = module.GrandchildConfig.fetch_global()
            expected = FlextStrictYamlConfigSource(
                module.GrandchildConfig,
                yaml_file=(
                    root / "synthpkg_base_chain" / "config" / "defaults.yaml",
                    package / "config" / "defaults.yaml",
                ),
                deep_merge=True,
            )()

            tm.that(inherited.model_dump(), eq=expected)
            tm.ok(module.GrandchildConfig.fetch_global() is inherited)

    @staticmethod
    def test_child_declared_file_order_overrides_its_parent(tmp_path: Path) -> None:
        """A child's explicit order wins when the same sources appear in its MRO."""
        with u.Tests.env_vars_context(
            env_vars={"XDG_CONFIG_HOME": str(tmp_path / "xdg")},
        ):
            root = tmp_path / "site-packages"
            _install_package(root, "synthpkg_ordered_chain", "greeting: defaults\n")
            package = root / "synthpkg_ordered_chain"
            first = package / "config" / "first.yaml"
            second = package / "config" / "second.yaml"
            first.write_text("greeting: first\nlevel: 1\n", encoding="utf-8")
            second.write_text("greeting: second\nlevel: 2\n", encoding="utf-8")
            (package / "owner.py").write_text(
                "from typing import ClassVar\n"
                "from synthpkg_ordered_chain._config import SynthConfig\n"
                "class ParentConfig(SynthConfig):\n"
                "    CONFIG_FILENAMES: ClassVar[tuple[str, ...]] = (\n"
                "        'first.yaml', 'second.yaml')\n"
                "class ChildConfig(ParentConfig):\n"
                "    CONFIG_FILENAMES: ClassVar[tuple[str, ...]] = (\n"
                "        'second.yaml', 'first.yaml')\n",
                encoding="utf-8",
            )
            module = lazy.load("synthpkg_ordered_chain.owner")
            expected = FlextStrictYamlConfigSource(
                module.ChildConfig,
                yaml_file=(second, first),
                deep_merge=True,
            )()

            tm.that(module.ChildConfig.fetch_global().model_dump(), eq=expected)

    @staticmethod
    def test_missing_declared_resource_never_borrows_repository_config(
        tmp_path: Path,
    ) -> None:
        """A missing packaged declaration fails even with a repository lookalike."""
        with u.Tests.env_vars_context(
            env_vars={"XDG_CONFIG_HOME": str(tmp_path / "xdg")},
        ):
            root = tmp_path / "src"
            _install_package(root, "synthpkg_missing", "greeting: packaged\n")
            package = root / "synthpkg_missing"
            (package / "config" / "defaults.yaml").unlink()
            (package / "config").rmdir()
            (tmp_path / "config").mkdir()
            (tmp_path / "config" / "defaults.yaml").write_text(
                "greeting: foreign\n", encoding="utf-8"
            )
            (package / "declared.py").write_text(
                "from typing import ClassVar\n"
                "from synthpkg_missing._config import SynthConfig\n"
                "class DeclaredConfig(SynthConfig):\n"
                "    CONFIG_FILENAMES: ClassVar[tuple[str, ...]] = (\n"
                "        'defaults.yaml',)\n",
                encoding="utf-8",
            )
            module = lazy.load("synthpkg_missing.declared")
            with flext_infra.FlextInfraTestRunner.nodes.raises(
                FileNotFoundError, match="declared config directory"
            ):
                module.DeclaredConfig.fetch_global()

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "layout", ["site-packages", "src"]
    )
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize("installed", [True, False])
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "owner_names",
        [("resource-owner",), ("resource-owner", "competing-owner")],
    )
    def test_import_package_owns_defaults_independently_of_distribution_records(
        tmp_path: Path,
        layout: str,
        owner_names: tuple[str, ...],
        *,
        installed: bool,
    ) -> None:
        """Distribution records cannot replace the imported package's resources."""
        with u.Tests.env_vars_context(
            env_vars={"XDG_CONFIG_HOME": str(tmp_path / "xdg")},
        ):
            package = "synthpkg_distribution_resource"
            source_root = tmp_path / layout
            _install_package(source_root, package, "greeting: source\n")
            (source_root / package / "declared.py").write_text(
                "from typing import ClassVar\n"
                f"from {package}._config import SynthConfig\n"
                "class DeclaredConfig(SynthConfig):\n"
                "    CONFIG_FILENAMES: ClassVar[tuple[str, ...]] = (\n"
                "        'defaults.yaml',)\n",
                encoding="utf-8",
            )
            site = tmp_path / "distribution" / "site-packages"
            for name in owner_names:
                metadata = site / f"{name.replace('-', '_')}-1.0.dist-info"
                metadata.mkdir(parents=True)
                (metadata / "METADATA").write_text(
                    f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n",
                    encoding="utf-8",
                )
                (metadata / "RECORD").write_text(
                    f"{package}/config/defaults.yaml,,\n",
                    encoding="utf-8",
                )
            config_dir = site / package / "config"
            default = config_dir / "defaults.yaml"
            if installed:
                config_dir.mkdir(parents=True, exist_ok=True)
                default.write_text("greeting: installed\n", encoding="utf-8")
            sys.path.insert(0, str(site))
            module = lazy.load(f"{package}.declared")
            config = module.DeclaredConfig.fetch_global()

            tm.that(config.greeting, eq="source")
            tm.ok(module.DeclaredConfig.fetch_global() is config)

    @staticmethod
    def test_explicit_config_dir_overlays_the_packaged_root(
        tmp_path: Path,
    ) -> None:
        """Given ``<PKG>_CONFIG_DIR``, When loaded, Then it wins over every layer."""
        xdg = tmp_path / "xdg"
        explicit = tmp_path / "explicit-config"
        with u.Tests.env_vars_context(
            env_vars={
                "XDG_CONFIG_HOME": str(xdg),
                "SYNTHPKG_ZETA_CONFIG_DIR": str(explicit),
            },
        ):
            TestPackagedConfigWithUserPreferences._seed_user_preferences(
                xdg, "synthpkg-zeta", "greeting: operator\n"
            )
            explicit.mkdir()
            (explicit / "defaults.yaml").write_text(
                "greeting: explicit\n",
                encoding="utf-8",
            )
            module = _install_package(
                tmp_path / "site-packages",
                "synthpkg_zeta",
                "greeting: packaged\nlevel: 4\n",
            )

            config = module.SynthConfig.fetch_global()

            tm.that(config.greeting, eq="explicit")
            tm.that(config.level, eq=4)


_LAYERED_SOURCE = """
from typing import ClassVar

from flext_core import FlextConfig


class LayeredConfig(FlextConfig):
    greeting: str = "unset"
    entries: list[int] = []


class DeclaredConfig(FlextConfig):
    CONFIG_FILENAMES: ClassVar[tuple[str, ...]] = ("defaults.yaml", "extra.yaml")
    entries: list[int]
"""


class TestConfigLayers:
    """Packaged, system, user and explicit layers, lowest to highest."""

    pytestmark = flext_infra.FlextInfraTestRunner.nodes.mark.usefixtures(
        "isolate_import_state"
    )

    PACKAGE: ClassVar[str] = "synthpkg_layers"
    NAMESPACE: ClassVar[str] = "synthpkg-layers"

    @flext_infra.FlextInfraTestRunner.nodes.fixture
    @classmethod
    def layers(cls, tmp_path: Path) -> Iterator[dict[str, Path]]:
        """Yield every layer directory, lowest first, selected by its variable."""
        if sys.platform not in {"linux", "linux2"}:
            flext_infra.FlextInfraTestRunner.nodes.skip(
                "XDG directories are Linux-specific"
            )
        site = tmp_path / "site-packages"
        roots = {
            "packaged": site / cls.PACKAGE / "config",
            "system-b": tmp_path / "b" / cls.NAMESPACE,
            "system-a": tmp_path / "a" / cls.NAMESPACE,
            "user": tmp_path / "home" / cls.NAMESPACE,
            "explicit": tmp_path / "explicit",
        }
        for root in roots.values():
            root.mkdir(parents=True)
        package = site / cls.PACKAGE
        (package / "__init__.py").write_text("", encoding="utf-8")
        (package / "_config.py").write_text(_LAYERED_SOURCE, encoding="utf-8")
        sys.path.insert(0, str(site))
        with u.Tests.env_vars_context(
            env_vars={
                "XDG_CONFIG_DIRS": f"{tmp_path / 'a'}:{tmp_path / 'b'}",
                "XDG_CONFIG_HOME": str(tmp_path / "home"),
                "SYNTHPKG_LAYERS_CONFIG_DIR": str(roots["explicit"]),
            },
        ):
            yield roots

    @classmethod
    def _load(cls) -> ModuleType:
        """Import the synthetic package.

        Returns:
            The module declaring the layered configurations.

        """
        return lazy.load(f"{cls.PACKAGE}._config")

    @staticmethod
    def _write(root: Path, name: str, text: str) -> Path:
        """Write one document of a layer.

        Returns:
            The written path.

        """
        path = root / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_layers_follow_the_specification_order(
        self, layers: dict[str, Path]
    ) -> None:
        """The first system entry outranks the next, below user and explicit."""
        expected = [
            self._write(root, "defaults.yaml", f"greeting: {name}\n")
            for name, root in layers.items()
        ]
        module = self._load()
        tm.that(module.LayeredConfig.config_files(), eq=expected)
        for name, path in reversed(list(zip(layers, expected, strict=True))):
            tm.that(module.LayeredConfig().greeting, eq=name)
            path.unlink()
        tm.that(module.LayeredConfig().greeting, eq="unset")

    def test_same_name_replaces_lists_and_other_names_concatenate(
        self, layers: dict[str, Path]
    ) -> None:
        """A redeclared document restates its lists; a new one contributes."""
        self._write(layers["packaged"], "defaults.yaml", "entries: [1]\n")
        self._write(layers["packaged"], "extra.yaml", "entries: [2]\n")
        self._write(layers["system-a"], "defaults.yaml", "greeting: system\n")
        self._write(layers["user"], "defaults.yaml", "entries: [3]\n")
        self._write(layers["explicit"], "added.toml", "entries = [4]\n")
        config = self._load().LayeredConfig()
        tm.that(config.greeting, eq="system")
        tm.that(config.entries, eq=[2, 3, 4])

    def test_rejected_list_item_never_blames_the_replaced_layer(
        self, layers: dict[str, Path]
    ) -> None:
        """The failure note follows the merge: a replaced list supplies nothing."""
        packaged = self._write(layers["packaged"], "defaults.yaml", "entries: [1]\n")
        user = self._write(layers["user"], "defaults.yaml", "entries: [text]\n")
        module = self._load()
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError) as caught:
            module.LayeredConfig.fetch_global()
        notes = " ".join(caught.value.__notes__)
        tm.ok(str(user) in notes)
        tm.ok(str(packaged) not in notes)

    def test_nested_section_replaces_its_lists_per_document(
        self, layers: dict[str, Path]
    ) -> None:
        """Lists below shared mappings follow the same-name rule at any depth."""
        module = self._load()

        class SectionConfig(module.LayeredConfig):
            """Config with one path-derived section."""

            Section: dict[str, dict[str, list[int]]]

        SectionConfig.__module__ = module.__name__
        for name, text in (
            ("packaged", "keep = [1]\nswap = [2]\n"),
            ("user", "swap = [3]\n"),
        ):
            section = layers[name] / "Section"
            section.mkdir()
            self._write(section, "leaf.toml", text)
        tm.that(SectionConfig().Section, eq={"leaf": {"keep": [1], "swap": [3]}})

    def test_declared_files_may_come_from_the_explicit_layer(
        self, layers: dict[str, Path]
    ) -> None:
        """An explicit layer restates only what it changes of a declared set."""
        packaged = self._write(layers["packaged"], "defaults.yaml", "entries: [1]\n")
        module = self._load()
        with flext_infra.FlextInfraTestRunner.nodes.raises(
            FileNotFoundError, match="declared config files do not exist"
        ):
            module.DeclaredConfig.config_files()
        extra = self._write(layers["explicit"], "extra.yaml", "entries: [2]\n")
        self._write(layers["explicit"], "neighbour.yaml", "unknown: 1\n")
        tm.that(module.DeclaredConfig.config_files(), eq=[packaged, extra])
        tm.that(module.DeclaredConfig().entries, eq=[1, 2])

    def test_explicit_layer_equal_to_the_packaged_root_adds_nothing(
        self, layers: dict[str, Path]
    ) -> None:
        """Selecting the packaged directory keeps the operator layers above it."""
        packaged = self._write(layers["packaged"], "defaults.yaml", "greeting: own\n")
        user = self._write(layers["user"], "defaults.yaml", "greeting: user\n")
        module = self._load()
        with u.Tests.env_vars_context(
            env_vars={"SYNTHPKG_LAYERS_CONFIG_DIR": str(layers["packaged"])},
        ):
            tm.that(module.LayeredConfig.config_files(), eq=[packaged, user])
