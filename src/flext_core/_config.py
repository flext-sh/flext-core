"""FlextConfig — frozen runtime config singleton (ADR-005 §7).

A thin layer over ``pydantic_settings.BaseSettings`` that depends on **nothing**
but stdlib + pydantic-settings. Declarative execution parametrization is loaded
from the declaring package's ``config/`` resource: every YAML and TOML file at its
top is auto-discovered and deep-merged, and a file inside a directory named by a
declared field feeds the section its path names (ADR-005). System, user and
``<PACKAGE>_CONFIG_DIR`` directories layer over it in that order. Frozen and static,
like constants; a per-class singleton exposed at the root as ``config``.

``FlextConfig`` is a **sibling** of ``FlextSettings`` — the two never expose each
other, and neither imports ``constants``/``c`` (constants import *these* as their
base). Access is lazy (``fetch_global`` reads the files at first call, never at
import), so ``c/t/p/m/u`` use it with zero import-time coupling.

Each library gets its own namespaced subclass (``class FlextCliConfig(FlextConfig)``)
with flat fields composed via MRO; a domain prefix (``cli_``/``mcp_``) is optional,
only to organize. Fields are unique at the subclass root.

Only ``fetch_global`` publishes a root. Direct construction is isolated; once
published, the root identity is stable. ``reset_for_testing`` reloads current
sources into that root only after complete validation, keeping imported handles
live without making config writable to consumers.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import inspect
import os
from importlib.metadata import distribution, distributions
from importlib.resources import files
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, ClassVar, Self, override

from pydantic import ValidationError
from pydantic_settings import (
    BaseSettings,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

import flext_core
from flext_core._constants import FlextConstantsConfig

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from importlib.metadata import Distribution

    from pydantic import JsonValue


class FlextConfig(BaseSettings):
    """Frozen per-class config singleton auto-loaded from ``config/``.

    Frozen: attribute mutation raises. Read-only — there is no ``update_global``;
    use ``fetch_global()``. Subclass per library and drop ``config/`` files;
    no per-domain wiring is required.
    """

    # NOTE (multi-agent): exact-file consumers declare their YAML surface here;
    # the empty default preserves deterministic directory auto-discovery.
    CONFIG_FILENAMES: ClassVar[tuple[str, ...]] = ()
    CONFIG_DIR_NAME: ClassVar[str] = FlextConstantsConfig.CONFIG_DIR_NAME
    """Packaged resource directory holding the declaring package's YAML files."""
    DISTRIBUTION_TREES: ClassVar[tuple[str, ...]] = ("config", "templates", "rules")
    """Root data trees every FLEXT distribution ships as wheel extra metadata."""
    EXTRA_METADATA_DIR: ClassVar[str] = "extra_metadata"
    """Dist-info directory where the build backend records the root data trees."""

    YAML_SUFFIXES: ClassVar[tuple[str, ...]] = (".yaml", ".yml")
    """YAML spellings admitted in a config directory, in merge order."""

    ENVIRONMENT_SOURCE: ClassVar[str] = "environment"
    """Name a failure note gives to values the process environment supplies."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        frozen=True,
        extra="forbid",
        env_prefix="FLEXT_CONFIG_",
        hide_input_in_errors=True,
    )

    _lock: ClassVar[RLock] = RLock()
    _instance: ClassVar[Self | None] = None

    @classmethod
    def _package_namespace(cls) -> str:
        """Return the namespace segment owned by the declaring package.

        Derived from the concrete subclass's own import package, so every
        FLEXT distribution owns ``<import-package-with-dashes>`` without
        naming itself anywhere (``flext_core`` -> ``flext-core``,
        ``sample_hub`` -> ``sample-hub``).

        Returns:
            The namespace segment owned by the declaring package.

        """
        package = cls.__module__.split(".", 1)[0]
        return package.replace("_", "-")

    @classmethod
    def _tree_prefix(cls, tree: str) -> tuple[str, str]:
        """Validate ``tree`` and return the dist-info path parts that hold it.

        Returns:
            The extra-metadata directory and tree name, in path order.

        Raises:
            ValueError: If ``tree`` is not a declared distribution tree.

        """
        if tree not in cls.DISTRIBUTION_TREES:
            msg = f"undeclared distribution tree: {tree!r}"
            raise ValueError(msg)
        return (cls.EXTRA_METADATA_DIR, tree)

    @staticmethod
    def _shipped_tree(installed: Distribution, prefix: tuple[str, str]) -> Path | None:
        """Return the dist-info relative root of one shipped tree, if recorded.

        Returns:
            ``<name>.dist-info/<extra metadata>/<tree>`` when the distribution
            records at least one file under it, else ``None``.

        """
        for path in installed.files or ():
            parts = path.parts
            if (
                len(parts) > len(prefix) + 1
                and parts[0].endswith(".dist-info")
                and parts[1 : len(prefix) + 1] == prefix
            ):
                return Path(parts[0], *prefix)
        return None

    @classmethod
    def distribution_tree(cls, distribution_name: str, tree: str) -> Path:
        """Resolve one root data tree an installed distribution ships.

        The build backend records ``config/``, ``templates/`` and ``rules/`` as
        dist-info extra metadata in wheel and editable installs alike, so one
        route serves both and never reads a source checkout.

        Returns:
            The installed directory of the tree.

        Raises:
            FileNotFoundError: If the distribution ships no such tree.

        """
        installed = distribution(distribution_name)
        root = cls._shipped_tree(installed, cls._tree_prefix(tree))
        if root is None:
            msg = f"distribution {distribution_name} ships no {tree} tree"
            raise FileNotFoundError(msg)
        return Path(str(installed.locate_file(root)))

    @classmethod
    def tree_distributions(cls, tree: str) -> tuple[str, ...]:
        """Name every installed distribution that ships one root data tree.

        Returns:
            The sorted names of the distributions carrying the tree.

        Raises:
            RuntimeError: If two installations claim the same distribution name.

        """
        prefix = cls._tree_prefix(tree)
        owners: dict[str, str] = {}
        for installed in distributions():
            if cls._shipped_tree(installed, prefix) is None:
                continue
            name = installed.name
            location = str(installed.locate_file(""))
            if owners.setdefault(name, location) != location:
                msg = f"distribution {name} is installed twice"
                raise RuntimeError(msg)
        return tuple(sorted(owners))

    @classmethod
    def _packaged_config_dir(cls) -> Path:
        """Resolve the packaged ``config/`` root, independent of the caller's CWD.

        The declaring import package owns its YAML as package data, read through
        ``importlib.resources`` without enumerating installed distributions.
        Repository overlays are separate explicit consumer inputs, never a
        replacement for a missing packaged default.

        Returns:
            The resulting ``Path``.

        """
        package = cls.__module__.partition(".")[0]
        return Path(str(files(package) / cls.CONFIG_DIR_NAME))

    @classmethod
    def _config_dir(cls) -> Path:
        """Return the directory ``<PACKAGE>_CONFIG_DIR`` names, else the packaged one.

        The explicit operator directory is the highest layer over the packaged
        defaults, never a replacement for them.

        Returns:
            The resulting ``Path``.

        """
        override = os.environ.get(
            f"{flext_core.FlextSettings.app_env_prefix(cls._package_namespace())}CONFIG_DIR"
        )
        return Path(override) if override else cls._packaged_config_dir()

    @classmethod
    def _config_roots(cls) -> tuple[Path, ...]:
        """Return every directory feeding this package, lowest layer first.

        The packaged defaults come first, then the system directories from the
        least to the most important, the user directory, and the directory
        ``<PACKAGE>_CONFIG_DIR`` names. A repeated directory keeps its highest
        layer, except the packaged one, which always stays the base.

        Returns:
            The unique roots, whether or not they exist.

        """
        namespace = cls._package_namespace()
        packaged = cls._packaged_config_dir()
        explicit = cls._config_dir()
        highest_first = (
            explicit,
            cls._user_config_dir(),
            *(
                root / namespace
                for root in flext_core.FlextSettings.system_config_roots()
            ),
        )
        overlays = dict.fromkeys(root for root in highest_first if root != packaged)
        return (packaged, *reversed(overlays))

    @classmethod
    def _user_config_dir(cls) -> Path:
        """Return the operator's optional preference directory for this package.

        Lives under the platform config root scoped by the package namespace
        (``$XDG_CONFIG_HOME/<namespace>`` on Linux). Packaged defaults stay
        immutable; anything declared here overlays them.

        Returns:
            The operator's optional preference directory for this package.

        """
        root = flext_core.FlextSettings.platform_config_root()
        return root / cls._package_namespace()

    @classmethod
    def _yaml_files_in(cls, directory: Path) -> list[Path]:
        """Return every YAML file in one directory, sorted for deterministic merge.

        Returns:
            Every YAML file in one directory, sorted for deterministic merge.

        """
        return [
            path
            for suffix in cls.YAML_SUFFIXES
            for path in sorted(directory.glob(f"*{suffix}"))
        ]

    @classmethod
    def _directory_files(cls, directory: Path) -> list[Path]:
        """Return the configuration files directly in one directory.

        Returns:
            Each admitted format in merge order, sorted within the format.

        """
        return [
            *cls._yaml_files_in(directory),
            *sorted(directory.glob(f"*{FlextConstantsConfig.CONFIG_TOML_SUFFIX}")),
        ]

    @staticmethod
    def _refuse_unreadable(error: OSError) -> None:
        """Propagate a listing failure that a directory walk would discard."""
        raise error

    @classmethod
    def _section_files(cls, section: Path) -> list[Path]:
        """Return every configuration file under one section directory.

        Each directory follows the order of the top one, before its
        subdirectories. Linked directories are read wherever they point, except a
        link back to a directory being walked, which would only repeat its files
        forever.

        Returns:
            The files in merge order; an absent section directory has none.

        """
        found: list[Path] = []
        if not section.is_dir():
            return found
        for folder, names, _documents in section.walk(
            on_error=cls._refuse_unreadable, follow_symlinks=True
        ):
            links = {name for name in names if (folder / name).is_symlink()}
            walked = (
                {path.resolve() for path in (folder, *folder.parents)}
                if links
                else set[Path]()
            )
            names[:] = sorted(
                name
                for name in names
                if name not in links or (folder / name).resolve() not in walked
            )
            found.extend(cls._directory_files(folder))
        return found

    @classmethod
    def _config_files_in(cls, directory: Path) -> list[Path]:
        """Return one root's YAML, TOML and declared-section files, in merge order.

        A subdirectory is a source only when its name is a declared field; any
        other one (``config/rules``) holds data that is not configuration.

        Returns:
            Every configuration file of the directory, sorted per group.

        """
        sections = (directory / name for name in cls.model_fields)
        nested = (path for section in sections for path in cls._section_files(section))
        return [
            *cls._directory_files(directory),
            *nested,
        ]

    @classmethod
    def config_section_dirs(cls) -> dict[Path, Path]:
        """Map each directory that may hold a section to its config root.

        Returns:
            One entry per declared field, in the packaged root and each overlay.

        """
        return {
            root / name: root
            for root in cls._config_roots()
            for name in cls.model_fields
        }

    @classmethod
    def _declared_files(cls, owners: tuple[Path, ...]) -> list[Path]:
        """Elect the declared files the packaged and explicit directories hold.

        Returns:
            The existing declared files, per directory in declaration order.

        Raises:
            FileNotFoundError: If no directory exists or none holds a declared file.
            ValueError: If a declared config filename is not a bare ``.yaml``,
                ``.yml`` or ``.toml`` name.

        """
        if not any(owner.is_dir() for owner in owners):
            msg = "declared config directory does not exist: " + ", ".join(
                map(str, owners)
            )
            raise FileNotFoundError(msg)
        invalid = tuple(
            filename
            for filename in cls.CONFIG_FILENAMES
            if Path(filename).name != filename
            or Path(filename).suffix
            not in {*cls.YAML_SUFFIXES, FlextConstantsConfig.CONFIG_TOML_SUFFIX}
        )
        if invalid:
            msg = "invalid declared config filenames: " + ", ".join(invalid)
            raise ValueError(msg)
        found = [
            path
            for owner in owners
            for filename in cls.CONFIG_FILENAMES
            if (path := owner / filename).is_file()
        ]
        held = {path.name for path in found}
        missing = tuple(
            str(owner / filename)
            for filename in cls.CONFIG_FILENAMES
            if filename not in held
            for owner in owners
        )
        if missing:
            msg = "declared config files do not exist: " + ", ".join(missing)
            raise FileNotFoundError(msg)
        return found

    @classmethod
    def config_files(cls) -> list[Path]:
        """Collect every layer's configuration files, lowest layer first.

        The packaged ``config/`` files come first, then the system directories,
        the user directory and ``<PACKAGE>_CONFIG_DIR``. Later files win on key
        collision, so an operator overrides the packaged defaults while every
        undeclared key keeps shipping its default. ``CONFIG_FILENAMES`` limits the
        packaged and explicit directories to the declared files.

        Returns:
            The resulting ``list[Path]``.

        """
        owners = tuple(dict.fromkeys((cls._packaged_config_dir(), cls._config_dir())))
        declared = cls._declared_files(owners) if cls.CONFIG_FILENAMES else None
        return [
            path
            for root in cls._config_roots()
            for path in (
                cls._config_files_in(root)
                if declared is None or root not in owners
                else [path for path in declared if path.parent == root]
            )
        ]

    @classmethod
    def _transform_loaded_yaml(
        cls,
        data: dict[str, JsonValue],
    ) -> dict[str, JsonValue]:
        """Transform merged YAML before validation on subclass override.

        Default is identity (no transformation). Override to apply env
        expansion, section filtering, or any data reshaping without
        reimplementing ``settings_customise_sources`` or the YAML source.

        Returns:
            The resulting ``dict[str, JsonValue]``.

        """
        return data

    @classmethod
    def _config_source_files(cls) -> list[Path]:
        """Compose each declaring owner's YAML in base-to-subclass precedence.

        Each hook is bound to its own class, so inherited namespaces retain their
        package resources. Shared files keep the most specific declaration's order
        and enter the existing list-aware merger once.

        Returns:
            Ordered, unique source paths for the complete config inheritance chain.

        """
        paths = tuple(
            path
            for owner in reversed(cls.__mro__)
            if issubclass(owner, FlextConfig)
            for path in owner.config_files()
        )
        return list(reversed(dict.fromkeys(reversed(paths))))

    @classmethod
    def _source_sections(cls) -> dict[Path, tuple[str, ...]]:
        """Map every source file to the nested section its path names.

        Each owner resolves its roots once, and only its own declared fields name
        a section, so an inherited package keeps feeding the sections it declares.

        Returns:
            The ordered source files; an empty section means the file feeds the
            root through its explicit envelope.

        """
        roots = {
            top: root
            for owner in cls.__mro__
            if issubclass(owner, FlextConfig)
            for top, root in owner.config_section_dirs().items()
        }
        sections: dict[Path, tuple[str, ...]] = {}
        for path in cls._config_source_files():
            root = next((roots[top] for top in path.parents if top in roots), None)
            parts = path.relative_to(root).with_suffix("").parts if root else ()
            sections[path] = tuple(part.replace("-", "_") for part in parts)
        return sections

    @classmethod
    def config_overlay_bases(cls) -> dict[Path, Path]:
        """Map each root of this package to the packaged one it layers over.

        Returns:
            One entry per root; the packaged root maps to itself.

        """
        return dict.fromkeys(cls._config_roots(), cls._packaged_config_dir())

    @classmethod
    def _source_overlays(cls, paths: Iterable[Path]) -> dict[Path, Path]:
        """Map every source file to the packaged path it layers over.

        Files of one package with the same path below their roots are layers of
        one document, whether or not the package ships that document.

        Returns:
            The packaged path per file; a file outside every root has none.

        """
        bases = {
            root: base
            for owner in cls.__mro__
            if issubclass(owner, FlextConfig)
            for root, base in owner.config_overlay_bases().items()
        }
        return {
            path: bases[root] / path.relative_to(root)
            for path in paths
            if (root := next((top for top in path.parents if top in bases), None))
        }

    @classmethod
    @override
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Env + every ``config/`` file deep-merged; no dotenv/secret sources.

        Returns:
            The resulting ``tuple[PydanticBaseSettingsSource, ...]``.

        """
        _ = (dotenv_settings, file_secret_settings)
        sections = cls._source_sections()
        return (
            init_settings,
            env_settings,
            # NOTE (multi-agent): one canonical loader rejects duplicate keys
            # before settings construction; consumers never add local parsers.
            flext_core.FlextStrictYamlConfigSource(
                settings_cls,
                yaml_file=list(sections),
                deep_merge=True,
                transform=cls._transform_loaded_yaml,
                sections=sections,
                overlays=cls._source_overlays(sections),
            ),
        )

    @classmethod
    def _suppliers(
        cls,
        documents: Sequence[tuple[str, JsonValue]],
        location: tuple[int | str, ...],
    ) -> list[str]:
        """Replay the source merge along one location to find who supplies it.

        Mappings of successive documents combine, and so do lists of files; any
        other value replaces what earlier documents declared.

        Returns:
            The names still supplying the deepest declared step.

        """
        held = list(documents)
        for step in location:
            if isinstance(step, int):
                values = [
                    (name, item)
                    for name, value in held
                    if isinstance(value, list)
                    for item in value
                ][step : step + 1]
            else:
                values = [
                    (name, value[step])
                    for name, value in held
                    if isinstance(value, dict) and step in value
                ]
            if not values:
                break
            name, last = values[-1]
            combined = (
                dict
                if isinstance(last, dict)
                else list
                if isinstance(last, list) and name != cls.ENVIRONMENT_SOURCE
                else ()
            )
            held = values[-1:]
            for entry in reversed(values[:-1]):
                if not isinstance(entry[1], combined):
                    break
                held.insert(0, entry)
        return [name for name, _ in held]

    @classmethod
    def _rejected_sources(cls, error: ValidationError) -> list[str]:
        """Name the sources that supply the rejected values, never the values.

        Returns:
            The files or the environment each failure comes from, once each.

        """
        sections = cls._source_sections()
        source = flext_core.FlextStrictYamlConfigSource(
            cls, sections=sections, overlays=cls._source_overlays(sections)
        )
        documents: list[tuple[str, JsonValue]] = [
            (str(path), document)
            for path, document in source.read_documents(tuple(sections))
        ]
        environment = EnvSettingsSource(cls)()
        if environment:
            documents.append((cls.ENVIRONMENT_SOURCE, environment))
        rejected = (
            name
            for detail in error.errors()
            for name in cls._suppliers(documents, detail["loc"])
        )
        return list(dict.fromkeys(rejected))

    @classmethod
    def _load_sources(cls) -> Self:
        """Validate current sources with their declaring owner in failure notes.

        Returns:
            A fully validated, unpublished config candidate.

        Raises:
            ValidationError: If the configuration is invalid.

        """
        try:
            return cls()
        except ValidationError as error:
            if getattr(error, "__notes__", None):
                # A document that failed to parse already names its own file.
                raise
            sources = ", ".join(cls._rejected_sources(error))
            error.add_note(
                f"Configuration owner: {inspect.getfile(cls)}; sources: {sources}"
            )
            raise

    @classmethod
    def fetch_global(cls) -> Self:
        """Return the shared frozen root, publishing only after validation."""
        with cls._lock:
            instance = cls.__dict__.get("_instance")
            if isinstance(instance, cls):
                return instance
            created = cls._load_sources()
            cls._instance = created
            return created

    @classmethod
    def reset_for_testing(cls) -> None:
        """Reload a published root in place; keep unused concrete classes lazy.

        Repoint through the real environment seam, then restore and reset again.
        Invalid sources leave the published reference and validated state intact.
        """
        with cls._lock:
            instance = cls.__dict__.get("_instance")
            if isinstance(instance, cls):
                validated = cls._load_sources()
                instance.__setstate__(validated.__getstate__())


config: FlextConfig
"""The process-wide frozen config singleton; resolved on first read."""


def __getattr__(name: str) -> FlextConfig:
    """Resolve the published config singleton on first access.

    The singleton axiom: nothing is instantiated at import; the module owns
    the lazy entry and calls ``fetch_global`` when the name is read.

    Returns:
        The frozen config singleton.

    Raises:
        AttributeError: For any other name.

    """
    if name == "config":
        return FlextConfig.fetch_global()
    raise AttributeError(name)


__all__: list[str] = ["FlextConfig", "config"]
