"""FlextSettingsDirectories — application identity and filesystem roots (layer-0).

Pure layer-zero owner behind ``FlextSettings``: it resolves the application
namespace and every user and system directory from the environment, following the
XDG base directory specification on Linux and the native layout elsewhere. It
performs no I/O, declares no settings field and imports no facade.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, ClassVar, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, computed_field
from pydantic_settings import BaseSettings

if TYPE_CHECKING:
    from collections.abc import Callable


class FlextSettingsDirectories(BaseSettings):
    """Directory contract every settings class inherits from ``FlextSettings``."""

    class AppDirectories(BaseModel):
        """Application directories of one home; a value object without any I/O."""

        model_config: ClassVar[ConfigDict] = ConfigDict(
            frozen=True, extra="forbid", strict=True, hide_input_in_errors=True
        )

        home: Annotated[Path, Field(description="Home every directory belongs to.")]
        cache_dir: Annotated[Path, Field(description="Disposable cached data.")]
        config_dir: Annotated[Path, Field(description="User configuration.")]
        data_dir: Annotated[Path, Field(description="Durable user data.")]
        state_dir: Annotated[Path, Field(description="Persistent user state.")]
        work_dir: Annotated[Path, Field(description="Scratch space.")]
        runtime_dir: Annotated[Path, Field(description="Ephemeral runtime files.")]

    class PlatformRoot(NamedTuple):
        """Native locations of one user directory root, relative to the home."""

        apple: str
        windows_env_var: str
        windows: str
        xdg_env_var: str
        xdg: str

    ENV_PREFIX: ClassVar[str] = "FLEXT_"

    PLATFORM_ROOTS: ClassVar[Mapping[str, PlatformRoot]] = MappingProxyType({
        "cache": PlatformRoot(
            "Library/Caches",
            "LOCALAPPDATA",
            "AppData/Local",
            "XDG_CACHE_HOME",
            ".cache",
        ),
        "config": PlatformRoot(
            "Library/Application Support",
            "APPDATA",
            "AppData/Roaming",
            "XDG_CONFIG_HOME",
            ".config",
        ),
        "data": PlatformRoot(
            "Library/Application Support",
            "LOCALAPPDATA",
            "AppData/Local",
            "XDG_DATA_HOME",
            ".local/share",
        ),
        "state": PlatformRoot(
            "Library/Application Support",
            "LOCALAPPDATA",
            "AppData/Local",
            "XDG_STATE_HOME",
            ".local/state",
        ),
    })
    """Root of each user directory; ``work`` shares the ``cache`` one."""

    _namespace_lock: ClassVar[threading.Lock] = threading.Lock()
    _app_namespace: ClassVar[str | None] = None

    @staticmethod
    def app_env_prefix(namespace: str) -> str:
        """Return the environment prefix owned by one application namespace."""
        normalized = "".join(char if char.isalnum() else "_" for char in namespace)
        return f"{normalized.upper()}_"

    @staticmethod
    def _directory_environment(home: Path | None) -> Mapping[str, str]:
        """Return the variables that may relocate the directories of one home.

        Returns:
            The process environment for the process home (``None``), or nothing
            for another home, which that environment does not describe.

        """
        return os.environ if home is None else {}

    @classmethod
    def _platform_root(cls, name: str, home: Path | None = None) -> Path:
        """Return the OS-native user directory root for one platform convention.

        Linux/BSD honour the XDG environment variable and its declared default;
        macOS uses its ``~/Library`` directory; Windows honours its environment
        variable and declared default. The XDG specification makes a relative
        value invalid, so it is ignored.

        Returns:
            The resulting ``Path``.

        """
        root = FlextSettingsDirectories.PLATFORM_ROOTS[name]
        environment = cls._directory_environment(home)
        user_home = home or Path.home()
        if sys.platform == "darwin":
            return user_home / root.apple
        if sys.platform == "win32":
            windows_override = environment.get(root.windows_env_var)
            return (
                Path(windows_override) if windows_override else user_home / root.windows
            )
        xdg_override = Path(environment.get(root.xdg_env_var, ""))
        return xdg_override if xdg_override.is_absolute() else user_home / root.xdg

    @staticmethod
    def _system_roots(env_var: str, *defaults: str) -> tuple[Path, ...]:
        """Return one XDG system search list, most important root first.

        An unset or empty variable selects the specification defaults; relative
        entries are invalid and dropped. macOS and Windows declare no XDG list.

        Returns:
            The absolute roots, once each.

        """
        if sys.platform in {"darwin", "win32"}:
            return ()
        declared = os.environ.get(env_var)
        roots = map(Path, declared.split(os.pathsep) if declared else defaults)
        return tuple(dict.fromkeys(root for root in roots if root.is_absolute()))

    @staticmethod
    def platform_config_root() -> Path:
        """Return the OS-native config root shared with configuration loading.

        Returns:
            The platform config root, including its existing environment override.

        """
        return FlextSettingsDirectories._platform_root("config")

    @staticmethod
    def platform_state_root() -> Path:
        """Return the OS-native state root shared by every application namespace.

        Returns:
            The platform state root, including its existing environment override.

        """
        return FlextSettingsDirectories._platform_root("state")

    @staticmethod
    def system_config_roots() -> tuple[Path, ...]:
        """Return the system config roots shared with configuration loading.

        Returns:
            The ``XDG_CONFIG_DIRS`` roots, most important first.

        """
        return FlextSettingsDirectories._system_roots("XDG_CONFIG_DIRS", "/etc/xdg")

    @staticmethod
    def _validate_app_namespace(namespace: str) -> str:
        """Return one safe application namespace segment or fail validation.

        Raises:
            ValueError: If application namespace must be one non-empty path segment.

        """
        candidate = namespace.strip()
        if (
            not candidate
            or candidate in {".", ".."}
            or Path(candidate).name != candidate
        ):
            msg = "application namespace must be one non-empty path segment"
            raise ValueError(msg)
        return candidate

    @classmethod
    def apply_app_namespace(cls, namespace: str) -> None:
        """Set the outer application identity once for the current process."""
        candidate = cls._validate_app_namespace(namespace)
        with FlextSettingsDirectories._namespace_lock:
            if FlextSettingsDirectories._app_namespace is None:
                FlextSettingsDirectories._app_namespace = candidate

    @classmethod
    def reset_app_namespace(cls) -> None:
        """Clear the process application identity for isolated tests."""
        with FlextSettingsDirectories._namespace_lock:
            FlextSettingsDirectories._app_namespace = None

    @classmethod
    def _owner_namespace(cls) -> str:
        """Return the owning project's own namespace, derived from ``env_prefix``.

        This is the default identity when no application registered one, so a
        standalone project (e.g. ``sample-hub``) transparently owns its own
        directories without being forced to call ``apply_app_namespace``.
        """
        env_prefix = cls.model_config.get("env_prefix") or cls.ENV_PREFIX
        return env_prefix.rstrip("_").lower().replace("_", "-")

    @classmethod
    def _current_app_namespace(cls) -> str:
        """Return the effective namespace.

        Precedence: an explicitly registered application identity
        (``apply_app_namespace``) wins so every library shares it; then the
        ``FLEXT_APP_NAMESPACE`` environment override; otherwise the owning
        project's own namespace prevails as the default (registration is never
        mandatory).
        """
        registered = FlextSettingsDirectories._app_namespace or os.environ.get(
            "FLEXT_APP_NAMESPACE",
        )
        return cls._validate_app_namespace(registered or cls._owner_namespace())

    @classmethod
    def _absolute_app_dir(cls, name: str, root: str, home: Path | None = None) -> Path:
        namespace = cls._current_app_namespace()
        override = cls._directory_environment(home).get(
            f"{cls.app_env_prefix(namespace)}{name.upper()}_DIR"
        )
        path = (
            Path(override) if override else cls._platform_root(root, home) / namespace
        )
        if not path.is_absolute():
            msg = f"{name}_dir must be absolute"
            raise ValueError(msg)
        return path

    @computed_field
    @property
    def home(self) -> Path:
        """Home directory every user directory derives from."""
        return Path.home()

    @computed_field
    @property
    def system_data_dirs(self) -> tuple[Path, ...]:
        """Consuming application's system data directories, most important first."""
        namespace = self._current_app_namespace()
        roots = self._system_roots("XDG_DATA_DIRS", "/usr/local/share", "/usr/share")
        return tuple(root / namespace for root in roots)

    @computed_field
    @property
    def system_config_dirs(self) -> tuple[Path, ...]:
        """Consuming application's system config directories, most important first."""
        namespace = self._current_app_namespace()
        return tuple(root / namespace for root in self.system_config_roots())

    @computed_field
    @property
    def cache_dir(self) -> Path:
        """Consuming application's cache directory."""
        return self._absolute_app_dir("cache", "cache")

    @computed_field
    @property
    def work_dir(self) -> Path:
        """Consuming application's scratch/work directory."""
        return self._absolute_app_dir("work", "cache")

    @computed_field
    @property
    def data_dir(self) -> Path:
        """Consuming application's durable data directory."""
        return self._absolute_app_dir("data", "data")

    @computed_field
    @property
    def state_dir(self) -> Path:
        """Consuming application's persistent state directory."""
        return self._absolute_app_dir("state", "state")

    @computed_field
    @property
    def config_dir(self) -> Path:
        """Consuming application's user configuration directory."""
        return self._absolute_app_dir("config", "config")

    @computed_field
    @property
    def runtime_dir(self) -> Path:
        """Consuming application's ephemeral runtime directory."""
        return self.resolve_runtime_dir(work_directory=lambda: self.work_dir)

    @classmethod
    def directories_for(cls, home: Path) -> AppDirectories:
        """Resolve every application directory of one home, without any I/O.

        The process environment relocates directories of the process home only;
        any other home gets the platform layout below it.

        Returns:
            The directories of ``home``.

        Raises:
            ValueError: If ``home`` is not absolute.

        """
        if not home.is_absolute():
            msg = f"home must be absolute: {str(home)!r}"
            raise ValueError(msg)
        other = None if home == Path.home() else home
        return cls.AppDirectories(
            home=home,
            cache_dir=cls._absolute_app_dir("cache", "cache", other),
            config_dir=cls._absolute_app_dir("config", "config", other),
            data_dir=cls._absolute_app_dir("data", "data", other),
            state_dir=cls._absolute_app_dir("state", "state", other),
            work_dir=cls._absolute_app_dir("work", "cache", other),
            runtime_dir=cls.resolve_runtime_dir(home=other),
        )

    @classmethod
    def resolve_runtime_dir(
        cls,
        *,
        work_directory: Callable[[], Path] | None = None,
        home: Path | None = None,
    ) -> Path:
        """Resolve the application runtime before or after settings construction.

        An instance supplies its work directory lazily so an explicit runtime
        override never evaluates an unused work-directory setting. A ``home``
        reads no environment override; without one the process home applies.

        Returns:
            The absolute application runtime directory.

        Raises:
            ValueError: If runtime_dir must be absolute.

        """
        namespace = cls._current_app_namespace()
        environment = cls._directory_environment(home)
        override = environment.get(f"{cls.app_env_prefix(namespace)}RUNTIME_DIR")
        if override:
            path = Path(override)
        else:
            xdg_runtime_dir = environment.get("XDG_RUNTIME_DIR")
            if xdg_runtime_dir:
                path = Path(xdg_runtime_dir) / namespace
            else:
                work = (
                    work_directory()
                    if work_directory is not None
                    else cls._absolute_app_dir("work", "cache", home)
                )
                path = work / "run"
        if not path.is_absolute():
            msg = "runtime_dir must be absolute"
            raise ValueError(msg)
        return path


__all__: list[str] = ["FlextSettingsDirectories"]
