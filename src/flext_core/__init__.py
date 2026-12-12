# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core.__version__ import (
        FlextVersion,
        __author__,
        __author_email__,
        __description__,
        __license__,
        __title__,
        __url__,
        __version__,
        __version_info__,
    )
    from flext_core._config import FlextConfig, config
    from flext_core._settings import FlextSettings, PydanticBaseSettingsSource, settings
    from flext_core.api import FlextCore, core
    from flext_core.cli import FlextCli
    from flext_core.config_sources import FlextStrictYamlConfigSource
    from flext_core.constants import FlextConstants, c
    from flext_core.container import FlextContainer
    from flext_core.context import FlextContext
    from flext_core.decorators import FlextDecoratorsRuntime, d
    from flext_core.dispatcher import FlextDispatcher
    from flext_core.exceptions import FlextExceptions, e
    from flext_core.flextlazy_bootstrap import FlextLazyBootstrap
    from flext_core.flextlazy_exports import FlextLazyExports
    from flext_core.flextlazy_native_export import FlextTypingNativeExport
    from flext_core.handlers import FlextHandlers, h
    from flext_core.lazy import LAZY_STATE, lazy, lazy_invalidate
    from flext_core.mixins import FlextMixins, x
    from flext_core.models import FlextModels, m
    from flext_core.protocols import FlextProtocols, p
    from flext_core.registry import FlextRegistry
    from flext_core.result import FlextResult, r
    from flext_core.service import FlextService, s
    from flext_core.settings_config import FlextSettingsConfig
    from flext_core.typings import FlextTypes, t
    from flext_core.utilities import FlextUtilities, u


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "LAZY_STATE": ".lazy",
    "FlextCli": ".cli",
    "FlextConfig": "._config",
    "FlextConstants": ".constants",
    "FlextContainer": ".container",
    "FlextContext": ".context",
    "FlextCore": ".api",
    "FlextDecoratorsRuntime": ".decorators",
    "FlextDispatcher": ".dispatcher",
    "FlextExceptions": ".exceptions",
    "FlextHandlers": ".handlers",
    "FlextLazyBootstrap": ".flextlazy_bootstrap",
    "FlextLazyExports": ".flextlazy_exports",
    "FlextMixins": ".mixins",
    "FlextModels": ".models",
    "FlextProtocols": ".protocols",
    "FlextRegistry": ".registry",
    "FlextResult": ".result",
    "FlextService": ".service",
    "FlextSettings": "._settings",
    "FlextStrictYamlConfigSource": ".config_sources",
    "FlextTypes": ".typings",
    "FlextTypingNativeExport": ".flextlazy_native_export",
    "FlextUtilities": ".utilities",
    "FlextVersion": ".__version__",
    "PydanticBaseSettingsSource": "._settings",
    "__author__": ".__version__",
    "__author_email__": ".__version__",
    "__description__": ".__version__",
    "__license__": ".__version__",
    "__title__": ".__version__",
    "__url__": ".__version__",
    "__version__": ".__version__",
    "__version_info__": ".__version__",
    "c": ".constants",
    "config": "._config",
    "core": ".api",
    "d": ".decorators",
    "e": ".exceptions",
    "h": ".handlers",
    "lazy": ".lazy",
    "lazy_invalidate": ".lazy",
    "m": ".models",
    "p": ".protocols",
    "r": ".result",
    "s": ".service",
    "settings": "._settings",
    "t": ".typings",
    "u": ".utilities",
    "x": ".mixins",
}
__all__ = (
    "LAZY_STATE",
    "FlextCli",
    "FlextConfig",
    "FlextConstants",
    "FlextContainer",
    "FlextContext",
    "FlextCore",
    "FlextDecoratorsRuntime",
    "FlextDispatcher",
    "FlextExceptions",
    "FlextHandlers",
    "FlextLazyBootstrap",
    "FlextLazyExports",
    "FlextMixins",
    "FlextModels",
    "FlextProtocols",
    "FlextRegistry",
    "FlextResult",
    "FlextService",
    "FlextSettings",
    "FlextSettingsConfig",
    "FlextStrictYamlConfigSource",
    "FlextTypes",
    "FlextTypingNativeExport",
    "FlextUtilities",
    "FlextVersion",
    "PydanticBaseSettingsSource",
    "__author__",
    "__author_email__",
    "__description__",
    "__license__",
    "__title__",
    "__url__",
    "__version__",
    "__version_info__",
    "c",
    "config",
    "core",
    "d",
    "e",
    "h",
    "lazy",
    "lazy_invalidate",
    "m",
    "p",
    "r",
    "s",
    "settings",
    "t",
    "u",
    "x",
)

install_lazy_exports(
    __name__,
    globals(),
    {
        "FlextCli": ".cli",
        "FlextConfig": "._config",
        "FlextConstants": ".constants",
        "FlextContainer": ".container",
        "FlextContext": ".context",
        "FlextCore": ".api",
        "FlextDecoratorsRuntime": ".decorators",
        "FlextDispatcher": ".dispatcher",
        "FlextExceptions": ".exceptions",
        "FlextHandlers": ".handlers",
        "FlextLazy": ".lazy",
        "FlextLazyAttribute": ".flextlazy_attribute",
        "FlextLazyBootstrap": ".flextlazy_bootstrap",
        "FlextLazyExports": ".flextlazy_exports",
        "FlextLazyInstance": ".flextlazy_instance",
        "FlextLazyMember": ".flextlazy_member",
        "FlextLazyNamespaceMeta": ".flextlazy_namespace",
        "FlextMixins": ".mixins",
        "FlextModelMeta": ".flextlazy_namespace",
        "FlextModels": ".models",
        "FlextProtocols": ".protocols",
        "FlextRegistry": ".registry",
        "FlextResult": ".result",
        "FlextService": ".service",
        "FlextSettings": "._settings",
        "FlextSettingsConfig": ".settings_config",
        "FlextStrictYamlConfigSource": ".config_sources",
        "FlextTypes": ".typings",
        "FlextTypingNativeExport": ".flextlazy_native_export",
        "FlextUtilities": ".utilities",
        "FlextVersion": ".__version__",
        "PydanticBaseSettingsSource": "._settings",
        "__author__": ".__version__",
        "__author_email__": ".__version__",
        "__description__": ".__version__",
        "__license__": ".__version__",
        "__title__": ".__version__",
        "__url__": ".__version__",
        "__version_info__": ".__version__",
        "c": ".constants",
        "cleanup_submodule_namespace": ".lazy",
        "config": "._config",
        "core": ".api",
        "d": ".decorators",
        "defer_lazy_bases": ".lazy",
        "defer_lazy_instances": ".lazy",
        "e": ".exceptions",
        "h": ".handlers",
        "lazy": ".lazy",
        "lazy_getattr": ".lazy",
        "lazy_member": ".lazy",
        "lazy_namespace": ".lazy",
        "m": ".models",
        "merge_lazy_imports": ".lazy",
        "normalize_lazy_imports": ".lazy",
        "p": ".protocols",
        "r": ".result",
        "resolve_lazy_members": ".lazy",
        "s": ".service",
        "settings": "._settings",
        "t": ".typings",
        "u": ".utilities",
        "x": ".mixins",
    },
    public_exports=__all__,
)

if not TYPE_CHECKING:
    from flext_core.__version__ import __version__
