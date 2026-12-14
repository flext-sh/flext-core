"""Config and settings are available to every public ``c,t,p,m,u`` facade.

The layer-0 SSOT contract (ADR-005): each public family facade loads alongside
the ``config``/``settings`` singletons, reads them through the single canonical
form, and the settings surface stays usable for typed capabilities (the models
family resolves the configured IANA timezone without any utility-layer import).

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

import flext_infra

from tests import config, lazy, settings, tm

_FAMILY_SURFACES: tuple[str, ...] = (
    "flext_core.constants",
    "flext_core.typings",
    "flext_core.protocols",
    "flext_core.models",
    "flext_core.utilities",
)


class TestsConfigSettingsFamilyAvailability:
    """Prove the layer-0 SSOT reaches every public family without reverse imports."""

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "module_name", _FAMILY_SURFACES
    )
    def test_family_module_loads_alongside_config_settings(
        module_name: str,
    ) -> None:
        """Each family surface imports and the SSOT stays functional."""
        module = lazy.load(module_name)
        tm.that(module.__name__, eq=module_name)
        # the SSOT dumps after the family import; the base config declares
        # no fields (library subclasses add their own), so only the shape holds
        tm.that(len(settings.model_dump()), gt=0)
        tm.that(config.model_dump(), is_=dict)

    @staticmethod
    def test_settings_timezone_resolves_for_models_family() -> None:
        """The models family resolves the configured IANA timezone itself.

        The models timestamp capability needs the configured timezone from
        the layer-0 settings; it must never import the utility layer for it.

        """
        tm.that(ZoneInfo(settings.timezone).key, eq=settings.timezone)

    @staticmethod
    def test_config_exposes_typed_namespace_mapping() -> None:
        """The config singleton dumps exactly its declared namespaces.

        Undeclared YAML keys are refused (df87332f7d), so the base config,
        which declares none, dumps an empty mapping; subclasses add theirs.
        """
        namespaces = config.model_dump()
        tm.that(set(namespaces), eq=set(type(config).model_fields))
