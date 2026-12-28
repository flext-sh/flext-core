"""Report when pydantic-settings loads around the settings lazy entry.

Runs in a fresh interpreter: the root import alone must load neither the
``FlextSettingsConfig`` owner nor ``pydantic_settings``; the first access to
``FlextSettingsConfig`` loads both.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys

from flext_core import r

owner = "flext_core.settings_config"
sys.stdout.write(f"{'pydantic_settings' in sys.modules} {owner in sys.modules}\n")

result = r[int].ok(1)
sys.stdout.write(
    f"{result.value} {'flext_core.config_sources' in sys.modules} "
    f"{'pydantic_settings' in sys.modules} {'flext_core.constants' in sys.modules}\n"
)

from flext_core import m

sys.stdout.write(f"{bool(m.StrictModel)} {'pydantic_settings' in sys.modules}\n")

from flext_core._utilities import FlextUtilitiesConfig

yaml_value = FlextUtilitiesConfig.Yaml.unique_key_load("probe: 1")
sys.stdout.write(f"{yaml_value == {'probe': 1}} {'pydantic_settings' in sys.modules}\n")

from flext_core import u

sys.stdout.write(f"{u.Yaml.unique_key_load('probe: 1') == {'probe': 1}} ")
sys.stdout.write(f"{'pydantic_settings' in sys.modules}\n")

from flext_core import FlextSettingsConfig

sys.stdout.write(
    f"{'pydantic_settings' in sys.modules} {owner in sys.modules} "
    f"{FlextSettingsConfig.__name__}\n"
)

from flext_core import FlextSettings

sys.stdout.write(f"{u.settings_base() is FlextSettings} ")
sys.stdout.write(f"{u.now().tzinfo == u.configured_timezone()}\n")
