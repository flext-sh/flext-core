"""Settings-backed operations for Core utilities.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from datetime import UTC
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from flext_core import FlextSettings

if TYPE_CHECKING:
    from datetime import tzinfo

    from flext_core import p


class FlextUtilitiesSettingsRuntime:
    """Resolve the operations that read the active settings."""

    @staticmethod
    def configured_timezone() -> tzinfo:
        """Resolve the configured IANA timezone.

        Returns:
            The timezone selected by the active settings.

        """
        name = FlextSettings.fetch_global().timezone
        return UTC if name.upper() == "UTC" else ZoneInfo(name)

    @staticmethod
    def settings_base() -> p.SettingsType:
        """Return the canonical settings class.

        Returns:
            The canonical settings type.

        """
        return FlextSettings


__all__: list[str] = ["FlextUtilitiesSettingsRuntime"]
