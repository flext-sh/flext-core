# AUTO-GENERATED FILE — Regenerate with: make check
"""Settings helpers for parameter access and manipulation.

Only the helpers used by ``src/`` (any FLEXT project) are retained.  Dead
validators (URL scheme / trace-debug), log-level bootstraps, and the
``_try_get_*`` attribute-resolution ladders were removed after the
fire-test audit - callers that need narrowing must go through Pydantic
models directly.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import MutableSequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from datetime import tzinfo

    from flext_core import p


class _FlextUtilitiesSettingsEnvironment:
    """Calls to ``FlextUtilitiesSettingsEnvironment``."""

    @staticmethod
    def resolve_process_environment() -> Mapping[str, str]:
        """Resolve the inherited process environment as a plain string mapping.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._settings import FlextUtilitiesSettingsEnvironment

        part = FlextUtilitiesSettingsEnvironment
        return part.resolve_process_environment()


class _FlextUtilitiesSettingsRuntime:
    """Calls to ``FlextUtilitiesSettingsRuntime``."""

    @staticmethod
    def configured_timezone() -> tzinfo:
        """Resolve the configured IANA timezone.

        Returns:
            The result of the part.

        """
        from flext_core._utilities._settings import FlextUtilitiesSettingsRuntime

        part = FlextUtilitiesSettingsRuntime
        return part.configured_timezone()

    @staticmethod
    def settings_base() -> p.SettingsType:
        """Return the canonical settings class.

        The part documents the rest.

        """
        from flext_core._utilities._settings import FlextUtilitiesSettingsRuntime

        part = FlextUtilitiesSettingsRuntime
        return part.settings_base()


class FlextUtilitiesSettings(
    _FlextUtilitiesSettingsEnvironment, _FlextUtilitiesSettingsRuntime
):
    """Settings utilities for consumers."""


__all__: MutableSequence[str] = ["FlextUtilitiesSettings"]
