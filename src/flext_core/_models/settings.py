"""Settings patterns extracted from FlextModels.

This module contains the FlextModelsSettings class with all settings-related patterns
as nested classes. It should NOT be imported directly - use
FlextModels.Settings instead.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import MutableSequence, Sequence
from typing import TYPE_CHECKING, Annotated, ClassVar, Self

from pydantic import AliasChoices, ConfigDict, model_validator

from flext_core import FlextSettingsConfig, c, t
from flext_core._models import FlextModelsBase, FlextModelsPydantic
from flext_core._settings_directories import FlextSettingsDirectories

if TYPE_CHECKING:
    from warnings import deprecated


class FlextModelsSettings:
    """Settings pattern container class.

    This class acts as a namespace container for settings patterns.
    All nested classes are accessed via FlextModels.Settings.* in the main
    models.py.
    """

    # Settings types moved to the FlextSettingsConfig lazy entry. The one name
    # with runtime consumers keeps a marked pass-through until 2026-12-19
    # (one week, ADR-028 Decision 7 item 1); the census rewires every use.
    SettingsConfigDict: ClassVar[
        Annotated[
            type[FlextSettingsConfig.SettingsConfigDict],
            deprecated(
                "compat: m.SettingsConfigDict -> "
                "FlextSettingsConfig.SettingsConfigDict; "
                "fix: import FlextSettingsConfig from flext_core "
                "(removed 2026-12-19)",
            ),
        ]
    ] = FlextSettingsConfig.SettingsConfigDict

    AppDirectories = FlextSettingsDirectories.AppDirectories
    """Directories of one home, declared by their layer-zero settings owner."""

    class SettingsValue(FlextModelsBase.ImmutableValueModel):
        """Frozen settings branch model that preserves Pydantic env coercion."""

        model_config: ClassVar[ConfigDict] = ConfigDict(
            str_strip_whitespace=True,
            validate_default=True,
            validate_return=True,
        )

    class RetryConfiguration(
        FlextModelsBase.RetryConfigurationMixin,
    ):
        """Retry configuration with advanced validation."""

        max_retries: Annotated[
            t.PositiveInt,
            FlextModelsPydantic.Field(
                default=c.MAX_RETRY_ATTEMPTS,
                le=c.MAX_RETRY_ATTEMPTS,
                alias="max_attempts",
                validation_alias=AliasChoices("max_attempts", "max_retries"),
                serialization_alias="max_attempts",
                description="Maximum retry attempts from c (Constants default)",
            ),
        ] = c.MAX_RETRY_ATTEMPTS
        exponential_backoff: Annotated[
            bool,
            FlextModelsPydantic.Field(
                default=True,
                description=(
                    "Whether to use exponential backoff between retry attempts."
                ),
            ),
        ] = True
        backoff_multiplier: Annotated[
            t.BackoffMultiplier,
            FlextModelsPydantic.Field(
                default=c.DEFAULT_BACKOFF_MULTIPLIER,
                description="Backoff multiplier for exponential backoff",
            ),
        ] = c.DEFAULT_BACKOFF_MULTIPLIER
        retry_on_exceptions: Annotated[
            Sequence[type[BaseException]],
            FlextModelsPydantic.Field(description="Exception types to retry on"),
        ] = FlextModelsPydantic.Field(
            default=(),
            validate_default=True,
        )
        retry_on_status_codes: Annotated[
            Sequence[int],
            FlextModelsPydantic.Field(
                max_length=c.HTTP_STATUS_MIN,
                description="HTTP status codes to retry on",
            ),
        ] = FlextModelsPydantic.Field(
            default=(),
            validate_default=True,
        )

        @model_validator(mode="after")
        def validate_delay_consistency(self) -> Self:
            """Validate delay configuration consistency.

            Returns:
                The resulting ``Self``.

            Raises:
                ValueError: If ``self.max_delay_seconds < self.initial_delay_seconds``.

            """
            if self.max_delay_seconds < self.initial_delay_seconds:
                raise ValueError(c.ERR_MODEL_MAX_DELAY_LESS_THAN_INITIAL)
            return self


__all__: MutableSequence[str] = ["FlextModelsSettings"]
