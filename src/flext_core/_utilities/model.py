"""Utilities module - FlextUtilitiesModel.

Extracted from flext_core for better modularity.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

from pydantic import TypeAdapter

import flext_core
from flext_core import _utilities, p, t
from flext_core._models import FlextModelsPydantic

if TYPE_CHECKING:
    from collections.abc import Mapping


class FlextUtilitiesModel:
    """Utilities for Pydantic model initialization."""

    @staticmethod
    def dump(
        model: p.BaseModel,
        options: p.ModelDumpOptions | None = None,
        **kwargs: t.JsonPayload,
    ) -> Mapping[str, t.JsonPayload]:
        """Unified Pydantic serialization with options.

        Generic replacement for: model.model_dump() with consistent return type.

        Args:
            model: Pydantic model instance to serialize.
            options: Optional Pydantic model_dump arguments within the settings model.
            **kwargs: Inline serialization options mapped to ModelDumpOptions;
                invalid options fail loudly instead of silently falling
                back to defaults.

        Returns:
            Dictionary representation of the model.

        """
        opts = _utilities.FlextUtilitiesArgs.parse_model(
            options.model_dump(exclude_none=True) if options is not None else kwargs,
            flext_core.m.ModelDumpOptions,
        ).unwrap()
        opts_dict = opts.model_dump(exclude_none=True)
        adapter = _utilities.FlextUtilitiesTypingAdapterJson.json_mapping_adapter()
        dumped: t.JsonMapping = adapter.validate_python(
            model.model_dump(mode="json", **opts_dict),
        )
        return dumped

    @staticmethod
    def settings_base() -> p.SettingsType:
        """Return the canonical ``FlextSettings`` class (layer zero, static).

        Returns:
            The resulting ``p.SettingsType``.

        """
        settings_cls: p.SettingsType = flext_core.FlextSettings
        return settings_cls

    @overload
    @staticmethod
    def validate_value[TValue](
        target: type[TValue],
        data: t.ValidationInput[p.BaseModel],
        *,
        from_json: bool = False,
        strict: bool | None = None,
    ) -> p.Result[TValue]: ...

    @overload
    @staticmethod
    def validate_value[TValue](
        target: t.ValueAdapter[TValue],
        data: t.ValidationInput[p.BaseModel],
        *,
        from_json: bool = False,
        strict: bool | None = None,
    ) -> p.Result[TValue]: ...

    @staticmethod
    def validate_value[TValue](
        target: t.ValueAdapter[TValue] | type[TValue],
        data: t.ValidationInput[p.BaseModel],
        *,
        from_json: bool = False,
        strict: bool | None = None,
    ) -> p.Result[TValue]:
        """Validate one value through a model class or TypeAdapter.

        Python inputs retain their native types until the target validates them.
        JSON inputs still require encoded text or bytes at the runtime boundary.

        Returns:
            The resulting ``p.Result[TValue]``.

        """
        try:
            adapter: t.ValueAdapter[TValue] = (
                target
                if isinstance(target, TypeAdapter)
                else FlextModelsPydantic.type_adapter(target)
            )
            if from_json:
                if not isinstance(data, flext_core.c.STR_BINARY_TYPES):
                    return flext_core.e.fail_validation(
                        "json_input",
                        error="JSON validation requires str or bytes input",
                    )
                return flext_core.r[TValue].ok(
                    adapter.validate_json(data, strict=strict)
                )
            return flext_core.r[TValue].ok(adapter.validate_python(data, strict=strict))
        except flext_core.c.EXC_ATTR_RUNTIME_VALIDATION as exc:
            return flext_core.e.fail_validation(error=exc)


__all__: list[str] = ["FlextUtilitiesModel"]
