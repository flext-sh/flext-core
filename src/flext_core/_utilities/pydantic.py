"""Pydantic v2 runtime utilities and validators exported via FlextUtilities.

Field helpers, validators, type adapters, and JSON helpers.

Architecture: Abstraction boundary - utilities layer

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
from pathlib import Path

from pydantic import BaseModel, validate_call, with_config
from pydantic_core import from_json, to_json, to_jsonable_python

import flext_core
from flext_core import FlextTypingNativeExport, t
from flext_core._models import FlextModelsPydantic
from flext_core._utilities import (
    FlextUtilitiesTypingAdapterJson,
    FlextUtilitiesTypingAdapterScalars,
)


class FlextUtilitiesPydantic(
    FlextUtilitiesTypingAdapterJson,
    FlextUtilitiesTypingAdapterScalars,
    FlextModelsPydantic,
):
    """Runtime utilities: field helpers, validators, type adapters, JSON handlers.

    Extends the models pydantic part (same re-exports, one lineage): the
    facade collision law sees a single declaring root per pydantic name.

    **NEVER import pydantic directly outside flext-core/src/.**
    Use u.* / up.* instead.
    """

    # Re-exports inherited from FlextModelsPydantic (Field, SkipValidation,
    # AfterValidator, PlainValidator, WrapValidator, PlainSerializer,
    # computed_field, model_serializer, field_validator, model_validator,
    # type_adapter, empty):
    # single declaring root per pydantic name keeps the facade collision law
    # green; the u.field_validator/u.model_validator pass-throughs retired at
    # census zero (fleet, merges and the standalone consumer).

    validate_call = FlextTypingNativeExport(validate_call)
    with_config = FlextTypingNativeExport(with_config)

    from_json = FlextTypingNativeExport(from_json)
    to_json = FlextTypingNativeExport(to_json)
    to_jsonable_python = FlextTypingNativeExport(to_jsonable_python)

    @staticmethod
    def normalize_to_container(
        value: flext_core.p.GuardInput,
    ) -> t.JsonPayload:
        """Preserve model identity and use native JSON for supported data shapes.

        Returns:
            The original ordinary model or a validated runtime data value.

        Raises:
            TypeError: If the value has no supported container representation.

        """
        root_model = isinstance(
            value, (flext_core.m.ConfigMap, flext_core.m.Dict, flext_core.m.ObjectList)
        )
        if value is None:
            return None
        if isinstance(value, BaseModel) and not root_model:
            return value
        if isinstance(value, Path):
            return str(value)
        source = value
        if (
            root_model
            or isinstance(
                value,
                (*flext_core.c.PAYLOAD_LEAF_TYPES, Mapping, AbstractSet),
            )
            or (
                isinstance(value, Sequence)
                and not isinstance(value, flext_core.c.STR_BYTES_TYPES)
            )
        ):
            return FlextUtilitiesPydantic.normalize_to_json_value(source)
        message = flext_core.c.ERR_RUNTIME_CONTAINER_INVALID_TYPE.format(
            type_name=type(value).__name__,
        )
        raise TypeError(message)

    @staticmethod
    def _json_data[OutputT: t.JsonValue](
        value: flext_core.p.GuardInput | flext_core.p.ModelInput,
        adapter: t.ValueAdapter[OutputT],
    ) -> OutputT:
        if isinstance(value, flext_core.p.HasModelDump):
            return adapter.validate_python(value.model_dump(mode="json"), strict=True)
        payload = (
            flext_core.m.ConfigMap.model_validate(value).root
            if isinstance(value, Mapping)
            else value
        )
        return adapter.validate_python(to_jsonable_python(payload), strict=True)

    @staticmethod
    def normalize_to_json_value(
        value: flext_core.p.GuardInput | flext_core.p.ModelInput,
    ) -> t.JsonValue:
        """Serialize through the native SDK and validate the JSON value contract.

        Returns:
            A validated JSON scalar, object or array.

        """
        return FlextUtilitiesPydantic._json_data(
            value, FlextUtilitiesTypingAdapterJson.json_value_adapter()
        )

    @staticmethod
    def normalize_to_json_mapping(
        value: flext_core.p.GuardInput | flext_core.p.ModelInput,
    ) -> t.JsonMapping:
        """Serialize through the same SDK pipeline and require a JSON object.

        Returns:
            The validated JSON mapping.

        """
        return FlextUtilitiesPydantic._json_data(
            value, FlextUtilitiesTypingAdapterJson.json_dict_adapter()
        )

    @staticmethod
    def _normalize_metadata_input_mapping(
        value: flext_core.p.MetadataInput,
    ) -> t.JsonMapping | None:
        """Validate string-keyed metadata before serializing its values.

        Returns:
            The normalized mapping, or None for absent metadata.

        """
        if value is None:
            return None
        return FlextUtilitiesPydantic.normalize_to_json_mapping(value)

    @staticmethod
    def validate_metadata_model_input[ModelT: BaseModel](
        value: flext_core.p.MetadataInput,
        metadata_model: type[ModelT],
    ) -> ModelT:
        """Materialize the requested SDK model from validated metadata attributes.

        Returns:
            The original matching model or a validated metadata model.

        """
        if isinstance(value, metadata_model):
            return value
        attributes = FlextUtilitiesPydantic._normalize_metadata_input_mapping(value)
        return metadata_model.model_validate({
            flext_core.c.FIELD_ATTRIBUTES: {}
            if attributes is None
            else dict(attributes)
        })


__all__: tuple[str, ...] = ("FlextUtilitiesPydantic",)
