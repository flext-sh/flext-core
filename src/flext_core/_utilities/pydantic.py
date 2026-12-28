"""Pydantic validation and JSON conversion for the utilities facade.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence, Set as AbstractSet
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, validate_call, with_config
from pydantic_core import from_json, to_json, to_jsonable_python

from flext_core import FlextTypingNativeExport, t
from flext_core._constants import (
    FlextConstantsBase,
    FlextConstantsErrors,
    FlextConstantsMixins,
)
from flext_core._models import FlextModelsContainers, FlextModelsPydantic
from flext_core._protocols import FlextProtocolsResult
from flext_core._utilities import (
    FlextUtilitiesTypingAdapterJson,
    FlextUtilitiesTypingAdapterScalars,
)

if TYPE_CHECKING:
    from flext_core import p


class FlextUtilitiesPydantic(
    FlextUtilitiesTypingAdapterJson,
    FlextUtilitiesTypingAdapterScalars,
    FlextModelsPydantic,
):
    """Validate JSON with the same Pydantic contracts as the models facade."""

    validate_call = FlextTypingNativeExport(validate_call)
    with_config = FlextTypingNativeExport(with_config)

    from_json = FlextTypingNativeExport(from_json)
    to_json = FlextTypingNativeExport(to_json)
    to_jsonable_python = FlextTypingNativeExport(to_jsonable_python)

    @staticmethod
    def normalize_to_container(
        value: p.GuardInput,
    ) -> t.JsonPayload:
        """Preserve model identity and use native JSON for supported data shapes.

        Returns:
            The original ordinary model or a validated runtime data value.

        Raises:
            TypeError: If the value has no supported container representation.

        """
        root_model = isinstance(
            value,
            (
                FlextModelsContainers.ConfigMap,
                FlextModelsContainers.Dict,
                FlextModelsContainers.ObjectList,
            ),
        )
        if value is None:
            return None
        if isinstance(value, BaseModel) and not root_model:
            return value
        if isinstance(value, Path):
            return str(value)
        if (
            root_model
            or isinstance(
                value,
                (*FlextConstantsBase.PAYLOAD_LEAF_TYPES, Mapping, AbstractSet),
            )
            or (
                isinstance(value, Sequence)
                and not isinstance(value, FlextConstantsBase.STR_BYTES_TYPES)
            )
        ):
            return FlextUtilitiesPydantic.normalize_to_json_value(value)
        message = FlextConstantsErrors.ERR_RUNTIME_CONTAINER_INVALID_TYPE.format(
            type_name=type(value).__name__,
        )
        raise TypeError(message)

    @staticmethod
    def _json_data[OutputT: t.JsonValue](
        value: p.GuardInput | p.ModelInput,
        adapter: t.ValueAdapter[OutputT],
    ) -> OutputT:
        if isinstance(value, FlextProtocolsResult.HasModelDump):
            return adapter.validate_python(value.model_dump(mode="json"), strict=True)
        payload = (
            FlextModelsContainers.ConfigMap.model_validate(value).root
            if isinstance(value, Mapping)
            else value
        )
        return adapter.validate_python(to_jsonable_python(payload), strict=True)

    @staticmethod
    def normalize_to_json_value(
        value: p.GuardInput | p.ModelInput,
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
        value: p.GuardInput | p.ModelInput,
    ) -> t.JsonMapping:
        """Serialize through the same SDK pipeline and require a JSON object.

        Returns:
            The validated JSON mapping.

        """
        return FlextUtilitiesPydantic._json_data(
            value, FlextUtilitiesTypingAdapterJson.json_dict_adapter()
        )

    @staticmethod
    def validate_metadata_model_input[ModelT: BaseModel](
        value: p.MetadataInput,
        metadata_model: type[ModelT],
    ) -> ModelT:
        """Materialize the requested SDK model from validated metadata attributes.

        Returns:
            The original matching model or a validated metadata model.

        """
        if isinstance(value, metadata_model):
            return value
        attributes: t.JsonDict = (
            {}
            if value is None
            else dict(FlextUtilitiesPydantic.normalize_to_json_mapping(value))
        )
        return metadata_model.model_validate({
            FlextConstantsMixins.FIELD_ATTRIBUTES: attributes
        })


__all__: tuple[str, ...] = ("FlextUtilitiesPydantic",)
