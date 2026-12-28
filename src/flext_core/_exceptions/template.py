"""Exception template rendering — render_template, render_error_template.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from flext_core import t
from flext_core._constants import (
    FlextConstantsErrors,
    FlextConstantsPydantic,
    FlextConstantsValidation,
)
from flext_core._models import FlextModelsContainers, FlextModelsPydantic
from flext_core._utilities import FlextUtilitiesPydantic

if TYPE_CHECKING:
    from flext_core import p


class FlextExceptionsTemplate:
    """Template rendering helpers for exception and result messages."""

    type TemplateValues = (
        Mapping[str, t.JsonPayload | None] | FlextModelsContainers.ConfigMap
    )

    @staticmethod
    def _template_values(
        params: p.BaseModel | None,
        values: FlextExceptionsTemplate.TemplateValues,
    ) -> p.ConfigMap:
        """Build template substitution values using params data and field metadata.

        Returns:
            The resulting ``m.ConfigMap``.

        """
        payload: t.JsonDict = (
            params.model_dump(mode="json", exclude_none=True)
            if params is not None
            else {}
        )
        if isinstance(params, FlextModelsPydantic.BaseModel):
            payload |= {
                f"{field_name}_description": field_help
                for field_name, field_info in type(params).model_fields.items()
                if isinstance(
                    (field_help := field_info.description or field_info.title),
                    str,
                )
                and field_help
            }
        payload |= {
            key: FlextUtilitiesPydantic.normalize_to_json_value(value)
            for key, value in values.items()
            if value is not None
        }
        return FlextModelsContainers.ConfigMap.model_validate(payload)

    @staticmethod
    def render_template(
        template: str,
        *,
        params: p.BaseModel | None = None,
        **values: t.JsonPayload | None,
    ) -> str:
        """Render a message template from params + explicit values.

        Fail-fast: raises ValueError when any placeholder value is missing.

        Returns:
            The resulting ``str``.

        Raises:
            ValueError: If a ``KeyError`` is caught.

        """
        payload = FlextExceptionsTemplate._template_values(params, values)
        try:
            return template.format_map(dict(payload))
        except KeyError as exc:
            message = FlextConstantsErrors.ERR_TEMPLATE_MISSING_VALUE.format(
                key=str(exc).strip("'"), template=template
            )
            raise ValueError(message) from exc

    @staticmethod
    def validation_issues(error: t.ValidationError) -> list[t.JsonDict]:
        """List each location and rule that rejected the input, without the input.

        The message of a few native rules quotes the input, such as the received
        tag of a union, so those rules are named instead. The text of a custom
        validator is kept.

        Returns:
            One ``loc``, ``type`` and ``msg`` mapping per rejected location.

        """
        quotes_input = FlextConstantsValidation.VALIDATION_RULES_QUOTING_INPUT
        return [
            {
                "loc": ".".join(map(str, issue["loc"])),
                "type": issue["type"],
                "msg": issue["type"] if issue["type"] in quotes_input else issue["msg"],
            }
            for issue in error.errors(
                include_url=False, include_context=False, include_input=False
            )
        ]

    @staticmethod
    def error_text(error: BaseException | str) -> str:
        """Render an exception for a message, a payload or a log field.

        ``str`` of a validation error repeats the rejected input, which may be a
        credential, so its locations and rules are rendered instead.

        Returns:
            The text of the exception, without the input of a validation error.

        """
        if not isinstance(error, FlextConstantsPydantic.ValidationError):
            return str(error)
        return "; ".join(
            f"{issue['loc'] or error.title}: {issue['msg']}"
            for issue in FlextExceptionsTemplate.validation_issues(error)
        )

    @staticmethod
    def result_error_data(
        params: p.BaseModel | None,
        **values: t.JsonPayload | None,
    ) -> p.ConfigMap | None:
        """Build canonical error_data payload from params and explicit values.

        Returns:
            The resulting ``m.ConfigMap | None``.

        """
        payload = FlextExceptionsTemplate._template_values(params, values)
        return payload or None


__all__: list[str] = ["FlextExceptionsTemplate"]
