"""Pydantic and data model type guard implementations for Flext core.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import MutableSequence
from typing import TYPE_CHECKING

from pydantic import BaseModel as PydanticBaseModel

if TYPE_CHECKING:
    from typing import TypeIs

    from flext_core import p, t


class FlextUtilitiesGuardsTypeModel:
    """Pydantic and data model type guards."""

    @staticmethod
    def model_type(
        value: t.TypeHintSpecifier,
    ) -> TypeIs[t.ModelClass[t.BaseModelType]]:
        """Narrow a runtime value to a canonical Pydantic model class.

        Returns:
            The resulting ``TypeIs[t.ModelClass[t.BaseModelType]]``.

        """
        return isinstance(value, type) and issubclass(value, PydanticBaseModel)

    @staticmethod
    def pydantic_model(
        value: p.GuardInput | p.BaseModel | t.JsonValue | PydanticBaseModel | None,
    ) -> TypeIs[p.BaseModel]:
        """Narrow value to the canonical Pydantic model carrier.

        Accepts both ``m.BaseModel`` and
        ``m.RootModel`` subclasses — they share
        ``PydanticBaseModel`` as a common ancestor and both expose
        ``model_dump`` / ``model_validate``.

        Returns:
            The resulting ``TypeIs[mp.BaseModel]``.

        from pydantic import BaseModel as PydanticBaseModel

        """
        return (
            isinstance(value, PydanticBaseModel)
            and hasattr(value, "model_dump")
            and callable(value.model_dump)
        )


__all__: MutableSequence[str] = ["FlextUtilitiesGuardsTypeModel"]
