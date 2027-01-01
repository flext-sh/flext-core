"""Domain helper utilities for entities, value objects, and aggregates.

The helpers consolidate common DDD checks so domain services and dispatcher
handlers can validate identity and immutability without duplicating boilerplate
logic.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import MutableSequence, Sequence
from typing import TYPE_CHECKING

from flext_core import c, t
from flext_core._models import (
    FlextModelsBase,
    FlextModelsContainers,
    FlextModelsDomainEvent,
)
from flext_core._utilities import FlextUtilitiesGuardsTypeCore

if TYPE_CHECKING:
    from collections.abc import Mapping


if TYPE_CHECKING:
    from flext_core import p


class FlextUtilitiesDomain:
    """Reusable DDD helpers for dispatcher-driven domain workflows."""

    @staticmethod
    def same_type(
        obj_a: t.JsonPayload | p.HasModelDump,
        obj_b: t.JsonPayload | p.HasModelDump,
    ) -> bool:
        """Exact-type identity comparison (no MRO traversal).

        Returns True only when both objects are the exact same concrete type.

        Returns:
            The resulting ``bool``.

        """
        return type(obj_a) is type(obj_b)

    @staticmethod
    def hash_value_object_by_value(
        obj: t.JsonPayload | p.HasModelDump,
    ) -> int:
        """Hash value object by all attributes. Falls back to repr hash.

        Returns:
            The resulting ``int``.

        """
        if isinstance(obj, c.PAYLOAD_LEAF_TYPES):
            return hash(obj)
        if isinstance(obj, FlextModelsBase.FrozenValueModel):
            return hash(obj)
        if isinstance(obj, FlextModelsBase.EnforcedModel):
            data = obj.model_dump()
            return hash(tuple(sorted((k, str(v)) for k, v in data.items())))
        if hasattr(obj, "__iter__"):
            return hash(repr(obj))
        try:
            obj_dict = vars(obj)
        except c.EXC_ATTR_TYPE:
            obj_dict = None
        if obj_dict is None:
            return hash(repr(obj))
        items: Sequence[tuple[str, t.JsonValue]] = [
            (
                k,
                v
                if isinstance(v, (str, int, float, bool, type(None)))
                else FlextUtilitiesGuardsTypeCore.type_name(v),
            )
            for k, v in sorted(obj_dict.items())
        ]
        return hash(tuple(items))

    @staticmethod
    def add_domain_event(
        entity: p.HasDomainEvents[FlextModelsDomainEvent.DomainEvent],
        event_type: str,
        data: p.ConfigMap | Mapping[str, t.JsonPayload | None] | None = None,
        aggregate_id: str | None = None,
    ) -> p.DomainEvent:
        """Create a domain event and append it to the entity's event buffer.

        Pass ``aggregate_id`` explicitly when the entity's stable identity
        differs from ``unique_id`` (e.g. a surrogate ``id`` field). Pydantic's
        ``BeforeValidator`` on ``DomainEvent.data`` handles all normalization.

        Returns:
            The resulting ``mde.DomainEvent``.

        """
        if data is None:
            normalized_data = FlextModelsContainers.ConfigMap(root={})
        elif isinstance(data, FlextModelsContainers.ConfigMap):
            normalized_data = data
        else:
            normalized_data = FlextModelsContainers.ConfigMap.model_validate(data)
        entry = FlextModelsDomainEvent.DomainEvent(
            event_type=event_type,
            aggregate_id=aggregate_id if aggregate_id is not None else entity.unique_id,
            data=normalized_data,
        )
        entity.domain_events.append(entry)
        return entry


__all__: MutableSequence[str] = ["FlextUtilitiesDomain"]
