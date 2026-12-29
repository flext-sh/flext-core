# AUTO-GENERATED FILE — Regenerate with: make check
"""Source-derived structural model contracts.

Copyright (c) 2026 FLEXT Team. All rights reserved.
src/flext_core/_protocols/entry
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import ItemsView, KeysView, Mapping, ValuesView
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from flext_core._protocols import FlextProtocolsBase

if TYPE_CHECKING:
    from flext_core import t


class FlextProtocolsEntry:
    """Own the structural contracts declared by its model source."""

    @runtime_checkable
    class AttributeRule(FlextProtocolsBase.FrozenModel, Protocol):
        """Structural data contract projected from the owning model."""

        @property
        def syntax(self) -> Literal["text", "number", "flag", "map", "json", "entry"]:
            """Type of the attribute value."""
            ...

        @property
        def required(self) -> bool:
            """Whether the attribute must be present after defaults."""
            ...

        @property
        def many(self) -> bool:
            """Whether a text attribute holds a sequence of strings."""
            ...

        @property
        def values(self) -> tuple[str, ...]:
            """Closed set of accepted text values."""
            ...

        @property
        def pattern(self) -> str | None:
            """Regular expression every text value must match."""
            ...

        @property
        def default(self) -> t.JsonValue:
            """Value applied when the attribute is absent."""
            ...

        @property
        def when(self) -> Mapping[str, tuple[str, ...]]:
            """Sibling attribute values under which this attribute exists."""
            ...

        @property
        def disjoint(self) -> tuple[str, ...]:
            """Sibling attributes whose keys cannot collide with this one."""
            ...

        @property
        def kind(self) -> str | None:
            """Kind of the nested entries of a syntax 'entry' attribute."""
            ...

    @runtime_checkable
    class Entry(FlextProtocolsBase.FrozenModel, Protocol):
        """Structural data contract projected from the owning model."""

        @property
        def attributes(
            self,
        ) -> Mapping[str, t.EntryAttributeValue[FlextProtocolsEntry.Entry]]:
            """Normalized attributes of the entry."""
            ...

        @property
        def id(self) -> str:
            """Stable identifier of the entry inside its kind."""
            ...

        @property
        def kind(self) -> str:
            """Declared kind of the entry."""
            ...

        @property
        def enabled(self) -> bool:
            """Whether the entry is active."""
            ...

        @property
        def rules(self) -> Mapping[str, FlextProtocolsEntry.AttributeRule]:
            """Schema rules of the kind that declared the entry."""
            ...

        def get(
            self, key: str, default: t.EntryAttributeValue | None = None
        ) -> t.EntryAttributeValue | None:
            """Return one attribute value or the default."""
            ...

        def has_attribute(self, key: str) -> bool:
            """Report whether one attribute exists."""
            ...

        def keys(self) -> KeysView[str]:
            """Return the attribute names."""
            ...

        def items(self) -> ItemsView[str, t.EntryAttributeValue]:
            """Return the attribute name-value pairs."""
            ...

        def values(self) -> ValuesView[t.EntryAttributeValue]:
            """Return the attribute values."""
            ...

        def text(self, key: str) -> str:
            """Read one single text attribute."""
            ...

        def texts(self, key: str) -> tuple[str, ...]:
            """Read one many-text attribute."""
            ...

        def number(self, key: str) -> float:
            """Read one number attribute."""
            ...

        def flag(self, key: str) -> bool:
            """Read one flag attribute."""
            ...

        def mapping(self, key: str) -> Mapping[str, str]:
            """Read one map attribute."""
            ...

        def payload(self, key: str) -> t.JsonValue:
            """Read one JSON attribute."""
            ...

        def entries(self, key: str) -> tuple[FlextProtocolsEntry.Entry, ...]:
            """Read one nested-entries attribute."""
            ...

    @runtime_checkable
    class EntryView(FlextProtocolsBase.FrozenModel, Protocol):
        """Structural data contract projected from the owning model."""

        @property
        def entry(self) -> FlextProtocolsEntry.Entry:
            """Entry read through the typed view."""
            ...

        @property
        def id(self) -> str:
            """The stable entry identifier."""
            ...

        @property
        def kind(self) -> str:
            """The declared kind name."""
            ...

        @property
        def enabled(self) -> bool:
            """Whether the entry is active."""
            ...

    @runtime_checkable
    class EntryCatalog(FlextProtocolsBase.FrozenModel, Protocol):
        """Structural data contract projected from the owning model."""

        @property
        def kinds(
            self,
        ) -> Mapping[str, Mapping[str, FlextProtocolsEntry.AttributeRule]]:
            """Schema of each declared kind: kind to attribute rules."""
            ...

        @property
        def entries_by_kind(
            self,
        ) -> Mapping[str, tuple[FlextProtocolsEntry.Entry, ...]]:
            """Validated entries grouped by kind."""
            ...

        def rules(self, kind: str) -> Mapping[str, FlextProtocolsEntry.AttributeRule]:
            """Return the schema rules of one kind."""
            ...

        def entries(self, kind: str) -> tuple[FlextProtocolsEntry.Entry, ...]:
            """Return every validated entry of one kind."""
            ...

        def entry(self, kind: str, entry_id: str) -> FlextProtocolsEntry.Entry:
            """Return one entry by kind and id."""
            ...


__all__: list[str] = [
    "FlextProtocolsEntry",
]
