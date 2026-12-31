"""Declarative entries: one Entry model, a YAML schema per kind, typed reading.

ADR-043 defines the contract. A collection of same-type items declared in
configuration is normalized, defaulted and validated once at load by
``EntryCatalog`` against the schema of its kind. Services read entries through
the typed readers of ``Entry`` (the ``p.Entry`` protocol) or through a typed
``EntryView`` declared by the consumer, with keys from a ``StrEnum`` in the
consuming package's ``c`` family.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import re
from collections.abc import ItemsView, KeysView, Mapping, ValuesView
from typing import ClassVar, Literal, Self, cast

from pydantic import ValidationError

from flext_core import p, t
from flext_core._models import FlextModelsBase, FlextModelsPydantic

_KINDS_KEY = "kinds"
_ENTRIES_BY_KIND_KEY = "entries_by_kind"
_RESERVED_KEYS = frozenset({"id", "kind", "enabled"})
_SCHEMA_KEYS = frozenset({
    "syntax",
    "required",
    "many",
    "values",
    "pattern",
    "default",
    "when",
    "disjoint",
    "kind",
})
_KIND_NAME = re.compile(r"^[a-z][a-z0-9-]*$")
_ATTRIBUTE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


def _reattach_rules(
    entry: FlextModelsEntry.Entry,
    kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
) -> FlextModelsEntry.Entry:
    """Return ``entry`` with its empty rules replaced from ``kinds``.

    Nested entries live inside ``entry`` attributes of the ``entry`` syntax
    and lose their rules to the same dump exclusion; the declared kind of
    every nested entry names its schema in ``kinds``.

    Returns:
        The entry with its own and every nested entry's rules restored.

    """
    rules = dict(kinds.get(entry.kind, {}))
    attributes: dict[str, t.EntryAttributeValue[FlextModelsEntry.Entry]] = {}
    nested_changed = False
    for key, value in entry.attributes.items():
        if (
            isinstance(value, tuple)
            and value
            and isinstance(value[0], FlextModelsEntry.Entry)
        ):
            rebuilt: tuple[FlextModelsEntry.Entry, ...] = tuple(
                _reattach_rules(item, kinds)
                for item in value
                if isinstance(item, FlextModelsEntry.Entry)
            )
            nested_changed = nested_changed or rebuilt != value
            attributes[key] = rebuilt
        else:
            attributes[key] = value
    update: dict[str, object] = {}
    if not entry.rules:
        update["rules"] = rules
    if nested_changed:
        update["attributes"] = attributes
    return entry.model_copy(update=update) if update else entry


def _describe(value: object) -> str:
    """Describe one input value for a schema refusal message.

    Returns:
        A short description such as ``text 'many'``, ``number 12`` or ``list``.

    """
    if isinstance(value, str):
        return f"text {value!r}"
    if isinstance(value, bool):
        return f"flag {str(value).lower()}"
    if isinstance(value, (int, float)):
        return f"number {value}"
    if isinstance(value, Mapping):
        return "map"
    if isinstance(value, (list, tuple)):
        return "list"
    return type(value).__name__


class FlextModelsEntry:
    """Declarative entries: one Entry model, a YAML schema per kind, typed reading."""

    class AttributeRule(FlextModelsBase.FrozenModel):
        """Declaration of one attribute of one kind (ADR-043 Decision 3)."""

        model_config: ClassVar[t.ConfigDict] = FlextModelsPydantic.ConfigDict(
            str_strip_whitespace=False,
        )

        syntax: Literal["text", "number", "flag", "map", "json", "entry"] = (
            FlextModelsPydantic.Field(
                default="text",
                description="Type of the attribute value.",
            )
        )
        required: bool = FlextModelsPydantic.Field(
            default=False,
            description="Whether the attribute must be present after defaults.",
        )
        many: bool = FlextModelsPydantic.Field(
            default=False,
            description="Whether a text attribute holds a sequence of strings.",
        )
        values: tuple[str, ...] = FlextModelsPydantic.Field(
            default=(),
            description="Closed set of accepted text values.",
        )
        pattern: str | None = FlextModelsPydantic.Field(
            default=None,
            description="Regular expression every text value must match.",
        )
        default: t.JsonValue = FlextModelsPydantic.Field(
            default=None,
            description="Value applied when the attribute is absent.",
        )
        when: Mapping[str, tuple[str, ...]] = FlextModelsPydantic.Field(
            default_factory=dict,
            description="Sibling attribute values under which this attribute exists.",
        )
        disjoint: tuple[str, ...] = FlextModelsPydantic.Field(
            default=(),
            description="Sibling attributes whose keys cannot collide with this one.",
        )
        kind: str | None = FlextModelsPydantic.Field(
            default=None,
            description="Kind of the nested entries of a syntax 'entry' attribute.",
        )

    class AttributeMap[ValueT = object]:
        """Common read interface over the attributes of one entry (ADR-043)."""

        attributes: Mapping[str, ValueT]

        def get(self, key: str, default: ValueT | None = None) -> ValueT | None:
            """Return one attribute value or the default.

            Args:
                key: Attribute name.
                default: Value returned when the attribute is absent.

            Returns:
                The stored value, or ``default`` when ``key`` is absent.

            """
            return self.attributes.get(key, default)

        def has_attribute(self, key: str) -> bool:
            """Report whether one attribute exists.

            Args:
                key: Attribute name.

            Returns:
                Whether ``key`` is present.

            """
            return key in self.attributes

        def keys(self) -> KeysView[str]:
            """Return the attribute names.

            Returns:
                The attribute-name view.

            """
            return self.attributes.keys()

        def items(self) -> ItemsView[str, ValueT]:
            """Return the attribute name-value pairs.

            Returns:
                The attribute items view.

            """
            return self.attributes.items()

        def values(self) -> ValuesView[ValueT]:
            """Return the attribute values.

            Returns:
                The attribute values view.

            """
            return self.attributes.values()

    class Entry(FlextModelsBase.FrozenModel, AttributeMap[t.EntryAttributeValue]):
        """One declarative entry: identity, attributes and typed readers.

        Readers are named after the schema syntax and return concrete types:
        ``text(key)``, ``texts(key)``, ``number(key)``, ``flag(key)``,
        ``mapping(key)``, ``payload(key)`` and ``entries(key)``.
        """

        model_config: ClassVar[t.ConfigDict] = FlextModelsPydantic.ConfigDict(
            str_strip_whitespace=False,
        )

        id: str = FlextModelsPydantic.Field(
            min_length=1,
            description="Stable identifier of the entry inside its kind.",
        )
        kind: str = FlextModelsPydantic.Field(
            min_length=1,
            description="Declared kind of the entry.",
        )
        enabled: bool = FlextModelsPydantic.Field(
            default=True,
            description="Whether the entry is active.",
        )
        attributes: Mapping[str, t.EntryAttributeValue[FlextModelsEntry.Entry]] = (
            FlextModelsPydantic.Field(
                default_factory=dict,
                description="Normalized attributes of the entry.",
            )
        )
        rules: Mapping[str, FlextModelsEntry.AttributeRule] = FlextModelsPydantic.Field(
            default_factory=dict,
            exclude=True,
            description="Schema rules of the kind that declared the entry.",
        )

        def _rule(self, key: str) -> FlextModelsEntry.AttributeRule:
            """Return the declared rule of one attribute.

            Args:
                key: Attribute name.

            Returns:
                The declared attribute rule.

            Raises:
                KeyError: If the kind does not declare the attribute.

            """
            rule = self.rules.get(key)
            if rule is None:
                msg = f"{self.kind} '{self.id}': unknown attribute {key!r}"
                raise KeyError(msg)
            return rule

        def _stored(self, key: str) -> t.EntryAttributeValue[FlextModelsEntry.Entry]:
            """Return the stored value of one declared attribute.

            Args:
                key: Attribute name.

            Returns:
                The stored normalized value.

            Raises:
                KeyError: If the attribute has no value.

            """
            value = self.attributes.get(key)
            if value is None:
                msg = f"{self.kind} '{self.id}': attribute {key!r} is absent"
                raise KeyError(msg)
            return value

        def _expect(
            self,
            key: str,
            syntax: str,
            *,
            many: bool = False,
        ) -> FlextModelsEntry.AttributeRule:
            """Require one attribute to be declared with the expected shape.

            Args:
                key: Attribute name.
                syntax: Expected schema syntax.
                many: Whether the reader expects a many-text attribute.

            Returns:
                The declared attribute rule.

            Raises:
                TypeError: If the attribute is declared with another syntax.

            """
            rule = self._rule(key)
            declared = f"{rule.syntax} with many" if rule.many else rule.syntax
            reader = (
                "texts"
                if syntax == "text" and many
                else "payload"
                if syntax == "json"
                else syntax
            )
            if rule.syntax != syntax or (syntax == "text" and rule.many != many):
                msg = (
                    f"{self.kind} '{self.id}': attribute {key!r} is declared as "
                    f"{declared}; {reader}() expects {syntax}"
                )
                raise TypeError(msg)
            return rule

        def text(self, key: str) -> str:
            """Read one single text attribute.

            Args:
                key: Attribute name.

            Returns:
                The text value.

            Raises:
                TypeError: If the attribute is not declared as single text.

            """
            self._expect(key, "text")
            stored = self._stored(key)
            if not isinstance(stored, str):
                msg = f"{self.kind} '{self.id}': attribute {key!r} is not text"
                raise TypeError(msg)
            return stored

        def texts(self, key: str) -> tuple[str, ...]:
            """Read one many-text attribute.

            Args:
                key: Attribute name.

            Returns:
                The tuple of text values.

            Raises:
                TypeError: If the attribute is not declared as many text.

            """
            self._expect(key, "text", many=True)
            stored = self._stored(key)
            if not isinstance(stored, tuple) or not all(
                isinstance(item, str) for item in stored
            ):
                msg = f"{self.kind} '{self.id}': attribute {key!r} is not a text list"
                raise TypeError(msg)
            return tuple(item for item in stored if isinstance(item, str))

        def number(self, key: str) -> float:
            """Read one number attribute.

            Args:
                key: Attribute name.

            Returns:
                The number value.

            Raises:
                TypeError: If the attribute is not declared as a number.

            """
            self._expect(key, "number")
            stored = self._stored(key)
            if isinstance(stored, bool) or not isinstance(stored, (int, float)):
                msg = f"{self.kind} '{self.id}': attribute {key!r} is not a number"
                raise TypeError(msg)
            return float(stored)

        def flag(self, key: str) -> bool:
            """Read one flag attribute.

            Args:
                key: Attribute name.

            Returns:
                The flag value.

            Raises:
                TypeError: If the attribute is not declared as a flag.

            """
            self._expect(key, "flag")
            stored = self._stored(key)
            if not isinstance(stored, bool):
                msg = f"{self.kind} '{self.id}': attribute {key!r} is not a flag"
                raise TypeError(msg)
            return stored

        def mapping(self, key: str) -> Mapping[str, str]:
            """Read one map attribute.

            Args:
                key: Attribute name.

            Returns:
                The mapping of text values.

            Raises:
                TypeError: If the attribute is not declared as a map.

            """
            self._expect(key, "map")
            stored = self._stored(key)
            if not isinstance(stored, Mapping):
                msg = f"{self.kind} '{self.id}': attribute {key!r} is not a map"
                raise TypeError(msg)
            normalized: dict[str, str] = {}
            for item_key, item_value in stored.items():
                if not isinstance(item_key, str) or not isinstance(item_value, str):
                    msg = f"{self.kind} '{self.id}': attribute {key!r} is not a map"
                    raise TypeError(msg)
                normalized[item_key] = item_value
            return normalized

        def payload(self, key: str) -> t.JsonValue:
            """Read one JSON attribute.

            Args:
                key: Attribute name.

            Returns:
                The stored JSON value.

            Raises:
                TypeError: If the attribute is not declared as json.

            """
            self._expect(key, "json")
            stored = self._stored(key)
            if isinstance(stored, tuple):
                msg = f"{self.kind} '{self.id}': attribute {key!r} is not a JSON value"
                raise TypeError(msg)
            return cast("t.JsonValue", stored)

        def entries(self, key: str) -> tuple[p.Entry, ...]:
            """Read one nested-entries attribute.

            Args:
                key: Attribute name.

            Returns:
                The nested entries.

            Raises:
                TypeError: If the attribute is not declared as nested entries.

            """
            self._expect(key, "entry")
            stored = self._stored(key)
            if not isinstance(stored, tuple):
                msg = (
                    f"{self.kind} '{self.id}': attribute {key!r} is not a list "
                    "of entries"
                )
                raise TypeError(msg)
            result: list[p.Entry] = []
            for item in stored:
                if not isinstance(item, FlextModelsEntry.Entry):
                    msg = (
                        f"{self.kind} '{self.id}': attribute {key!r} is not a list "
                        "of entries"
                    )
                    raise TypeError(msg)
                result.append(item)
            return tuple(result)

    class EntryView(FlextModelsBase.FrozenModel):
        """Typed read base over one declarative entry (ADR-043 Decision 4)."""

        entry: t.Port[p.Entry] = FlextModelsPydantic.Field(
            exclude=True,
            description="Entry read through the typed view.",
        )

        @property
        def id(self) -> str:
            """The stable entry identifier.

            Returns:
                The stable entry id.

            """
            return self.entry.id

        @property
        def kind(self) -> str:
            """The declared kind name.

            Returns:
                The declared kind name.

            """
            return self.entry.kind

        @property
        def enabled(self) -> bool:
            """Whether the entry is active.

            Returns:
                The enabled flag.

            """
            return self.entry.enabled

    class EntryCatalog(FlextModelsBase.FrozenModel):
        """Declared kinds and validated entries of one domain (ADR-043)."""

        kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]] = (
            FlextModelsPydantic.Field(
                default_factory=dict,
                description="Schema of each declared kind: kind to attribute rules.",
            )
        )
        entries_by_kind: Mapping[str, tuple[FlextModelsEntry.Entry, ...]] = (
            FlextModelsPydantic.Field(
                default_factory=dict,
                description="Validated entries grouped by kind.",
            )
        )

        @FlextModelsPydantic.model_validator(mode="after")
        def _rules_of_kind(self) -> Self:
            """Reattach the kind schema to entries rebuilt from a dump.

            ``Entry`` excludes its rules from the dump, so a catalog dump
            revalidated through ``model_validate`` carries entries with no
            rules and every reader would raise ``KeyError``. Rules belong to
            the kind, so the declared schema of the entry's kind wins; nested
            entries of ``syntax: entry`` attributes lose them the same way.

            Returns:
                The catalog whose entries carry their kind's declared rules.

            """
            if not self.entries_by_kind:
                return self
            entries: dict[str, tuple[FlextModelsEntry.Entry, ...]] = {}
            changed = False
            for kind, items in self.entries_by_kind.items():
                rebuilt = tuple(_reattach_rules(item, self.kinds) for item in items)
                if rebuilt != items:
                    changed = True
                entries[kind] = rebuilt
            if not changed:
                return self
            return self.__class__(
                kinds=dict(self.kinds),
                entries_by_kind=entries,
            )

        @classmethod
        def from_document(cls, document: Mapping[str, t.JsonValue]) -> Self:
            """Normalize, default and validate one domain document once.

            Args:
                document: One domain mapping: ``kinds`` plus one collection per
                    kind, named by the plural of the kind; the model-dump
                    shape (``kinds`` plus ``entries_by_kind``) is accepted
                    too, so a dumped catalog documents back unchanged.

            Returns:
                The validated catalog.

            Raises:
                TypeError: If the document or one of its sections has the wrong shape.
                ValueError: If the schema or any entry is invalid.

            """
            if not isinstance(document, Mapping):
                msg = "entry document must be a mapping"
                raise TypeError(msg)
            raw_kinds = document.get(_KINDS_KEY)
            if not isinstance(raw_kinds, Mapping) or not raw_kinds:
                msg = "entry document must declare a non-empty 'kinds' mapping"
                raise ValueError(msg)
            kinds = cls._parse_kinds(raw_kinds)
            cls._check_kind_references(kinds)
            if _ENTRIES_BY_KIND_KEY in document:
                document = cls._document_from_dump(document, kinds)
            entries = cls._parse_entries(document, kinds)
            return cls(kinds=kinds, entries_by_kind=entries)

        def rules(self, kind: str) -> Mapping[str, FlextModelsEntry.AttributeRule]:
            """Return the schema rules of one kind.

            Args:
                kind: Declared kind name.

            Returns:
                The attribute rules of the kind.

            Raises:
                KeyError: If the kind is not declared.

            """
            declared = self.kinds.get(kind)
            if declared is None:
                known = ", ".join(sorted(self.kinds))
                msg = f"unknown kind {kind!r}; declared: {known}"
                raise KeyError(msg)
            return declared

        def entries(self, kind: str) -> tuple[p.Entry, ...]:
            """Return every validated entry of one kind.

            Args:
                kind: Declared kind name.

            Returns:
                The entries of the kind in document order.

            """
            self.rules(kind)
            return tuple(self.entries_by_kind.get(kind, ()))

        def entry(self, kind: str, entry_id: str) -> p.Entry:
            """Return one entry by kind and id.

            Args:
                kind: Declared kind name.
                entry_id: Entry identifier.

            Returns:
                The entry with that id.

            Raises:
                KeyError: If the kind or the entry is unknown.

            """
            self.rules(kind)
            items = self.entries_by_kind.get(kind, ())
            for candidate in items:
                if candidate.id == entry_id:
                    return candidate
            known = ", ".join(sorted(item.id for item in items))
            msg = f"{kind}: unknown entry {entry_id!r}; known: {known}"
            raise KeyError(msg)

        @classmethod
        def _parse_kinds(
            cls,
            raw_kinds: Mapping[str, t.JsonValue],
        ) -> dict[str, dict[str, FlextModelsEntry.AttributeRule]]:
            """Parse the ``kinds`` mapping into validated attribute rules.

            Args:
                raw_kinds: The declared ``kinds`` mapping.

            Returns:
                The attribute rules of each declared kind.

            Raises:
                TypeError: If a kind or attribute declaration has the wrong shape.

            """
            kinds: dict[str, dict[str, FlextModelsEntry.AttributeRule]] = {}
            for raw_kind, raw_attributes in raw_kinds.items():
                cls._check_kind_name(raw_kind)
                if not isinstance(raw_attributes, Mapping):
                    msg = f"kind '{raw_kind}': attributes must be a mapping"
                    raise TypeError(msg)
                rules: dict[str, FlextModelsEntry.AttributeRule] = {}
                for raw_name, raw_rule in raw_attributes.items():
                    name = cls._parse_attribute_name(raw_kind, raw_name)
                    rules[name] = cls._parse_rule(raw_kind, name, raw_rule)
                kinds[raw_kind] = rules
            return kinds

        @staticmethod
        def _check_kind_name(raw_kind: object) -> None:
            """Validate one kind name.

            Args:
                raw_kind: Declared kind name.

            Raises:
                TypeError: If the kind name is not text.
                ValueError: If the kind name is invalid or reserved.

            """
            if not isinstance(raw_kind, str):
                msg = f"invalid kind name {raw_kind!r}; expected text"
                raise TypeError(msg)
            if _KIND_NAME.fullmatch(raw_kind) is None:
                msg = f"invalid kind name {raw_kind!r}; expected lowercase text"
                raise ValueError(msg)
            if raw_kind in _RESERVED_KEYS or raw_kind == _KINDS_KEY:
                msg = f"kind {raw_kind!r} is reserved"
                raise ValueError(msg)

        @staticmethod
        def _parse_attribute_name(kind: str, raw_name: object) -> str:
            """Validate one attribute name.

            Args:
                kind: Kind that declares the attribute.
                raw_name: Declared attribute name.

            Returns:
                The validated attribute name.

            Raises:
                TypeError: If the attribute name is not text.
                ValueError: If the name is invalid or reserved.

            """
            if not isinstance(raw_name, str):
                msg = (
                    f"kind '{kind}': invalid attribute name {raw_name!r}; expected text"
                )
                raise TypeError(msg)
            if _ATTRIBUTE_NAME.fullmatch(raw_name) is None:
                msg = (
                    f"kind '{kind}': invalid attribute name {raw_name!r}; "
                    "expected lowercase snake_case text"
                )
                raise ValueError(msg)
            if raw_name in _RESERVED_KEYS:
                msg = f"kind '{kind}': {raw_name!r} is a reserved entry key"
                raise ValueError(msg)
            return raw_name

        @classmethod
        def _parse_rule(
            cls,
            kind: str,
            name: str,
            raw_rule: object,
        ) -> FlextModelsEntry.AttributeRule:
            """Parse and check the schema rule of one attribute.

            Args:
                kind: Kind that declares the attribute.
                name: Attribute name.
                raw_rule: Declared rule mapping.

            Returns:
                The validated attribute rule.

            Raises:
                TypeError: If the rule definition is not a mapping.
                ValueError: If the rule is invalid.

            """
            if not isinstance(raw_rule, Mapping):
                msg = f"kind '{kind}': attribute {name!r} definition must be a mapping"
                raise TypeError(msg)
            unknown = sorted(str(key) for key in set(raw_rule) - _SCHEMA_KEYS)
            if unknown:
                msg = (
                    f"kind '{kind}': attribute {name!r} has unknown schema key "
                    f"{unknown[0]!r}"
                )
                raise ValueError(msg)
            try:
                rule = FlextModelsEntry.AttributeRule.model_validate(
                    dict(raw_rule),
                    strict=False,
                )
            except ValidationError as exc:
                msg = f"kind '{kind}': attribute {name!r} is invalid: {exc}"
                raise ValueError(msg) from exc
            cls._check_rule(kind, name, rule)
            return rule

        @classmethod
        def _check_rule(
            cls,
            kind: str,
            name: str,
            rule: FlextModelsEntry.AttributeRule,
        ) -> None:
            """Check the schema bindings of one attribute rule.

            Args:
                kind: Kind that declares the attribute.
                name: Attribute name.
                rule: Validated attribute rule.

            """
            cls._check_text_options(kind, name, rule)
            cls._check_entry_options(kind, name, rule)
            cls._check_disjoint_option(kind, name, rule)
            if rule.default is not None:
                cls._normalize_value(
                    rule,
                    rule.default,
                    f"kind '{kind}': attribute {name!r} default",
                )

        @staticmethod
        def _check_text_options(
            kind: str,
            name: str,
            rule: FlextModelsEntry.AttributeRule,
        ) -> None:
            """Check the options that only apply to text attributes.

            Args:
                kind: Kind that declares the attribute.
                name: Attribute name.
                rule: Validated attribute rule.

            Raises:
                ValueError: If a text-only option is used with another syntax.

            """
            if rule.many and rule.syntax != "text":
                msg = (
                    f"kind '{kind}': attribute {name!r} uses 'many' with syntax "
                    f"{rule.syntax!r}; 'many' requires 'text'"
                )
                raise ValueError(msg)
            if rule.values and rule.syntax != "text":
                msg = (
                    f"kind '{kind}': attribute {name!r} uses 'values' with syntax "
                    f"{rule.syntax!r}; 'values' requires 'text'"
                )
                raise ValueError(msg)
            if rule.pattern is None:
                return
            if rule.syntax != "text":
                msg = (
                    f"kind '{kind}': attribute {name!r} uses 'pattern' with syntax "
                    f"{rule.syntax!r}; 'pattern' requires 'text'"
                )
                raise ValueError(msg)
            try:
                re.compile(rule.pattern)
            except re.error as exc:
                msg = (
                    f"kind '{kind}': attribute {name!r} has an invalid pattern "
                    f"{rule.pattern!r}: {exc}"
                )
                raise ValueError(msg) from exc

        @staticmethod
        def _check_entry_options(
            kind: str,
            name: str,
            rule: FlextModelsEntry.AttributeRule,
        ) -> None:
            """Check the ``kind`` and ``default`` options of entry attributes.

            Args:
                kind: Kind that declares the attribute.
                name: Attribute name.
                rule: Validated attribute rule.

            Raises:
                ValueError: If the entry options are inconsistent.

            """
            if rule.syntax == "entry":
                if rule.kind is None:
                    msg = (
                        f"kind '{kind}': attribute {name!r} uses syntax 'entry' "
                        "without 'kind'"
                    )
                    raise ValueError(msg)
                if rule.default is not None:
                    msg = (
                        f"kind '{kind}': attribute {name!r} cannot declare 'default' "
                        "with syntax 'entry'"
                    )
                    raise ValueError(msg)
                return
            if rule.kind is not None:
                msg = (
                    f"kind '{kind}': attribute {name!r} sets 'kind' with syntax "
                    f"{rule.syntax!r}; 'kind' requires 'entry'"
                )
                raise ValueError(msg)

        @staticmethod
        def _check_disjoint_option(
            kind: str,
            name: str,
            rule: FlextModelsEntry.AttributeRule,
        ) -> None:
            """Check the ``disjoint`` option of one attribute rule.

            Args:
                kind: Kind that declares the attribute.
                name: Attribute name.
                rule: Validated attribute rule.

            Raises:
                ValueError: If ``disjoint`` is used with another syntax.

            """
            if rule.disjoint and rule.syntax not in {"map", "entry"}:
                msg = (
                    f"kind '{kind}': attribute {name!r} uses 'disjoint' with syntax "
                    f"{rule.syntax!r}; 'disjoint' requires 'map' or 'entry'"
                )
                raise ValueError(msg)

        @classmethod
        def _check_kind_references(
            cls,
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> None:
            """Validate references between kinds and sibling attributes.

            Args:
                kinds: Parsed rules of every kind.

            """
            for kind, rules in kinds.items():
                for name, rule in rules.items():
                    cls._check_rule_references(kind, name, rule, rules, kinds)

        @staticmethod
        def _check_rule_references(
            kind: str,
            name: str,
            rule: FlextModelsEntry.AttributeRule,
            rules: Mapping[str, FlextModelsEntry.AttributeRule],
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> None:
            """Validate the kind and sibling references of one attribute rule.

            Args:
                kind: Kind that declares the attribute.
                name: Attribute name.
                rule: Attribute rule.
                rules: Rules of the declaring kind.
                kinds: Rules of every declared kind.

            Raises:
                ValueError: If a reference is unknown or has the wrong syntax.

            """
            if (
                rule.syntax == "entry"
                and rule.kind is not None
                and rule.kind not in kinds
            ):
                msg = (
                    f"kind '{kind}': attribute {name!r} references unknown kind "
                    f"{rule.kind!r}"
                )
                raise ValueError(msg)
            for sibling in rule.when:
                sibling_rule = rules.get(sibling)
                if sibling_rule is None:
                    msg = (
                        f"kind '{kind}': attribute {name!r} uses 'when' with "
                        f"unknown attribute {sibling!r}"
                    )
                    raise ValueError(msg)
                if sibling_rule.syntax != "text" or sibling_rule.many:
                    msg = (
                        f"kind '{kind}': attribute {name!r} uses 'when' with "
                        f"attribute {sibling!r}; 'when' requires single text"
                    )
                    raise ValueError(msg)
            for sibling in rule.disjoint:
                sibling_rule = rules.get(sibling)
                if sibling_rule is None:
                    msg = (
                        f"kind '{kind}': attribute {name!r} uses 'disjoint' with "
                        f"unknown attribute {sibling!r}"
                    )
                    raise ValueError(msg)
                if sibling_rule.syntax not in {"map", "entry"}:
                    msg = (
                        f"kind '{kind}': attribute {name!r} uses 'disjoint' with "
                        f"attribute {sibling!r}; 'disjoint' requires 'map' or 'entry'"
                    )
                    raise ValueError(msg)

        @classmethod
        def _document_from_dump(
            cls,
            document: Mapping[str, t.JsonValue],
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> dict[str, t.JsonValue]:
            """Return the declarative document of one model-dump shape document.

            A dumped catalog carries ``kinds`` and ``entries_by_kind``, where
            every entry keeps the ``attributes`` wrapper and nested entries
            arrive as a list of mappings keyed by ``id``. The dump shape is
            inverted into the declarative document: one collection per kind,
            named by its plural, with flat entries and mapping-shaped nested
            entries, so the same parser validates both shapes.

            Args:
                document: The dump shape document.
                kinds: Parsed rules of every declared kind.

            Returns:
                The equivalent declarative document.

            Raises:
                TypeError: If ``entries_by_kind`` or one entry has the wrong shape.
                ValueError: If ``entries_by_kind`` names an unknown kind or
                    repeats a kind already declared as a collection.

            """
            raw_dump = document.get(_ENTRIES_BY_KIND_KEY)
            if not isinstance(raw_dump, Mapping):
                msg = "entry document 'entries_by_kind' must be a mapping"
                raise TypeError(msg)
            converted: dict[str, t.JsonValue] = {
                key: value
                for key, value in document.items()
                if key != _ENTRIES_BY_KIND_KEY
            }
            for kind, raw_items in raw_dump.items():
                rules = kinds.get(kind)
                if rules is None:
                    msg = f"unknown kind {kind!r}"
                    raise ValueError(msg)
                collection = f"{kind}s"
                if collection in converted:
                    msg = f"entry document declares kind {kind!r} twice"
                    raise ValueError(msg)
                converted[collection] = cls._collection_from_dump(
                    kind, raw_items, rules, kinds
                )
            return converted

        @classmethod
        def _collection_from_dump(
            cls,
            kind: str,
            raw_items: t.JsonValue,
            rules: Mapping[str, FlextModelsEntry.AttributeRule],
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> list[dict[str, t.JsonValue]]:
            """Return the flat declarative entries of one dumped collection.

            Args:
                kind: Kind of the collection.
                raw_items: Dumped entries of the kind.
                rules: Parsed rules of the kind.
                kinds: Parsed rules of every declared kind.

            Returns:
                The flat entries in dump order.

            Raises:
                TypeError: If the collection or one entry has the wrong shape.

            """
            if not isinstance(raw_items, (list, tuple)):
                msg = (
                    f"kind '{kind}': entries must be a list; got {_describe(raw_items)}"
                )
                raise TypeError(msg)
            return [
                cls._entry_from_dump(kind, raw_entry, rules, kinds)
                for raw_entry in raw_items
            ]

        @classmethod
        def _entry_from_dump(
            cls,
            kind: str,
            raw_entry: t.JsonValue,
            rules: Mapping[str, FlextModelsEntry.AttributeRule],
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> dict[str, t.JsonValue]:
            """Return the flat declarative form of one dumped entry.

            Args:
                kind: Declared kind of the entry.
                raw_entry: The dumped entry mapping.
                rules: Parsed rules of the kind.
                kinds: Parsed rules of every declared kind.

            Returns:
                The flat entry mapping the declarative parser accepts.

            Raises:
                TypeError: If the entry, its ``attributes`` mapping or a
                    nested-entries value has the wrong shape.

            """
            if not isinstance(raw_entry, Mapping):
                msg = f"kind '{kind}': entry must be a mapping; got {_describe(raw_entry)}"
                raise TypeError(msg)
            raw_attributes = raw_entry.get("attributes")
            if not isinstance(raw_attributes, Mapping):
                msg = (
                    f"kind '{kind}': entry {raw_entry.get('id')!r} has invalid "
                    f"attributes; got {_describe(raw_attributes)}"
                )
                raise TypeError(msg)
            flat: dict[str, t.JsonValue] = {
                key: value
                for key, value in raw_entry.items()
                if key != "attributes"
            }
            for name, raw_value in raw_attributes.items():
                if not isinstance(name, str):
                    msg = f"kind '{kind}': invalid attribute name {name!r}"
                    raise TypeError(msg)
                rule = rules.get(name)
                if (
                    rule is not None
                    and rule.syntax == "entry"
                    and isinstance(raw_value, (list, tuple))
                ):
                    flat[name] = cls._children_from_dump(kind, name, raw_value, kinds)
                else:
                    flat[name] = raw_value
            return flat

        @classmethod
        def _children_from_dump(
            cls,
            kind: str,
            name: str,
            raw_items: t.JsonValue,
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> dict[str, t.JsonValue]:
            """Return the mapping-shaped nested entries of one dumped attribute.

            Args:
                kind: Kind declaring the nested-entries attribute.
                name: Attribute name.
                raw_items: The dumped list of nested entries.
                kinds: Parsed rules of every declared kind.

            Returns:
                The nested mapping keyed by each child's id.

            Raises:
                TypeError: If a nested entry is not a mapping.
                ValueError: If a nested entry has no valid 'id'.

            """
            children: dict[str, t.JsonValue] = {}
            for index, raw_child in enumerate(raw_items):
                if not isinstance(raw_child, Mapping):
                    msg = (
                        f"kind '{kind}': attribute {name!r} nested entry at "
                        f"position {index} must be a mapping; "
                        f"got {_describe(raw_child)}"
                    )
                    raise TypeError(msg)
                child_id = raw_child.get("id")
                if not isinstance(child_id, str) or not child_id:
                    msg = (
                        f"kind '{kind}': attribute {name!r} nested entry at "
                        f"position {index} has no valid 'id'"
                    )
                    raise ValueError(msg)
                child_rules = kinds.get(
                    child_id and str(raw_child.get("kind") or kind),
                    {},
                )
                children[child_id] = cls._entry_from_dump(
                    child_rules and str(raw_child.get("kind") or kind) or kind,
                    raw_child,
                    child_rules,
                    kinds,
                )
            return children

        @classmethod
        def _parse_entries(
            cls,
            document: Mapping[str, t.JsonValue],
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> dict[str, tuple[FlextModelsEntry.Entry, ...]]:
            """Parse every declared collection of the document.

            Args:
                document: One domain mapping.
                kinds: Parsed rules of every kind.

            Returns:
                The validated entries grouped by kind.

            Raises:
                ValueError: If a collection or entry is invalid.

            """
            collections = {f"{kind}s": kind for kind in kinds}
            entries: dict[str, tuple[FlextModelsEntry.Entry, ...]] = {}
            for collection_key, raw_items in document.items():
                if collection_key == _KINDS_KEY:
                    continue
                kind = collections.get(collection_key)
                if kind is None:
                    candidate = collection_key.removesuffix("s")
                    msg = f"unknown kind {candidate!r}"
                    raise ValueError(msg)
                entries[kind] = cls._parse_collection(kind, raw_items, kinds)
            return entries

        @classmethod
        def _parse_collection(
            cls,
            kind: str,
            raw_items: t.JsonValue,
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> tuple[FlextModelsEntry.Entry, ...]:
            """Parse and validate every entry of one kind's collection.

            Args:
                kind: Kind of the collection.
                raw_items: Raw collection document.
                kinds: Parsed rules of every kind.

            Returns:
                The validated entries in document order.

            Raises:
                TypeError: If the collection or an entry is not a mapping/list.
                ValueError: If the collection or any entry is invalid.

            """
            if not isinstance(raw_items, (list, tuple)):
                msg = (
                    f"kind '{kind}': entries must be a list; got {_describe(raw_items)}"
                )
                raise TypeError(msg)
            parsed: list[FlextModelsEntry.Entry] = []
            seen: set[str] = set()
            for index, raw_entry in enumerate(raw_items):
                if not isinstance(raw_entry, Mapping):
                    msg = (
                        f"kind '{kind}': entry at position {index} must be a mapping; "
                        f"got {_describe(raw_entry)}"
                    )
                    raise TypeError(msg)
                raw_id = raw_entry.get("id")
                if not isinstance(raw_id, str) or not raw_id:
                    msg = f"kind '{kind}': entry at position {index} has no valid 'id'"
                    raise ValueError(msg)
                if raw_id in seen:
                    msg = f"{kind}: duplicate id {raw_id!r}"
                    raise ValueError(msg)
                seen.add(raw_id)
                parsed.append(cls._build_entry(kind, raw_id, raw_entry, kinds))
            return tuple(parsed)

        @classmethod
        def _build_entry(
            cls,
            kind: str,
            entry_id: str,
            raw_entry: Mapping[str, t.JsonValue],
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> FlextModelsEntry.Entry:
            """Build and validate one entry against the rules of its kind.

            Args:
                kind: Kind of the entry.
                entry_id: Entry identifier.
                raw_entry: Raw flat entry mapping.
                kinds: Parsed rules of every kind.

            Returns:
                The validated entry.

            Raises:
                TypeError: If one attribute value has the wrong shape.
                ValueError: If the entry violates the kind schema.

            """
            rules = kinds[kind]
            attributes: dict[str, t.EntryAttributeValue[FlextModelsEntry.Entry]] = {}
            enabled = True
            for key, raw_value in raw_entry.items():
                if key == "id":
                    continue
                if key == "kind":
                    if raw_value != kind:
                        msg = (
                            f"{kind} '{entry_id}': kind {raw_value!r} does not match "
                            f"collection kind {kind!r}"
                        )
                        raise ValueError(msg)
                    continue
                if key == "enabled":
                    if not isinstance(raw_value, bool):
                        msg = (
                            f"{kind} '{entry_id}': attribute 'enabled' expects a "
                            f"flag; got {_describe(raw_value)}"
                        )
                        raise TypeError(msg)
                    enabled = raw_value
                    continue
                rule = rules.get(key)
                if rule is None:
                    msg = f"{kind} '{entry_id}': unknown attribute {key!r}"
                    raise ValueError(msg)
                where = f"{kind} '{entry_id}': attribute {key!r}"
                if rule.syntax == "entry":
                    child_kind = rule.kind
                    if child_kind is None:
                        msg = (
                            f"kind '{kind}': attribute {key!r} uses syntax 'entry' "
                            "without 'kind'"
                        )
                        raise ValueError(msg)
                    attributes[key] = cls._parse_children(
                        child_kind,
                        where,
                        raw_value,
                        kinds,
                    )
                else:
                    attributes[key] = cls._normalize_value(rule, raw_value, where)
            attributes = cls._apply_defaults(kind, entry_id, rules, attributes)
            cls._check_when(kind, entry_id, rules, attributes)
            cls._check_required(kind, entry_id, rules, attributes)
            cls._check_disjoint(kind, entry_id, rules, attributes)
            return FlextModelsEntry.Entry(
                id=entry_id,
                kind=kind,
                enabled=enabled,
                attributes=attributes,
                rules=rules,
            )

        @staticmethod
        def _condition_holds(
            rule: FlextModelsEntry.AttributeRule,
            attributes: Mapping[str, t.EntryAttributeValue[FlextModelsEntry.Entry]],
        ) -> bool:
            """Report whether every ``when`` condition of one rule holds.

            Args:
                rule: Attribute rule.
                attributes: Normalized attributes of the entry.

            Returns:
                Whether all conditions hold.

            """
            for sibling, allowed in rule.when.items():
                current = attributes.get(sibling)
                if not isinstance(current, str) or current not in allowed:
                    return False
            return True

        @classmethod
        def _apply_defaults(
            cls,
            kind: str,
            entry_id: str,
            rules: Mapping[str, FlextModelsEntry.AttributeRule],
            attributes: Mapping[str, t.EntryAttributeValue[FlextModelsEntry.Entry]],
        ) -> dict[str, t.EntryAttributeValue[FlextModelsEntry.Entry]]:
            """Fill absent attributes with their declared defaults.

            Args:
                kind: Kind of the entry.
                entry_id: Entry identifier.
                rules: Rules of the kind.
                attributes: Explicit attributes of the entry.

            Returns:
                The attributes with defaults applied.

            """
            result = dict(attributes)
            for name, rule in rules.items():
                if name in result or rule.default is None:
                    continue
                if not cls._condition_holds(rule, result):
                    continue
                where = f"{kind} '{entry_id}': attribute {name!r}"
                result[name] = cls._normalize_value(rule, rule.default, where)
            return result

        @classmethod
        def _check_when(
            cls,
            kind: str,
            entry_id: str,
            rules: Mapping[str, FlextModelsEntry.AttributeRule],
            attributes: Mapping[str, t.EntryAttributeValue[FlextModelsEntry.Entry]],
        ) -> None:
            """Refuse attributes present while their ``when`` condition fails.

            Args:
                kind: Kind of the entry.
                entry_id: Entry identifier.
                rules: Rules of the kind.
                attributes: Normalized attributes of the entry.

            Raises:
                ValueError: If an attribute is present outside its condition.

            """
            for name, rule in rules.items():
                if name not in attributes or not rule.when:
                    continue
                if cls._condition_holds(rule, attributes):
                    continue
                for sibling, allowed in rule.when.items():
                    current = attributes.get(sibling)
                    if not isinstance(current, str) or current not in allowed:
                        msg = (
                            f"{kind} '{entry_id}': attribute {name!r} is not "
                            f"allowed when {sibling} is {current!r}"
                        )
                        raise ValueError(msg)

        @classmethod
        def _check_required(
            cls,
            kind: str,
            entry_id: str,
            rules: Mapping[str, FlextModelsEntry.AttributeRule],
            attributes: Mapping[str, t.EntryAttributeValue[FlextModelsEntry.Entry]],
        ) -> None:
            """Refuse entries missing a required attribute.

            Args:
                kind: Kind of the entry.
                entry_id: Entry identifier.
                rules: Rules of the kind.
                attributes: Normalized attributes of the entry.

            Raises:
                ValueError: If a required attribute is missing.

            """
            for name, rule in rules.items():
                if not rule.required or name in attributes:
                    continue
                if not cls._condition_holds(rule, attributes):
                    continue
                msg = f"{kind} '{entry_id}': attribute {name!r} is required"
                raise ValueError(msg)

        @staticmethod
        def _entry_keys(
            value: t.EntryAttributeValue[FlextModelsEntry.Entry],
        ) -> set[str]:
            """Return the keys of one map or nested-entry attribute.

            Args:
                value: Normalized attribute value.

            Returns:
                The mapping keys or the id of each nested entry.

            """
            if isinstance(value, Mapping):
                return set(value)
            if isinstance(value, tuple):
                return {
                    item.id
                    for item in value
                    if isinstance(item, FlextModelsEntry.Entry)
                }
            return set()

        @classmethod
        def _check_disjoint(
            cls,
            kind: str,
            entry_id: str,
            rules: Mapping[str, FlextModelsEntry.AttributeRule],
            attributes: Mapping[str, t.EntryAttributeValue[FlextModelsEntry.Entry]],
        ) -> None:
            """Refuse key collisions between attributes declared disjoint.

            Args:
                kind: Kind of the entry.
                entry_id: Entry identifier.
                rules: Rules of the kind.
                attributes: Normalized attributes of the entry.

            Raises:
                ValueError: If a key collides between disjoint siblings.

            """
            for name, rule in rules.items():
                if not rule.disjoint or name not in attributes:
                    continue
                own_keys = cls._entry_keys(attributes[name])
                for sibling in rule.disjoint:
                    sibling_value = attributes.get(sibling)
                    if sibling_value is None:
                        continue
                    collisions = sorted(own_keys & cls._entry_keys(sibling_value))
                    if collisions:
                        msg = (
                            f"{kind} '{entry_id}': attribute {name!r} key "
                            f"{collisions[0]!r} collides with {sibling!r}"
                        )
                        raise ValueError(msg)

        @classmethod
        def _parse_children(
            cls,
            child_kind: str,
            where: str,
            raw_value: t.JsonValue,
            kinds: Mapping[str, Mapping[str, FlextModelsEntry.AttributeRule]],
        ) -> tuple[FlextModelsEntry.Entry, ...]:
            """Parse the nested entries of a ``syntax: entry`` attribute.

            Args:
                child_kind: Declared kind of every nested entry.
                where: Message prefix naming kind, entry id and attribute.
                raw_value: Raw nested mapping.
                kinds: Parsed rules of every kind.

            Returns:
                The validated child entries.

            Raises:
                TypeError: If the nested value or a child is not a mapping.
                ValueError: If a nested id is invalid.

            """
            if not isinstance(raw_value, Mapping):
                msg = (
                    f"{where} expects a mapping of entries; got {_describe(raw_value)}"
                )
                raise TypeError(msg)
            parsed: list[FlextModelsEntry.Entry] = []
            for raw_child_id, raw_child in raw_value.items():
                if not isinstance(raw_child_id, str) or not raw_child_id:
                    msg = f"{where} has an invalid nested entry id {raw_child_id!r}"
                    raise ValueError(msg)
                if not isinstance(raw_child, Mapping):
                    msg = (
                        f"{child_kind} '{raw_child_id}': nested entry must be a "
                        f"mapping; got {_describe(raw_child)}"
                    )
                    raise TypeError(msg)
                child_raw: dict[str, t.JsonValue] = dict(raw_child)
                declared_id = child_raw.get("id")
                if declared_id is not None and declared_id != raw_child_id:
                    msg = (
                        f"{child_kind} '{raw_child_id}': nested id {declared_id!r} "
                        "does not match its mapping key"
                    )
                    raise ValueError(msg)
                child_raw.setdefault("id", raw_child_id)
                parsed.append(
                    cls._build_entry(child_kind, raw_child_id, child_raw, kinds)
                )
            return tuple(parsed)

        @classmethod
        def _normalize_value(
            cls,
            rule: FlextModelsEntry.AttributeRule,
            value: t.JsonValue,
            where: str,
        ) -> t.EntryAttributeValue[FlextModelsEntry.Entry]:
            """Validate and normalize one attribute value for its rule.

            Args:
                rule: Declared rule of the attribute.
                value: Raw value.
                where: Message prefix naming kind, id and attribute.

            Returns:
                The normalized value of the declared syntax.

            Raises:
                TypeError: If the value has the wrong shape for the syntax.

            """
            if rule.syntax == "text":
                return cls._normalize_text(rule, value, where)
            if rule.syntax == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    msg = f"{where} expects a number; got {_describe(value)}"
                    raise TypeError(msg)
                return float(value)
            if rule.syntax == "flag":
                if not isinstance(value, bool):
                    msg = f"{where} expects a flag; got {_describe(value)}"
                    raise TypeError(msg)
                return value
            if rule.syntax == "map":
                return cls._normalize_map(value, where)
            if rule.syntax == "json":
                return cls._normalize_json(value, where)
            msg = f"{where} expects a mapping of entries; got {_describe(value)}"
            raise TypeError(msg)

        @classmethod
        def _normalize_json(cls, value: t.JsonValue, where: str) -> t.JsonValue:
            """Normalize one JSON attribute value.

            Args:
                value: Raw value.
                where: Message prefix naming kind, id and attribute.

            Returns:
                The normalized JSON value.

            Raises:
                TypeError: If the value is not JSON-compatible.

            """
            if value is None or isinstance(value, (str, bool, int, float)):
                return value
            if isinstance(value, Mapping):
                normalized: dict[str, t.JsonValue] = {}
                for key, item in value.items():
                    if not isinstance(key, str):
                        msg = (
                            f"{where} expects a JSON object with text keys; got {key!r}"
                        )
                        raise TypeError(msg)
                    normalized[key] = cls._normalize_json(item, where)
                return normalized
            if isinstance(value, (list, tuple)):
                return [cls._normalize_json(item, where) for item in value]
            msg = f"{where} expects a JSON value; got {_describe(value)}"
            raise TypeError(msg)

        @classmethod
        def _normalize_text(
            cls,
            rule: FlextModelsEntry.AttributeRule,
            value: t.JsonValue,
            where: str,
        ) -> str | tuple[str, ...]:
            """Validate one text attribute, single or many.

            Args:
                rule: Declared rule of the attribute.
                value: Raw value.
                where: Message prefix naming kind, id and attribute.

            Returns:
                The text or the tuple of texts.

            Raises:
                TypeError: If the value is not text or a list of text.

            """
            if rule.many:
                if not isinstance(value, (list, tuple)) or not all(
                    isinstance(item, str) for item in value
                ):
                    msg = f"{where} expects a list of text; got {_describe(value)}"
                    raise TypeError(msg)
                return tuple(
                    cls._check_text(rule, item, where)
                    for item in value
                    if isinstance(item, str)
                )
            if not isinstance(value, str):
                msg = f"{where} expects text; got {_describe(value)}"
                raise TypeError(msg)
            return cls._check_text(rule, value, where)

        @staticmethod
        def _check_text(
            rule: FlextModelsEntry.AttributeRule,
            value: str,
            where: str,
        ) -> str:
            """Check ``values`` and ``pattern`` of one text value.

            Args:
                rule: Declared rule of the attribute.
                value: Text value.
                where: Message prefix naming kind, id and attribute.

            Returns:
                The accepted text.

            Raises:
                ValueError: If ``values`` or ``pattern`` rejects the text.

            """
            if rule.values and value not in rule.values:
                msg = f"{where} must be one of {list(rule.values)}; got {value!r}"
                raise ValueError(msg)
            if rule.pattern is not None and re.search(rule.pattern, value) is None:
                msg = f"{where} does not match {rule.pattern!r}; got {value!r}"
                raise ValueError(msg)
            return value

        @staticmethod
        def _normalize_map(value: t.JsonValue, where: str) -> dict[str, str]:
            """Validate a string-to-string mapping.

            Args:
                value: Raw value.
                where: Message prefix naming kind, id and attribute.

            Returns:
                The normalized mapping.

            Raises:
                TypeError: If the value is not a string-to-string mapping.

            """
            if not isinstance(value, Mapping):
                msg = f"{where} expects a map; got {_describe(value)}"
                raise TypeError(msg)
            normalized: dict[str, str] = {}
            for key, item in value.items():
                if not isinstance(key, str) or not isinstance(item, str):
                    msg = (
                        f"{where} expects a map of text to text; got {_describe(value)}"
                    )
                    raise TypeError(msg)
                normalized[key] = item
            return normalized


FlextModelsEntry.Entry.model_rebuild()
FlextModelsEntry.EntryCatalog.model_rebuild()

__all__: list[str] = ["FlextModelsEntry"]
