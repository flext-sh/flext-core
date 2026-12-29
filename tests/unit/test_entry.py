"""Behavioral contract of declarative entries (FLEXT ADR-043).

Exercises ``m.EntryCatalog``, ``m.Entry``, ``m.EntryView``, ``m.AttributeRule``
and the ``p.Entry`` protocol only through the public ``m``/``p`` facades.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from flext_infra import FlextInfraTestRunner

from tests import m, p, t, tm


class _WidgetKey(StrEnum):
    """Keys of the ``widget`` kind used by the tests."""

    NAME = "name"
    COUNT = "count"
    ACTIVE = "active"
    MODE = "mode"
    TAGS = "tags"
    ENVIRONMENT = "environment"
    CREDENTIAL = "credential"
    NOTE = "note"


def _widget_document(
    *,
    rules: t.JsonMapping | None = None,
    entries: list[t.JsonValue] | None = None,
) -> t.JsonMapping:
    """Build one domain document with ``widget`` and ``credential`` kinds.

    Returns:
        The document mapping.

    """
    widget_rules: dict[str, t.JsonValue] = {
        "name": {"required": True},
        "count": {"syntax": "number", "default": 1},
        "active": {"syntax": "flag", "default": True},
        "mode": {"values": ["fast", "safe"], "default": "fast"},
        "tags": {"many": True, "default": []},
        "environment": {"syntax": "map"},
        "credential": {"syntax": "entry", "kind": "credential"},
        "note": {},
    }
    if rules:
        widget_rules.update(rules)
    default_entries: list[t.JsonValue] = [
        {
            "id": "alpha",
            "name": "first",
            "environment": {"MODE": "fast"},
            "credential": {"API_TOKEN": {"variable": "API_TOKEN"}},
        },
        {"id": "beta", "name": "second", "enabled": False},
    ]
    return {
        "kinds": {
            "widget": widget_rules,
            "credential": {
                "variable": {"required": True, "pattern": "^[A-Z_][A-Z0-9_]*$"},
                "prefix": {},
            },
        },
        "widgets": default_entries if entries is None else list(entries),
    }


def _refusal_cases() -> tuple[tuple[t.JsonMapping, type[Exception], str], ...]:
    """Build every schema refusal case of ADR-043 Decision 5.

    Returns:
        Tuples of document, expected exception type and expected message.

    """
    return (
        (
            _widget_document(
                entries=[{"id": "alpha", "name": "first", "color": "red"}]
            ),
            ValueError,
            "widget 'alpha': unknown attribute 'color'",
        ),
        (
            _widget_document(entries=[{"id": "alpha"}]),
            ValueError,
            "widget 'alpha': attribute 'name' is required",
        ),
        (
            _widget_document(entries=[{"id": "alpha", "name": 12}]),
            TypeError,
            "widget 'alpha': attribute 'name' expects text; got number 12",
        ),
        (
            _widget_document(
                entries=[{"id": "alpha", "name": "first", "count": "many"}]
            ),
            TypeError,
            "widget 'alpha': attribute 'count' expects a number; got text 'many'",
        ),
        (
            _widget_document(
                entries=[{"id": "alpha", "name": "first", "active": "yes-please"}]
            ),
            TypeError,
            "widget 'alpha': attribute 'active' expects a flag; got text 'yes-please'",
        ),
        (
            _widget_document(
                entries=[{"id": "alpha", "name": "first", "environment": ["MODE"]}]
            ),
            TypeError,
            "widget 'alpha': attribute 'environment' expects a map; got list",
        ),
        (
            _widget_document(
                entries=[{"id": "alpha", "name": "first", "mode": "turbo"}]
            ),
            ValueError,
            (
                "widget 'alpha': attribute 'mode' must be one of ['fast', 'safe']; "
                "got 'turbo'"
            ),
        ),
        (
            _widget_document(
                rules={"slug": {"pattern": "^[a-z][a-z0-9-]*$"}},
                entries=[{"id": "alpha", "name": "first", "slug": "Alpha"}],
            ),
            ValueError,
            (
                "widget 'alpha': attribute 'slug' does not match "
                "'^[a-z][a-z0-9-]*$'; got 'Alpha'"
            ),
        ),
        (
            _widget_document(
                rules={
                    "transport": {"required": True, "values": ["stdio", "http"]},
                    "url": {
                        "required": True,
                        "pattern": "^https://",
                        "when": {"transport": ["http"]},
                    },
                },
                entries=[
                    {
                        "id": "alpha",
                        "name": "first",
                        "transport": "stdio",
                        "url": "https://example.test",
                    }
                ],
            ),
            ValueError,
            "widget 'alpha': attribute 'url' is not allowed when transport is 'stdio'",
        ),
        (
            _widget_document(
                entries=[
                    {"id": "alpha", "name": "first"},
                    {"id": "alpha", "name": "second"},
                ]
            ),
            ValueError,
            "widget: duplicate id 'alpha'",
        ),
        (
            {
                "kinds": {"widget": {"name": {"required": True}}},
                "gadgets": [],
            },
            ValueError,
            "unknown kind 'gadget'",
        ),
        (
            _widget_document(rules={"id": {}}),
            ValueError,
            "kind 'widget': 'id' is a reserved entry key",
        ),
        (
            _widget_document(rules={"count": {"syntax": "number", "min": 1}}),
            ValueError,
            "kind 'widget': attribute 'count' has unknown schema key 'min'",
        ),
        (
            _widget_document(rules={"count": {"syntax": "number", "many": True}}),
            ValueError,
            (
                "kind 'widget': attribute 'count' uses 'many' with syntax "
                "'number'; 'many' requires 'text'"
            ),
        ),
        (
            _widget_document(rules={"credential": {"syntax": "entry"}}),
            ValueError,
            "kind 'widget': attribute 'credential' uses syntax 'entry' without 'kind'",
        ),
        (
            _widget_document(
                rules={"credential": {"syntax": "entry", "kind": "missing"}}
            ),
            ValueError,
            "kind 'widget': attribute 'credential' references unknown kind 'missing'",
        ),
        (
            _widget_document(rules={"count": {"syntax": "number", "default": "x"}}),
            TypeError,
            "kind 'widget': attribute 'count' default expects a number; got text 'x'",
        ),
        (
            _widget_document(
                rules={
                    "environment": {"syntax": "map"},
                    "bindings": {
                        "syntax": "entry",
                        "kind": "credential",
                        "disjoint": ["environment"],
                    },
                },
                entries=[
                    {
                        "id": "alpha",
                        "name": "first",
                        "environment": {"MODE": "fast"},
                        "bindings": {"MODE": {"variable": "MODE"}},
                    }
                ],
            ),
            ValueError,
            (
                "widget 'alpha': attribute 'bindings' key 'MODE' collides with "
                "'environment'"
            ),
        ),
        (
            _widget_document(
                entries=[
                    {
                        "id": "alpha",
                        "name": "first",
                        "kind": "credential",
                    }
                ]
            ),
            ValueError,
            "widget 'alpha': kind 'credential' does not match collection kind 'widget'",
        ),
        (
            _widget_document(
                entries=[{"id": "alpha", "name": "first", "enabled": "yes"}]
            ),
            TypeError,
            "widget 'alpha': attribute 'enabled' expects a flag; got text 'yes'",
        ),
        (
            {
                "kinds": {"widget": {"name": {"required": True}}},
                "widgets": {"id": "alpha"},
            },
            TypeError,
            "kind 'widget': entries must be a list; got map",
        ),
        (
            _widget_document(entries=["alpha"]),
            TypeError,
            "kind 'widget': entry at position 0 must be a mapping; got text 'alpha'",
        ),
        (
            _widget_document(entries=[{"name": "first"}]),
            ValueError,
            "kind 'widget': entry at position 0 has no valid 'id'",
        ),
        (
            _widget_document(
                entries=[
                    {
                        "id": "alpha",
                        "name": "first",
                        "credential": {
                            "API_TOKEN": {
                                "variable": "API_TOKEN",
                                "extra": "x",
                            }
                        },
                    }
                ]
            ),
            ValueError,
            "credential 'API_TOKEN': unknown attribute 'extra'",
        ),
        (
            _widget_document(
                entries=[
                    {
                        "id": "alpha",
                        "name": "first",
                        "credential": {"API_TOKEN": {}},
                    }
                ]
            ),
            ValueError,
            "credential 'API_TOKEN': attribute 'variable' is required",
        ),
    )


class TestsFlextCoreEntry:
    """Observable contract of declarative entries through ``m``/``p``."""

    class _WidgetView(m.EntryView):
        """Typed view over one ``widget`` entry."""

        @property
        def name(self) -> str:
            """The widget name."""
            return self.entry.text(_WidgetKey.NAME)

        @property
        def count(self) -> float:
            """The widget count."""
            return self.entry.number(_WidgetKey.COUNT)

        @property
        def tags(self) -> tuple[str, ...]:
            """The widget tags."""
            return self.entry.texts(_WidgetKey.TAGS)

        @property
        def environment(self) -> Mapping[str, str]:
            """The widget environment."""
            return self.entry.mapping(_WidgetKey.ENVIRONMENT)

        @property
        def credentials(self) -> tuple[p.Entry, ...]:
            """The widget nested credential entries."""
            return self.entry.entries(_WidgetKey.CREDENTIAL)

    @staticmethod
    def _refusal(
        document: t.JsonMapping,
        expected: type[Exception],
        message: str,
    ) -> None:
        """Assert that one document is refused with the exact message."""
        with FlextInfraTestRunner.nodes.raises(expected) as raised:
            m.EntryCatalog.from_document(document)
        if isinstance(raised.value, KeyError):
            tm.that(raised.value.args[0], eq=message)
        else:
            tm.that(str(raised.value), eq=message)

    @staticmethod
    def test_guide_example_builds_and_reads_one_entry() -> None:
        """The section 1 example prints "first 1.0"."""
        catalog = m.EntryCatalog.from_document({
            "kinds": {
                "widget": {
                    "name": {"required": True},
                    "count": {"syntax": "number", "default": 1},
                },
            },
            "widgets": [
                {"id": "alpha", "name": "first"},
            ],
        })
        widget = catalog.entry("widget", "alpha")
        tm.that(f"{widget.text('name')} {widget.number('count')}", eq="first 1.0")

    @staticmethod
    def test_document_builds_flat_entries_with_defaults() -> None:
        """Flat entries read concrete types, defaults and nested entries."""
        catalog = m.EntryCatalog.from_document(_widget_document())
        tm.that(len(catalog.entries("widget")), eq=2)
        alpha = catalog.entry("widget", "alpha")
        tm.that(alpha.id, eq="alpha")
        tm.that(alpha.kind, eq="widget")
        tm.that(alpha.enabled, truth=True)
        tm.that(alpha.text("name"), eq="first")
        tm.that(alpha.number("count"), eq=1.0)
        tm.that(isinstance(alpha.number("count"), float), truth=True)
        tm.that(alpha.flag("active"), truth=True)
        tm.that(alpha.text("mode"), eq="fast")
        tm.that(alpha.texts("tags"), eq=())
        tm.that(alpha.mapping("environment"), eq={"MODE": "fast"})
        children = alpha.entries("credential")
        tm.that(len(children), eq=1)
        tm.that(children[0].id, eq="API_TOKEN")
        tm.that(children[0].kind, eq="credential")
        tm.that(children[0].text("variable"), eq="API_TOKEN")
        tm.that(catalog.entries("credential"), eq=())
        tm.that(catalog.rules("widget")["name"].required, truth=True)
        beta = catalog.entry("widget", "beta")
        tm.that(beta.enabled, eq=False)
        tm.that(isinstance(alpha, m.Entry), truth=True)
        tm.that(isinstance(alpha, p.Entry), truth=True)

    @staticmethod
    def test_attribute_map_reads_attributes() -> None:
        """Entry inherits the common AttributeMap read interface."""
        catalog = m.EntryCatalog.from_document(_widget_document())
        alpha = catalog.entry("widget", "alpha")
        tm.that(alpha.has_attribute("name"), truth=True)
        tm.that(alpha.has_attribute("color"), eq=False)
        tm.that(alpha.get("name"), eq="first")
        tm.that(alpha.get("color"), eq=None)
        tm.that("name" in tuple(alpha.keys()), truth=True)
        tm.that(dict(alpha.items())["name"], eq="first")
        tm.that("first" in alpha.values(), truth=True)

    @staticmethod
    def test_view_exposes_properties_and_excludes_entry_from_dump() -> None:
        """The typed view wraps one entry and stays out of serialization."""
        catalog = m.EntryCatalog.from_document(_widget_document())
        view = TestsFlextCoreEntry._WidgetView(entry=catalog.entry("widget", "alpha"))
        tm.that(view.id, eq="alpha")
        tm.that(view.kind, eq="widget")
        tm.that(view.enabled, truth=True)
        tm.that(view.name, eq="first")
        tm.that(view.count, eq=1.0)
        tm.that(view.tags, eq=())
        tm.that(view.environment, eq={"MODE": "fast"})
        tm.that(len(view.credentials), eq=1)
        tm.that(view.model_dump(), eq={})

    @staticmethod
    def test_readers_fail_loud_on_wrong_reader_and_unknown_key() -> None:
        """Wrong reader is TypeError; declared/absent key is KeyError."""
        catalog = m.EntryCatalog.from_document(_widget_document())
        alpha = catalog.entry("widget", "alpha")
        with FlextInfraTestRunner.nodes.raises(TypeError) as wrong_number:
            alpha.number("name")
        tm.that(
            str(wrong_number.value),
            eq=(
                "widget 'alpha': attribute 'name' is declared as text; "
                "number() expects number"
            ),
        )
        with FlextInfraTestRunner.nodes.raises(TypeError) as wrong_text:
            alpha.text("count")
        tm.that(
            str(wrong_text.value),
            eq=(
                "widget 'alpha': attribute 'count' is declared as number; "
                "text() expects text"
            ),
        )
        with FlextInfraTestRunner.nodes.raises(TypeError) as wrong_many:
            alpha.texts("name")
        tm.that(
            str(wrong_many.value),
            eq=(
                "widget 'alpha': attribute 'name' is declared as text; "
                "texts() expects text"
            ),
        )
        with FlextInfraTestRunner.nodes.raises(KeyError) as unknown:
            alpha.text("color")
        tm.that(unknown.value.args[0], eq="widget 'alpha': unknown attribute 'color'")
        with FlextInfraTestRunner.nodes.raises(KeyError) as absent:
            alpha.text("note")
        tm.that(absent.value.args[0], eq="widget 'alpha': attribute 'note' is absent")

    @staticmethod
    def test_catalog_refuses_unknown_kind_and_entry() -> None:
        """Catalog lookups fail loud naming declared alternatives."""
        catalog = m.EntryCatalog.from_document(_widget_document())
        with FlextInfraTestRunner.nodes.raises(KeyError) as unknown_kind:
            catalog.entries("gadget")
        tm.that(
            unknown_kind.value.args[0],
            eq="unknown kind 'gadget'; declared: credential, widget",
        )
        with FlextInfraTestRunner.nodes.raises(KeyError) as unknown_rule:
            catalog.rules("gadget")
        tm.that(
            unknown_rule.value.args[0],
            eq="unknown kind 'gadget'; declared: credential, widget",
        )
        with FlextInfraTestRunner.nodes.raises(KeyError) as unknown_entry:
            catalog.entry("widget", "missing")
        tm.that(
            unknown_entry.value.args[0],
            eq="widget: unknown entry 'missing'; known: alpha, beta",
        )

    @FlextInfraTestRunner.nodes.mark.parametrize(
        ("document", "expected", "message"),
        _refusal_cases(),
    )
    def test_refusals_name_kind_id_and_key(
        self,
        document: t.JsonMapping,
        expected: type[Exception],
        message: str,
    ) -> None:
        """Every schema refusal carries its exact kind, id and key."""
        self._refusal(document, expected, message)

    @staticmethod
    def test_condition_and_required_are_checked_together() -> None:
        """A conditional attribute is required only while its condition holds."""
        rules: t.JsonMapping = {
            "transport": {"required": True, "values": ["stdio", "http"]},
            "command": {
                "many": True,
                "required": True,
                "when": {"transport": ["stdio"]},
            },
            "url": {
                "required": True,
                "pattern": "^https://",
                "when": {"transport": ["http"]},
            },
        }
        catalog = m.EntryCatalog.from_document(
            _widget_document(
                rules=rules,
                entries=[
                    {
                        "id": "alpha",
                        "name": "first",
                        "transport": "http",
                        "url": "https://example.test",
                    }
                ],
            )
        )
        alpha = catalog.entry("widget", "alpha")
        tm.that(alpha.text("transport"), eq="http")
        tm.that(alpha.has_attribute("command"), eq=False)
        with FlextInfraTestRunner.nodes.raises(ValueError) as missing:
            m.EntryCatalog.from_document(
                _widget_document(
                    rules=rules,
                    entries=[
                        {
                            "id": "alpha",
                            "name": "first",
                            "transport": "stdio",
                        }
                    ],
                )
            )
        tm.that(
            str(missing.value),
            eq="widget 'alpha': attribute 'command' is required",
        )

    @staticmethod
    def test_default_is_skipped_when_condition_is_false() -> None:
        """A default of a conditional attribute never violates its ``when``."""
        catalog = m.EntryCatalog.from_document(
            _widget_document(
                rules={
                    "transport": {"required": True, "values": ["stdio", "http"]},
                    "url": {
                        "default": "https://example.test",
                        "when": {"transport": ["http"]},
                    },
                },
                entries=[
                    {
                        "id": "alpha",
                        "name": "first",
                        "transport": "stdio",
                    }
                ],
            )
        )
        alpha = catalog.entry("widget", "alpha")
        tm.that(alpha.has_attribute("url"), eq=False)

    @staticmethod
    def test_entry_text_preserves_leading_and_trailing_whitespace() -> None:
        """Entry values are data and are never stripped."""
        catalog = m.EntryCatalog.from_document({
            "kinds": {"credential": {"prefix": {}}},
            "credentials": [{"id": "API_TOKEN", "prefix": "Bearer "}],
        })
        tm.that(
            catalog.entry("credential", "API_TOKEN").text("prefix"),
            eq="Bearer ",
        )

    @staticmethod
    def test_catalog_dump_revalidates_with_readers_intact() -> None:
        """A dumped catalog revalidates into a usable catalog (flext-yywyr).

        ``Entry`` excludes its rules from the dump; the revalidated catalog
        must reattach each entry's kind schema, or every reader fails.
        """
        catalog = m.EntryCatalog.from_document({
            "kinds": {"credential": {"prefix": {}}},
            "credentials": [{"id": "API_TOKEN", "prefix": "Bearer "}],
        })
        dumped = catalog.model_dump(mode="python")
        rebuilt = m.EntryCatalog.model_validate(dumped)
        tm.that(
            rebuilt.entry("credential", "API_TOKEN").text("prefix"),
            eq="Bearer ",
        )
        tm.that(rebuilt, eq=catalog)

    @staticmethod
    def test_nested_entries_revalidate_with_readers_intact() -> None:
        """Nested entries of an ``entry`` attribute keep their kind rules."""
        catalog = m.EntryCatalog.from_document({
            "kinds": {
                "widget": {"credentials": {"syntax": "entry", "kind": "credential"}},
                "credential": {"prefix": {}},
            },
            "widgets": [
                {
                    "id": "alpha",
                    "credentials": {"c1": {"prefix": "Bearer "}},
                },
            ],
        })
        dumped = catalog.model_dump(mode="python")
        rebuilt = m.EntryCatalog.model_validate(dumped)
        widget = rebuilt.entry("widget", "alpha")
        tm.that(
            widget.entries("credentials")[0].text("prefix"),
            eq="Bearer ",
        )
        tm.that(rebuilt, eq=catalog)

    @staticmethod
    def test_json_syntax_reads_structured_values() -> None:
        """A json attribute keeps nested objects, lists and scalar types."""
        document: t.JsonMapping = {
            "kinds": {
                "widget": {
                    "settings": {
                        "syntax": "json",
                        "default": {
                            "retries": 3,
                            "nested": {"enabled": True},
                            "labels": ["a", " b "],
                            "empty": None,
                        },
                    },
                }
            },
            "widgets": [
                {
                    "id": "alpha",
                    "settings": {
                        "retries": 2,
                        "ratio": 1.5,
                        "nested": {"enabled": False, "name": "x"},
                        "labels": ["one", " two "],
                        "empty": None,
                    },
                },
                {"id": "beta"},
            ],
        }
        catalog = m.EntryCatalog.from_document(document)
        alpha = catalog.entry("widget", "alpha")
        tm.that(
            alpha.payload("settings"),
            eq={
                "retries": 2,
                "ratio": 1.5,
                "nested": {"enabled": False, "name": "x"},
                "labels": ["one", " two "],
                "empty": None,
            },
        )
        tm.that(
            catalog.entry("widget", "beta").payload("settings"),
            eq={
                "retries": 3,
                "nested": {"enabled": True},
                "labels": ["a", " b "],
                "empty": None,
            },
        )

    @staticmethod
    def test_payload_reader_refuses_another_syntax() -> None:
        """Reading a text attribute with payload() names the declared syntax."""
        catalog = m.EntryCatalog.from_document(_widget_document())
        alpha = catalog.entry("widget", "alpha")
        with FlextInfraTestRunner.nodes.raises(TypeError) as raised:
            alpha.payload("name")
        tm.that(
            str(raised.value),
            eq=(
                "widget 'alpha': attribute 'name' is declared as text; "
                "payload() expects json"
            ),
        )

    @staticmethod
    def test_json_syntax_refuses_non_text_many() -> None:
        """A json attribute cannot declare many: JSON carries its own lists."""
        document: t.JsonMapping = {
            "kinds": {
                "widget": {
                    "settings": {"syntax": "json", "many": True},
                }
            },
            "widgets": [{"id": "alpha"}],
        }
        with FlextInfraTestRunner.nodes.raises(ValueError) as raised:
            m.EntryCatalog.from_document(document)
        tm.that(
            str(raised.value),
            eq=(
                "kind 'widget': attribute 'settings' uses 'many' with syntax "
                "'json'; 'many' requires 'text'"
            ),
        )

    @staticmethod
    def test_json_syntax_refuses_non_text_object_key() -> None:
        """A JSON object with a non-text key names kind, id and attribute."""
        document = {
            "kinds": {"widget": {"settings": {"syntax": "json"}}},
            "widgets": [{"id": "alpha", "settings": {1: "x"}}],
        }
        with FlextInfraTestRunner.nodes.raises(TypeError) as raised:
            m.EntryCatalog.from_document(document)  # type: ignore[arg-type]
        tm.that(
            str(raised.value),
            eq=(
                "widget 'alpha': attribute 'settings' expects a JSON object "
                "with text keys; got 1"
            ),
        )

    @staticmethod
    def test_json_syntax_refuses_non_json_value() -> None:
        """A non-JSON value names kind, id and attribute."""
        document = {
            "kinds": {"widget": {"settings": {"syntax": "json"}}},
            "widgets": [{"id": "alpha", "settings": b"bytes"}],
        }
        with FlextInfraTestRunner.nodes.raises(TypeError) as raised:
            m.EntryCatalog.from_document(document)  # type: ignore[arg-type]
        tm.that(
            str(raised.value),
            eq="widget 'alpha': attribute 'settings' expects a JSON value; got bytes",
        )

    @staticmethod
    def test_unknown_document_shape_fails() -> None:
        """A non-mapping document or missing kinds fails loud."""
        with FlextInfraTestRunner.nodes.raises(TypeError) as not_mapping:
            m.EntryCatalog.from_document([])  # type: ignore[arg-type]
        tm.that(str(not_mapping.value), eq="entry document must be a mapping")
        with FlextInfraTestRunner.nodes.raises(ValueError) as no_kinds:
            m.EntryCatalog.from_document({})
        tm.that(
            str(no_kinds.value),
            eq="entry document must declare a non-empty 'kinds' mapping",
        )
