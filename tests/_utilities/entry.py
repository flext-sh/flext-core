"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from tests import t


class TestsFlextUtilitiesEntry:
    """Utilities for relocated helpers."""

    @staticmethod
    def refusal_cases() -> tuple[tuple[t.JsonMapping, type[Exception], str], ...]:
        """Build every schema refusal case of ADR-043 Decision 5.

        Returns:
        Tuples of document, expected exception type and expected message.

        """
        return (
            (
                TestsFlextUtilitiesEntry.widget_document(
                    entries=[{"id": "alpha", "name": "first", "color": "red"}]
                ),
                ValueError,
                "widget 'alpha': unknown attribute 'color'",
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(entries=[{"id": "alpha"}]),
                ValueError,
                "widget 'alpha': attribute 'name' is required",
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    entries=[{"id": "alpha", "name": 12}]
                ),
                TypeError,
                "widget 'alpha': attribute 'name' expects text; got number 12",
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    entries=[{"id": "alpha", "name": "first", "count": "many"}]
                ),
                TypeError,
                "widget 'alpha': attribute 'count' expects a number; got text 'many'",
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    entries=[{"id": "alpha", "name": "first", "active": "yes-please"}]
                ),
                TypeError,
                (
                    "widget 'alpha': attribute 'active' expects a flag; got text "
                    "'yes-please'"
                ),
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    entries=[{"id": "alpha", "name": "first", "environment": ["MODE"]}]
                ),
                TypeError,
                "widget 'alpha': attribute 'environment' expects a map; got list",
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    entries=[{"id": "alpha", "name": "first", "mode": "turbo"}]
                ),
                ValueError,
                (
                    "widget 'alpha': attribute 'mode' must be one of ['fast', 'safe']; "
                    "got 'turbo'"
                ),
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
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
                TestsFlextUtilitiesEntry.widget_document(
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
                (
                    "widget 'alpha': attribute 'url' is not allowed when transport is "
                    "'stdio'"
                ),
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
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
                TestsFlextUtilitiesEntry.widget_document(rules={"id": {}}),
                ValueError,
                "kind 'widget': 'id' is a reserved entry key",
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    rules={"count": {"syntax": "number", "min": 1}}
                ),
                ValueError,
                "kind 'widget': attribute 'count' has unknown schema key 'min'",
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    rules={"count": {"syntax": "number", "many": True}}
                ),
                ValueError,
                (
                    "kind 'widget': attribute 'count' uses 'many' with syntax "
                    "'number'; 'many' requires 'text'"
                ),
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    rules={"credential": {"syntax": "entry"}}
                ),
                ValueError,
                (
                    "kind 'widget': attribute 'credential' uses syntax 'entry' without "
                    "'kind'"
                ),
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    rules={"credential": {"syntax": "entry", "kind": "missing"}}
                ),
                ValueError,
                (
                    "kind 'widget': attribute 'credential' references unknown kind "
                    "'missing'"
                ),
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
                    rules={"count": {"syntax": "number", "default": "x"}}
                ),
                TypeError,
                (
                    "kind 'widget': attribute 'count' default expects a number; got "
                    "text "
                    "'x'"
                ),
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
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
                TestsFlextUtilitiesEntry.widget_document(
                    entries=[
                        {
                            "id": "alpha",
                            "name": "first",
                            "kind": "credential",
                        }
                    ]
                ),
                ValueError,
                (
                    "widget 'alpha': kind 'credential' does not match collection kind "
                    "'widget'"
                ),
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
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
                TestsFlextUtilitiesEntry.widget_document(entries=["alpha"]),
                TypeError,
                (
                    "kind 'widget': entry at position 0 must be a mapping; got text "
                    "'alpha'"
                ),
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(entries=[{"name": "first"}]),
                ValueError,
                "kind 'widget': entry at position 0 has no valid 'id'",
            ),
            (
                TestsFlextUtilitiesEntry.widget_document(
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
                TestsFlextUtilitiesEntry.widget_document(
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

    @staticmethod
    def widget_document(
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


__all__: list[str] = ["TestsFlextUtilitiesEntry"]
