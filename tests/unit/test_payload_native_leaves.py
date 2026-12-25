"""Native payload leaves keep their value and type at the JSON boundary.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal

import flext_infra

from tests import FlextDispatcher, m, p, t, tm, u


class TestsFlextCorePayloadNativeLeaves:
    """Amounts, dates and timestamps are never read as one another."""

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "value",
        [
            Decimal("1500.00"),
            date(2026, 12, 24),
            datetime(2026, 12, 24, 1, 30, tzinfo=UTC),
            datetime(2026, 12, 24, 1, 30, tzinfo=timezone(timedelta(hours=-3))),
        ],
        ids=["decimal", "date", "datetime-utc", "datetime-offset"],
    )
    def test_mapping_values_serialize_like_the_same_top_level_value(
        value: t.JsonPayload,
    ) -> None:
        """Wrapping a value in a mapping never changes its JSON form or type."""
        expected = u.to_jsonable_python(value)
        tm.that(u.normalize_to_json_value(value), eq=expected)
        tm.that(u.normalize_to_json_value({"field": value}), eq={"field": expected})
        tm.that(u.normalize_to_json_mapping({"field": value}), eq={"field": expected})
        stored = m.ConfigMap.model_validate({"field": value}).root["field"]
        tm.that(stored, eq=value)
        tm.ok(type(stored) is type(value))
        tm.that(u.normalize_to_container(stored), eq=expected)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("value", "equal"),
        [
            (Decimal("2.5"), Decimal("2.50")),
            (date(2026, 12, 24), date(2026, 12, 24)),
        ],
        ids=["decimal", "date"],
    )
    def test_stored_leaf_behaves_as_native_data_everywhere(
        value: t.JsonPayload, equal: t.JsonPayload
    ) -> None:
        """Handlers, extraction, registration and hashing admit the same leaves."""
        dispatcher = FlextDispatcher()

        def handler(_message: p.Routable) -> t.JsonPayload:
            return value

        tm.ok(dispatcher.register_handler(handler, message_type="leaf"))
        tm.that(tm.ok(dispatcher.dispatch(m.Command(command_type="leaf"))), eq=value)
        stored = m.ConfigMap(root={"field": value})
        tm.that(tm.ok(u.extract(stored, "field")), eq=value)
        tm.ok(u.registry_same_value(value, equal))
        tm.that(
            u.hash_value_object_by_value(value), eq=u.hash_value_object_by_value(equal)
        )

    @staticmethod
    def test_encoded_number_is_never_read_as_a_timestamp() -> None:
        """Bytes have no payload form, even when they spell an epoch offset."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError):
            m.ConfigMap.model_validate({"field": b"1500"})

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("document", "expected"),
        [
            ('{"field": "1500.00"}', "1500.00"),
            ('{"field": "2026-12-24"}', "2026-12-24"),
            ('{"field": "2026-12-24T01:30:00Z"}', "2026-12-24T01:30:00Z"),
            ('{"field": 1500.5}', 1500.5),
            ('{"field": 1500}', 1500),
            ('{"field": true}', True),
            ('{"field": null}', None),
        ],
        ids=[
            "amount-text",
            "date-text",
            "datetime-text",
            "float",
            "int",
            "bool",
            "null",
        ],
    )
    def test_json_document_keeps_its_own_types(
        document: str, expected: t.JsonPayload
    ) -> None:
        """Reading JSON text never promotes a value to a native leaf."""
        loaded = m.ConfigMap.model_validate_json(document)
        reloaded = m.ConfigMap.model_validate_json(loaded.model_dump_json())
        for stored in (loaded.root["field"], reloaded.root["field"]):
            tm.that(stored, eq=expected)
            tm.ok(type(stored) is type(expected))

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "payload",
        [
            {"field": {"amount": Decimal("1500.00")}},
            {"field": [Decimal("1500.00")]},
        ],
    )
    def test_nested_amount_is_rejected_instead_of_changed(
        payload: p.GuardInput,
    ) -> None:
        """Nested collections admit JSON only; an amount there fails loudly."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError):
            u.normalize_to_json_value(payload)


__all__: tuple[str, ...] = ("TestsFlextCorePayloadNativeLeaves",)
