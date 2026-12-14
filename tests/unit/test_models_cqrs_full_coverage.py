"""Behavioral tests for the FlextModels CQRS public contract.

These tests exercise only the observable public surface of the CQRS models
(``Pagination``, ``Query``, ``Command``, ``Event``, ``Handler`` and the
``FlextMessage`` discriminated union) through the ``m`` / ``c`` facades. No
private attributes, internal collaborators, or module internals are touched.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import flext_infra

from tests import c, m, tm, u


class TestsFlextCoreModelsCqrs:
    """Public-contract behavior of the CQRS models."""

    # ------------------------------------------------------------------ #
    # Pagination                                                         #
    # ------------------------------------------------------------------ #
    @staticmethod
    def test_pagination_applies_documented_defaults() -> None:
        """Test pagination applies documented defaults."""
        page = m.Pagination()

        tm.that(page.page, eq=c.FIRST_PAGE_INDEX)
        tm.that(page.size, eq=c.DEFAULT_PAGE_SIZE)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("page", "size"),
        [
            (c.FIRST_PAGE_INDEX, c.MIN_PAGE_SIZE),
            (c.FIRST_PAGE_INDEX + 2, c.DEFAULT_PAGE_SIZE),
            (c.FIRST_PAGE_INDEX + 1, c.MAX_PAGE_SIZE),
            (c.FIRST_PAGE_INDEX + 9, c.DEFAULT_PAGE_SIZE),
        ],
    )
    def test_pagination_limit_equals_size(page: int, size: int) -> None:
        """Test pagination limit equals size."""
        tm.that(m.Pagination(page=page, size=size).limit, eq=size)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("completed_pages", "size"),
        [
            (0, c.MIN_PAGE_SIZE),
            (1, c.DEFAULT_PAGE_SIZE),
            (2, c.MAX_PAGE_SIZE),
            (4, c.DEFAULT_PAGE_SIZE),
        ],
    )
    def test_pagination_offset_is_derived_from_page_and_size(
        completed_pages: int,
        size: int,
    ) -> None:
        """Test pagination offset is derived from page and size."""
        pagination = m.Pagination(page=c.FIRST_PAGE_INDEX + completed_pages, size=size)
        tm.that(pagination.offset, eq=completed_pages * size)

    @staticmethod
    def test_pagination_exposes_computed_fields_in_dump() -> None:
        """Test pagination exposes computed fields in dump."""
        dumped = m.Pagination(
            page=c.FIRST_PAGE_INDEX + 1,
            size=c.DEFAULT_PAGE_SIZE,
        ).model_dump()

        tm.that(dumped["limit"], eq=c.DEFAULT_PAGE_SIZE)
        tm.that(dumped["offset"], eq=c.DEFAULT_PAGE_SIZE)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "size",
        [c.MIN_PAGE_SIZE - 1, c.MAX_PAGE_SIZE + 1, c.MAX_PAGE_SIZE + 2],
    )
    def test_pagination_rejects_size_outside_configured_bounds(size: int) -> None:
        """Configured pagination bounds reject values on either side."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError):
            m.Pagination(size=size)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("page", "size"),
        [(0, c.MIN_PAGE_SIZE), (c.FIRST_PAGE_INDEX, 0), (-1, c.MIN_PAGE_SIZE)],
    )
    def test_pagination_rejects_non_positive_bounds(page: int, size: int) -> None:
        """Test pagination rejects non positive bounds."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError):
            m.Pagination(page=page, size=size)

    # ------------------------------------------------------------------ #
    # Query pagination coercion                                          #
    # ------------------------------------------------------------------ #
    @staticmethod
    def test_query_defaults_to_a_pagination_instance() -> None:
        """Test query defaults to a pagination instance."""
        query = m.Query()

        tm.that(query.pagination, is_=m.Pagination)
        tm.that(query.pagination.page, eq=c.FIRST_PAGE_INDEX)
        tm.that(query.pagination.size, eq=c.DEFAULT_PAGE_SIZE)
        tm.that(query.message_type, eq=c.HandlerMode.QUERY)

    @staticmethod
    def test_query_coerces_pagination_mapping_including_stringified_ints() -> None:
        """Test query coerces pagination mapping including stringified ints."""
        query = m.Query.model_validate({
            "pagination": {
                "page": str(c.FIRST_PAGE_INDEX + 3),
                "size": str(c.DEFAULT_PAGE_SIZE),
            },
            "filters": {},
        })

        tm.that(query.pagination, is_=m.Pagination)
        tm.that(query.pagination.page, eq=c.FIRST_PAGE_INDEX + 3)
        tm.that(query.pagination.size, eq=c.DEFAULT_PAGE_SIZE)

    @staticmethod
    def test_query_uses_default_pagination_when_none_supplied() -> None:
        """Test query uses default pagination when none supplied."""
        query = m.Query.model_validate({"pagination": None, "filters": {}})

        tm.that(query.pagination, is_=m.Pagination)
        tm.that(query.pagination.page, eq=c.FIRST_PAGE_INDEX)

    @staticmethod
    def test_query_rejects_invalid_pagination() -> None:
        """Invalid explicit pagination retains its native validation failure."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError):
            m.Query.model_validate({
                "pagination": {"size": c.MAX_PAGE_SIZE + 1},
                "filters": {},
            })

    @staticmethod
    def test_query_subclass_pagination_override_is_honored() -> None:
        """Test query subclass pagination override is honored."""

        class CustomQuery(m.Query):
            class Pagination(m.Pagination):
                pass

        query = CustomQuery.model_validate({
            "pagination": {"page": c.FIRST_PAGE_INDEX, "size": c.MIN_PAGE_SIZE},
            "filters": {},
        })

        tm.that(type(query.pagination) is CustomQuery.Pagination, truth=True)
        tm.that(query.pagination.page, eq=c.FIRST_PAGE_INDEX)
        tm.that(query.pagination.size, eq=c.MIN_PAGE_SIZE)

    # ------------------------------------------------------------------ #
    # Command / Event identity                                           #
    # ------------------------------------------------------------------ #
    @staticmethod
    def test_command_has_default_type_and_generated_id() -> None:
        """Test command has default type and generated id."""
        command = m.Command()

        tm.that(command.message_type, eq=c.HandlerMode.COMMAND)
        tm.that(command.command_type, eq=c.DEFAULT_COMMAND_TYPE)
        tm.that(command.command_id.startswith("cmd_"), truth=True)

    @staticmethod
    def test_command_generates_unique_ids() -> None:
        """Test command generates unique ids."""
        tm.that(m.Command().command_id, ne=m.Command().command_id)

    @staticmethod
    def test_command_accepts_explicit_type() -> None:
        """Test command accepts explicit type."""
        tm.that(m.Command(command_type="run").command_type, eq="run")

    @staticmethod
    def test_event_has_event_type_and_generated_id() -> None:
        """Test event has event type and generated id."""
        event = m.Event(event_type="created", aggregate_id="agg-1")

        tm.that(event.message_type, eq=c.HandlerType.EVENT)
        tm.that(event.event_type, eq="created")
        tm.that(event.event_id.startswith("evt_"), truth=True)

    # ------------------------------------------------------------------ #
    # Handler                                                            #
    # ------------------------------------------------------------------ #
    @staticmethod
    def test_handler_stores_identity_and_defaults_mode_to_command() -> None:
        """Test handler stores identity and defaults mode to command."""
        handler = m.HandlerConfig(
            handler_type=c.HandlerType.QUERY,
            handler_id="h-1",
            handler_name="handler",
        )

        tm.that(handler.handler_id, eq="h-1")
        tm.that(handler.handler_name, eq="handler")
        tm.that(handler.handler_type, eq=c.HandlerType.QUERY)
        tm.that(handler.handler_mode, eq=c.HandlerType.COMMAND)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "handler_type",
        [c.HandlerType.COMMAND, c.HandlerType.QUERY, c.HandlerType.EVENT],
    )
    def test_handler_accepts_each_handler_type(
        handler_type: c.HandlerType,
    ) -> None:
        """Test handler accepts each handler type."""
        handler = m.HandlerConfig(
            handler_type=handler_type, handler_id="h", handler_name="n"
        )

        tm.that(handler.handler_type, eq=handler_type)

    @staticmethod
    def test_handler_rejects_empty_identity() -> None:
        """Test handler rejects empty identity."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError):
            m.HandlerConfig(
                handler_type=c.HandlerType.COMMAND,
                handler_id="",
                handler_name="",
            )

    # ------------------------------------------------------------------ #
    # FlextMessage discriminated union                                   #
    # ------------------------------------------------------------------ #
    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("payload", "expected_cls"),
        [
            ({"message_type": c.HandlerMode.COMMAND, "command_type": "run"}, m.Command),
            ({"message_type": c.HandlerMode.QUERY, "filters": {}}, m.Query),
            (
                {
                    "message_type": c.HandlerType.EVENT,
                    "event_type": "created",
                    "aggregate_id": "agg-1",
                },
                m.Event,
            ),
        ],
    )
    def test_flext_message_union_discriminates_on_message_type(
        payload: Mapping[str, str | Mapping[str, str]],
        expected_cls: type,
    ) -> None:
        """Test flext message union discriminates on message type."""
        adapter = u.type_adapter(m.FlextMessage.__value__)

        parsed = adapter.validate_python(payload)

        tm.that(isinstance(parsed, expected_cls), truth=True)
        message = cast("m.Command | m.Query | m.Event", parsed)
        tm.that(message.message_type, eq=payload["message_type"])
