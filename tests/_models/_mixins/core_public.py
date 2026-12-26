"""Core public model helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, MutableSequence, Sequence
from datetime import date, datetime
from typing import Annotated, ClassVar, Self

from flext_core import m
from tests import c, t


class TestsFlextModelsCorePublic:
    """Core public model helpers."""

    class RegistryQuery(m.Query):
        """A routed query used alongside the canonical command in registry tests."""

        query_type: str | None = "registry-query"

    class HandlerObservations(m.ManagedModel):
        """Owned effects recorded by an actual capability-based test handler."""

        handled: MutableSequence[str] = m.Field(default_factory=list)

    class ConfigSection(m.ContractModel):
        """Strict config section whose date admits no text."""

        approved: date

    class ConnectionSettings(m.BaseModel):
        """A validated network port used in nested settings updates."""

        port: t.PortNumber = c.LDAP_PORT

    class PortKey(ConnectionSettings, frozen=True):
        """Hashable settings key with the same validation as a connection."""

    class ConfigSections(m.ContractModel):
        """Config section fed by a nested directory."""

        nibo_base: TestsFlextModelsCorePublic.ConfigSection

    class ConfigDomain(m.ContractModel):
        """Config root section fed by an envelope file and by its own directory."""

        reply: str
        layouts: TestsFlextModelsCorePublic.ConfigSections

    class BinaryContract(m.ContractModel):
        """Binary contract exercising the public JSON persistence boundary."""

        payload: bytes

    class DispatchRequest(m.BaseModel):
        """Request shape used by generator behavior tests.

        It shows its input like a foreign model does, so a test of a failure or of
        the log proves that the route hides the input, not the model.
        """

        model_config: ClassVar[t.ConfigDict] = m.ConfigDict(
            frozen=True, hide_input_in_errors=False
        )

        command_name: str
        tenant: str
        environment: str

    class DispatchAudit(m.BaseModel):
        """Dispatch audit payload used by generator behavior tests."""

        model_config: ClassVar[t.ConfigDict] = m.ConfigDict(frozen=True)

        correlation_id: str
        command_id: str
        event_id: str
        replay_key: str
        opaque_id: str
        aggregate_id: str
        emitted_at: str
        generated_at: datetime

    class QueryAudit(m.BaseModel):
        """Query audit payload used by generator behavior tests."""

        model_config: ClassVar[t.ConfigDict] = m.ConfigDict(frozen=True)

        request_id: str
        explicit_id: str
        lookup_id: str
        query_id: str
        event_channel_id: str
        ulid_token: str
        manual_id: str
        external_token: str

    class OrchestrationAudit(m.BaseModel):
        """Orchestration audit payload used by generator behavior tests."""

        model_config: ClassVar[t.ConfigDict] = m.ConfigDict(frozen=True)

        entity_id: str
        batch_id: str
        transaction_id: str
        saga_id: str
        timestamped_batch_id: str
        explicit_uuid: str

    class DispatchEnvelope(m.BaseModel):
        """Normalized dispatch metadata payload used by type-guard tests."""

        model_config: ClassVar[t.ConfigDict] = m.ConfigDict(frozen=True)

        command_name: str
        correlation_id: str
        attempt_count: int
        tags: Sequence[str]
        started_at: datetime

    class ManifestSnapshot(m.BaseModel):
        """Manifest snapshot used by public text-helper tests."""

        model_config: ClassVar[t.ConfigDict] = m.ConfigDict(frozen=True)

        app_id: str
        normalized_key: str
        manifest_path: str
        manifest_content: str

    class BootstrapSnapshot(m.BaseModel):
        """Bootstrap snapshot used by public settings-helper tests."""

        model_config: ClassVar[t.ConfigDict] = m.ConfigDict(frozen=True)

        env_file: str
        process_environment: Mapping[str, str]
        log_level: str

    class PublicPayload(m.BaseModel):
        """Payload model used to exercise the public Pydantic facade."""

        model_config: ClassVar[t.ConfigDict] = m.ConfigDict(populate_by_name=True)

        raw_name: Annotated[str, m.Field(alias="rawName")]
        visits: int = 0
        _events: list[str] = m.PrivateAttr(default_factory=list)

        @m.field_validator("raw_name")
        @classmethod
        def normalize_name(cls, value: str) -> str:
            return value.strip().title()

        @m.model_validator(mode="after")
        def record_validation(self) -> Self:
            self._events.append("validated")
            return self

        @m.computed_field
        @property
        def label(self) -> str:
            return f"{self.raw_name}:{self.visits}"

        @m.field_serializer("visits")
        @staticmethod
        def serialize_visits(value: int) -> str:
            return f"{value} visits"

    class KwargsComputedPayload(m.BaseModel):
        """Computed field through the kwargs-only ``computed_field`` overload."""

        raw: str

        @m.computed_field(alias="upperLabel", description="Uppercase label")
        @property
        def label(self) -> str:
            return self.raw.upper()

    class PlainSerializedPayload(m.BaseModel):
        """Model serialized through the bare plain model serializer."""

        name: str

        @m.model_serializer
        def serialize(self) -> str:
            return self.name


__all__: list[str] = ["TestsFlextModelsCorePublic"]
