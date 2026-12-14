"""Example models for ex10.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import Annotated

import flext_core
from examples import p
from flext_core import m


class ExamplesFlextModelsEx10:
    """Examples namespace wrapper for ex10 models."""

    class Message(m.Command):
        text: Annotated[str, m.Field(description="Message text content")]

    class DerivedMessage(Message):
        pass

    class ContextPayload(m.Value):
        text: Annotated[str, m.Field(description="Text payload for context")]

    class Entity(m.Value):
        unique_id: Annotated[str, m.Field(description="Unique identifier for entity")]

    class ProcessorGood(m.Value):
        marker: Annotated[
            str,
            m.Field(description="Marker indicating successful processing"),
        ] = "good"

        @staticmethod
        def process() -> bool:
            return True

    class ProcessorBad(m.Value):
        marker: Annotated[
            str,
            m.Field(description="Marker indicating failed processing"),
        ] = "bad"

    class ProtocolHandler(m.BaseModel):
        message_type: Annotated[
            type[p.Command],
            m.Field(description="Message type for protocol handler"),
        ] = m.Command

        @staticmethod
        def handle(message: p.Examples.Message) -> p.Result[str]:
            return flext_core.r[str].ok(message.text)


__all__: list[str] = ["ExamplesFlextModelsEx10"]
