"""Example models for ex11.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import Annotated

import flext_core
from examples import p
from flext_core import m


class ExamplesFlextModelsEx11:
    """Examples namespace wrapper for ex11 models."""

    class Payload(m.Value):
        text: Annotated[str, m.Field(description="Payload text content")]

    class ServiceHandlerConfig(m.BaseModel):
        enabled: Annotated[
            bool,
            m.Field(description="Whether the service is enabled"),
        ] = True

    class ServiceHandlerLike(m.BaseModel):
        message_type: Annotated[
            type[p.Value],
            m.Field(description="Message type handled by this handler"),
        ] = m.Value

        @staticmethod
        def handle(message: p.Examples.Payload) -> p.Result[str]:
            return flext_core.r[str].ok(message.text)

    class ProcessorProtocolGood(m.Value):
        status: Annotated[str, m.Field(description="Processing outcome status")] = "ok"

    class ProcessorProtocolBad(m.Value):
        status: Annotated[str, m.Field(description="Processing failure status")] = "bad"


__all__: list[str] = ["ExamplesFlextModelsEx11"]
