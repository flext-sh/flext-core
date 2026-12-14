"""Dispatcher test helpers for flext-core tests.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, override

from flext_tests import u

import flext_core
from flext_core import h, s
from tests import m, p, t

if TYPE_CHECKING:
    from collections.abc import Callable


class TestsFlextUtilitiesDispatch:
    """Dispatcher test helpers."""

    @staticmethod
    def handler_module(
        name: str,
        **members: p.RegisterableService | p.DispatchableHandler | p.HandlerCallable,
    ) -> t.RegistryModule:
        """Build a discovery module, retaining command-specific handler signatures.

        Returns:
            A module exposing the supplied members without import patches.

        """
        module = ModuleType(name)
        for member_name, value in members.items():
            setattr(module, member_name, value)
        return module

    class HandlerService(s):
        """Real service methods consumed by the class-discovery contract."""

        response_prefix: str = ""

        @h.handler(command=m.Command, options=m.DecoratorConfig(priority=100))
        def create(self, request: p.CommandRoutable) -> p.Result[str]:
            return flext_core.r[str].ok(self.response_prefix + request.command_type)

        @h.handler(command=m.Event, options=m.DecoratorConfig(priority=50))
        def delete(self, _request: p.Routable) -> p.Result[str]:
            return flext_core.r[str].ok(self.response_prefix + "deleted")

        @h.handler(
            command=m.Tests.RegistryQuery, options=m.DecoratorConfig(priority=10)
        )
        def query(self, _request: p.Routable) -> p.Result[str]:
            return flext_core.r[str].ok(self.response_prefix + "queried")

        def plain(self, _request: p.Routable) -> p.Result[str]:
            return flext_core.r[str].ok(self.response_prefix + "plain")

    class InheritedHandlerService(HandlerService):
        """An inherited API changes only the explicitly overridden operation."""

        @override
        @h.handler(command=m.Command, options=m.DecoratorConfig(priority=200))
        def create(self, request: p.CommandRoutable) -> p.Result[str]:
            _ = request
            return flext_core.r[str].ok("overridden")

    class PrivateHandlerService(s):
        """Class discovery preserves explicitly decorated private operations."""

        response_prefix: str = ""

        @h.handler(command=m.Command)
        def _private(self, _request: p.Routable) -> p.Result[str]:
            return flext_core.r[str].ok(self.response_prefix + "private")

    class DescriptorHandlerService(s):
        """Native static/class method descriptors keep their declaration metadata."""

        @staticmethod
        @h.handler(command=m.Command)
        def static(_request: p.Routable) -> p.Result[str]:
            return flext_core.r[str].ok("static")

        @classmethod
        @h.handler(command=m.Event)
        def class_method(cls, _request: p.Routable) -> p.Result[str]:
            return flext_core.r[str].ok("class")

    class CapabilityHandler(m.Tests.HandlerObservations):
        """Accept command models beyond the request's inferred first route."""

        @staticmethod
        def can_handle(message_type: type) -> bool:
            return issubclass(message_type, m.Command)

        def handle(self, message: p.Tests.InferredCommand) -> p.Result[t.JsonPayload]:
            self.handled.append(message.command_type)
            return flext_core.r[t.JsonPayload].ok(message.command_type)

    class AutoSubscriber(m.Tests.HandlerObservations):
        """Observe any routable publication through the existing capability protocol."""

        @staticmethod
        def can_handle(message_type: type) -> bool:
            _ = message_type
            return True

        def handle(self, message: p.Routable) -> p.Result[t.JsonPayload]:
            self.handled.append(u.resolve_message_route(message))
            return flext_core.r[t.JsonPayload].ok(value=True)

    class Handler(h[t.JsonPayload, t.JsonPayload]):
        """Simple handler used by public registry scenarios."""

        @override
        def handle(self, message: t.JsonPayload) -> p.Result[t.JsonPayload]:
            return flext_core.r[t.JsonPayload].ok(message)

    class Middleware:
        """Forward the original model through the middleware contract."""

        @staticmethod
        def process[TResult](
            command: p.BaseModel,
            next_handler: Callable[[p.BaseModel], p.Result[TResult]],
        ) -> p.Result[TResult]:
            """Return the next handler's result without replacing its payload."""
            return next_handler(command)


__all__: list[str] = ["TestsFlextUtilitiesDispatch"]
