"""Service declarations exercising bytecode listing boundaries.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from builtins import classmethod as class_method
from builtins import property as managed_property
from collections.abc import Callable
from functools import cached_property as cached
from typing import ClassVar

from pydantic import field_validator as validate_field

import flext_core
from flext_core import p, s


def decorate(
    *_values: type, **_options: type
) -> Callable[[Callable[..., p.Result[bool]]], Callable[..., p.Result[bool]]]:
    """Keep the decorated operation unchanged."""
    return lambda function: function


class AnnotationMembers:
    """Excluded names in annotations or defaults are ordinary function metadata."""

    def annotated(self, value: property) -> None:
        """Keep a property annotation."""

    def defaulted(self, value: type = staticmethod) -> None:
        """Keep a staticmethod default."""

    @decorate(property)
    def positional(self) -> p.Result[bool]:
        """Keep a decorator argument."""
        return flext_core.r[bool].ok(value=True)

    @decorate(marker=classmethod)
    def keyword(self) -> p.Result[bool]:
        """Keep a decorator keyword."""
        return flext_core.r[bool].ok(value=True)


class AliasedService(s[bool]):
    """Imported aliases preserve descriptor semantics."""

    limit: int = 1

    @managed_property
    def size(self) -> int:
        """Read the size."""
        return self.limit

    @size.setter
    def size(self, value: int) -> None:
        """Write the size."""
        self.limit = value

    @class_method
    def build(cls) -> int:
        """Build nothing."""
        return 1

    @cached
    def total(self) -> int:
        """Cache the total."""
        return self.limit

    @validate_field("limit")
    def valid_limit(cls, value: int) -> int:
        """Validate the limit."""
        return value

    @decorate(property)
    def positional(self) -> p.Result[bool]:
        """Keep a decorator argument."""
        return flext_core.r[bool].ok(value=True)

    @decorate(marker=classmethod)
    def keyword(self) -> p.Result[bool]:
        """Keep a decorator keyword."""
        return flext_core.r[bool].ok(value=True)


class ShadowBase(s[bool]):
    """Operations can be shadowed by any subclass binding."""

    def property_override(self) -> p.Result[bool]:
        """The child replaces this operation with a property."""
        return flext_core.r[bool].ok(value=True)

    def class_override(self) -> p.Result[bool]:
        """The child replaces this operation with a classmethod."""
        return flext_core.r[bool].ok(value=True)

    def assigned(self) -> p.Result[bool]:
        """The child replaces this operation with a value."""
        return flext_core.r[bool].ok(value=True)

    def run(self) -> p.Result[bool]:
        """Keep the inherited operation."""
        return flext_core.r[bool].ok(value=True)


class ShadowService(ShadowBase):
    """Non-operation bindings hide operations inherited from a base."""

    assigned: ClassVar[None] = None

    @property
    def property_override(self) -> int:
        """Replace the inherited function with a property."""
        return 1

    @classmethod
    def class_override(cls) -> int:
        """Replace the inherited function with a classmethod."""
        return 1


class DeletedBindingService(ShadowService):
    """Deleted class bindings do not remain in the operation catalogue."""

    @property
    def run(self) -> int:
        """Temporarily hide the inherited operation."""
        return 1

    del run

    def removed(self) -> p.Result[bool]:
        """This local operation is deleted before class creation."""
        return flext_core.r[bool].ok(value=True)

    del removed


class AliasedOperationsService(s[bool]):
    """The final binding name determines whether a method alias is public."""

    def run(self) -> p.Result[bool]:
        """Run the shared operation."""
        return flext_core.r[bool].ok(value=True)

    alias = run
    _private_alias = run

    def _hidden(self) -> p.Result[bool]:
        """Expose the private implementation through its public alias."""
        return flext_core.r[bool].ok(value=True)

    exposed = _hidden


class PlainWorker:
    """A class outside the service hierarchy."""

    def run(self) -> None:
        """This method is not a service operation."""


class EmptyService(s[bool]):
    """A service without operations."""


def service_base() -> type[s[bool]]:
    """Provide a computed base whose expression cannot be decoded."""
    return s[bool]


class UndecodableService(service_base()):
    """A computed base is rejected without executing the module."""

    def run(self) -> p.Result[bool]:
        """Run the service."""
        return flext_core.r[bool].ok(value=True)
