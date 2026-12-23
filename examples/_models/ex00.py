"""Example 00 models.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from examples import c, r, t
from examples._models import ExamplesFlextModelsErrors
from flext_core import m

if TYPE_CHECKING:
    from examples import p


class ExamplesFlextModelsEx00:
    """Example 00 model namespace."""

    class UserProfile(m.Entity):
        """User profile transport model."""

        name: Annotated[str, m.Field(min_length=1, description="User display name")]
        email: Annotated[str, m.Field(min_length=1, description="User email address")]
        status: Annotated[c.Status, m.Field(description="User account status")] = (
            c.Status.ACTIVE
        )

        def activate(self) -> p.Result[bool]:
            """Activate user once.

            Returns:
                The resulting ``p.Result[bool]``.

            """
            if self.status == c.Status.ACTIVE:
                return r[bool].fail("Already active")
            self.status = c.Status.ACTIVE
            return r[bool].ok(value=True)

    class UserInput(m.Value):
        """Raw user input model."""

        name: Annotated[str, m.Field(min_length=1, description="User display name")]
        email: Annotated[str, m.Field(min_length=1, description="User email address")]

        @m.field_validator("name", "email", mode="before")
        @classmethod
        def validate_non_empty_text(cls, value: t.JsonPayload) -> str:
            """Validate text input.

            Returns:
                The resulting ``str``.

            Raises:
                TypeError: If ``not isinstance(value, str)``.
                ValueError: If ``not normalized``.

            """
            if not isinstance(value, str):
                raise TypeError(
                    ExamplesFlextModelsErrors.ErrorMessages.EXPECTED_TEXT_INPUT
                )
            normalized = value.strip()
            if not normalized:
                raise ValueError(
                    ExamplesFlextModelsErrors.ErrorMessages.TEXT_INPUT_CANNOT_BE_EMPTY
                )
            return normalized


__all__: list[str] = ["ExamplesFlextModelsEx00"]
