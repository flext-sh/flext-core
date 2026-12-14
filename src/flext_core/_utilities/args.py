"""Utilities module - FlextUtilitiesArgs.

Extracted from flext_core for better modularity.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import MutableSequence
from typing import TYPE_CHECKING

import flext_core
from flext_core import t

if TYPE_CHECKING:
    from collections.abc import Mapping

    from flext_core import p


class FlextUtilitiesArgs:
    """Utilities for model-based option parsing."""

    @staticmethod
    def parse_model[M: t.BaseModelType](
        kwargs: Mapping[str, t.JsonPayload],
        model_cls: t.ModelClass[M],
        *,
        allow_empty: bool = True,
    ) -> p.Result[M]:
        """Parse kwargs directly into a Pydantic model with detailed error collection.

        Args:
            kwargs: Dictionary of arguments.
            model_cls: BaseModel subclass to populate.
            allow_empty: If true, empty kwargs will validate empty model
                instances successfully.

        Returns:
            Result containing hydrated model, or detailed string of failed
            validation fields.

        """
        if not kwargs and allow_empty:
            empty_kwargs: t.JsonMapping = {}
            kwargs = empty_kwargs
        try:
            return flext_core.r[M].ok(model_cls.model_validate(kwargs))
        except flext_core.c.EXC_ATTR_RUNTIME_VALIDATION as exc:
            return flext_core.r[M].fail_op("parse options model", exc)

    @staticmethod
    def resolve_options[P, M: t.BaseModelType](
        options: P | None,
        kwargs: Mapping[str, t.JsonPayload],
        model_cls: t.ModelClass[M],
        *,
        allow_empty: bool = True,
    ) -> p.Result[P | M]:
        """Resolve options from a pre-instantiated model or kwargs concisely.

        Reduces boilerplate by returning an r[M] which callers can unwrap_or()
        or gracefully fail.

        Returns:
            The resulting ``p.Result[M]``.

        """
        if options is not None:
            return flext_core.r[P | M].ok(options)
        return FlextUtilitiesArgs.parse_model(
            kwargs,
            model_cls,
            allow_empty=allow_empty,
        )


__all__: MutableSequence[str] = ["FlextUtilitiesArgs"]
