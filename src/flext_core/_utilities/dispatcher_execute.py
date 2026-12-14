"""Handler execution helper extracted from FlextDispatcher.

Encapsulates the success/failure pipeline that runs a resolved
``p.RoutedHandlerCallable`` against a routable message and adapts the
return value (``r[T]`` or raw payload) to the dispatcher's canonical
``r[t.JsonPayload]`` contract. Exposed through the utility facade and consumed
by ``FlextDispatcher``.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import cast

import flext_core
from flext_core import _utilities, p, t


class FlextUtilitiesDispatcherExecute:
    """Handler execution helper extracted from FlextDispatcher."""

    @staticmethod
    def _adapt_dispatcher_output(
        raw_output: t.JsonPayload | p.Result[t.JsonPayload] | None,
        dispatch_result: type[flext_core.r[t.JsonPayload]],
    ) -> p.Result[t.JsonPayload]:
        result: p.Result[t.JsonPayload]
        if raw_output is None:
            result = dispatch_result.fail_op(
                "validate handler return payload",
                flext_core.c.ERR_HANDLER_RETURNED_NONE,
            )
        elif isinstance(raw_output, p.Result):
            if raw_output.failure:
                result = dispatch_result.from_failure(raw_output)
            else:
                output_value = raw_output.value
                if _utilities.FlextUtilitiesGuardsTypeCore.container_value(
                    output_value
                ):
                    payload: t.JsonPayload = output_value
                    result = dispatch_result.ok(payload)
                elif _utilities.FlextUtilitiesGuardsTypeModel.pydantic_model(
                    output_value
                ):
                    model_payload: t.JsonPayload = output_value
                    result = dispatch_result.ok(model_payload)
                else:
                    result = dispatch_result.fail_op(
                        "validate handler success payload",
                        flext_core.c.ERR_HANDLER_RETURNED_NON_CONTAINER_SUCCESS_RESULT,
                    )
        elif _utilities.FlextUtilitiesGuardsTypeCore.container_value(
            raw_output
        ) or _utilities.FlextUtilitiesGuardsTypeModel.pydantic_model(raw_output):
            result = dispatch_result.ok(raw_output)
        else:
            result = dispatch_result.fail_op(
                "validate handler return payload",
                flext_core.c.ERR_HANDLER_RETURNED_NON_CONTAINER_VALUE,
            )
        return result

    @staticmethod
    def _normalize_dispatcher_output(
        raw_candidate: t.JsonPayload | p.ResultView[t.JsonPayload] | None,
        dispatch_result: type[flext_core.r[t.JsonPayload]],
    ) -> t.JsonPayload | p.Result[t.JsonPayload] | None:
        if isinstance(raw_candidate, flext_core.r):
            return cast("p.Result[t.JsonPayload]", raw_candidate)
        if raw_candidate is None:
            return None
        if isinstance(raw_candidate, p.ResultView):
            return FlextUtilitiesDispatcherExecute._from_result_view(
                raw_candidate,
                dispatch_result,
            )
        if _utilities.FlextUtilitiesGuardsTypeCore.container_value(
            raw_candidate
        ) or _utilities.FlextUtilitiesGuardsTypeModel.pydantic_model(raw_candidate):
            return raw_candidate
        return dispatch_result.fail_op(
            "validate handler return payload",
            flext_core.c.ERR_HANDLER_RETURNED_NON_CONTAINER_VALUE,
        )

    @staticmethod
    def _from_result_view(
        view: p.ResultView[t.JsonPayload],
        dispatch_result: type[flext_core.r[t.JsonPayload]],
    ) -> t.JsonPayload | p.Result[t.JsonPayload]:
        """Adapt one ResultView outcome into the dispatcher result type.

        Returns:
            The resulting ``t.JsonPayload | p.Result[t.JsonPayload]``.

        """
        if view.failure:
            return dispatch_result.from_failure(view)
        success_value = view.value
        if _utilities.FlextUtilitiesGuardsTypeCore.container_value(
            success_value
        ) or _utilities.FlextUtilitiesGuardsTypeModel.pydantic_model(success_value):
            return dispatch_result.ok(success_value)
        return dispatch_result.fail_op(
            "normalize handler result view",
            flext_core.c.ERR_HANDLER_RETURNED_NON_CONTAINER_SUCCESS_RESULT,
        )

    @staticmethod
    def execute_dispatcher_handler(
        *,
        resolved_handler: p.RoutedHandlerCallable,
        message: p.Routable,
    ) -> p.Result[t.JsonPayload]:
        """Execute ``resolved_handler(message)`` and adapt the outcome.

        The adapted outcome type is ``r[JsonPayload]``.

        The handler may return either an ``r[T]`` instance (Result-like
        canonical) or a raw payload (container or Pydantic model). All other
        shapes are rejected with the canonical fail-op messages from the
        enforcement constants.

        Returns:
            The resulting ``p.Result[t.JsonPayload]``.

        """
        dispatch_result = flext_core.r[t.JsonPayload]
        try:
            raw_candidate = resolved_handler(message)
            raw_output = FlextUtilitiesDispatcherExecute._normalize_dispatcher_output(
                raw_candidate,
                dispatch_result,
            )
            return FlextUtilitiesDispatcherExecute._adapt_dispatcher_output(
                raw_output,
                dispatch_result,
            )
        except (
            TypeError,
            ValueError,
            RuntimeError,
            KeyError,
            AttributeError,
            OSError,
            LookupError,
            ArithmeticError,
        ) as exc:
            return dispatch_result.fail_op("execute resolved handler", exc)


__all__ = ["FlextUtilitiesDispatcherExecute"]
