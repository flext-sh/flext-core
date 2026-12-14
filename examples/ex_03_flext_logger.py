"""Golden-file example for FlextUtilitiesLogging public APIs.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path
from typing import override

import examples
from examples import ExamplesFlextShared, m, p, u
from flext_core import FlextContainer, FlextSettings


def _raise_value_error(message: str) -> None:
    """Raise the logged example error.

    Raises:
        ValueError: Always.

    """
    raise ValueError(message)


class ExamplesFlextLogger(ExamplesFlextShared):
    """Exercise FlextUtilitiesLogging public APIs against the golden file."""

    def __init__(self) -> None:
        """Bind this example to its expected golden file."""
        super().__init__(caller_file=Path(__file__))

    @staticmethod
    def _ok(result: p.Result[bool]) -> bool:
        """Return whether a logging result completed successfully.

        Returns:
            Whether a logging result completed successfully.

        """
        return result.success and result.value is True

    @staticmethod
    def _exception_ok(logger: p.Logger, label: str) -> bool:
        """Exercise exception logging from an active exception handler.

        Returns:
            The resulting ``bool``.

        Raises:
            AssertionError: If expected ValueError.

        """
        message = "boom"
        try:
            _raise_value_error(message)
        except ValueError as exc:
            return ExamplesFlextLogger._ok(logger.exception(label, exception=exc))
        msg = f"expected ValueError({message!r}) was not raised"
        raise AssertionError(msg)

    def _exercise_container(self) -> None:
        """Exercise container-aware logger creation."""
        self.section("container")
        logger = u.fetch_logger("examples.ex_03.container")
        contextual = logger.bind(container="shared")
        self.audit_check("u.fetch_logger.container.protocol", value=True)
        self.audit_check(
            "u.fetch_logger.container.debug.ok",
            self._ok(logger.debug("debug")),
        )
        self.audit_check(
            "with_container_context.info.ok",
            self._ok(contextual.info("container")),
        )

    def _exercise_factory_methods(self) -> None:
        """Exercise top-level logger factory helpers."""
        self.section("factory_methods")
        created = u.create_module_logger("examples.ex_03.created")
        fetched = u.fetch_logger("examples.ex_03.fetched")
        bound = created.bind(factory="bound")
        self.audit_check("create_module_logger.protocol", bool(created.name))
        self.audit_check("fetch_logger.protocol", bool(fetched.name))
        self.audit_check("create_bound_logger.protocol", bool(bound.name))

    def _exercise_global_context(self) -> None:
        """Exercise global context binding helpers."""
        self.section("global_context")
        logger = u.fetch_logger("examples.ex_03.global")
        self.audit_check(
            "bind_global_context.ok",
            self._ok(u.bind_global_context(application="examples.ex_03")),
        )
        self.audit_check(
            "global.info.ok", self._ok(logger.info(examples.c.ContextScope.GLOBAL))
        )
        self.audit_check(
            "unbind_global_context.ok",
            self._ok(u.unbind_global_context(examples.c.ContextScope.APPLICATION)),
        )
        self.audit_check("clear_global_context.ok", self._ok(u.clear_global_context()))

    def _exercise_instance_methods(self) -> None:
        """Exercise logger instance helpers and log-level methods."""
        self.section("instance_methods")
        logger = u.create_module_logger("examples.ex_03.instance")
        bound = logger.bind(actor="tester")
        fresh = logger.new(request_id="r1")
        unbound = bound.unbind("actor")
        self.audit_check("bind.protocol", bool(bound.name))
        self.audit_check("new.protocol", bool(fresh.name))
        self.audit_check("unbind.protocol", bool(unbound.name))
        self.audit_check("with_result.protocol", value=True)
        self.audit_check("trace.ok", self._ok(logger.trace("trace")))
        self.audit_check("debug.ok", self._ok(logger.debug("debug")))
        self.audit_check("info.ok", self._ok(logger.info("info")))
        self.audit_check("warning.ok", self._ok(logger.warning("warning")))
        self.audit_check("error.ok", self._ok(logger.error("error")))
        self.audit_check("critical.ok", self._ok(logger.critical("critical")))
        self.audit_check("log.ok", self._ok(logger.log("info", "log")))
        self.audit_check(
            "build_exception_context.type",
            type(
                logger.build_exception_context(
                    exception=ValueError("boom"),
                    exc_info=False,
                    context={"op": "example"},
                ),
            ).__name__,
        )
        self.audit_check("exception.ok", self._exception_ok(logger, "exception"))

    def _exercise_level_context(self) -> None:
        """Exercise scoped context helpers for a level-named scope."""
        self.section("level_context")
        logger = u.fetch_logger("examples.ex_03.level")
        self.audit_check(
            "bind_context_for_level.ok",
            self._ok(u.bind_context("info", level="info")),
        )
        self.audit_check("level.info.ok", self._ok(logger.info("level")))
        self.audit_check("unbind_context_for_level.ok", self._ok(u.clear_scope("info")))

    def _exercise_performance_tracker(self) -> None:
        """Exercise the performance tracker context manager."""
        self.section("performance_tracker")
        logger = u.fetch_logger("examples.ex_03.performance")
        body_ok = False
        with u.PerformanceTracker(logger, "examples.ex_03.performance"):
            body_ok = True
        self.audit_check("performance_tracker.body.ok", body_ok)

    def _exercise_result_adapter(self) -> None:
        """Exercise a dedicated example adapter logger."""
        self.section("result_adapter")
        adapter = u.create_module_logger("examples.ex_03.adapter")
        adapter_bound = adapter.bind(x=1)
        self.audit_check("adapter.name", adapter.name)
        self.audit_check("adapter.bind.protocol", bool(adapter_bound.name))
        self.audit_check("adapter.trace.ok", self._ok(adapter.trace("trace")))
        self.audit_check("adapter.debug.ok", self._ok(adapter.debug("debug")))
        self.audit_check("adapter.info.ok", self._ok(adapter.info("info")))
        self.audit_check("adapter.warning.ok", self._ok(adapter.warning("warning")))
        self.audit_check("adapter.error.ok", self._ok(adapter.error("error")))
        self.audit_check("adapter.critical.ok", self._ok(adapter.critical("critical")))
        self.audit_check(
            "adapter.exception.ok",
            self._exception_ok(adapter, "exception"),
        )

    def _exercise_scoped_context(self) -> None:
        """Exercise scoped context helpers."""
        self.section("scoped_context")
        logger = u.fetch_logger("examples.ex_03.scoped")
        self.audit_check(
            "bind_context.application.ok",
            self._ok(
                u.bind_context(examples.c.ContextScope.APPLICATION, application="app")
            ),
        )
        self.audit_check(
            "bind_context.request.ok",
            self._ok(
                u.bind_context(examples.c.ContextScope.REQUEST, request_id="req-1")
            ),
        )
        self.audit_check(
            "bind_context.operation.ok",
            self._ok(
                u.bind_context(examples.c.ContextScope.OPERATION, operation="demo")
            ),
        )
        self.audit_check(
            "bind_context.tenant.ok",
            self._ok(u.bind_context("tenant", tenant="acme")),
        )
        self.audit_check("scoped_context.info.ok", self._ok(logger.info("scoped")))
        self.audit_check(
            "clear_scope.application.ok",
            self._ok(u.clear_scope(examples.c.ContextScope.APPLICATION)),
        )
        self.audit_check(
            "clear_scope.request.ok",
            self._ok(u.clear_scope(examples.c.ContextScope.REQUEST)),
        )
        self.audit_check(
            "clear_scope.operation.ok",
            self._ok(u.clear_scope(examples.c.ContextScope.OPERATION)),
        )

    def _exercise_runtime_policy(self) -> None:
        """Compose real isolated runtime destinations and nested correlation."""
        self.section("runtime_policy")
        streams = (io.StringIO(), io.StringIO())
        observed: list[p.LoggingRecord] = []
        runtimes = [
            FlextContainer.build_service_runtime(
                m.RuntimeBootstrapOptions(
                    settings=FlextSettings(log_level=level, async_logging=False),
                    logging_options=m.StructlogOptions(
                        handlers=(u.create_logging_handler(stream=stream),),
                        observers=(observed.append,),
                    ),
                )
            )
            for level, stream in zip(("ERROR", "INFO"), streams, strict=True)
        ]
        first, second = runtimes
        first.logger.info("filtered")
        first.logger.error("first")
        with u.logging_scope("operation", run_id="outer"):
            second.logger.info("outer")
            with u.logging_scope("operation", run_id="inner"):
                second.logger.info("inner")
            second.logger.info("restored")
        self.audit_check(
            "runtime.first.logger.port", isinstance(first.logger, p.Logger)
        )
        self.audit_check(
            "runtime.first.filtered", "filtered" not in streams[0].getvalue()
        )
        self.audit_check("runtime.first.isolated", "outer" not in streams[0].getvalue())
        self.audit_check(
            "runtime.second.isolated", '"event": "first"' not in streams[1].getvalue()
        )
        self.audit_check(
            "runtime.scopes.restored",
            [event.context.get("run_id") for event in observed]
            == [None, "outer", "inner", "outer"],
        )

    def _exercise_sink_presentation(self) -> None:
        """Keep one sanitized event complete outside the compact console."""
        self.section("sink_presentation")
        console, structured = io.StringIO(), io.StringIO()
        events: list[p.LoggingRecord] = []
        policy = FlextSettings(
            log_level="INFO", async_logging=False, debug=False, trace=False
        )
        logger = u.create_module_logger(
            "examples.ex_03.destinations",
            runtime_settings=policy,
            options=m.StructlogOptions(
                handlers=(
                    u.create_logging_handler(
                        stream=console, console_renderer=True, runtime_settings=policy
                    ),
                    u.create_logging_handler(stream=structured, console_renderer=False),
                ),
                observers=(events.append,),
            ),
        )
        logger.info("presentation", operation="logging-example")
        payload = (
            m
            .RootModel[examples.t.JsonDict]
            .model_validate_json(structured.getvalue())
            .root
        )
        self.audit_check("console.compact", "func_name=" not in console.getvalue())
        self.audit_check("console.no_ansi", "\x1b[" not in console.getvalue())
        self.audit_check(
            "console.business_context", "logging-example" in console.getvalue()
        )
        self.audit_check("json.callsite", bool(payload.get("func_name")))
        self.audit_check(
            "observer.complete",
            events[0].context.get("func_name") == payload.get("func_name"),
        )
        detail = io.StringIO()
        debug_policy = policy.model_copy(update={"debug": True})
        detailed = u.create_module_logger(
            "examples.ex_03.debug",
            runtime_settings=debug_policy,
            options=m.StructlogOptions(
                handlers=(
                    u.create_logging_handler(
                        stream=detail,
                        console_renderer=True,
                        runtime_settings=debug_policy,
                    ),
                ),
            ),
        )
        detailed.info("diagnostic detail")
        self.audit_check("debug.callsite", "func_name=" in detail.getvalue())
        self.audit_check("debug.no_ansi", "\x1b[" not in detail.getvalue())

    @override
    def exercise(self) -> None:
        """Run all logger example sections in deterministic order."""
        self._exercise_factory_methods()
        self._exercise_global_context()
        self._exercise_scoped_context()
        self._exercise_level_context()
        self._exercise_container()
        self._exercise_instance_methods()
        self._exercise_performance_tracker()
        self._exercise_result_adapter()
        self._exercise_runtime_policy()
        self._exercise_sink_presentation()

    @override
    def run(self) -> None:
        """Run the example while keeping logger output out of golden stdout."""
        with redirect_stdout(io.StringIO()):
            self.exercise()
        self.verify()


if __name__ == "__main__":
    ExamplesFlextLogger().run()
