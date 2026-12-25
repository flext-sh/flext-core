# Service Patterns

<!-- TOC START -->

- [Overview](#overview)
- [A service](#a-service)
- [Ports](#ports)
- [Composition root](#composition-root)
- [Settings and the runtime hook](#settings-and-the-runtime-hook)
- [Operations are the API](#operations-are-the-api)
  - [Running an operation](#running-an-operation)
  - [Transports (target contract, partly implemented)](#transports-target-contract-partly-implemented)
- [Registry composition](#registry-composition)
- [Failures](#failures)
- [Forbidden forms](#forbidden-forms)
- [examples-backed service flows](#examples-backed-service-flows)

<!-- TOC END -->

## Overview

A service is one use case: a `FlextService` (`s`) subclass whose public methods return
`p.Result[...]` and whose collaborators are ports. The fleet contract is
[ADR-019](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/019-service-contract-ports-operations.md).
The CLI derived from typed operations arrives in a later slice of that ADR; this guide
covers what the kernel provides today.

| Layer            | Where                         | Role                                                          |
| ---------------- | ----------------------------- | ------------------------------------------------------------- |
| Declarations     | `c → t → p → m → u`           | Data, types, port protocols, models, helpers                  |
| Project base     | `base.py`                     | `Flext<X>ServiceBase(s[...])` and its runtime hook            |
| Use cases        | `services/`                   | One service per use case; imports declarations and `p` ports  |
| Adapters         | A package outside `services/` | Implement ports with the owner's libraries                    |
| Composition root | The owning service            | Selects the implementation of each port it declares           |
| Package facade   | `api.py`                      | Composes services by MRO; selects no implementation           |

## A service

```python
from __future__ import annotations

from typing import Annotated

from flext_core import m, p, r, s


class CreateUserService(s[str]):
    """Create a user and return its name."""

    username: Annotated[str, m.Field(description="Username for the create flow.")] = ""

    def execute(self) -> p.Result[str]:
        """Create the user and return its name.

        Returns:
            The resulting ``p.Result[str]``.

        """
        if not self.username:
            return r[str].fail("username_required")
        return r[str].ok(self.username)


created_service = CreateUserService(username="alice").execute()
missing_service = CreateUserService().execute()
if created_service.value != "alice":
    message = "Unexpected created username"
    raise RuntimeError(message)
if not missing_service.failure:
    message = "Expected missing username failure"
    raise RuntimeError(message)
```

Fields are ports or business parameters the root fills from `config` and `settings`. The
service module imports `p`, `t` and `m` at runtime: Pydantic resolves field annotations
when the class is created, and `model_rebuild` is forbidden.

## Ports

A port is a `@runtime_checkable` Protocol extending `p.Base` with the minimal capability
the service consumes, published in the project's `p` as `p.<Ns>.<Name>`. The service
declares it with `t.Port`:

```python
from __future__ import annotations

from typing import Protocol, runtime_checkable

from flext_core import m, p, r, s, t


@runtime_checkable
class Clock(p.Base, Protocol):
    """Current time in seconds."""

    def now(self) -> int:
        """Read the current instant.

        Returns:
            The resulting ``int``.

        """
        ...


class FixedClock:
    """Adapter that always returns the same instant."""

    @staticmethod
    def now() -> int:
        """Return the fixed instant.

        Returns:
            The resulting ``int``.

        """
        return 42


class StampService(s[int]):
    """Stamp an event with the time its clock reads."""

    clock: t.Port[Clock] = m.Field(exclude=True, description="Clock the stamp reads.")

    def execute(self) -> p.Result[int]:
        """Stamp the event with the clock reading.

        Returns:
            The resulting ``p.Result[int]``.

        """
        return r[int].ok(self.clock.now())


expected_now = 42
stamped = StampService(clock=FixedClock()).execute()
if stamped.value != expected_now:
    message = "Unexpected stamped instant"
    raise RuntimeError(message)
if "clock" in StampService.model_json_schema()["properties"]:
    message = "Expected clock port to stay out of the schema"
    raise RuntimeError(message)
try:
    StampService.model_validate({"clock": "not a clock"})
except m.ValidationError:
    pass
else:
    message = "Expected port validation rejection"
    raise RuntimeError(message)
```

- `t.Port[P]` supplies an instance-validation schema and excludes the port from JSON
  Schema. Pydantic validates the value with
  `isinstance` on construction and on assignment, and the port never enters the JSON
  Schema. `exclude=True` stays on the field: field metadata cannot live in the alias.
- Dependencies use runtime-checkable Protocols from `p`. The annotation also resolves
  aliases, generic origins and concrete classes, preserving supplied instances without
  conversion; it does not recursively validate generic arguments. Pydantic rejects a
  Protocol that is not runtime-checkable.
- A port has no `None` default. The owning service names the factory of its
  implementation as the field's `default_factory`; without one, the caller must supply
  the port. The runtime seeds of `x` are the only typed absence (see below).

## Composition root

The owning service is the composition root of its ports: it names the factory of each
implementation, for every consumer and transport. `api.py` is only the MRO facade and
selects none
([ADR-019 Decision 2](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/019-service-contract-ports-operations.md#decision)).
There is no protocol-keyed container binding and no `compose()` step. A caller may still
pass another implementation through the constructor, for example one instance shared by
two services:

```python
from __future__ import annotations

from typing import Protocol, runtime_checkable

from flext_core import m, p, r, s, t


@runtime_checkable
class Clock(p.Base, Protocol):
    """Current time in seconds."""

    def now(self) -> int:
        """Read the current instant.

        Returns:
            The resulting ``int``.

        """
        ...


class SystemClock:
    """Adapter reading a fixed instant for the example."""

    @staticmethod
    def now() -> int:
        """Return the instant.

        Returns:
            The resulting ``int``.

        """
        return 7


class StampService(s[int]):
    """Stamp an event with the time its clock reads."""

    clock: t.Port[Clock] = m.Field(exclude=True, description="Clock the stamp reads.")

    def execute(self) -> p.Result[int]:
        """Stamp the event with the clock reading.

        Returns:
            The resulting ``p.Result[int]``.

        """
        return r[int].ok(self.clock.now())


class AuditService(s[int]):
    """Audit an event with the time its clock reads."""

    clock: t.Port[Clock] = m.Field(
        default_factory=SystemClock,
        exclude=True,
        description="Clock the audit reads.",
    )

    def execute(self) -> p.Result[int]:
        """Audit the event with the clock reading.

        Returns:
            The resulting ``p.Result[int]``.

        """
        return r[int].ok(self.clock.now())


clock = SystemClock()
stamps = StampService(clock=clock)
audit = AuditService(clock=clock)
if stamps.execute().value != audit.execute().value:
    message = "Both services must read the shared clock"
    raise RuntimeError(message)
if not isinstance(AuditService().clock, SystemClock):
    message = "The owning service must select its own clock"
    raise TypeError(message)
```

- Constructing an adapter performs no I/O; it connects on first use, so importing
  `api.py` touches no infrastructure.
- Services never call `fetch_global()`; only settings and config keep that singleton
  (ADR-016 item 6). The kernel still exposes it on services until that migration lands.
- `FlextContainer` is the registry of the core runtime (settings, context, command bus,
  logger). Services and adapters never call it. Its writes follow one rule path: an
  empty, duplicate or reserved name raises `e.ValidationError`; see
  [Dependency Injection Advanced](dependency-injection-advanced.md).

## Settings and the runtime hook

The project base declares its settings class once, in a classmethod the core reads
through `p.RuntimeBootstrapProvider`; `FlextService` itself declares no hook:

```python
from __future__ import annotations

from flext_core import FlextSettings, m, p, s


class FlextBillingSettings(FlextSettings):
    """Settings of the billing project."""


class FlextBillingServiceBase(s[int]):
    """Service base of the billing project."""

    @classmethod
    def runtime_bootstrap_options(cls) -> p.RuntimeBootstrapOptions:
        """Declare the project settings type for the core runtime.

        Returns:
            The resulting ``p.RuntimeBootstrapOptions``.

        """
        return m.RuntimeBootstrapOptions(settings_type=FlextBillingSettings)
```

- `u.resolve_runtime_options(component)` merges the hook's options with the instance
  seeds `runtime_settings`, `settings_type`, `settings_overrides` and `initial_context`;
  a seed set on the instance wins. It also accepts an `m.RuntimeBootstrapOptions`, which
  it returns unchanged; any other source raises `TypeError`.
- `FlextContainer.build_service_runtime(source)` builds the validated
  `m.ServiceRuntime`: settings elected by `u.resolve_runtime_settings`, the context, a
  scope of the injected or shared container, and the container's command bus as
  dispatcher. Failing to resolve the dispatcher raises with its cause.
- Seeds and ports are validated: `runtime_settings` must satisfy `p.Settings` and
  `initial_context` must satisfy `p.Context`. Runtime seeds never enter the JSON Schema.
- A service never reads a global `settings` or `config`; it receives values through
  fields or the runtime. A base never redeclares `__init__` nor uses
  `settings or X.fetch_global()`.

## Operations are the API

An operation is a public instance method declared below `FlextService` and decorated
with `@h.handler(...)` (command) or `@h.query(...)` (read). A method without that
declaration is never exposed. It takes nothing or exactly one request, returns
`p.Result[...]` and has a docstring whose first line is its summary.
`u.service_operations(Service)` discovers the operations of a service class and returns
frozen `m.ServiceOperation` values sorted by name.

The signature names the request by its `p` protocol; the decorator names the concrete
model once: `@h.handler(command=m.Domain.Request)`. The example below shows input-less
operations with constructor-supplied data.

```python
from __future__ import annotations

from flext_core import h, m, p, r, s, u


class GreeterService(s[str]):
    """Greet people."""

    greeting: str = m.Field(description="Greeting supplied by the composition root.")
    name: str = m.Field(description="Name supplied by the composition root.")
    ping_response: str = m.Field(description="Liveness response supplied by the root.")

    @h.query()
    def greet(self) -> p.Result[str]:
        """Greet a person by name.

        Returns:
            The resulting ``p.Result[str]``.

        """
        return r[str].ok(f"{self.greeting} {self.name}")

    @h.query()
    def ping(self) -> p.Result[str]:
        """Answer a liveness ping.

        Returns:
            The resulting ``p.Result[str]``.

        """
        return r[str].ok(self.ping_response)


operations = u.service_operations(GreeterService)
expected_names = ["greet", "ping"]
if [op.name for op in operations] != expected_names:
    message = "Unexpected discovered operation names"
    raise RuntimeError(message)
if any(op.request is not None for op in operations):
    message = "Expected no-input operations to declare no request model"
    raise RuntimeError(message)
expected_summary = "Answer a liveness ping."
if operations[1].summary != expected_summary:
    message = "Unexpected ping summary"
    raise RuntimeError(message)

greeter = GreeterService(greeting="hello", name="Ada", ping_response="pong")
greeted = greeter.greet()
if not greeted.success or greeted.value != f"{greeter.greeting} {greeter.name}":
    message = "Unexpected greeting result"
    raise RuntimeError(message)
pinged = greeter.ping()
if not pinged.success or pinged.value != greeter.ping_response:
    message = "Unexpected liveness response"
    raise RuntimeError(message)
```

- Every name `FlextService` exposes is excluded even when overridden (`execute`,
  `track`, `model_*`, …), together with private names, ports and other fields,
  properties, computed fields, classmethods, staticmethods, and Pydantic validators and
  serializers.
- Discovery is lazy: the CLI and tools call it; class creation never checks operation
  shape. The result is cached per class.
- Annotations are resolved without `eval`. A request-bearing operation annotates its
  consumed capability through `p.Request` (or a `t` alias), and declares the concrete
  Pydantic schema once with `@h.handler(command=m.Request)`. Both declarations must
  resolve at the owner; discovery rejects missing or contradictory metadata. The
  catalog retains the original operation callable, not a name-based dispatch wrapper.
- A malformed operation raises `TypeError` naming the operation, the annotation, the
  module and the fix: an async or generic method, `*args`, `**kwargs`, keyword-only
  parameters or defaults, more than one request, a missing docstring, a request that is
  not a protocol, missing concrete Pydantic command metadata, unsupported timeout or
  middleware policies, or a return that is not `p.Result[...]`. Two sibling
  classes declaring one operation name, and a service without operations, fail the same
  way.

### Running an operation

A transport runs an operation only through `u.invoke_operation`. It parses the payload
once, builds the service only when the input is valid, and returns the operation's own
result. For example:

```python
from __future__ import annotations

from flext_core import c, h, p, r, s, u


class PingService(s[str]):
    """Answer pings."""

    @h.query()
    def ping(self) -> p.Result[str]:
        """Answer a liveness ping.

        Returns:
            The service name.

        """
        return r[str].ok(type(self).__name__)


(ping,) = u.service_operations(PingService)
answered = u.invoke_operation(ping, PingService, {})
if not answered.success:
    message = "Expected the operation to run"
    raise RuntimeError(message)
rejected = u.invoke_operation(ping, PingService, {"force": True})
if rejected.error_code != c.ErrorCode.VALIDATION_ERROR:
    message = "Expected the unknown field to be refused"
    raise RuntimeError(message)
```

- `payload` is a mapping, or the request instance the transport already built.
- A strict request accepts the text a transport carries, such as a date or a number.
- A rejected payload fails with `c.ErrorCode.VALIDATION_ERROR`. `error` and
  `error_data["errors"]` name each location and rule without the input Pydantic would
  print. Payload keys and the text of a custom validator remain, so such a validator must
  not repeat a secret. `exception` keeps the native error, which carries the input; do
  not print or log it.
- Exceptions raised by `provide` or by the operation escape unchanged.
- Do not add `@u.validate_call` to an operation or parse again in the handler.

### Transports (target contract, partly implemented)

ADR-019 Decision 5 (amended 2026-10-24) makes operations the only surface a transport
serves. A separate tracked epic delivers it; until its slices land, the current
behavior above is what runs.

- Core, in the code: `@h.query`, input-less declarations, `u.invoke_operation`, and
  `public_name`, `kind`, `default` and `output` on `m.ServiceOperation`. Still open: the
  exclusion of every `FlextService` name, which hides operations such as `validate`.
- CLI: `main = cli.entry(<facade>)` in `api.py`; commands and options derive from the
  operations, never from a hand-kept route list.
- HTTP: `web.application(<facade>)` maps queries to GET and commands to POST.
- Singer/dbt: the `flext-meltano` bases drive `singer_sdk` programmatically.
- Consumers never import Typer, Click, FastAPI, Starlette, uvicorn or `singer_sdk`.
  Superseded signatures stay as `warnings.deprecated` pass-throughs until their census
  reaches zero.

## Registry composition

`FlextRegistry.create(dispatcher, discovery_module=module)` composes an explicitly
supplied dispatcher and discovers only the supplied module. Omit `discovery_module`
when no discovery is required. There is no creation/auto-discovery flag or implicit
stack scan.
`h.Discovery.scan_module(module)` returns original decorated callables and metadata;
it neither invokes them nor stringifies their results.

Handler discovery reads attached declaration metadata without invoking a candidate's
dynamic attribute lookup. Bound instance and class methods retain the metadata of
their original function; static methods retain their function metadata directly.
Missing metadata means no handler declaration, while genuinely attached malformed
metadata remains an error.
Discovery inspects callable declarations without imposing the dispatcher's request
signature: a handler accepting its declared command remains discoverable even when
its input is narrower than the general routable protocol.

`register_handlers` and `register_bindings` publish atomically: an invalid or conflicting
entry leaves every route unchanged. Their summary distinguishes exact new `registered`
entries from idempotent `skipped` entries. The same callable is idempotent; another
callable on the same command route conflicts, regardless of priority. A binding must
agree with the concrete command metadata. Dispatch preserves owned model identity and
Result failures with their causes through the canonical executor.

Instance plugin storage is isolated by default. Sharing requires injecting the same
`p.Registry` explicitly; class scope is selected only with `c.RegistrationScope.CLASS`.
Registration preserves the plugin object, rejects conflicting replacements, validates
before publication, and removal releases the key for registration again. The executable
`examples/ex_12_flext_registry.py` demonstrates these contracts, including a service
consuming a required `t.Port[p.Registry]` declared in its model owner through MRO.

## Failures

The first failure propagates with its cause: inside a result boundary as
`r.fail(msg, exception=exc)` or `e.fail_*`, outside as a typed `e.*` exception raised
`from` the cause. `unwrap()` and `.value` chain the carried exception:

```python
from __future__ import annotations

from flext_core import r

failure = r[int].fail("lookup failed", exception=KeyError("user-7"))
try:
    failure.unwrap()
except KeyError:
    pass
else:
    message = "Expected unwrap to raise on failure"
    raise RuntimeError(message)
```

Never replace a failure with `None`, `""`, `{}`, a default, `ok(True)`, a skipped item
or `unwrap_or(sentinel)`.

## Forbidden forms

1. `SkipValidation` on a dependency, including `Annotated[..., t.SkipValidation]`.
2. `getattr(x, "member", default)` on a typed member, or attribute-name probes.
3. Hand-rolled singletons (`fetch_instance`, `fetch_global_instance`, a local
   `_instance`).
4. `settings or X.fetch_global()`, or `__init__` redeclared to inject settings.
5. A service calling `fetch_global()`, or building infrastructure outside a declared
   port, including `PrivateAttr(default_factory=…)`.
6. `except …: return <default>`, or `contextlib.suppress` around an owner call.
7. `model_copy(update=)` to build an object that must be validated.
8. Compatibility aliases, or old and new paths side by side.

## examples-backed service flows

```python
from examples.ex_11_flext_service import ExampleService

ExampleService.run()
```
