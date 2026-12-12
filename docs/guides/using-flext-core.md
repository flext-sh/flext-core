<!-- AUTO-GENERATED FILE — regenerate through `make check` from the workspace root. -->
<!-- Source of truth: `<workspace-root>/docs/guides/using-flext-core.md`; adjust that workspace source, never this member projection. -->

# flext-core - Using flext-core

> Project profile: `flext-core`

<!-- TOC START -->

- [Aliases](#aliases)
- [Public capabilities](#public-capabilities)
- [Imports and family composition](#imports-and-family-composition)
  - [Strict composition standard](#strict-composition-standard)
- [Result flow](#result-flow)
- [Settings](#settings)
- [Configuration sources](#configuration-sources)
- [Container](#container)
- [Context, registry and dispatcher](#context-registry-and-dispatcher)
- [Logging](#logging)
- [Service runtime](#service-runtime)
- [Ports and composition](#ports-and-composition)
- [Domain models](#domain-models)
- [Need -> capability -> benefit](#need-capability-benefit)
- [What flext-core must not absorb](#what-flext-core-must-not-absorb)
- [Good practices](#good-practices)
- [Bad practices](#bad-practices)
- [Related](#related)

<!-- TOC END -->

`flext_core` is the base package for result flow, settings, container wiring, logging,
and service runtime.

## Aliases

Import canonical aliases from the package root:

The examples below import only the aliases they consume from `flext_core`.

| Alias | Purpose                            |
| ----- | ---------------------------------- |
| `c`   | constants / constants namespace    |
| `d`   | decorators                         |
| `e`   | errors / exceptions                |
| `h`   | handlers                           |
| `m`   | models / Pydantic helpers          |
| `p`   | protocols                          |
| `r`   | result (`FlextResult`)             |
| `s`   | service / runtime (`FlextService`) |
| `t`   | typings                            |
| `u`   | utilities                          |
| `x`   | mixins / execution                 |

**Important:** `s` is the service/runtime alias. Settings classes (`FlextSettings`,
`FlextCliSettings`, `FlextTestsSettings`) have no short alias.

## Public capabilities

The alphabet groups reusable declarations and behavior. The public root also exposes
named capabilities and singletons with distinct responsibilities:

| Surface                       | Responsibility                                                              | Consumer boundary                                                                       |
| ----------------------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `FlextCore`, `core`           | Compose the foundation's registry and dispatcher services                   | Use the composed public facade; inject application dependencies at the application root |
| `FlextSettings`, `settings`   | Read and validate external inputs                                           | Reuse the process singleton or an explicitly constructed isolated settings class        |
| `FlextConfig`, `config`       | Load and derive typed configuration                                         | Consume the validated owner rather than parsing the same configuration again            |
| `FlextStrictYamlConfigSource` | Supply strict YAML settings input                                           | Configure at the settings owner; do not create a competing YAML loader                  |
| `FlextContainer`              | Manage explicitly named infrastructure registrations                        | Restrict construction and lookup to composition                                         |
| `FlextContext`                | Carry execution context and metadata                                        | Pass the context explicitly to the consuming boundary                                   |
| `FlextRegistry`               | Register services, plugins and handler bindings against an explicit runtime | Preserve payload identity and registry ownership                                        |
| `FlextDispatcher`             | Register and execute handlers and event subscribers                         | Preserve the Result, original callable and first failure                                |
| `FlextLazy`                   | Install generated PEP 562 export hooks                                      | Bootstrap infrastructure; ordinary application imports use generated package exports    |

This is a responsibility map, not a second export registry. The declaring modules'
explicit `__all__`, native inheritance and generated public reference determine the
available names. An accepted migration target is not proof that every installed
distribution already implements it.

## Imports and family composition

Import a public name from the nearest owning package whose generated initializer
exports its declaring module. Root facade letters come from the project's public
package; internal family declarations use their owning family package. A child's
exports are not automatically available from every ancestor.

While composing a family's own facade, importing the upstream same-letter facade is
canonical: for example, a CLI utilities declaration can consume `u` from `flext_core`.
It must not import its own package's `u`, whose construction includes that declaration.
Reverse-layer runtime imports remain prohibited. The precise grammar and native
binding election belong to ADR-028 Decision 10.

An initializer reexports declared names; it never invents an alias to compensate for a
missing declaration. Structural changes use `make mod`, including dependent exports.
Generated initializers are published by `make check` and the shared publication owner,
never repaired by copying an old initializer over current source.

Lazy export means resolving an attribute when requested, through PEP 562. It does not
make Python imports asynchronous. A bare successful package import is insufficient to
prove the deferred exports work: acceptance must resolve the consumed symbols and
exercise their public behavior in a fresh process.

### Strict composition standard

Status (2026-12-06): the lazy runtime is merged
([flext-core #845](https://github.com/flext-sh/flext-core/pull/845)), with
corrections and acceptance still owed under `flext-qhekj`. The operation
listing merged in
[flext-core #846](https://github.com/flext-sh/flext-core/pull/846) at
[`d60fe521`](https://github.com/flext-sh/flext-core/commit/d60fe521cae45eca96c3c55c788cee8b2dcce862).
Its strict-shape, typed-refusal and parity acceptance remain owed under
ADR-028 Decision 20 items 7-9. ~~That merge also does not establish the lazy
runtime's refusal, cause-preservation or descendant-cache acceptance.~~
(Superseded 2026-12-10: typed-refusal and descendant-cache acceptance are no
longer owed; the lazy runtime has no stand-ins or caches of predicted members,
see below.) The generator, fleet propagation and strict gate remain the
following stages under `flext-j56gi`, `flext-r01ic` and `flext-jedsn`.

Each kind of class has one form. ~~The lazy runtime is owned by
ADR-018, lazy discovery on use;~~
Superseded 2026-12-10. The lazy runtime follows
ADR-018, no pre-discovery
and
Import the real parts:
`import pkg` loads nothing; the package map holds export name to module; the
first access imports that module and its real parts through the native MRO; a
missing name raises `AttributeError`; there are no stand-ins. The
service-operation catalogue is owned by
ADR-028 Decision 20.

| Kind                                | Form                                                                                                                                                                                                                                                            | Prohibited                                             |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| Namespace part (`c`, `t`, `p`, `u`) | Plain class, with no state and no metaclass                                                                                                                                                                                                                     | Inheriting a model, protocol or ABC; declaring a field |
| Facade root                         | Generated                                                                                                                                                                                                                                                       | Hand-written lazy wiring                               |
| Model and service                   | Models derive `m.BaseModel`; services derive `FlextService` (`s[T]`), per ADR-019; may inherit lower layers                                                                                                                                                     | An own metaclass                                       |
| Protocol                            | A `Protocol` inheriting only protocols, in `_protocols/`                                                                                                                                                                                                        | Inheriting a concrete class                            |
| Service operation                   | Public method with `h.handler(command=<model>)` for commands with input, `h.handler(command=None, options=m.DecoratorConfig(default=True))` for input-less commands, `@h.query(command=<model>)` for queries with input, or `@h.query()` for input-less queries | Static spec, name convention, `getattr` by name        |
| Import                              | `from <package> import X`, through the lazy initializer                                                                                                                                                                                                         | Importing a module file; authored `import_module`      |

## Result flow

Use `r[T]` to construct explicit success or domain-failure results, and chain
railway combinators (`.map`, `.flat_map`, `.map_or`, `.unwrap_or`, `r.traverse`,
`r.from_validation`, `r.create_from_callable`) instead of repeating imperative
`if result.failure: return ...` ladders or declaring local `outcome = r[T]`
type aliases. Failure constructors (`r.fail`, `r.fail_op`, `r.from_failure`)
return `p.Result[Never]`, which is covariant with every `p.Result[T]`, so no
redundant type specialization is required on failure branches. Do not convert
unexpected runtime exceptions into success or ad-hoc error dictionaries.

```python
from __future__ import annotations

from math import isclose

from flext_core import p, r


def safe_divide(a: float, b: float) -> p.Result[float]:
    """Divide ``a`` by ``b`` and fail explicitly on a zero divisor.

    Returns:
        The quotient, or a ``division_by_zero`` failure.

    """
    if b == 0:
        return r.fail("division_by_zero")
    return r.ok(a / b)


expected_quotient = 10.0
quotient = safe_divide(10, 2).map(lambda value: value * 2.0)
if not quotient.success or not isclose(quotient.value, expected_quotient):
    message = "Expected a successful doubled quotient"
    raise RuntimeError(message)
if not safe_divide(10, 0).failure:
    message = "Expected division by zero to fail"
    raise RuntimeError(message)
```

## Settings

Settings owns deployment and environment input; config owns validated loading and
derivation. Reuse their existing singleton contracts rather than reconstructing them
inside each operation. A service with required collaborators receives those objects
through its declared ports at composition time.

```python
from __future__ import annotations
```

Subprojects extend `FlextSettings` with their own `env_prefix`:

```python
from __future__ import annotations

from flext_core import FlextSettings, m


class GreetingSettings(FlextSettings):
    """Greeting settings read from ``GREETING_*`` environment variables."""

    model_config = SettingsConfigDict(env_prefix="GREETING_")
```

Family internals may consume settings/config through the acyclic layer-zero contract.
Those layer-zero owners cannot import their own `c/t/p/m/u` families to derive the
configuration those families need. This includes nested settings/config modules.
The shared test infrastructure owns coverage of availability from nested family
classes, singleton identity and the current loading-performance contract.

## Configuration sources

Repository YAML declarations live in the root `config/` tree and ship through the
declared distribution mechanism. Read them through `FlextConfig` and the standard
distribution-tree resolver so the same contract works from an editable workspace,
wheel or source distribution. Do not join package-relative paths or reconstruct a
configuration parser in the consumer.

`FlextStrictYamlConfigSource` is the settings-source boundary for YAML input. Its
strict parsing and failure behavior belong to that owner. Typed settings/config
values remain the source of expected configurable values in tests and executable
documentation; examples and golden files must not freeze today's project defaults.

## Container

This example belongs at a composition root. A business service receives the resolved
collaborator directly through its protocol port; it does not look it up by this name.

```python
from __future__ import annotations

from flext_core import FlextContainer, p

container = FlextContainer()
container.bind("service", "ready")
resolved: p.Result[str] = container.resolve("service", type_cls=str)

expected_service = "ready"
if not resolved.success or resolved.value != expected_service:
    message = "Expected the bound service to resolve"
    raise RuntimeError(message)
```

## Context, registry and dispatcher

`core` currently exposes registry and dispatcher services through cooperative MRO.
Applications compose their own adapters and services in their own `api.py`; they do
not use the foundation singleton as an application service locator.

An execution context carries metadata without selecting implementations. Inject a
registry's runtime explicitly and retain its dispatcher for that runtime. A handler
registration preserves the original callable and declared payload contract; command
collisions and unsupported execution policy fail explicitly. Event fan-out does not
promise rollback of subscriber effects already performed.

The service/composition target is maintained in ADR-019, whose implementation status
must be read before relying on a proposed transport capability. No API, registry or
dispatcher migration is complete merely because this guide describes its contract.

## Logging

An application elects logging policy once at its composition root. Services consume
the runtime's `p.Logger` through `self.logger`; a function without a runtime receives
the same port explicitly. `RuntimeBootstrapOptions.logger` retains an existing
application logger, while `logging_options` supplies the existing structlog
extensions without setup or a factory in each service. Settings remain the owner
of severity, debug/trace and the `console` or `json` profile.

The ordinary console shows business context without repeating callsite, thread and
process metadata. Debug/trace retains that detail. JSON sinks and observers receive
the complete sanitized event; console presentation never removes their fields.
Callsite collection is skipped when no selected destination requires it. Results
and progress remain CLI presentation rather than automatic logging rewrites.

Direct bindings remain useful at application boundaries. Operation scopes restore
prior correlation values, including when an inner operation fails:

```python
from flext_core import u

logger = u.fetch_logger(__name__)
with u.logging_scope("operation", correlation_id="request"):
    logger.info("user.created", user_id=42)
```

For custom destinations, the root passes
`m.RuntimeBootstrapOptions(settings=application_settings,
logging_options=m.StructlogOptions(handlers=(application_handler,)))` when building
the runtime. A supplied `logger=application_logger` is preserved when the CLI
rebinds settings. The native CLI pipeline copies the operation context at each
thread submission; an application-owned executor needs the same per-submission
`copy_context().run` boundary, not a shared mutable context.

## Service runtime

```python
from __future__ import annotations

from typing import override

from flext_core import p, r, s


class GreetingService(s[str]):
    """Service returning a fixed greeting."""

    @override
    def execute(self) -> p.Result[str]:
        """Return the greeting as a successful result."""
        return r[str].ok("Hello!")


expected_greeting = "Hello!"
runtime = GreetingService.fetch_global()
result = runtime.execute()
if not result.success or result.value != expected_greeting:
    message = "Expected the greeting service to succeed"
    raise RuntimeError(message)
```

## Ports and composition

An application composition root constructs adapters and passes them to its
services. A dependency uses `t.Port[p.X]`, with a runtime-checkable protocol and an
excluded field declaration, so service construction validates the supplied
collaborator without serializing it into the request or response.

Service `execute()` returns `p.Result[T]`. Project-specific bases add their own
settings and options through MRO; inheriting directly from `s` does not replace
those local specializations. `fetch_global()` builds the service without
arguments and is not a way to supply required ports. `with_settings()` creates an
isolated settings snapshot; it does not retain an injected settings object by
reference.

## Domain models

`m.Entity` and `m.AggregateRoot` follow Pydantic equality: two instances are equal
when they have the same type and field values, so two entities that share a
`unique_id` but differ in another field are unequal. Compare identity explicitly
with `a.unique_id == b.unique_id`, and key entity collections by `unique_id`. A
mutable entity is not hashable; only frozen models such as `m.Value` hash, by
their field values. Entities define no custom `__eq__`/`__hash__`, and consumers
that relied on identity equality are rewired fleet-wide by rule. This is the
Pydantic way the operator ruled on 2026-10-25 (tracker memory
`operator-ruling-2026-10-25-entity-equality-pydantic-way`; ADR-028 Decision 14).

## Need -> capability -> benefit

| Need               | Capability                                           | Benefit                                                     |
| ------------------ | ---------------------------------------------------- | ----------------------------------------------------------- |
| Service foundation | `s[T]` / `FlextService[T]`                           | Shared validation and lifecycle; `T` is the result payload  |
| Railway results    | `r[T]` / `FlextResult[T]`                            | One failure-preserving result implementation                |
| Typed ports        | `t.Port[p.X]`                                        | Constructor-level dependency injection, no service locator  |
| Data validation    | `m` presets and `u.validate_value`                   | Shared typed boundaries; strict presets for strict ingress  |
| Configuration      | `FlextConfig`, `FlextSettings`, `config`, `settings` | Shared contracts; application objects stay consumer-owned   |
| Handlers           | `h` / `FlextHandlers`                                | Typed operation metadata and registration                   |
| Lazy exports       | Declared root exports                                | Components load on first access through the generated init  |

## What flext-core must not absorb

| Public capability declaration                                                                                                             | Accepted decision         |
| ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| This section directs consumers to generic workspace-analysis and structural-refactoring capabilities, not their implementation libraries. | FLEXT ADR-028 Decision 15 |

- CLI frameworks and command rendering belong to `flext-cli`.
- Code generation, workspace analysis and structural refactoring, locks, and Git belong
  to `flext-infra` capability facades.
- Pytest fixtures and matchers belong to `flext-tests`.
- Domain adapters and LDAP/LDIF/Meltano semantics belong to their packages.
- Application authorization and use cases belong to the application.

## Good practices

- Use aliases instead of importing nested modules directly.
- Use the upstream same-letter facade when composing a family, following the
  declared direction; use the local facade in its consumers.
- Use `r[T]` for fallible paths.
- Use the shared public test fixtures for isolated settings, configuration,
  containers and service composition.
- Remember: `s` = service/runtime, never settings.

## Bad practices

Do not instantiate the base service to execute domain logic: its `execute()` raises
`NotImplementedError`. Implement the typed operation in a concrete service, and obtain
its singleton through `fetch_global()`.

Do not import an aggregate from one of the components required to construct that
aggregate. Do not rename numbered fragments into invented domains or introduce a
second lazy loader to accommodate a move. The Core bootstrap target consolidates
the numbered implementation in the existing `FlextLazy` owner while preserving
consumed public signatures.

Public signatures follow
ADR-028 Decision 7 item 1:
a replaced signature may stay as a marked pass-through for at most one week
after its marked transition lands. Every reported use, including declared
external consumers, is fixed immediately, and the pass-through is deleted when
the week ends. An exception exists only when the operator documents and
authorizes it.

## Related

- `flext-core/src/flext_core/README.md`
- Foundation API reference
- Semantic family and bootstrap ownership
- Generator declarations
- Service composition contract
- Facade and consumer boundaries
