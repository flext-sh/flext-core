# Clean Architecture

<!-- Revision 2026-12-14.3; Marlon Costa <marlon.costa@datacosmos.com.br>; Datacosmos. -->

<!-- TOC START -->

- [Layer Hierarchy](#layer-hierarchy)
- [Dependency Rules](#dependency-rules)
- [Layer Responsibilities](#layer-responsibilities)
- [Current Composition](#current-composition)
- [Next Steps](#next-steps)
- [See Also](#see-also)
- [Verification Commands](#verification-commands)

<!-- TOC END -->

**Status**: Source-reviewed; DI transition incomplete
**Version**: 0.12.0-dev | **Date**: 2026-12-14

This guide helps Core consumers locate the owners of CQRS orchestration, domain
models and runtime composition. Its source observations use
[Core `246a8ac9`](https://github.com/flext-sh/flext-core/tree/246a8ac99151a8bbd9e54fa2d1d76383d4d73bca);
the architectural review contract was checked against
[FLEXT `8bec0dac`](https://github.com/flext-sh/flext/blob/8bec0dace10ba67092f31652b7f10a2a9437f715/docs/GOVERNANCE.md#engineering-conformance-review).
Source review does not establish completion of the proposed DI migration.

## Layer Hierarchy

The existing L0-L3 vocabulary groups responsibilities. It is not a verified import
graph of the current implementation. The source owners are listed separately below;
the observed container-to-dispatcher construction is recorded under
[Current Composition](#current-composition).

| Layer | Responsibility                                        |
| ----- | ----------------------------------------------------- |
| L3    | Application orchestration                             |
| L2    | Domain behavior and runtime infrastructure            |
| L1    | Results and typed failures                            |
| L0    | Configuration, constants, type declarations and ports |

## Dependency Rules

The [root architecture review](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/GOVERNANCE.md#engineering-conformance-review)
owns the required direction and placement:

- Keep dependencies inward toward `flext-core`; services declare their consumed
  ports with their adapter factories. A command route declares its service owner
  once, resolves it through the generated lazy export, and constructs only that
  service with its ports and the config domains it reads. `api.py` composes services
  only for consumers that need the aggregate, under
  [ADR-019's 2026-11-19 amendment](https://github.com/flext-sh/flext/blob/8bec0dace10ba67092f31652b7f10a2a9437f715/docs/architecture/adr/019-service-contract-ports-operations.md).
- Publish the canonical `c -> t -> p -> m -> u` families in their declared order.
  Reverse imports are `TYPE_CHECKING`-only; generated facades expose their source
  declarations rather than becoming another implementation owner.
- Keep config/settings at layer zero under the root contract. Place algorithms in
  `u`, reusable foundations in bases, use cases in services, aggregate composition
  in `api` and transport in `cli`.

These are the required boundaries. The shared-container and singleton paths below
remain implementation observations, not evidence that the target is complete.

## Layer Responsibilities

Paths below are relative to `src/flext_core/`. They identify current owners; this
review does not decide the layer placement of `container.py` or `registry.py`.

| Concern                    | Current source owner                                                                    | Responsibility                                                                                                                     |
| -------------------------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Constants, types and ports | `constants.py`, `typings.py`, `protocols.py`; `_constants/`, `_typings/`, `_protocols/` | Public facade families expose defaults, aliases and collaborator contracts from their canonical declarations.                      |
| Results and failures       | `result.py`, `exceptions.py`, `_exceptions/`                                            | `r` carries success or failure; exception types retain failure context. Failure terminals such as `unwrap()` can raise.            |
| Domain and services        | `models.py`, `_models/`, `mixins.py`, `service.py`                                      | Pydantic models, entities and domain events support typed service behavior and runtime access.                                     |
| Runtime composition        | `container.py`, `_settings.py`, `context.py`                                            | Settings, context, named registrations and scoped service runtimes.                                                                |
| Runtime helpers            | `_utilities/model_runtime.py`                                                           | Registry comparison, handler metadata and settings election; runtime construction stays in `FlextContainer.build_service_runtime`. |
| Logging                    | `_utilities/logging.py`, `_utilities/_logging/`, exposed through `utilities.py`         | Structured logging, context propagation and supplied logging settings.                                                             |
| Dispatch                   | `dispatcher.py`, `_utilities/dispatcher_execute.py`                                     | Atomic handler registration, immutable route snapshots and execution of the selected handler.                                      |
| Registration               | `registry.py`                                                                           | Coordinates registrations and dispatch through its supplied runtime.                                                               |
| Handlers and decorators    | `handlers.py`, `_handlers/`, `decorators.py`, `_decorators/`                            | Handler execution and explicitly selected decorators.                                                                              |
| Reliability                | `_utilities/reliability.py`, `_decorators/runtime.py`                                   | Explicit retry utilities and timeout decorators; these are not an automatic dispatcher pipeline.                                   |

At the observed revision, `handler_metadata()` in `_utilities/model_runtime.py`
rejects non-empty middleware or a timeout in handler metadata. The dispatcher does
not establish the earlier guide's claimed automatic rate-limiting, circuit-breaking,
retry and timeout chain. Use the existing owner of a supported capability and its
contract; do not infer runtime behavior from an obsolete path or a policy name.

## Current Composition

The following observations are bound to Core `246a8ac9`:

- [`api.py`](https://github.com/flext-sh/flext-core/blob/246a8ac99151a8bbd9e54fa2d1d76383d4d73bca/src/flext_core/api.py) composes `FlextServiceRegistry` and
  `FlextServiceDispatcher` through MRO. Access to `core` resolves
  `FlextCore.fetch_global()` through module `__getattr__`; the instance is not
  assigned in the module body.
- [`service.py`](https://github.com/flext-sh/flext-core/blob/246a8ac99151a8bbd9e54fa2d1d76383d4d73bca/src/flext_core/service.py) still provides a per-class
  `fetch_global()` singleton. Lazy resolution does not remove that lifecycle.
- [`container.py`](https://github.com/flext-sh/flext-core/blob/246a8ac99151a8bbd9e54fa2d1d76383d4d73bca/src/flext_core/container.py) uses
  `options.container or cls.shared()` in `build_service_runtime()`. Core-service
  registration preserves a supplied dispatcher and otherwise constructs
  `flext_core.FlextDispatcher()`.

The last edge crosses the old guide's L2-container/L3-dispatcher assignment.
Recording the edge does not approve an exception or decide a replacement layer.
Follow the existing
[DI review contract](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/GOVERNANCE.md#engineering-conformance-review)
for its resolution. The
[ADR-019 source reviewed here](https://github.com/flext-sh/flext/blob/8bec0dace10ba67092f31652b7f10a2a9437f715/docs/architecture/adr/019-service-contract-ports-operations.md)
remains `PROPOSED`; it requires its implementation slices and post-merge proof
before acceptance.

## Next Steps

1. Read [CQRS Architecture](cqrs.md) for dispatcher and handler usage.
1. Use [Domain-Driven Design](../guides/domain-driven-design.md) for domain models.
1. Read [Advanced DI](../guides/dependency-injection-advanced.md) and
   [Service Patterns](../guides/service-patterns.md) against the current composition
   observations above and the root contract.

## See Also

- [Architecture Overview](overview.md): entrypoint for the topology vocabulary,
  execution flows and navigation.
- [Architecture Patterns](patterns.md): related implementation patterns.
- [README](https://github.com/flext-sh/flext-core/blob/246a8ac99151a8bbd9e54fa2d1d76383d4d73bca/README.md): package entrypoint.
- [Documentation Standards](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/standards/documentation.md):
  source ownership, generation and publication.

## Verification Commands

Check source paths, links and the stated revision when editing this guide. Follow
the [root validation cycle](https://github.com/flext-sh/flext/blob/0.12.0-dev/AGENTS.md#build--test)
for applicable gates. On the shared host, run the existing entrypoints from
`flext-core/` through the local execution boundary:

```bash
ai-hub run -- make check
ai-hub run -- make tests
```

A primary check and an incremental test selection prove only their reported scope.
A documentation edit or a successful build does not establish full DI acceptance.
