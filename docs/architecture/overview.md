# Architecture Overview

<!-- Revision 2026-12-14.1; Marlon Costa <marlon.costa@datacosmos.com.br>; Datacosmos. -->

<!-- TOC START -->

- [Layered Topology](#layered-topology)
- [Layer Catalog (source-aligned)](#layer-catalog-source-aligned)
- [Key Execution Flows](#key-execution-flows)
- [Next Steps](#next-steps)
- [Related Documentation](#related-documentation)
- [Verification Commands](#verification-commands)

<!-- TOC END -->

**Status**: Source-reviewed; migration status recorded in Clean Architecture | **Version**: 0.12.0-dev | **Date**: 2026-12-14

FLEXT-Core provides CQRS routing, typed service contracts and Pydantic domain
models on Python 3.13+. This overview explains their execution flows. Source
observations were checked against
[Core `6ee7fd6b`](https://github.com/flext-sh/flext-core/tree/6ee7fd6ba995fe8a72d6e03b2e1b9909958726ee).
[Clean Architecture](clean-architecture.md) maintains the physical owner map,
dependency rules and the distinction between current composition and the DI target.

## Layered Topology

The [L0-L3 vocabulary](clean-architecture.md#layer-hierarchy) groups contracts,
results, domain behavior and application orchestration. It describes
responsibilities; it does not certify a strict import graph for every current
module. The [dependency rules](clean-architecture.md#dependency-rules) define the
required direction and placement.

Read [Current Composition](clean-architecture.md#current-composition) for the
observed container-to-dispatcher construction and lazy singleton lifecycle.
Those observations remain distinct from acceptance of the proposed DI migration.

## Layer Catalog (source-aligned)

The [source-owner catalog](clean-architecture.md#layer-responsibilities) is the
single maintained map for constants, types, ports, results, failures, domain
models, service runtimes, logging, registration, dispatch and reliability.
Update source paths and owner assignments there; this overview does not maintain
a second module inventory or assign another layer to the container or registry.

## Key Execution Flows

- **Registration and command/query dispatch** —
  [`FlextDispatcher`](https://github.com/flext-sh/flext-core/blob/6ee7fd6ba995fe8a72d6e03b2e1b9909958726ee/src/flext_core/dispatcher.py)
  validates a registration batch before atomically publishing its route snapshot.
  `dispatch()` reads one snapshot, selects the matching handler and returns its
  result or a routing failure. Handler execution does not hold the publication
  lock. See [CQRS Architecture](cqrs.md) for executable usage.
- **Event publication** — `publish()` uses one snapshot for the supplied events
  and invokes subscribers in input/registration order. It stops at the first
  failure; effects already produced by earlier subscribers remain.
- **Dependency injection** — services declare collaborator ports through
  `t.Port[p.X]`, validated on construction and assignment. Under the required
  [route-composition contract](clean-architecture.md#dependency-rules), a command
  route declares its owning service and resolves only that service, its ports
  and the config domains it reads. `api.py` composes services for consumers that
  need the aggregate. The
  [current runtime observations](clean-architecture.md#current-composition)
  record the remaining shared-container and singleton paths; they do not certify
  completion of that contract.
- **Domain validation** —
  [`Entity`, `Value` and `AggregateRoot`](https://github.com/flext-sh/flext-core/blob/6ee7fd6ba995fe8a72d6e03b2e1b9909958726ee/src/flext_core/_models/entity.py)
  provide Pydantic-backed domain models. Entities carry identity, timestamps,
  version information and an in-process domain-event buffer. Values use the frozen
  value-model base; `AggregateRoot` marks the consistency boundary. Publishing
  buffered events is an explicit dispatcher operation.

Dispatch does not provide the earlier guide's claimed automatic context
enrichment, query caching, rate-limiting, circuit-breaking, retry or timeout
pipeline. Consult the
[current capability owners](clean-architecture.md#layer-responsibilities)
for explicitly selected logging, retry and timeout behavior and the restrictions
on handler metadata.

## Next Steps

1. Read [Clean Architecture](clean-architecture.md) for dependency rules, owners
   and current composition.
1. Use [CQRS Architecture](cqrs.md) for handler and dispatcher usage.
1. Consult [Architecture Patterns](patterns.md) for related patterns.
1. Review [Architecture Decisions](decisions.md) for the recorded rationale.
1. Follow [Getting Started](../guides/getting-started.md) for practical usage.

## Related Documentation

**Within Project**:

- [Service Patterns](../guides/service-patterns.md): domain service contracts.
- [API Reference](../api-reference/README.md): public API navigation.
- [README](https://github.com/flext-sh/flext-core/blob/6ee7fd6ba995fe8a72d6e03b2e1b9909958726ee/README.md): package entrypoint.

**External Resources**:

- [PEP 257 - Docstring Conventions](https://peps.python.org/pep-0257/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)

## Verification Commands

Check links and source revisions when editing this page. Follow the
[existing validation route](clean-architecture.md#verification-commands).
On the shared host, run from `flext-core/`:

```bash
ai-hub run -- make check
ai-hub run -- make tests
```

Record the executed scope. A primary check and a selected test population do not
prove the site build; verify documentation links through the declared build.
