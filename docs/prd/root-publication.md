# Root publication: flext-core requirements

- **Status:** Draft
- **Owner:** FLEXT operator
- **Decision date:** pending
- **Target phase:** 0.12.x (integration `0.12.0-dev`)
- **Parent PRD:** [root publication and import routes](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/plans/2026-12-24-root-publication/plan.md),
  owner of the publication forms and of the consumers
- **Requirements this document does not repeat:** on-use loading, native inheritance
  behavior, the import budget and the hook inherited from `settings` and `config` are
  R-05 to R-11 of the [hierarchical reuse PRD](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/plans/2026-12-24-hierarchical-reuse/plan.md);
  the loading form is decision 1 there.
- **Owning ADRs:** [ADR-018](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/018-generator-declarations.md),
  [ADR-019](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/019-service-contract-ports-operations.md),
  [ADR-028 Decision 10](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/028-facade-boundary-orchestrators-declarative-enforcement.md#decision-10)

<!-- TOC START -->

- [Problem](#problem)
- [Goals](#goals)
- [Non-goals](#non-goals)
- [Users](#users)
- [Requirements](#requirements)
- [Architecture](#architecture)
- [Migration and rollout](#migration-and-rollout)
- [Acceptance criteria](#acceptance-criteria)
- [Risks](#risks)
- [Open questions for the operator](#open-questions-for-the-operator)
- [References](#references)

<!-- TOC END -->

## Problem

Every `flext-*` package publishes its root through `install_lazy_exports` from here
([`lazy.py`](../../src/flext_core/lazy.py),
[`flextlazy_exports.py`](../../src/flext_core/flextlazy_exports.py)). The installer
already does the hardest part: it reads and imports nothing at install time and resolves
each name on first access. Three gaps remain in this layer and repeat in every package
above it:

1. **The failure does not point to the owner.** A missing name raises
   `module '<package>' has no attribute '<name>'` (`FlextLazyExports.get`). When the name
   exists in a subpackage, the reader does not learn that it must be published at the root.
2. **Form (b) of the parent PRD has no written contract.** A class declared in a root
   module is already published by the literal map in `__init__.py`; nothing states that
   this is the accepted form for a capability that does not compose into the facade.
3. **A port's factory may load early.** A `t.Port[p.X]` field with a `default_factory`
   that names another package's implementation forces the service module to import that
   implementation. The current behavior has not been measured.

## Goals

- The installer publishes every P-02 form of the parent PRD with no code of its own in
  the package.
- The missing-name failure points to the missing publication.
- Declaring a port does not load the implementation before the first construction.

## Non-goals

- The loading engine or namespace (decision 1 of the hierarchical reuse PRD).
- The `settings` and `config` hook (R-11 there).
- Domain ports (HTTP, credential, database) in `flext-core`: they stay in the owning
  package.

## Users

| User                    | Need                                                              |
| ----------------------- | ----------------------------------------------------------------- |
| `flext-*` package above | Publish a capability at the root without writing publication code |
| `flext-infra` generator | A stable contract for the literal map it writes                   |
| Consumer                | Learn from the failure that the root does not publish the name    |

## Requirements

| ID   | Priority | Requirement                                                                                                                                                                 | Parent PRD |
| ---- | -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| C-01 | Must     | A class declared in a root module and listed in the literal map of `__init__.py` is publication form (b); the installer resolves it on first access like any export.        | P-02 (b)   |
| C-02 | Must     | A name missing at the root raises `AttributeError` with the package, the name and the indication that the root does not publish it; it never returns a substitute.          | P-04       |
| C-03 | Should   | The `default_factory` of a `t.Port[p.X]` field does not import the implementation when the service module is imported; it loads on the first construction that uses it.     | P-02 (c)   |
| C-04 | Must     | The package facade is only the MRO of its parts, as in `FlextCore(FlextServiceRegistry, FlextServiceDispatcher)` ([`api.py`](../../src/flext_core/api.py)); it is form (a). | P-02 (a)   |

## Architecture

| Parent PRD form | `flext-core` piece                         | What the package above writes                              |
| --------------- | ------------------------------------------ | ---------------------------------------------------------- |
| (a) facade      | `FlextService` and native MRO              | the `Flext<Package>` class with the parts as bases         |
| (b) root class  | `install_lazy_exports` and the literal map | the class in a root module; the generator writes the entry |
| (c) port        | `t.Port`, `p.Base`, `@runtime_checkable`   | the protocol in `p` and the field in the owning service    |

The installer remains without a member table and without a stand-in, as ADR-018 requires.

## Migration and rollout

1. C-02 and C-04 first: only error text and a documented contract.
2. C-03 after measuring: a test in a fresh process shows whether the factory loads early;
   if it does, the fix lands with the test.
3. C-01 lands together with the first library that uses form (b) (the async client of
   `flext-api`, if the operator chooses that form).

## Acceptance criteria

| ID    | Requirement | Observable condition                                                                                                      |
| ----- | ----------- | ------------------------------------------------------------------------------------------------------------------------- |
| AC-01 | C-01        | A test package with a class in a root module publishes it and resolves it only on first access                            |
| AC-02 | C-02        | `getattr` of a name missing at the root raises `AttributeError` whose message cites the package and the name              |
| AC-03 | C-03        | In a fresh process, importing the module of a service with a port does not put the implementation module in `sys.modules` |
| AC-04 | all         | `make check` and `make tests` pass in `flext-core`                                                                        |

## Risks

| Risk                                                                    | Response                                                               |
| ----------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| Tests of other packages read the error message                          | Tests must assert the exception type and the name, not the whole text  |
| C-03 may require a change to `t.Port`, used by every service            | Only with the AC-03 test red first; without it, nothing changes        |

## Open questions for the operator

1. Does form (b) need a marker on the declaration, or is presence in the literal map
   enough? Recommendation: the map is enough; a marker would be a second declaration of
   the same fact.

## References

- Code at revision `43f3e36c52`: [`lazy.py`](../../src/flext_core/lazy.py),
  [`flextlazy_exports.py`](../../src/flext_core/flextlazy_exports.py),
  [`api.py`](../../src/flext_core/api.py).
- Parent PRD, requirements P-02 and P-04; hierarchical reuse PRD, R-05 to R-11.
