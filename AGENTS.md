# AGENTS.md — flext-core

Law: `~/.agents/rules/law.md`. Workspace contract: the branch-matched
[FLEXT root](https://github.com/flext-sh/flext/blob/0.12.0-dev/AGENTS.md)
(`../AGENTS.md` inside the workspace). This file holds only this package's facts.

**Package:** `flext_core` · deps: **none** (foundation of the
dependency graph)

## Overview

Enterprise Foundation Framework (Python 3.13 + Clean Architecture). Defines the facade
alphabet every other `flext-*` package composes via MRO. Must never import another
`flext-*` package. Its public `api.py` composes registry and dispatcher services through
pure cooperative MRO and exposes `core = FlextCore.fetch_global()`.

## Conventions (specific to this package)

- Config/settings owners are layer-zero pure and own their respective singletons;
  module naming and the narrow acyclic helper allowance follow ADR-005 and ADR-028.
  Historical `_config.py` / `_settings.py` spellings are migration inputs, not an
  exception to the current filename contract.
- `lazy.py` (`FlextLazy`) builds the PEP-562 export map used by every generated
  `__init__`.
- Never hand-edit `__init__.py` or `# AUTO-GENERATED` facet roots; their exports are
  changed at the source owner and published through `make check`.
- Family part names are not semantic responsibilities. Reorganize them through
  `make mod`, updating the MRO and all public lazy exports in the same candidate, per
  [FLEXT ADR-028 Decisions 17–18](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/028-facade-boundary-orchestrators-declarative-enforcement.md#decision-17)
  and the family-shape contract in
  [ADR-014 §3](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/014-family-part-shape-rope-codemod-rules.md#3b-one-semantic-engine-two-safe-modes).
- Config/settings canonical pattern: ADR-005 (§1–§2) and the declaring module's
  docstring.
- Generic-wrapper retirement follows ADR-028 Decision 7: preserve the canonical
  non-generic domain contracts, including `StrDict` and `ScalarMapping`, while
  replacing generic collection indirection through the native semantic owner.

### Lazy bootstrap responsibility

The source consolidation target is
[ADR-014 Core lazy bootstrap](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/014-family-part-shape-rope-codemod-rules.md#core-lazy-bootstrap).
Keep `FlextLazy` as the public bootstrap owner and preserve the consumed map,
installation and descriptor contracts. Generated initializers must be able to load
that owner before any package whose initializer it installs. Migrate consumed
public signatures under ADR-028 Decision 7; an absent source file is not evidence
that its consumer census is zero. `flext-ir794` owns this cut under `flext-brr3y`.

### Failure factory responsibility

The public exception factory exposes one failure-construction capability. Its numbered
inheritance fragments are one implementation owner, not distinct facades: consolidate
their methods without changing the public `e.fail_*` behavior or inventing module
suffixes. This declaration implements [ADR-014 §1](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/014-family-part-shape-rope-codemod-rules.md#1-semantic-facade-ownership)
and [ADR-028 Decision 17](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/028-facade-boundary-orchestrators-declarative-enforcement.md#decision-17).
