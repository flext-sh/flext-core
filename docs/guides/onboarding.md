<!-- AUTO-GENERATED FILE — regenerate through `make check` from the workspace root. -->
<!-- Source of truth: `<workspace-root>/docs/guides/onboarding.md`; adjust that workspace source, never this member projection. -->

# flext-core - Onboarding

> Project profile: `flext-core`

<!-- Revision 2026-12-07.1; Marlon Costa <marlon.costa@datacosmos.com.br>; Datacosmos. -->

<!-- TOC START -->

- [Resolve authority](#resolve-authority)
- [Prepare and discover](#prepare-and-discover)
- [Establish the baseline](#establish-the-baseline)
- [Change safely](#change-safely)
- [Generated surfaces](#generated-surfaces)
- [Command grammar](#command-grammar)
- [Related guides](#related-guides)

<!-- TOC END -->

Use this sequence before changing any FLEXT package. All actions start at the workspace
root.

## Resolve authority

Read, in order:

1. the universal authority named by the
   exact context router (`.agents/skills/flext-context-routing/SKILL.md`);
2. the workspace root law (`AGENTS.md`) and exact local
   FLEXT law (`.agents/skills/flext-law/SKILL.md`);
3. the nearest package `AGENTS.md`;
4. the active Bead and its current evidence.

Confirm the package's canonical config, settings, public API, and owned `c`, `t`, `p`,
`m`, and `u` surfaces before adding or moving a symbol.

Record the engineering conformance review
before implementation: existing owner/helper reuse, domain and public namespace,
MRO order, declaration/behavior separation, explicit DI, inward dependencies,
complete consumer cutover, and runtime/fixed-point evidence.

## Prepare and discover

```bash
make setup
make help
```

The workspace virtual environment and root dispatcher are the only command surface.
Never enter a member directory to run a parallel tool command.

## Establish the baseline

Follow the [workspace validation cycle](https://github.com/flext-sh/flext/blob/0.12.0-dev/AGENTS.md#build--test)
for setup, unchanged-input convergence, public runtime, tests and integration.

Tests run only through the retained Testmon cache. Apply the root
connectivity prerequisite contract (`AGENTS.md`):
availability skips are unmet prerequisites, not successful runtime validation.
Warnings, empty collection, missing tools, and suppressed failures remain explicit.

## Change safely

- Use semantic refactoring automation for hierarchy discovery and rewiring.
- Place declarations at their canonical `c`, `t`, `p`, or `m` owner; reusable behavior
  belongs in `u`, bases, or services under the linked FLEXT responsibility map.
- Exercise only public facades with `tm`, the unified `conftest.py`, and typed shared
  fixtures.
- Do not use mocks, fakes, stubs, patching, monkeypatch mutation, private construction,
  or hardcoded project values.
- Remove the old owner after every consumer is rewired; leave no compatibility path or
  duplicate registry.

## Generated surfaces

Change the source owner, then run `make check` once through the validation cycle
above; its internal convergence establishes the fixed point. After a failure,
correct the cause and run it again. Run `make setup` first when the change affects
setup inputs, such as locks, dependencies or toolchain. Use `make mod` only when
the admitted change requires semantic refactoring.

Generated member guides identify their root source and exact regeneration rule. Never
edit those projections by hand.

## Command grammar

Do not add undeclared project, file, pattern, phase, fix, or changed-only selectors
to the standard verbs. If `make help` does not expose a required workflow, repair
its canonical Make owner before continuing.

## Related guides

- Getting started
- Development
- Configuration
- Testing
- Using flext-core
- Using flext-cli
- Using flext-tests
