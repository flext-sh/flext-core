<!-- AUTO-GENERATED FILE — regenerate through `make check` from the workspace root. -->
<!-- Source of truth: `<workspace-root>/docs/guides/testing.md`; adjust that workspace source, never this member projection. -->

# flext-core - Testing

> Project profile: `flext-core`

<!-- Revision 2026-12-08.1; supersedes 2026-11-29.1; Marlon Costa <marlon.costa@datacosmos.com.br>; Datacosmos. -->

<!-- TOC START -->

- [Test design](#test-design)
- [Pydantic and type checking](#pydantic-and-type-checking)
- [Canonical execution](#canonical-execution)
- [Generated documentation](#generated-documentation)
- [Execution budgets and the shared runner](#execution-budgets-and-the-shared-runner)
- [Related guides](#related-guides)

<!-- TOC END -->

FLEXT tests prove observable runtime behavior through public package facades. The
workspace root `AGENTS.md` and the nearest package scope remain authoritative.

Where Gas City and Beads are selected, resolve their effective state and canonical
store through `~/agents/rules/coordination/gascity.md`. The active Bead owns the
declared scope and evidence. A running supervisor or session is not project runtime
or test acceptance, and orchestration is not a workaround for a missing native
environment. Do not assume another city's activation or connection settings.

## Test design

- Exercise only public `api.py` surfaces and canonical `c`, `t`, `p`, `m`, and `u`
  facades.
- Test service bootstrap return annotations use the imported `p` facade; construct
  their runtime options through `m`. Missing protocol imports are errors, not
  deferred annotations that can be left unresolved.
- Follow the current source-owned signatures and return contracts. A sequence return
  does not promise a mutable list, and a structural port exposes only its declared
  properties. Update stale callers instead of widening production parameters.
- Construct canonical models directly with their declared fields and collection
  types. Keep serialization round-trips for serialization tests; do not use them,
  unchecked copies, casts, or local conversion helpers to adapt an outdated fixture.
- Exercise malformed external data through the public validation boundary. Keep valid
  service calls typed, and retain their failure scenarios through real providers.
- Project-owned helpers, including decorators, belong to the single `u` surface;
  do not introduce a competing `d`/`de` helper facade or compatibility shim.
- Put shared setup in the unified `conftest.py` and typed fixtures under
  `tests/fixtures/`.
- For tests of generated Make recipes, the test fabric declares
  `make.admission.host_load_gate: false` in the fixture's untracked
  `config/codegen.local.yaml`. For tests of host load refusal, keep admission
  enabled and exercise the refusal. *(Superseded 2026-12-10: admission waits in a
  queue and never refuses; see the
  ADR-032 amendment.)* Both cases retain the CPU and memory limits.
- Generated project bootstrap calls the shared `install_local_packages` owner
  directly at collection time. A per-project class that only forwards that call
  adds no behavior and duplicates the same implementation across the fleet.
- Use `tm` matchers and shared `flext-tests` builders for assertions and test data.
- Read project-owned values from typed config or settings. Never freeze current defaults
  in tests, examples, or golden files.
- Use real, bounded dependencies. Mocks, fakes, stubs, patching, monkeypatch mutation,
  and assertions about private construction are prohibited.
- Preserve warning diagnostics and the runner's native gate verdict under
  ADR-001.
  A warning label alone does not establish failure. Unexpected skips, empty
  collection, and suppressed failures remain red.
  Connectivity prerequisite skips follow root `AGENTS.md`, section "Production
  Readiness And Connectivity Tests"; they never prove the omitted service works.

Private attribute usage is enforced by Ruff's `private-member-access` (`SLF001`) in
source, tests, examples, and scripts according to the typed path policy. The
`ban-test-private-access` ast-grep rule retains only dynamic private-module imports; it
does not duplicate that attribute detection or require deleting test scenarios.

## Pydantic and type checking

Pydantic 2 is mandatory for owned model contracts. Consume it through the canonical
FLEXT facades and model presets; do not introduce `pydantic.v1`, raw consumer bases, or
compatibility models. Static analysis does not replace runtime validation.

Upstream Pydantic declaration primitives retain their library/model owner. Moving
project helpers does not authorize importing `u` backward into `m`, `config`, or
`settings`, or changing validation behavior merely to relocate a decorator.

Ruff is the one formatter and linter and Pyrefly the one type checker
(operator order 2026-11-13 `ag-6w7a`; global `rules/python.md`).
`flext-infra/config/tooling.yaml` owns the Ruff and Pyrefly policy. Change and
regenerate the producer, never hand-edit a consumer projection. Correct YAML alone
does not prove that the installed checker consumed the policy. Never weaken an
analyzer or exclude source, tests, examples, or scripts from their native gates.

Revalidate a lawful Pydantic 2 declaration through the public consumer before encoding
its behavior in tests. Do not replace a validator or computed field with a shim,
unchecked mapping, cast, or alternate model to satisfy the checker.

## Canonical execution

Run tests only through the selected repository's Make dispatcher:

```bash
make tests
```

`make tests` discovers the complete applicable inventory and executes native
incremental Testmon selection once, retaining the project's persistent database.
It does not add a full rerun. The generated Make boundary fixes the population
to the typed project/workspace declarations; caller variables cannot replace it
with a file or narrower directory. The runner accounts for collection, selection,
execution and declared exclusions through its existing typed receipts. Never
clear or replace the database, or invoke the underlying runner directly.

The supported Testmon environment combines installed toolchain provenance, the
elected pytest policy and the marker scope. Separating marker scopes preserves
executions that another scope deselects. Configuration edits do not otherwise name
a new environment: the existing recorder tracks the config files a test opens and
the typed config leaves it reads, so changed inputs reselect their consumers while
the persistent database remains available. The pytest policy itself keys the
environment because it shapes the run rather than an individual test's behavior.

`make.testmon_cache` owns the database filename and config-receipt directory. Both
live in the elected fixture checkout when one supplies the run, otherwise in the repository
checkout. The [config-receipt contract](#execution-budgets-and-the-shared-runner)
explains how those reads affect incremental selection.

For an explicitly requested complete execution, use:

```bash
make tests-full
```

`make tests-full` executes the complete applicable population once without a
preliminary incremental run, and records the execution in Testmon for later
incremental runs. This is the 2026-11-19 amendment in
ADR-029.
Both operations retain source admission, runtime/input identity, applicability,
original failures and the complete invocation deadline. Full execution is not
a coverage-mode substitute or a second runner.

Harness gates (`harness-gate-markers` in the pytest section of `tooling.yaml`)
are deselected by both operations and reported NOT EXECUTED, because their inputs
exist only under the harness that provides them. That harness runs them through
the same runner:

```bash
make tests-harness
make tests-harness MARKER=docker
```

`make tests-harness` selects only the harness gate markers, through the
persistent Testmon selection in a Testmon environment of its own marker scope,
and reports every other external gate NOT EXECUTED in the same receipt under
`.reports/tests/`. `MARKER` narrows the run to one declared harness gate marker;
any other marker fails before execution, and the `tests` and `tests-full` routes
refuse a marker instead of ignoring it. A project whose harness provisions its inputs in
fixtures declares that provisioning in its `custom.mk` `_custom-tests-harness`
hook, which ends in `_builtin-tests-harness`.

CI approval runs setup, the primary check, and `make tests` in the fast
`GLOBAL_INCREMENTAL` mode. Marker selection in the
[pytest runner command](https://github.com/flext-sh/flext-infra/blob/0.12.0-dev/src/flext_infra/validate/_pytest_runner/command.py)
owns that scope, and the
[CI workflow](https://github.com/flext-sh/flext-infra/blob/0.12.0-dev/.github/workflows/ci.yml)
runs its approval steps.
In CI, that mode deselects `slow` and the configured external-gate markers,
including Docker and remote services. Local `make tests` also deselects `slow`;
its external-gate applicability remains with the same runner owner.
`make tests-full` retains applicable `slow` items; harness gates keep their
separate execution scope.
The generated pre-commit hook runs the rows declared for its own context.
No compatibility aliases or file selectors belong to these operations.

The complete suite retains its declared services, network access and authentication
requirements. Connectivity prerequisite skips follow root `AGENTS.md`; they never
prove the omitted service works. Marker applicability belongs to typed configuration,
and the runner records every excluded item. An exclusion is never a passed test. A
runner that violates this contract is repaired at its owner and rerun through Make.

Each phase retains its mode, raw process outcome, collection manifest, and
diagnostics. The latest receipt names the current attempt even when collection fails.
Incremental phases retain their database and cache accounting. Full phases record
their Testmon database and reconcile execution against their complete applicable
inventory; a cache hit does not establish full execution.
Warning totals include selection, inventory, and suite occurrences, with blocking and
explicitly suspended warnings reported separately. The existing non-strict MRO
enforcement suspension remains visible in those receipts. Unexpected skips block
acceptance; connectivity prerequisite skips retain their explicit unavailable reason
and never establish production readiness.

The persistent database remains available for impact analysis and later runs.
An incremental cache hit requires integrity checks and complete deselection
accounting; report it as selection evidence, never tests executed and passed.
Empty collection or zero execution cannot admit `make tests-full`.

A receipt used for acceptance must identify the exact source candidate, local changes,
installed dependencies and checker policy, command, working directory, declared scope,
raw exit, and decisive output. A root gitlink, an installed editable provider, and a
remote integration tip are different identities until their relationship is proven.
Record not-executed cases explicitly; never transfer an older passing count to new
source or newly added tests.

For executable Markdown, use the actual collector's eligibility and item identities.
Reconcile eligible fences with collection and successful setup, call, and teardown;
an enabled Markdown option or accepted file path is not execution evidence. Invalid
eligible Python fails visibly, and skipped, deselected, retried, or missing items are
not passed fences. Do not substitute the formatter's parseable-block inventory or a
second parser for the runtime collector.

Reports have invocation scope. A formatter-only or spelling-only `PASS` is not a full
lint/type/test receipt, and a mutable latest-report path does not preserve the result
of an earlier command. Use the existing typed receipt owner to retain each phase's
identity and outcome. Administrative PR integration does not replace native runtime,
lint, type, coverage, or post-merge proof.

Run the complete verification phase through the same dispatcher:

```bash
make check CHECK_PHASE=complete
```

Bare `make check` selects the primary prerequisites. The complete phase retains
the invocation context's gate partition and, outside the commit-hook context,
adds projection and documentation validation. Local convergence and the CI/commit
boundaries follow the check-phase contract.

The lower-level checker resolves `scope=self` with no project selection to the
current declared repository; a root without project metadata fails even if it
contains declared members. The public `make check` route explicitly captures
`scope=all`, including governed members. The
workspace scope contract
separates that inventory from projection and documentation scopes.

Conformance can explicitly select multiple repository owners for one generation
transaction. Lazy-init opens a separate Rope index for each selected owner and combines
the authenticated inputs and publication plans; it never widens the parent's implicit
scan to include submodules. A module target must resolve in exactly one selected owner.
Missing or ambiguous targets fail before publication, and repeated generation verifies
the complete selected set.

Use only the inputs declared for the operation. If a required workflow is missing,
repair its existing owner and rerun the standard verb; do not introduce a parallel
diagnostic command or revive retired aliases.

## Generated documentation

Member copies of this guide are generated projections. Change this root source and
regenerate from the workspace root:

```bash
make check
```

Do not edit a member projection by hand.

## Execution budgets and the shared runner

Budgets are configuration-owned by `flext-infra/src/flext_infra/config/tooling.yaml`:
`ordinary-timeout-seconds` (2 s) measures the test call, `slow-timeout-seconds`
(20 s) applies to `slow` and the heavy capability markers, and
`run-timeout-seconds` (240 s) is the per-member suite clock — each member owns its
own budget from the moment it is dispatched, and a shared clock that leaves later
members only the budget their predecessors did not spend is rejected.
`harness-run-timeout-seconds` (fleet default 240 s) is the suite clock of
`make tests-harness`, which also pays for the provisioning its harness fixtures
own; a repository whose measured harness needs more declares it in its own
`config/tooling.yaml` overlay instead of raising the incremental budget. Collection,
session setup, fixture teardown and plugin bookkeeping belong to the suite deadline; an
item budget never pays for them. A test that starts a child process is a
process-boundary test and carries the `slow` marker instead of straining the ordinary
budget. This classification also excludes the case from fast CI; its passing receipt
must come from a mode that actually selects it.

At the suite deadline the runner sends SIGINT, then SIGTERM and SIGKILL at
fractions of `termination-grace-seconds`. That reserve is what lets each worker
flush its pending Testmon results and publish its profile before it is killed; a
reserve too short loses both.

`make tests` selects only the tests affected by a change. Besides the Python lines
a test executes, Testmon records the config leaves the test reads: one receipt per
leaf in the `config_receipts_directory` that `codegen.yaml` declares beside the
Testmon database. Editing a YAML value then reselects only that value's consumers;
without receipts every test depends on every config file and each run reselects
the whole suite. A fresh checkout starts with an empty database, so its first
runs select every applicable item in the elected marker scope; each run stores the
results its workers flushed, and the
selection shrinks until a run fits the suite budget. Expensive selected tests
delay that warm-up. A test over the ordinary budget is repaired or receives its
declared `slow` classification; its acceptance must come from a mode that actually
selects it.

CLI coverage runs in-process through `u.Tests.cli_in_process`, which owns stream
capture, the environment scope and termination-handler restoration; the caller keeps
only its domain configuration.

## Related guides

- Development
- Troubleshooting
- Testing standards
- Engineering SOP
