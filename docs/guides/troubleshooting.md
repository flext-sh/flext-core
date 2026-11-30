<!-- AUTO-GENERATED FILE — regenerate through `make check` from the workspace root. -->
<!-- Source of truth: `<workspace-root>/docs/guides/troubleshooting.md`; adjust that workspace source, never this member projection. -->

# flext-core - Troubleshooting

> Project profile: `flext-core`

<!-- Revision 2026-11-28.1; Marlon Costa <marlon.costa@datacosmos.com.br>; Datacosmos. -->

<!-- TOC START -->

- [Establish the command surface](#establish-the-command-surface)
- [Repair at the owner](#repair-at-the-owner)
- [Documentation failures](#documentation-failures)
- [Test failures](#test-failures)
- [Related guides](#related-guides)

<!-- TOC END -->

Troubleshooting preserves the same command, ownership, and failure contracts as normal
development. Diagnose from the workspace root and keep the first raw traceback or
non-zero exit as the causal evidence.

## Establish the command surface

```bash
make help
```

Use the exact declared root verb. Do not invoke an underlying linter, type checker, test
runner, generator, or ad-hoc script, and do not attach undeclared project, file, pattern,
changed-only, fix, or phase selectors.

## Repair at the owner

- Generated output is evidence, not an edit target. Correct config, settings, templates,
  or generator ownership first.
- A broken or missing Make verb is a defect in the root dispatcher. Repair that owner
  before resuming the workflow.
- Do not catch, retry, fall back, normalize, suppress, skip, or partially apply a
  failing operation.
- Warnings, skipped checks, empty output, and missing tools remain failures until their
  owner is corrected.

After correcting the source, resume the
[workspace validation cycle](https://github.com/flext-sh/flext/blob/0.12.0-dev/AGENTS.md#build--test)
at setup. It owns convergence, public runtime, tests and renewed integration
evidence; semantic refactoring runs only when the admitted repair requires it.

Test diagnosis still runs through `make tests`, with the retained Testmon cache. Direct
or cache-clearing test runs do not count as evidence.

## Documentation failures

For stale member guides, change the matching root file under `docs/guides/` and run
`make check`. Generated member guides carry their source and exact regeneration
command in the header; never patch those projections.

For a docs audit failure, remove the invalid command or test-double example at the
canonical root source. Do not add an allowlist or weaken the audit.

The generator template defines default lexical rules, and `config/workspace.yaml`
declares repository-specific audit data. Both render into each repository's
`docs/docs_config.json`. Placeholder patterns recognize unfinished markers such as
TODO followed by a colon while ordinary prose remains valid. A dated document that
records a real machine path may be listed by its exact Markdown path under
`docs_audit.historical_evidence_files`; a directory prefix does not exempt later
documents. Add only files whose observed path is necessary to preserve the
historical record, then run `make check` to verify the projection.

## Test failures

Tests must observe public facades and use `tm`, the unified `conftest.py`, and typed
shared fixtures. Replace mocks, fakes, stubs, patching, monkeypatch mutation, private
construction, and hardcoded project values at their owning test infrastructure.

## Related guides

- Configuration
- Testing
- Development
