# Runtime directories and config ingress requirements

- **Status:** Draft
- **Owner:** flext-core
- **Decision date:** 2026-12-24
- **Target phase:** MVP
- **Shared record:**
  [PRD set, measured state and reuse matrix](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/prd/platform/runtime-configuration.md);
  this PRD is the first of three
- **Governing ADRs:**
  [ADR-005](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/005-config-settings-constants-templates-schemas-ssot.md)
  (§§1, 2 and 5, amendment 2026-12-22),
  [ADR-010 §3a](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/010-unified-project-standardization-via-codegen.md#3a-namespaced-runtime-directories-via-settings),
  [ADR-016](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/016-settings-config-singleton-contract.md),
  [ADR-018](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/018-generator-declarations.md),
  [ADR-028](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/architecture/adr/028-facade-boundary-orchestrators-declarative-enforcement.md)
  (Decisions 10 and 16)

<!-- TOC START -->

- [Problem](#problem)
- [Goals](#goals)
- [Non-goals](#non-goals)
- [Users and use cases](#users-and-use-cases)
- [User stories](#user-stories)
- [Requirements](#requirements)
- [State of implementation](#state-of-implementation)
- [Acceptance criteria](#acceptance-criteria)
- [Success metrics](#success-metrics)
- [User journey](#user-journey)
- [Scope boundary](#scope-boundary)
- [Assumptions and risks](#assumptions-and-risks)
- [Open questions](#open-questions)
- [Approval](#approval)

<!-- TOC END -->

## Problem

An application needs to know where its files live and what its configuration says. FLEXT
answers only in part. Before the first slice it knew the user's directories, not the
system ones, and it could not answer for another home. A configuration file still cannot
refer to those directories. ADR-010 §3a calls a path derived by hand drift, and ADR-005
forbids a loader in a consumer, yet a consumer has to write both today.

## Goals

- `settings` answers for every XDG directory, under the name of the application.
- A configuration file refers to a directory by name, from a closed list that the
  consumer declares and never implements.
- One written contract says what goes in `config` and what goes in `settings`.
- A consumer writes declarations only: a subclass and its class variables.

## Non-goals

- Binding a value to another home when it is rendered. It is template behavior, required
  in the
  [flext-cli PRD](https://github.com/flext-sh/flext-cli/blob/0.12.0-dev/docs/prd/deferred-binding.md).
- The engine that loads a letter on use (ADR-018, delivered by its own epic). This change
  works with it and without it.
- Compatibility aliases (ADR-005 §5).

## Users and use cases

| User                  | Need                                   | Use case                                                                 |
| --------------------- | -------------------------------------- | ------------------------------------------------------------------------ |
| Application developer | Directories without deriving them      | Reads `settings.state_dir` in flext-cli, flext-api, flext-auth or an app |
| Host administrator    | Defaults for every user of the machine | Puts a file in `/etc/xdg/<ns>`                                           |
| Operator              | An overlay that names directories      | Writes `${ACME_STATE_DIR}/db.sqlite` in YAML or TOML                     |
| Renderer              | The directories of any home            | Asks `directories_for(home)` for an agent home or a sandbox              |

## User stories

- As an application developer, I want every directory from `settings`, so that I never
  read the environment.
- As an operator, I want an unknown name to fail and to tell me the file, so that a
  typing mistake never becomes a wrong path.
- As a renderer, I want the directories of any home, so that a sandbox never receives
  the paths of the running process.

## Requirements

| ID    | Priority | Requirement                                                                                                                                                                                                                                        | Phase |
| ----- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- |
| R-001 | Must     | `system_data_dirs` and `system_config_dirs` (`tuple[Path, ...]`) come from `XDG_DATA_DIRS` (default `/usr/local/share:/usr/share`) and `XDG_CONFIG_DIRS` (default `/etc/xdg`), joined with the application namespace; relative entries are dropped | MVP   |
| R-002 | Must     | `bin_dir` (`~/.local/bin`) and `home` (`Path`) are computed fields of `settings`                                                                                                                                                                   | MVP   |
| R-003 | Must     | A relative `XDG_*_HOME` is ignored, as the specification says, before the namespace is joined                                                                                                                                                      | MVP   |
| R-004 | Must     | `FlextSettings.directories_for(home: Path) -> FlextSettings.AppDirectories` gives every directory for `home`; environment overrides apply only when `home == settings.home`; it returns a value and does no I/O                                    | MVP   |
| R-005 | Must     | `FlextConfig` reads its layers from lowest to highest: packaged `config/`, `system_config_dirs` in reverse specification order, the user `config_dir`, `<NS>_CONFIG_DIR`                                                                           | MVP   |
| R-006 | Must     | Files of the same name merge in depth and replace lists; files of different names keep concatenating lists. Inside a layer, the file order and the path-derived sections of the ADR-005 amendment apply                                            | MVP   |
| R-007 | Must     | Expansion happens in `FlextStrictYamlConfigSource`, before validation, with the grammar `${NAME}` and `${NAME:-default}`, up to a bounded fixed point; an unknown name or a residue is refused; the domains in `VERBATIM_DOMAINS` are skipped      | MVP   |
| R-008 | Must     | Only declared names expand: `HOME`, `<NS>_{DATA,STATE,CACHE,CONFIG,RUNTIME,WORK,BIN}_DIR`, and the consumer's `PLACEHOLDERS: ClassVar[Mapping[str, Callable[[], str]]]`, whose values are read on use                                              | MVP   |
| R-009 | Must     | The error of an unresolved placeholder names the file that supplies it, through the error note of the ADR-005 amendment, item 5                                                                                                                    | MVP   |
| R-010 | Must     | `docs/guides/settings.md` and `docs/guides/configuration.md` state the contract: `config` is reviewed policy and frozen, `settings` are runtime inputs and derived directories, and neither is built at import                                     | MVP   |
| R-011 | Must     | `_settings.py`, `_config.py` and `config_sources.py` import no composite facade of their own package (ADR-005 §2); the grammar constants live in a pure leaf of `_constants` and are read through `c`                                              | MVP   |
| R-012 | Must     | `import flext_core` and each letter stay below 100 new modules (ADR-028 Decision 16, R6), and no change adds more than 2                                                                                                                           | MVP   |
| R-013 | Must     | Pyrefly is clean, with no `Any` and no `cast`; a public helper that can fail returns `r[T]`; new code has 100 % branch coverage and no jscpd or qlty finding                                                                                       | MVP   |
| R-014 | Must     | A failure is loud: `ValueError` names the value and the file, and no default replaces it                                                                                                                                                           | MVP   |

The new public names are `home`, `bin_dir`, `system_data_dirs`, `system_config_dirs` and
`directories_for` on `FlextSettings`; `PLACEHOLDERS` and `VERBATIM_DOMAINS` on
`FlextConfig`; `FlextSettings.AppDirectories`, `c.XdgEnv.*` and `c.Placeholder.PATTERN`. No public
module is added, and every subclass inherits them. Directories are computed when read,
and the table is built inside `fetch_global`, so an import does no work.

A complete consumer:

```python
class AcmeSettings(FlextSettings):
    model_config = FlextSettingsConfig.SettingsConfigDict(env_prefix="ACME_")


class AcmeConfig(FlextConfig):
    PLACEHOLDERS: ClassVar = {"ACME_VENV": lambda: sys.prefix}
    VERBATIM_DOMAINS: ClassVar = frozenset({"agents"})
    Acme: Annotated[AcmeModels.Root, m.Field(description="Acme policy")]


# config/acme.yaml:  Acme: {db: "${ACME_STATE_DIR}/db.sqlite"}
```

The change is one minor release and deletes first: no removed consumer API keeps an
alias. The first consumer migrates in the same campaign, and the `upstream-ownership`
gate of the
[flext-infra PRD](https://github.com/flext-sh/flext-infra/blob/0.12.0-dev/docs/prd/hierarchy-enforcement.md)
refuses new derivations once this ships.

## State of implementation

Read at `0.12.0-dev` on 2026-12-24, after
[#932](https://github.com/flext-sh/flext-core/pull/932).

| Requirement                | State                                                                                                                          |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| R-001, R-003, R-004, R-005 | Implemented                                                                                                                    |
| R-006                      | Implemented with the layers of R-005                                                                                           |
| R-002                      | Partial: `settings.home` exists; `bin_dir` waits for open question 1                                                           |
| R-010                      | The [settings guide](../guides/settings.md#settings-and-config) states it; the configuration guide belongs to `flext-sh/flext` |
| R-007, R-008, R-009        | Not started: there is no `${NAME}` expansion                                                                                   |
| R-012                      | Not met at `4ca3bcec3`: with third-party modules, `c` loads 134 and `m` loads 374 (115 and 372 before #922 and #928)           |

AC-001, AC-002 and AC-003 have tests in `tests/unit/`.

## Acceptance criteria

| ID     | Requirement         | Pass condition                                                                                                  |
| ------ | ------------------- | --------------------------------------------------------------------------------------------------------------- |
| AC-001 | R-001, R-005        | `XDG_CONFIG_DIRS=/a:/b` gives `config_files()` in the order packaged, `/b/<ns>`, `/a/<ns>`, user, override      |
| AC-002 | R-003               | `XDG_DATA_HOME=rel` gives `data_dir == ~/.local/share/<ns>`                                                     |
| AC-003 | R-004               | `directories_for(Path("/tmp/h")).state_dir == Path("/tmp/h/.local/state/<ns>")` under any environment           |
| AC-004 | R-007, R-009, R-014 | An undeclared `${X}` fails and names the file; `${A:-${HOME}/x}` resolves; a cycle fails at the bound           |
| AC-005 | R-006, R-007, R-008 | YAML `${<NS>_STATE_DIR}/sub` and its TOML equivalent load expanded, with no consumer code                       |
| AC-006 | R-012               | In a fresh process, the module count of the package and of each letter changes by at most 2 and stays below 100 |

R-002 and R-010 have no criterion yet. `make check` and `make tests` cover R-011 and
R-013.

## Success metrics

| Metric                                               | Numeric target | Measurement method               | Review point     |
| ---------------------------------------------------- | -------------: | -------------------------------- | ---------------- |
| New modules added to the package and to each letter  |           <= 2 | `sys.modules` in a fresh process | the pull request |
| Branch coverage of the new code                      |          100 % | coverage report of the tests     | the pull request |

## User journey

```mermaid
flowchart LR
    A[Consumer declares namespace and placeholders] --> B[FlextConfig reads the layers]
    B --> C[Declared names expand]
    C --> D[The model validates]
    C -- unknown name --> E[Error that names the file]
```

## Scope boundary

```mermaid
flowchart LR
    I[Directories, layers, expansion at load] -. excluded .-> O[Binding at render, loading engine, consumer loaders]
```

## Assumptions and risks

| Assumption or risk                                                                                                                                                                                                                                   | Validation or response                                                           |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| A host with `/etc/xdg/<ns>` gains a layer                                                                                                                                                                                                            | Document it in the settings guide                                                |
| ADR-010 §3a names `set_app_namespace`; the code has `apply_app_namespace`                                                                                                                                                                            | Align both in the same change                                                    |
| The engine of ADR-018 is in the tip since [#922](https://github.com/flext-sh/flext-core/pull/922), and no generated facade uses it yet                                                                                                               | The change passes with the current form and with the generated form              |
| The ceiling of 100 modules in AC-006 already fails without this change (see the state above, and the [measurement of each letter](https://github.com/flext-sh/flext/blob/0.12.0-dev/docs/prd/platform/hierarchical-reuse.md#current-state-measured)) | Check the limit of 2 now; the ceiling also depends on the hierarchical reuse PRD |
| `<PACKAGE>_CONFIG_DIR` used to replace the packaged directory; it is now the highest layer                                                                                                                                                           | State the change of behavior in the release notes                                |

## Open questions

1. `bin_dir` has no XDG variable. Does it stay in core or move to the consumers?
2. What is the name of the class that owns the grammar constants, under the suffix rule
   of ADR-018?
3. The layers of `config` use the package name, and `settings.config_dir` uses the
   application name. Does `<ns>` in R-005 stay the package, as implemented?

## Approval

| Stakeholder    | Decision | Date       |
| -------------- | -------- | ---------- |
| FLEXT operator | Pending  | 2026-12-24 |
