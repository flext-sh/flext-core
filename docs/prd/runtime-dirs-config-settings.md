# PRD: runtime directories, config ingress expansion, config/settings contract

<!-- TOC START -->

- [Problem](#problem)
- [Goals](#goals)
- [Non-goals](#non-goals)
- [Users and use cases](#users-and-use-cases)
- [Requirements](#requirements)
- [Proposed design](#proposed-design)
  - [Layer ownership and MRO chain](#layer-ownership-and-mro-chain)
  - [Lazy surface](#lazy-surface)
  - [Public API](#public-api)
  - [Minimal consumer (declarations only)](#minimal-consumer-declarations-only)
- [Migration](#migration)
- [Acceptance criteria](#acceptance-criteria)
- [Assumptions and risks](#assumptions-and-risks)
- [Open questions](#open-questions)
- [PRD set](#prd-set)
- [References](#references)

<!-- TOC END -->

- **Status:** Draft
- **Owner:** flext-core
- **Decision date:** 2026-12-24
- **Base:** `0.12.0-dev` at `43f3e36c5`
- **Governing ADRs (flext-sh/flext):** ADR-005 §1–2 (with amendment 2026-12-22), ADR-010
  §3a, ADR-016, ADR-018, ADR-028 Decisions 10 and 16

## Problem

ADR-010 §3a makes `FlextSettings` the only owner of filesystem roots and calls hand
derivation "drift". The tip owns six user directories but not the full XDG
specification: no `XDG_DATA_DIRS`/`XDG_CONFIG_DIRS`, no `bin_dir`, and no resolution for
another home. `FlextConfig` has no `${…}` expansion. ADR-005 forbids consumer loaders,
yet ai-hub must subclass the source and carry its own engine (see the evidence in
`docs/prd/README.md`, §4).

## Goals

1. Complete XDG ownership in `FlextSettings`, for the application namespace (ADR-010
   §3a).
2. `${NAME}` and `${NAME:-default}` expansion inside `FlextConfig` ingress, with a
   closed table that consumers declare and never implement.
3. A written config-versus-settings contract matching ADR-005 §1.
4. Zero consumer code for any of the above: subclass plus ClassVar declarations only.

## Non-goals

- Deferred binding against another home at render time (flext-cli PRD; template behavior
  per ADR-005).
- The lazy engine itself (ADR-018, epic `flext-v4rtx`); this PRD must work under it.
- Compatibility aliases (ADR-005 §5 "Migration is deletion-first").

## Users and use cases

flext-cli, flext-api, flext-auth, flext-infra, ai-hub and every flext-* application read
directories from `settings` and policy from `config` without re-deriving either.

## Requirements

Functional:

- FR-1 `system_data_dirs` and `system_config_dirs` (`tuple[Path, ...]`) from
  `XDG_DATA_DIRS` (default `/usr/local/share:/usr/share`) and `XDG_CONFIG_DIRS` (default
  `/etc/xdg`), joined with the application namespace; relative entries are dropped.
- FR-2 `bin_dir` (`~/.local/bin`) and `home` (`Path`) computed fields.
- FR-3 Relative `XDG_*_HOME` values are ignored (specification) before the namespace is
  joined.
- FR-4 `FlextSettings.directories_for(home: Path) -> m.AppDirectories`: every directory
  for `home`; environment overrides apply only when `home == settings.home`. Value
  object only, no I/O.
- FR-5 `FlextConfig` layers, lowest to highest: packaged `config/`, then
  `system_config_dirs` (reverse specification order), then user `config_dir`, then
  `<NS>_CONFIG_DIR`. Same-name files deep-merge with list replace; different files keep
  list concatenation (the strict-source contract). Inside each layer the `.yaml`,
  `.yml`, `.toml` order and path-derived sections of the ADR-005 amendment 2026-12-22
  apply.
- FR-6 Ingress expansion in `FlextStrictYamlConfigSource` before validation: grammar
  `${NAME}` and `${NAME:-default}`; bounded fixed point; unknown names and residue
  refused; `VERBATIM_DOMAINS` skipped.
- FR-7 Table = `HOME` plus `<NS>_{DATA,STATE,CACHE,CONFIG,RUNTIME,WORK,BIN}_DIR` plus
  consumer `PLACEHOLDERS: ClassVar[Mapping[str, Callable[[], str]]]` (lazy values). Only
  declared names expand.
- FR-8 Error notes name the file supplying an unresolved placeholder, reusing the
  source-naming mechanism of the ADR-005 amendment (item 5).
- FR-9 Contract text in `docs/guides/settings.md` and `docs/guides/configuration.md`:
  config is reviewed policy and frozen; settings are runtime inputs and derived
  directories; neither singleton is built at import.

Non-functional (FLEXT strict):

- NFR-1 Layer 0: `_settings.py`, `_config.py` and `config_sources.py` import no own
  composite facade (ADR-005 §2); grammar constants live in the pure leaf `_constants`
  module and are re-exposed through `c`.
- NFR-2 ADR-028 Decision 16 R6: `import flext_core` and each letter stay below 100 new
  modules; no change adds more than 2 modules.
- NFR-3 pyrefly clean, no `Any` or `cast`, `r[T]` for fallible public helpers, 100 %
  branch coverage of new code, zero jscpd/qlty findings.
- NFR-4 Fail loud (`ValueError` naming value and file); no default substitution.

## Proposed design

### Layer ownership and MRO chain

```text
FlextSettings  ── FlextCliSettings  ── FlextInfraSettings  ── AiHubSettings   (single base, fields inherited)
FlextConfig    ── FlextCliConfig    ── FlextInfraConfig    ── AiHubConfig     (one domain per package)
FlextConstants ── FlextCliConstants(+Cli) ── FlextApiConstants(+Api) ── FlextAuthConstants(+Auth)
               └──────────────── FlextInfraConstants(+Infra) ────────┴── AiHubConstants(+AiHub)
```

This PRD adds members only at the root of each chain (`FlextSettings`, `FlextConfig`,
and the settings constants reached as `c.*`). Every subclass inherits them through C3;
no layer redeclares them.

### Lazy surface

No new public module. New fields live on existing classes; `m.AppDirectories` goes in
the `_models` family and is exported by the generated lazy `__init__`. Directories are
`computed_field`s resolved on read; the placeholder table is built inside
`fetch_global`, so import does no work (ADR-005 §2).

### Public API

`settings.{home,data_dir,state_dir,cache_dir,config_dir,runtime_dir,work_dir,bin_dir}`,
`settings.system_{data,config}_dirs`, `FlextSettings.directories_for(home)`,
`FlextConfig.PLACEHOLDERS`, `FlextConfig.VERBATIM_DOMAINS`, `c.XdgEnv.*`,
`c.Placeholder.PATTERN`.

### Minimal consumer (declarations only)

```python
class AcmeSettings(FlextSettings):
    model_config = FlextSettingsConfig.SettingsConfigDict(env_prefix="ACME_")


class AcmeConfig(FlextConfig):
    PLACEHOLDERS: ClassVar = {"ACME_VENV": lambda: sys.prefix}
    VERBATIM_DOMAINS: ClassVar = frozenset({"agents"})
    Acme: Annotated[AcmeModels.Root, m.Field(description="Acme policy")]


# config/acme.yaml:  Acme: {db: "${ACME_STATE_DIR}/db.sqlite"}
```

## Migration

Deletion-first, one minor release. The flext-infra `upstream-ownership` gate refuses
consumer re-derivations once this ships; ai-hub migrates in the same campaign. No alias
for any removed consumer API.

## Acceptance criteria

- AC-1 `XDG_CONFIG_DIRS=/a:/b` gives `config_files()` = packaged, `/b/<ns>`, `/a/<ns>`,
  user, override.
- AC-2 `XDG_DATA_HOME=rel` gives `data_dir == ~/.local/share/<ns>`.
- AC-3 `directories_for(Path("/tmp/h")).state_dir == Path("/tmp/h/.local/state/<ns>")`
  under any environment.
- AC-4 Undeclared `${X}` fails naming the file; `${A:-${HOME}/x}` resolves; a cycle
  fails at the bound.
- AC-5 YAML `${<NS>_STATE_DIR}/sub` and the TOML equivalent load expanded with no
  consumer code.
- AC-6 Fresh-process module counts for the package and each letter change by at most 2
  and stay below 100.

## Assumptions and risks

- Hosts with `/etc/xdg/<ns>` gain a layer; document it in the settings guide.
- ADR-010 §3a names `set_app_namespace` while the code has `apply_app_namespace`; align
  in the same change.
- The per-member lazy engine is not integrated on the tip (`flextlazy_namespace.py`
  absent); the change must pass with both the current and the ADR-018 generated forms.

## Open questions

- `bin_dir` has no XDG variable: keep it in core or move it to consumers?
- Owner class name for the grammar constants under the ADR-018 suffix rule.

## PRD set

This PRD is one of four that organize the same capability by owning library, lowest
layer first. Implementation order follows the table.

| Order | Repository           | PRD                                        | Scope                                                                              |
| ----- | -------------------- | ------------------------------------------ | ---------------------------------------------------------------------------------- |
| 1     | flext-sh/flext-core  | `docs/prd/runtime-dirs-config-settings.md` | XDG directories, config layers, ingress `${…}` expansion, config/settings contract |
| 2     | flext-sh/flext-cli   | `docs/prd/deferred-binding.md`             | Deferred binding of verbatim values to a chosen home; portability check            |
| 3     | flext-sh/flext-infra | `docs/prd/hierarchy-enforcement.md`        | Generated MRO facades, lazy wiring, upstream-ownership and budget gates            |
| 4     | datacosmos-br/ai-hub | `docs/prd/declare-only-runtime-config.md`  | First consumer: delete re-derivations, keep declarations only                      |

The research evidence for the whole set is in `docs/prd/README.md` of each repository
carrying a PRD of the set.

## References

- `src/flext_core/_settings.py` (directories, `apply_app_namespace` l.639, `cache_dir`
  l.694, `runtime_dir` l.742), `src/flext_core/_config.py` (`config_files`),
  `src/flext_core/config_sources.py`.
- `docs/guides/settings.md` (`runtime_dir` section).
- flext-sh/flext ADR-005, ADR-010, ADR-016, ADR-018, ADR-028.
- Evidence: `docs/prd/README.md` §8–§12.
