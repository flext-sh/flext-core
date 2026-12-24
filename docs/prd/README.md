# Product requirements documents

<!-- TOC START -->

- [Index](#index)
- [Research evidence](#research-evidence)
  - [1. Current layering (as implemented)](#1-current-layering-as-implemented)
  - [2. Config vs settings contract (as implemented)](#2-config-vs-settings-contract-as-implemented)
  - [3. Gaps in flext-core](#3-gaps-in-flext-core)
  - [4. ai-hub re-derivations that belong upstream (origin/dev)](#4-ai-hub-re-derivations-that-belong-upstream-origindev)
  - [5. flext-infra role](#5-flext-infra-role)
  - [6. flext-cli / agents](#6-flext-cli-agents)
  - [7. Notion SSOT pages consulted](#7-notion-ssot-pages-consulted)
  - [8. Re-verification on origin tips (2026-12-24)](#8-re-verification-on-origin-tips-2026-12-24)
  - [9. Platform ADRs (flext-sh/flext docs/architecture/adr/, read directly)](#9-platform-adrs-flext-shflext-docsarchitectureadr-read-directly)
  - [10. Notion SSOT pages (read in full)](#10-notion-ssot-pages-read-in-full)
  - [11. Design consequences for the PRDs](#11-design-consequences-for-the-prds)
  - [12. Reuse matrix](#12-reuse-matrix)

<!-- TOC END -->

## Index

| PRD                                                                                                        | Owner      | Status |
| ---------------------------------------------------------------------------------------------------------- | ---------- | ------ |
| [Runtime directories, config ingress expansion, config/settings contract](runtime-dirs-config-settings.md) | flext-core | Draft  |
| [Root publication](root-publication.md)                                                                    | flext-core | Draft  |

Sibling PRDs of the same set: flext-sh/flext-core
`docs/prd/runtime-dirs-config-settings.md`,
flext-sh/flext-cli `docs/prd/deferred-binding.md`, flext-sh/flext-infra
`docs/prd/hierarchy-enforcement.md`, datacosmos-br/ai-hub
`docs/prd/declare-only-runtime-config.md`.

## Research evidence

Read-only survey behind the hierarchical-reuse PRD set (MRO facades, lazy imports,
config versus settings, XDG). Revision 2, 2026-12-24. Notion pages are cited by title
only; code repositories do not link Notion.

Tips verified after `git fetch` (default branch `0.12.0-dev` for every flext-* repo):
flext-core `43f3e36c5` (#926), flext-cli `f7c6e87` (#591), flext-infra `59d3b6e4d5`
(#3478),
flext root `flext-sh/flext@0.12.0-dev` (shallow clone at `/home/user/flext-sh/flext`),
ai-hub `origin/dev` `d8e548eab` (#3100). Line numbers in §1–§6 were first taken on the
stale local
flext-core `81ede18`; §8 re-verifies them on the tip (shift of ~+3 lines, same content).

### 1. Current layering (as implemented)

| Layer | Owner                                                                                                                                       | Evidence                                                                                                                            |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 0     | flext-core: `FlextSettings`, `FlextConfig`, `FlextStrictYamlConfigSource`, lazy engine, `c/m/p/t/u/r/...`                                   | `flext-core/src/flext_core/__init__.py` (generated), `_settings.py`, `_config.py`, `config_sources.py`, `lazy.py`, `flextlazy_*.py` |
| 1     | flext-cli: `FlextCliSettings(FlextSettings)`, `FlextCliConfig(FlextConfig)`, `FlextCliConstants(FlextConstants)` with `class Cli(<parts…>)` | `flext-cli/src/flext_cli/_settings.py`, `_config.py`, `constants.py`                                                                |
| 2     | flext-infra (depends on flext-cli: `from flext_cli import m, t`), lazy-init codegen                                                         | `flext-infra/src/flext_infra/codegen/lazy_init.py`, `_models/_codegen/lazy_init.py`                                                 |
| 3     | consumers: ai-hub `AiHubConstants(FlextAuthConstants, FlextInfraConstants)`                                                                 | ai-hub `src/ai_hub/constants.py` (generated)                                                                                        |

#### MRO facade mechanism

- Each library's public facade (`constants.py`, `models.py`, …) is **generated**
  ("AUTO-GENERATED — make check")
  and composes the upper layer by inheritance plus one domain namespace class whose
  bases are the
  library's private parts: `class FlextCliConstants(FlextConstants): class
  Cli(FlextCliConstantsBase, …)`.
  Consumers inherit several upstream facades at once (ai-hub: auth + infra), so
  `c.Cli.*`, `c.Infra.*`,
  `c.AiHub.*` all resolve through one MRO.
- `FlextConfig` doc: "Each library gets its own namespaced subclass … with flat fields
  composed via MRO"
  (`_config.py` docstring). `FlextSettings` doc: "ONE base class, no MRO field-mixins"
  (`_settings.py`).

#### Lazy imports

- Package `__init__` = PEP 562 map `_LAZY_IMPORTS` + `install_lazy_exports`
  (`flext_core/lazy.py`,
  `flextlazy_bootstrap.py`, `flextlazy_exports.py`). Settings/config singletons resolve
  on first read via
  module `__getattr__` (`_settings.py` end of file).
- Planned (Notion "FLEXT · Framework e adoção nos projetos", section "Lazy import ·
  decisão e estado em
  23/12/2026"): per-member lookup on first use with cache (`flextlazy_namespace.py`);
  operator decision
  22/12 forbids pre-generated substitutes and direct module imports; ADR-018 updated
  (flext #979/#982).
  Engine existed 09/12, removed 10/12, **return not integrated**; behavior approval
  withdrawn 23/12
  (`super()`, `__init__`, dunder methods on unloaded parts). Measured facade-open cost
  with Pydantic
  cut: core 77 / cli 79 / infra 81 modules (ADR-028 limit <100). The flext-infra
  generator must wire
  facades to the engine.

### 2. Config vs settings contract (as implemented)

- **config** = `FlextConfig`: frozen, `extra="forbid"`, packaged `config/*.yaml`
  deep-merged, then
  operator overlay `$XDG_CONFIG_HOME/<namespace>/*.yaml`; `<PKG>_CONFIG_DIR` relocates
  (`_config.py` `_config_dir`, `_user_config_dir`, `config_files`). Hook
  `_transform_loaded_yaml`
  is the only extension point. Notion (same page, "Configuração em TOML"): `.toml`
  accepted since
  flext-core #917 (488808d8), ADR-005 amendment 22/12; ai-hub reads `.yaml` only and
  silently ignores TOML.
- **settings** = `FlextSettings`: mutable singleton, env/`.env.flext-<ns>`; universal
  fields plus
  computed `cache_dir/work_dir/data_dir/state_dir/config_dir/runtime_dir`
  (`_settings.py` 543–783):
  per-namespace, `<NS>_<KIND>_DIR` override, `XDG_*_HOME`, macOS/Windows variants,
  `runtime_dir` = override → `$XDG_RUNTIME_DIR/<ns>` → `work_dir/run`. Namespace
  precedence:
  `apply_app_namespace` → `FLEXT_APP_NAMESPACE` → derived from `env_prefix`.
- flext-cli states the split explicitly: "Settings carry ONLY simple scalars … Composed,
  nested, or
  validated structures belong in `config`" (`flext_cli/_settings.py` docstring).

### 3. Gaps in flext-core

1. No system search path: `XDG_DATA_DIRS` / `XDG_CONFIG_DIRS` are never read (grep in
   `src/flext_core`).
   `FlextConfig` overlays only the user config home; no `/etc/xdg/<ns>` or
   `/usr/share/<ns>` layer.
2. No placeholder/interpolation owner: `${VAR}` / `${VAR:-default}` expansion,
   closed-name table, fixed-point
   and residue checks, and **deferred binding against a chosen home** do not exist in
   flext-core.
3. `FlextSettings` exposes no "directories for home H" API: all roots read `Path.home()`
   and the live
   environment, so a renderer targeting another home (agent home, staging tree, test
   sandbox) has to
   re-derive.
4. `XDG_*` values are not checked for absolute paths before use (spec says relative
   values are ignored);
   the check happens only after the namespace is joined.
5. The settings guide (`docs/guides/settings.md` ~l.157) documents `runtime_dir` but not
   the other
   directories or the config/settings boundary.

### 4. ai-hub re-derivations that belong upstream (origin/dev)

| ai-hub code                                                                                                                              | What it re-derives                                              | Upstream owner                                      |
| ---------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | --------------------------------------------------- |
| `_settings.py` `AiHubSettingsRoot._hook_client_installed_root`                                                                           | `XDG_DATA_HOME` or `~/.local/share` + absolute check            | `FlextSettings.data_dir` (base root)                |
| `_settings.py` `default_root`                                                                                                            | `XDG_STATE_HOME` or `~/.local/state` + `/ai-hub`                | `FlextSettings.state_dir`                           |
| `_settings.py` `build_aihub_root` `config_home=`                                                                                         | `XDG_CONFIG_HOME` or `~/.config`                                | `FlextSettings.platform_config_root()`              |
| `_settings.py` `console=` `~/.local/bin`                                                                                                 | XDG user bin dir                                                | new `FlextSettings.bin_dir`                         |
| `_settings.py` `model_post_init` rebuild of `AiHub`                                                                                      | two-phase build because nested defaults run before the instance | lazy computed namespace in flext-core               |
| `_constants/base.py` `XDG_CONFIG_HOME_ENV`, `XDG_STATE_HOME_ENV`, `XDG_RUNTIME_DIR_ENV`; `_constants/hook_client.py` `XDG_DATA_HOME_ENV` | env-name constants                                              | `c` from flext-core                                 |
| `_constants/config_env.py` `AiHubConstantsConfigEnv`                                                                                     | placeholder grammar                                             | flext-core constants                                |
| `_utilities/config.py` `AiHubConfigEnv.expand_env/expand_text/_require_no_residue`                                                       | expansion engine, deferred half                                 | flext-core utility                                  |
| `_config.py` `_expansion_env`, `_settings_directory_env` (`AI_HUB_<KIND>_DIR`)                                                           | placeholder table built from settings dirs                      | `FlextConfig` (generic `${<NS>_<KIND>_DIR}`)        |
| `_config.py` `_AiHubConfigOverlaySource` (package → XDG → `AI_HUB_CONFIG_DIR` layers, same-name merge)                                   | overlay layering                                                | `FlextConfig` layers                                |
| `_models/_config/host_runtime.py` `_portable_root`                                                                                       | "expands under HOME" portability check                          | flext-core placeholder owner                        |
| `_constants/base.py` `ConfigPlaceholder` (`HOME`, `AI_HUB`)                                                                              | closed placeholder set                                          | declared by ai-hub only (stays), mechanism upstream |
| 61 `XDG_*_HOME`/`Path.home()` hits under `src/` (e.g. `services/validate_codex_surface.py`, `_native_acceptance/*`)                      | ad-hoc home use                                                 | settings `home` + deferred binding                  |

ai-hub ADR-0054 (repository registry in XDG config) and ADR-0010/0009 (YAML facade) are
the local
decisions consuming this.

### 5. flext-infra role

- Generates every facade and `__init__` (`codegen/lazy_init.py`,
  `_models/_codegen/lazy_init.py` model
  `PythonModuleFacts` with `classes` base expressions → it already knows each class's
  bases).
- Decision map `flext-infra/docs/architecture/adr/README.md` names ADR-005 (§§1–2
  config), ADR-010
  (codegen), ADR-014 (family shape) and lists divergences (ADR-012 missing).
- agents ADR-0044: flext-infra generates consumer Makefile/.mise.toml; agents ADR-0024
  flext generator
  declarations. Pattern = consumers declare, flext-infra projects.
- Gap: no gate that refuses a consumer redeclaring an upstream-owned concept (env-name
  constants for
  `XDG_*`, `Path.home()` in src, a second placeholder engine), and the lazy engine
  wiring is pending.

### 6. flext-cli / agents

- flext-cli: no change required for XDG directories; it already inherits
  `FlextSettings`. (Superseded by §11.3: deferred binding is template behavior, so
  flext-cli gets a PRD.)
- agents: consumes flext-infra generated surface (ADR-0044); no runtime directory logic
  found. No PRD.

### 7. Notion SSOT pages consulted

- "FLEXT · Framework e adoção nos projetos" (Projetos) — lazy import decision/state
  23/12, TOML config,
  ports/api.py as MRO facade (ADR-019).
- Search also surfaced "FLEXT · Plano restante por componente", "FLEXT · HTTP de saída e
  reuso entre
  bibliotecas", "FLEXT · Registro de evidências" (not read in full).
Rule kept: PRDs reference code and ADRs; they never link Notion from code. After the
PRDs were drafted, the flext-infra tip moved to `db11171f60` and the ai-hub tip to
`ae9730e64`; the facts cited here were re-checked on those tips.

### 8. Re-verification on origin tips (2026-12-24)

- flext-core `43f3e36c5`: `_config.py` reads `.yaml`, `.yml` **and `.toml`**
  (`config_files` docstring
  l.320–333 names `.toml`) — TOML #917 is on the tip. `_settings.py` l.565–783: same six
  directories,
  still no `XDG_DATA_DIRS`/`XDG_CONFIG_DIRS`, no `bin_dir`, no `directories_for(home)`.
- Lazy engine: tip has `lazy.py`, `flextlazy_bootstrap.py`, `flextlazy_exports.py`,
  `flextlazy_native_export.py`; **no `flextlazy_namespace.py`** — the per-member engine
  is not integrated.
- flext-cli tip: `FlextCliSettings(FlextSettings)` unchanged; docs has `roadmap/`, no
  `prd/`.
- flext-infra tip: `FlextInfraConstants` composes `FlextCliConstants` (`constants.py`
  l.10); docs has
  `architecture/adr` (decision map only), no `prd/`.

### 9. Platform ADRs (flext-sh/flext `docs/architecture/adr/`, read directly)

- **ADR-005** §1 owner table: invariants → `c`; reviewed policy → `config/`;
  env-overridable runtime →
  `settings.<Namespace>.*`; algorithms → `u.<Namespace>`; generated bodies →
  `templates/*.j2` rendered
  **only through flext-cli**. "`config` and `settings` are independent typed objects";
  "direct environment
  access in a leaf module … invalid". Amendment 2026-12-22: native TOML,
  `.yaml`→`.yml`→`.toml` order,
  path-derived sections (`config/<Field>/a/b.toml` → `Field.a.b`), error notes naming
  source files;
  "consumers still never declare their own loader". §2: "A package adds only its own
  namespace and
  inherits upstream same-letter facades"; C3 composes classes, Pydantic config is
  verified on the
  effective model, not inferred from MRO; "Nothing is instantiated at import" —
  `settings`/`config` are
  lazy entries calling `fetch_global()` (ADR-016 item 6). Across packages: flext-core
  runtime-minimal;
  **flext-cli is the universal owner of CLI, process, file, output, config, schema and
  template
  behavior**; flext-infra owns all static enforcement rules as config data.
- **ADR-010 §3a "Namespaced runtime directories via `settings`"**: every project
  resolves roots only
  through `settings`, "never through ad-hoc `Path.home()`/`os.environ` derivations";
  directories always
  use the **application** namespace (root singleton), never the library's; precedence
  `set_app_namespace` → `FLEXT_APP_NAMESPACE` → root project; `<APPNS>_<NAME>_DIR`
  overrides; "deriving
  these paths by hand is drift that Phase 3 enforcement rejects". (Note: ADR text says
  `set_app_namespace`; code is `apply_app_namespace` — naming divergence.)
- **ADR-014** §1 semantic facade ownership; "Core lazy bootstrap": one `FlextLazy`
  owner, no second loader.
- **ADR-018** "Dynamic resolution on use restored (2026-12-22)" + operator 2026-12-23
  ("é a única forma
  autorizada"): first use of a name finds its owning part, imports only that module,
  caches; touching a
  letter loads nothing; owner = native C3 order; forbidden: stand-ins,
  member/linearization tables,
  module-path imports. Generated form: under `if not TYPE_CHECKING:` a class with
  metaclass
  `FlextLazyNamespaceMeta` + one `lazy_namespace` call naming direct parts as (package
  root, exported
  name); under `else:` the same class with real bases (for pyrefly/Rope). Evidence
  2026-12-23: letters
  load 112–116 modules, `import ai_hub.cli` 3,301 → 974 modules; defect
  (super/`__init__`/dunders on
  unloaded parts) → "No engine is adopted … until the acceptance passes"; epic
  `flext-v4rtx`.
  "Structure of every facade letter": `c`/`t` single-purpose holders, `p` structural
  only, `m` no
  library type in a field.
- **ADR-019**: services consume collaborators through `t.Port[p.X]` ports; composition
  root/owning
  service selects implementations (Notion: decision 22/12, `api.py` is only the MRO
  facade of ports).
- **ADR-028** Decision 10: imports only through package lazy exports, never module
  paths; a family facade
  lists only upstream facades as bases **by class name** (`class
  FlextTargetOracleOicUtilities(
  FlextMeltanoUtilities, FlextOracleOicUtilities)`), then `u = …` plain alias; own parts
  compose inside
  one nested namespace class named by the package. Decision 16 R6 (amended 2026-12-22):
  **< 100 new
  modules** (stdlib included) for the package, each letter and each entry point, fresh
  process; `m`
  owns Pydantic; `import u` never loads Pydantic; excess repaired by the flext-infra
  codemod, never by
  raising the budget.
- ADR-024 (DI config, derived defaults, minimal overrides), ADR-027 (facade single-owner
  law) and
  ADR-036 (FLEXT consumes no ai-hub configuration) are listed but not quoted.

### 10. Notion SSOT pages (read in full)

- **"FLEXT · HTTP de saída e reuso entre bibliotecas"** (Engenharia, 24/12, Em
  andamento): principle
  "cada capacidade existe uma vez, na biblioteca mais baixa que a possui". Layers: 0
  core (result,
  settings, ports, service base) · 1 cli (process, file, formats, CLI) · 2 api (HTTP) ·
  3 auth (token) ·
  4 oracle-oic/wms · 5 taps/targets. How things go up:
  constants/types/protocols/models/`u` functions →
  **MRO** (a letter inherits its direct parents' letters); stateful/I/O services →
  **port `t.Port`** with
  the lower service in the factory; variable protocol step → subclass of a base.
  Measured: 1,120 lines
  repeat lower-layer work; `import flext_api` 65 modules but first letter use 738 (696
  without
  flext-web) — inheriting an unused parent is costly. Prevention rule: "Pai herdado sem
  uso: só
  acrescentar pai quando o pacote lê um nome dele". ai-hub item 7: replace own
  `HttpClient` port by
  flext-api's. ADR-040 proposed (flext #1000).
- **"FLEXT · Plano restante por componente"**: execution log of 13–24/12 (integrations,
  CI, gitlinks).
  Relevant: lazy fixes go through `make mod`/codemods with second-pass-no-diff proof;
  "Corrigir no dono,
  com o mínimo de código, DRY, MRO válida, SOLID…". No XDG/placeholder decisions.
- **"FLEXT · Registro de evidências"**: evidence log 10–21/12. Relevant:
  pydantic-settings cut-over in
  flext-core waits on fresh-import fix; `warnings.deprecated` pass-throughs for
  `m.BaseSettings` etc.
  (ADR-028 Decision 7); generated `__all__`/lazy map alignment. No XDG/placeholder
  decisions.
- **"FLEXT · Framework e adoção nos projetos"**: lazy engine state 23/12, TOML, ports
  (see §1, §2).

### 11. Design consequences for the PRDs

1. The **resolution of directories** belongs to flext-core `FlextSettings` (ADR-010 §3a
   names it the owner).
2. The **ingress expansion** of `${…}` happens inside `FlextConfig` load (layer 0,
   flext-core), because
   ADR-005 forbids consumer loaders and layer-0 cannot import flext-cli.
3. The **deferred binding / rendering against a chosen home** is template/output
   behaviour → flext-cli
   (`u.Cli`, beside `template_render`), per ADR-005 cross-package rule. Hence a
   flext-cli PRD is needed.
4. **Enforcement** (no `Path.home()`, no XDG literals, no own loader, facade bases by
   class name, module
   budget) is flext-infra config data (ADR-005 §6, ADR-010 Phase 3, ADR-028 D10/D16).
5. ai-hub keeps only declarations; it must not add flext-api/auth parents it does not
   read (HTTP page rule).

### 12. Reuse matrix

| Capability                                                        | Owner (layer)                                     | Mechanism                    | Consumers today            | Duplicates to delete                                           |
| ----------------------------------------------------------------- | ------------------------------------------------- | ---------------------------- | -------------------------- | -------------------------------------------------------------- |
| User XDG dirs (data/state/cache/config/runtime/work)              | flext-core `FlextSettings` (0)                    | inherited computed fields    | all                        | ai-hub `_settings.py` chains                                   |
| System dirs `XDG_DATA_DIRS`/`XDG_CONFIG_DIRS`                     | flext-core (0) — **new**                          | inherited fields             | none                       | —                                                              |
| `bin_dir`, `directories_for(home)`                                | flext-core (0) — **new**                          | inherited                    | none                       | ai-hub `~/.local/bin`, `Path.home()` sites                     |
| XDG env-name constants, placeholder grammar                       | flext-core `c` (0) — **new**                      | `c` MRO                      | none                       | ai-hub `_constants/base.py`, `config_env.py`, `hook_client.py` |
| Config layers packaged→system→user→override, YAML/TOML            | flext-core `FlextConfig` (0)                      | subclass                     | cli, infra, ai-hub         | ai-hub `_AiHubConfigOverlaySource`                             |
| `${…}` expansion at ingress, closed table, `<NS>_<KIND>_DIR`      | flext-core `FlextConfig` (0) — **new**            | ClassVar declaration         | none                       | ai-hub `AiHubConfigEnv.expand_env`, `_expansion_env`           |
| Deferred binding of verbatim domains to a home; portability check | flext-cli `u.Cli` (1) — **new**                   | `u` MRO                      | none                       | ai-hub `expand_text` callers, `_portable_root`                 |
| Template rendering                                                | flext-cli `u.Cli.template_render` (1)             | `u` MRO                      | infra, ai-hub              | —                                                              |
| Lazy per-member facade resolution                                 | flext-core engine (0) + flext-infra generator (2) | generated facades            | all (pending)              | —                                                              |
| Ownership/budget gates                                            | flext-infra (2)                                   | config rules in `make check` | all                        | ad-hoc local gates                                             |
| Outbound HTTP / credentials                                       | flext-api (2) / flext-auth (3)                    | `t.Port[p.Api.*]`            | oic, wms, ai-hub (planned) | ai-hub `HttpClient` port (ADR-040 item 7)                      |
