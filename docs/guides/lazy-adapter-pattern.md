<!-- AUTO-GENERATED FILE — regenerate through `make check` from the workspace root. -->
<!-- Source of truth: `<workspace-root>/docs/guides/lazy-adapter-pattern.md`; adjust that workspace source, never this member projection. -->

# flext-core - Lazy Adapter Pattern for Heavy Third-Party Libraries

> Project profile: `flext-core`

<!-- TOC START -->

- [Problem](#problem)
- [Solution: lazy adapter via PEP 562 \_\_getattr\_\_](#solution-lazy-adapter-via-pep-562-__getattr__)
- [Verification](#verification)
- [Measured (flext-core, 2026-12-10)](#measured-flext-core-2026-12-10)
- [Consumers](#consumers)
- [Related](#related)

<!-- TOC END -->

## Problem

Facade letters (`c`, `t`, `p`, `m`, `u`) must not load heavy third-party
libraries at import time. ADR-018 ("Structure of every facade letter") states:

- **`m` — no library type in a field.** Pydantic evaluates every field when the
  model class is created, so a field typed with a library class or with an alias
  of a deferred holder loads the library at import.
- **`u` — light boundary, private adapters.** The facade composes a boundary
  class whose methods delegate at call time. Modules that import the
  distribution are adapters in a private subpackage.

When a settings or config module needs a type from a heavy library (e.g.
`pydantic_settings.SettingsConfigDict`), importing it at module level in `m`
violates the rule because `m` is composed by the facade MRO.

## Solution: lazy adapter via PEP 562 `__getattr__`

1. **Move the library import to `_utilities/`** — create or extend a module
   in `_utilities/` that imports the heavy library at top level and exposes its
   names as class attributes:

    ```python
    # _utilities/pydantic.py
    import pydantic_settings


    class FlextUtilitiesPydantic:
        # Pydantic-settings adapter (lazy: loads only on access to u)
        BaseSettings = pydantic_settings.BaseSettings
        EnvSettingsSource = pydantic_settings.EnvSettingsSource
        SettingsConfigDict = pydantic_settings.SettingsConfigDict
        ForceDecode = pydantic_settings.ForceDecode
    ```

2. **Use the lazy export from `u`** — consumers access the type through the
   utilities facade, which is a lazy export of the package:

    ```python
    # _settings.py (layer-0, may also import pydantic_settings directly)
    from flext_core import u

    model_config: ClassVar[t.SettingsConfigDict] = u.SettingsConfigDict(...)
    ```

    For layer-0 modules that already import `pydantic_settings` directly (permitted
    by ADR-028 Decision 1), keep the direct import and use
    `pydantic_settings.SettingsConfigDict(...)`.

3. **`m` no longer references the library** — remove all `pydantic_settings`
   imports and class definitions from `_models/pydantic.py`.

4. **`t` uses `TYPE_CHECKING`** — move `import pydantic_settings` under
   `if TYPE_CHECKING:` in `_typings/pydantic.py`.

## Verification

```bash
# Gate 3: import must not load the heavy library
python -c "import flext_core; import sys; print('pydantic_settings' in sys.modules)"  # False

# Benchmark
python -X importtime -c "import flext_core" 2>&1 | tail -1
```

## Measured (flext-core, 2026-12-10)

| Metric                              | Before | After  |
| ----------------------------------- | ------ | ------ |
| `import flext_core`                 | 163 ms | 152 ms |
| `pydantic_settings in sys.modules`  | True   | False  |
| `m` references to pydantic_settings | 4      | 0      |

## Consumers

All `_settings.py` files in the fleet use `SettingsConfigDict` from
`pydantic_settings` directly (layer-0, permitted). The type annotation comes
from `t.SettingsConfigDict` (TYPE_CHECKING-only alias).

## Related

- ADR-018: "Structure of every facade letter" (amended 2026-12-10)
- ADR-028 Decision 1: external libraries imported at runtime only by owning
  domain's `c/t/p/m/u` modules (and layer-0 config/settings)
- ADR-005 §2: strict layer direction `c → t → p → m → u`
