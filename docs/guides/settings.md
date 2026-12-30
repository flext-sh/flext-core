# FLEXT Settings Guide

<!-- TOC START -->

- [Overview](#overview)
- [Basic Usage](#basic-usage)
- [Singleton Access](#singleton-access)
- [Safe Override Application](#safe-override-application)
- [Context-Specific Settings](#context-specific-settings)
- [Reload in a Running Process](#reload-in-a-running-process)
- [Custom Settings Models](#custom-settings-models)
- [Environment Variables](#environment-variables)
- [Settings and Config](#settings-and-config)
- [Application Directories](#application-directories)
- [Configuration Layers](#configuration-layers)
- [Best Practices](#best-practices)

<!-- TOC END -->

## Overview

`FlextSettings` is the canonical runtime configuration model in `flext-core`. It is a
Pydantic v2 settings model with:

- Typed fields
- Environment resolution
- Singleton access via `fetch_global()`
- Override helpers (`clone`, `fetch_global(overrides=...)`, `update_global`)
- Reload of a running process with `reload_global()`

All snippets below are standalone and executable.

## Basic Usage

Create settings with explicit overrides.

```python
from flext_core import FlextSettings

settings = FlextSettings(log_level="INFO", debug=False, trace=False)
expected_level = "INFO"
if settings.log_level != expected_level:
    message = "Unexpected log level value"
    raise RuntimeError(message)
if settings.debug is not False:
    message = "Expected debug override to stay disabled"
    raise RuntimeError(message)
```

Read `log_level` directly; `debug` and `trace` are independent typed flags on the model.

Use `c.DEBUG_MODE_DESCRIPTION`, `c.TRACE_MODE_DESCRIPTION`, and `c.LOG_LEVEL_DESCRIPTION`
to reuse the Core field labels in command options. The constants are available
before the settings model loads.

```python
from flext_core import FlextSettings

settings = FlextSettings(log_level="INFO", debug=True, trace=False)
expected_level = "INFO"
if settings.log_level != expected_level:
    message = "Unexpected log level value"
    raise RuntimeError(message)
if settings.debug is not True:
    message = "Expected debug override to be enabled"
    raise RuntimeError(message)
if settings.trace is not False:
    message = "Expected trace override to stay disabled"
    raise RuntimeError(message)
```

## Singleton Access

Use `fetch_global()` for canonical global access.

```python
from flext_core import FlextSettings

base = FlextSettings.fetch_global()
derived = FlextSettings.fetch_global(overrides={"debug": True})

if not isinstance(base, FlextSettings):
    message = "Expected base settings type"
    raise TypeError(message)
if not isinstance(derived, FlextSettings):
    message = "Expected derived settings type"
    raise TypeError(message)
if derived.debug is not True:
    message = "Expected debug override in derived settings"
    raise RuntimeError(message)
```

## Safe Override Application

Use `clone` to derive a modified copy without mutating the original.

```python
from flext_core import FlextSettings

settings = FlextSettings.fetch_global(overrides={"debug": False})
updated = settings.clone(debug=True)

if updated is settings:
    message = "Expected clone to produce a new instance"
    raise RuntimeError(message)
if updated.debug is not True:
    message = "Expected debug override in cloned settings"
    raise RuntimeError(message)
if settings.debug is not False:
    message = "Expected original settings to stay unchanged"
    raise RuntimeError(message)
```

## Context-Specific Settings

Use `fetch_global(overrides=...)` to derive worker/request-level configuration from the
global singleton.

```python
from flext_core import FlextSettings

worker_settings = FlextSettings.fetch_global(
    overrides={"debug": True, "log_level": "DEBUG"},
)

expected_level = "DEBUG"
if worker_settings.debug is not True:
    message = "Expected debug override in worker settings"
    raise RuntimeError(message)
if worker_settings.log_level != expected_level:
    message = "Unexpected worker log level"
    raise RuntimeError(message)
```

## Reload in a Running Process

`reload_global()` reads every source again into the instance that readers already hold.
It returns a result: a failure names the invalid field without its value and leaves the
previous state intact.

Declare a field that needs a new process, such as a listening port, with the native
`Field(frozen=True)`. A reload that would change it fails and names it.

```python
from flext_core import FlextSettings, m


class ServiceSettings(FlextSettings):
    limit: int = m.Field(default=10, ge=1)
    listen_port: int = m.Field(default=8000, frozen=True)


outcome = ServiceSettings.reload_global()
if outcome.failure:
    print(outcome.error)
```

Only the composition root of the application decides when to reload, for example in its
own signal handler. A library never calls it and never installs a handler. A service
takes one `clone()` at the start of its work and keeps that state until the end. The
sources win: values applied earlier with `update_global` are replaced.

## Custom Settings Models

Subclass `FlextSettings` to inherit the base fields. Import `FlextSettingsConfig`
only where you need the native settings SDK. Loading `r`, `t` or `m` alone
does not initialize settings sources.

Resolving an old type alias emits a `DeprecationWarning`. Migrate within seven
days of the first release carrying the warning. A later release does not
restart that window.

| Former name | Replacement |
| --- | --- |
| `t.SettingsConfigDict` | `FlextSettingsConfig.SettingsConfigDict` |
| `t.PydanticBaseSettings` | `FlextSettingsConfig.BaseSettings` |
| `t.PydanticBaseSettingsSource` | `FlextSettingsConfig.PydanticBaseSettingsSource` |

```python
from __future__ import annotations

from flext_core import FlextSettings, FlextSettingsConfig


class DocsDemoSettings(FlextSettings):
    """Settings subclass with a demo-scoped env prefix."""

    model_config = FlextSettingsConfig.SettingsConfigDict(
        env_prefix="FLEXT_DOCS_DEMO_", extra="ignore"
    )
    feature_enabled: bool = True


docs_settings = DocsDemoSettings(feature_enabled=True)
print(docs_settings.feature_enabled)
print(docs_settings.log_level)
```

The feature flag above is supplied explicitly. The inherited log level remains
resolved from the settings sources; the example does not assume its configured
default or the absence of environment overrides.

## Environment Variables

FLEXT settings are environment-aware through Pydantic settings.

`runtime_dir` and class-level `resolve_runtime_dir()` share the native application
directory resolver. An application runtime override precedes `XDG_RUNTIME_DIR`,
then the application work directory. Instance resolution passes its `work_dir`;
consumers assembling nested settings before an instance exists use the class
resolver instead of deriving a provisional directory from `HOME`.

```bash
export FLEXT_LOG_LEVEL=DEBUG
export FLEXT_DEBUG=true
```

Then in code:

```python
from flext_core import FlextSettings

settings = FlextSettings()
if not isinstance(settings.log_level, str):
    message = "Expected string log level"
    raise TypeError(message)
if not isinstance(settings.debug, bool):
    message = "Expected boolean debug flag"
    raise TypeError(message)
```

## Settings and Config

The two singletons have separate jobs and never expose each other:

- `config` (`FlextConfig`) is reviewed policy. It loads from files and is frozen.
- `settings` (`FlextSettings`) holds runtime inputs from the environment and the
  directories derived from them.

Importing a package builds neither one. Each is validated on its first read.

## Application Directories

`settings` owns every filesystem root of the application. Read them from there and
never derive one from `HOME` or an XDG variable.

| Attribute            | Linux root (default)                                   | Override             |
| -------------------- | ------------------------------------------------------ | -------------------- |
| `home`               | The home of the process                                | none                 |
| `data_dir`           | `XDG_DATA_HOME` (`~/.local/share`)                     | `<APP>_DATA_DIR`     |
| `state_dir`          | `XDG_STATE_HOME` (`~/.local/state`)                    | `<APP>_STATE_DIR`    |
| `cache_dir`          | `XDG_CACHE_HOME` (`~/.cache`)                          | `<APP>_CACHE_DIR`    |
| `work_dir`           | `XDG_CACHE_HOME` (`~/.cache`)                          | `<APP>_WORK_DIR`     |
| `config_dir`         | `XDG_CONFIG_HOME` (`~/.config`)                        | `<APP>_CONFIG_DIR`   |
| `runtime_dir`        | `XDG_RUNTIME_DIR` (`work_dir` + `run`)                 | `<APP>_RUNTIME_DIR`  |
| `system_data_dirs`   | `XDG_DATA_DIRS` (`/usr/local/share`, `/usr/share`)     | none                 |
| `system_config_dirs` | `XDG_CONFIG_DIRS` (`/etc/xdg`)                         | none                 |

The application namespace is joined to each root. An override names the complete
directory, so nothing is joined to it, and it must be absolute.

As the XDG specification requires, a relative `XDG_DATA_HOME`, `XDG_STATE_HOME`,
`XDG_CACHE_HOME` or `XDG_CONFIG_HOME` is ignored, and so is a relative entry of
`XDG_DATA_DIRS` or `XDG_CONFIG_DIRS`. The two system attributes list the most
important directory first. macOS and Windows have no XDG system lists, so both are
empty there.

A consumer that reads a root shared by every application, rather than its own
directory, reads it from the same owner. `FlextSettings.platform_config_root()`
returns the user config root and `FlextSettings.platform_state_root()` returns the
user state root, both without the application namespace and under the same rules,
so a relative `XDG_CONFIG_HOME` or `XDG_STATE_HOME` is ignored.

`directories_for(home)` returns the same user directories for any home as a frozen
`FlextSettings.AppDirectories`. It touches no file. Environment variables describe the process
home, so they apply only when `home` equals `settings.home`.

```python
from pathlib import Path

from flext_core import FlextSettings

directories = FlextSettings.directories_for(Path("/srv/build"))
if not directories.state_dir.is_relative_to("/srv/build"):
    message = "Expected the state directory below the given home"
    raise RuntimeError(message)
```

## Configuration Layers

`FlextConfig` merges the files of these directories, from the lowest layer to the
highest. `<package>` is the import package with dashes, such as `flext-core`.

1. The packaged `config/` directory.
2. `<root>/<package>` for each `XDG_CONFIG_DIRS` root, the first root last.
3. `<package>` below the user config root (`XDG_CONFIG_HOME`).
4. The directory `<PACKAGE>_CONFIG_DIR` names, such as `FLEXT_CORE_CONFIG_DIR`.

A host that has `/etc/xdg/<package>` therefore feeds that directory to the package.
`<PACKAGE>_CONFIG_DIR` adds the highest layer. It does not replace the packaged
defaults.

Mappings merge key by key and the highest layer wins every other value. Lists depend
on the file name:

- Files with the same path in different layers are one document, so the highest layer
  that declares a list replaces it.
- Files with different paths contribute to the same list, so their items concatenate.

A class that declares `CONFIG_FILENAMES` reads only those files from the packaged and
`<PACKAGE>_CONFIG_DIR` directories. Each declared file must exist in at least one of
them.

## Best Practices

- Read settings from `FlextSettings.fetch_global()` in application entrypoints.
- Use typed fields instead of ad-hoc dictionaries.
- Use `fetch_global(overrides=...)` or `clone(...)` for per-worker configuration.
- Subclass `FlextSettings` for bounded domains.
- Keep secrets in environment variables, not hardcoded in source.
