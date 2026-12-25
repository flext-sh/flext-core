"""Behavioral settings-source contracts for SDK types and runtime presets.

Exercises the pydantic-settings contracts that consumers read through
``FlextSettingsConfig``: observable override behavior only, never pydantic
internals or identity introspection.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import override

from flext_infra import FlextInfraTestRunner
from typing_extensions import TypeForm

from tests import FlextSettingsConfig, m, tm, u


class TestsFlextCorePydanticSettingsFacade:
    """Behavioral contract for the wide pydantic-settings facade exports."""

    @staticmethod
    def test_public_settings_preset_round_trips_json() -> None:
        """The public preset validates settings rather than a config mapping."""
        instance = FlextSettingsConfig.BaseSettings()
        restored = FlextSettingsConfig.BaseSettings.model_validate_json(
            instance.model_dump_json()
        )
        tm.that(restored.model_dump(), eq=instance.model_dump())

    @staticmethod
    def test_native_settings_alias_accepts_the_public_preset() -> None:
        """The native annotation accepts the original settings instance."""
        instance = FlextSettingsConfig.BaseSettings()
        adapter = u.type_adapter(TypeForm(FlextSettingsConfig.BaseSettings))
        tm.ok(adapter.validate_python(instance) is instance)

    class _TopicSettings(FlextSettingsConfig.BaseSettings):
        """Settings model whose customise hook is annotated through the facade."""

        topic: str = "default"

        @override
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[FlextSettingsConfig.BaseSettings],
            init_settings: FlextSettingsConfig.PydanticBaseSettingsSource,
            env_settings: FlextSettingsConfig.PydanticBaseSettingsSource,
            dotenv_settings: FlextSettingsConfig.PydanticBaseSettingsSource,
            file_secret_settings: FlextSettingsConfig.PydanticBaseSettingsSource,
        ) -> tuple[FlextSettingsConfig.PydanticBaseSettingsSource, ...]:
            """Init-only resolution proves the override is consulted.

            Returns:
                The constructor source alone.

            """
            _ = (settings_cls, env_settings, dotenv_settings, file_secret_settings)
            return (init_settings,)

    @staticmethod
    def test_base_settings_alias_provides_real_env_resolution() -> None:
        """The wide alias behaves as genuine pydantic-settings.

        Only the real settings base resolves constructor fields from the
        environment by default; a narrowed substitute (e.g. a plain model
        subclass) would leave the default in place.
        """

        class _EnvSettings(FlextSettingsConfig.BaseSettings):
            """Settings whose topic prefix is owned by the environment."""

            topic_prefix: str = "unset"

        with u.Tests.env_vars_context(env_vars={"TOPIC_PREFIX": "from-env"}):
            tm.that(_EnvSettings().topic_prefix, eq="from-env")
        tm.that(_EnvSettings(topic_prefix="explicit").topic_prefix, eq="explicit")

    def test_settings_override_annotated_through_alias_is_consulted(self) -> None:
        with u.Tests.env_vars_context(env_vars={"TOPIC": "from-env"}):
            tm.that(self._TopicSettings().topic, eq="default")
            tm.that(self._TopicSettings(topic="explicit").topic, eq="explicit")

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.slow
    def test_settings_entry_loads_pydantic_settings_only_on_access(
        tmp_path: Path,
    ) -> None:
        """The root import leaves pydantic-settings unloaded until first access.

        This documents the boundary that holds today. Touching ``m`` still
        loads pydantic-settings through ``c`` -> ``FlextConfig``; that chain is
        a recorded follow-up, so no assertion is made about ``m`` here.
        """
        probe = (
            Path(__file__).resolve().parents[2]
            / "fixtures"
            / "lazy-settings-boundary"
            / "probe.py"
        )
        result = u.Cli.run(
            [sys.executable, str(probe)], m.Cli.RunRequest(cwd=tmp_path, check=False)
        )
        tm.that(result.success, truth=True, msg=result.error)
        tm.that(
            u.Cli.process_succeeded(result.value.outcome),
            eq=True,
            msg=result.value.stderr,
        )
        tm.that(result.value.stderr, eq="")
        tm.that(
            result.value.stdout,
            eq="False False\n1 False False False\nTrue True FlextSettingsConfig\n",
        )
