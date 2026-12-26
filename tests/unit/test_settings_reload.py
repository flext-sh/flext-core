"""Public reload of the settings of a running process.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from tests import FlextSettings, m, tm, u


class TestsFlextCoreSettingsReload:
    """A reload reads every source again as a whole, or changes nothing."""

    class Owner(FlextSettings):
        """Settings a running process holds."""

        class PoolSettings(m.BaseModel):
            """Nested settings with one field that needs a new process."""

            size: int = m.Field(default=1, ge=1, frozen=True)
            timeout: int = 1

        limit: int = m.Field(default=1, ge=1)
        token: int = 1
        listen_port: int = m.Field(default=8000, frozen=True)
        Pool: PoolSettings = m.Field(default_factory=PoolSettings)

    @classmethod
    def test_changed_source_reaches_the_instance_readers_already_hold(cls) -> None:
        """The imported handle shows the new value and keeps its identity."""
        held = cls.Owner.fetch_global()
        with u.Tests.env_vars_context(env_vars={"FLEXT_LIMIT": "7"}):
            outcome = cls.Owner.reload_global()
        tm.ok(outcome.success)
        tm.ok(outcome.value is held)
        tm.ok(cls.Owner.fetch_global() is held)
        tm.that(held.limit, eq=7)

    @classmethod
    def test_invalid_source_keeps_every_field_and_hides_the_value(cls) -> None:
        """One bad field stops the good one, and the message names only the field."""
        held = cls.Owner.fetch_global()
        before = held.model_dump()
        rejected = "s3cret-token"
        with u.Tests.env_vars_context(
            env_vars={"FLEXT_LIMIT": "9", "FLEXT_TOKEN": rejected}
        ):
            outcome = cls.Owner.reload_global()
        tm.ok(outcome.failure)
        tm.that(held.model_dump(), eq=before)
        tm.that(str(outcome.error), has="token")
        tm.ok(rejected not in str(outcome.error))
        tm.ok(rejected not in str(outcome.error_data))

    @classmethod
    def test_fixed_fields_refuse_a_live_change_at_any_depth(cls) -> None:
        """Each changed fixed field is named, and the live field stays too."""
        held = cls.Owner.fetch_global()
        before = held.model_dump()
        with u.Tests.env_vars_context(
            env_vars={
                "FLEXT_LIMIT": "9",
                "FLEXT_LISTEN_PORT": "9443",
                "FLEXT_POOL__SIZE": "31",
            }
        ):
            outcome = cls.Owner.reload_global()
        tm.ok(outcome.failure)
        tm.that(str(outcome.error), has="listen_port, Pool.size")
        tm.ok("9443" not in str(outcome.error))
        tm.that(held.model_dump(), eq=before)

    @classmethod
    def test_live_field_beside_an_unchanged_fixed_one_reloads(cls) -> None:
        """A fixed field blocks only its own change."""
        held = cls.Owner.fetch_global()
        with u.Tests.env_vars_context(env_vars={"FLEXT_POOL__TIMEOUT": "5"}):
            outcome = cls.Owner.reload_global()
        tm.ok(outcome.success)
        tm.that(held.Pool.timeout, eq=5)

    @staticmethod
    def test_first_reload_publishes_the_root() -> None:
        """Before any read there is no old state to protect."""

        class Unused(FlextSettings):
            limit: int = m.Field(default=1, frozen=True)

        with u.Tests.env_vars_context(env_vars={"FLEXT_LIMIT": "3"}):
            outcome = Unused.reload_global()
        tm.ok(outcome.value is Unused.fetch_global())
        tm.that(outcome.value.limit, eq=3)

    @classmethod
    def test_test_reset_stands_for_a_new_process(cls) -> None:
        """The reset between tests may change a fixed field; a reload may not."""
        held = cls.Owner.fetch_global()
        with u.Tests.env_vars_context(env_vars={"FLEXT_LISTEN_PORT": "9443"}):
            cls.Owner.reset_for_testing()
            changed = held.listen_port
        cls.Owner.reset_for_testing()
        tm.that(changed, eq=9443)
        tm.that(held.listen_port, eq=8000)

    @classmethod
    def test_copy_taken_before_a_reload_keeps_one_state(cls) -> None:
        """A service that received a clone never sees the live object change."""
        copy = cls.Owner.fetch_global().clone()
        limit = copy.limit
        with u.Tests.env_vars_context(env_vars={"FLEXT_LIMIT": str(limit + 1)}):
            outcome = cls.Owner.reload_global()
        tm.that(outcome.value.limit, eq=limit + 1)
        tm.that(copy.limit, eq=limit)
