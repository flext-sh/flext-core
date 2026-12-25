"""Native TOML documents and path-derived sections of ``FlextConfig`` (ADR-005).

Each case writes a real config directory, selects it through the public
``<PACKAGE>_CONFIG_DIR`` relocation and reads the result through the public root.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import errno
import os
import tomllib
from collections.abc import Iterator
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import ClassVar, Self

import flext_infra

from tests import FlextConfig, FlextSettings, FlextStrictYamlConfigSource, m, tm, u


class TestsFlextCoreConfigTomlSections:
    """Observable contract of the TOML format and of the section directories."""

    class DomainConfig(FlextConfig):
        """Config whose single field owns the ``Domain/`` directory."""

        Domain: m.Tests.ConfigDomain

    class FlatConfig(FlextConfig):
        """Config fed only by files at the top of the directory."""

        first: int
        second: int
        items: list[int]

    class DeclaredConfig(FlextConfig):
        """Config that elects exactly one file."""

        CONFIG_FILENAMES: ClassVar[tuple[str, ...]] = ("convert.yaml",)
        reply: str

    @flext_infra.FlextInfraTestRunner.nodes.fixture
    @staticmethod
    def config_dir(tmp_path: Path) -> Iterator[Path]:
        """Yield an isolated config directory selected for this test package."""
        directory = tmp_path / "config"
        directory.mkdir()
        prefix = FlextSettings.app_env_prefix("tests")
        with u.Tests.env_vars_context(
            env_vars={
                f"{prefix}CONFIG_DIR": str(directory),
                "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
            },
        ):
            yield directory

    @staticmethod
    def _write(path: Path, text: str) -> Path:
        """Write one document, creating its directory.

        Returns:
            The written path.

        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    @classmethod
    def _domain(cls, config_dir: Path) -> Path:
        """Write the envelope and the nested section of ``DomainConfig``.

        Returns:
            The path of the nested section document.

        """
        cls._write(config_dir / "domain.yaml", "Domain:\n  reply: pong\n")
        return cls._write(
            config_dir / "Domain" / "layouts" / "nibo-base.toml",
            "approved = 2026-03-01\n",
        )

    def test_directory_named_by_a_field_feeds_its_nested_section(
        self, config_dir: Path
    ) -> None:
        """The path names the section and the native date reaches a strict model."""
        self._domain(config_dir)
        loaded = self.DomainConfig()
        tm.that(loaded.Domain.reply, eq="pong")
        tm.that(loaded.Domain.layouts.nibo_base.approved, eq=date(2026, 3, 1))

    def test_directory_that_is_not_a_field_is_not_a_source(
        self, config_dir: Path
    ) -> None:
        """Data trees such as ``rules/`` never reach the validated root."""
        self._domain(config_dir)
        foreign = self._write(config_dir / "rules" / "data.toml", "unknown = 1\n")
        tm.that(self.DomainConfig().Domain.reply, eq="pong")
        tm.ok(foreign not in self.DomainConfig.config_files())

    def test_top_level_toml_merges_after_yaml(self, config_dir: Path) -> None:
        """Both formats share one merge: later scalars win and lists concatenate."""
        self._write(config_dir / "a.yaml", "first: 1\nsecond: 1\nitems: [1]\n")
        self._write(config_dir / "b.toml", "second = 2\nitems = [2]\n")
        loaded = self.FlatConfig()
        tm.that((loaded.first, loaded.second, loaded.items), eq=(1, 2, [1, 2]))

    def test_section_directory_merges_formats_in_the_top_order(
        self, config_dir: Path
    ) -> None:
        """Inside a section TOML follows YAML, exactly as at the top."""
        section = self._domain(config_dir)
        self._write(section, "approved = 2026-05-01\n")
        self._write(section.with_suffix(".yaml"), "approved: text\n")
        loaded = self.DomainConfig()
        tm.that(loaded.Domain.layouts.nibo_base.approved, eq=date(2026, 5, 1))

    def test_unreadable_section_directory_is_a_loud_failure(
        self, config_dir: Path
    ) -> None:
        """A directory that cannot be listed never reads as an empty section."""
        unlistable = self._unlistable(self._domain(config_dir).parent)
        with flext_infra.FlextInfraTestRunner.nodes.raises(OSError) as caught:
            self.DomainConfig()
        tm.that(caught.value.errno, eq=errno.ENAMETOOLONG)
        tm.that(caught.value.filename, eq=str(unlistable))

    @staticmethod
    def _unlistable(parent: Path) -> Path:
        """Nest directories until one's path is too long for any user to list.

        Each level is created relative to its parent's descriptor, so only the
        walk, which lists by full path, meets the operating system's limit.

        Returns:
            The first nested directory whose path reaches ``PATH_MAX``.

        """
        limit = os.pathconf(parent, "PC_PATH_MAX")
        name = "d" * os.pathconf(parent, "PC_NAME_MAX")
        path = parent
        descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            while len(os.fsencode(path)) < limit:
                os.mkdir(name, dir_fd=descriptor)
                child = os.open(name, os.O_RDONLY | os.O_DIRECTORY, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
                path /= name
        finally:
            os.close(descriptor)
        return path

    def test_explicit_section_wins_over_the_user_one_on_reload_in_place(
        self, config_dir: Path, tmp_path: Path
    ) -> None:
        """``<PACKAGE>_CONFIG_DIR`` overrides the user layer, same root object."""

        class PublishedConfig(TestsFlextCoreConfigTomlSections.DomainConfig):
            """Own singleton slot, so no other case reads this publication."""

        self._domain(tmp_path / "xdg" / "tests")
        published = PublishedConfig.fetch_global()
        self._write(
            config_dir / "Domain" / "layouts" / "nibo-base.toml",
            "approved = 2026-05-01\n",
        )
        PublishedConfig.reset_for_testing()
        tm.ok(PublishedConfig.fetch_global() is published)
        tm.that(published.Domain.layouts.nibo_base.approved, eq=date(2026, 5, 1))

    def test_rejected_value_names_only_its_own_file(self, config_dir: Path) -> None:
        """A wrong key in a section cites that file and never its value."""
        section = self._domain(config_dir)
        rejected = "rejected-credential"
        self._write(section, f'unknown = "{rejected}"\n')
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError) as caught:
            self.DomainConfig.fetch_global()
        notes = " ".join(caught.value.__notes__)
        tm.ok(str(section) in notes)
        tm.ok("domain.yaml" not in notes)
        tm.that(f"{caught.value} {notes}", has="unknown", lacks=rejected)

    def test_repeated_toml_key_names_its_file(self, config_dir: Path) -> None:
        """A repeated key is a loud error that says where it is."""
        section = self._domain(config_dir)
        self._write(section, "approved = 2026-03-01\napproved = 2026-04-01\n")
        with flext_infra.FlextInfraTestRunner.nodes.raises(
            tomllib.TOMLDecodeError
        ) as caught:
            self.DomainConfig()
        tm.ok(str(section) in " ".join(caught.value.__notes__))

    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("name", "content"),
        [
            ("nibo-base.yaml", b"approved: 2026-03-01\n"),
            ("nibo-base.toml", b'approved = "\xff"\n'),
        ],
        ids=["yaml-date", "invalid-utf8"],
    )
    def test_unreadable_document_names_only_itself(
        self, config_dir: Path, name: str, content: bytes
    ) -> None:
        """A document that fails to parse is the single source its failure cites."""
        section = self._domain(config_dir).with_name(name)
        section.write_bytes(content)
        with flext_infra.FlextInfraTestRunner.nodes.raises(ValueError) as caught:
            self.DomainConfig.fetch_global()
        notes = " ".join(caught.value.__notes__)
        tm.ok(str(section) in notes)
        tm.ok("domain.yaml" not in notes)

    def test_missing_value_names_the_closest_section(self, config_dir: Path) -> None:
        """Without an envelope the section beside the absent value locates it."""
        section = self._domain(config_dir)
        (config_dir / "domain.yaml").unlink()
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError) as caught:
            self.DomainConfig.fetch_global()
        tm.ok(str(section) in " ".join(caught.value.__notes__))

    def test_every_rejected_file_is_named(self, config_dir: Path) -> None:
        """A section failure never hides the one of a top-level file."""
        section = self._domain(config_dir)
        self._write(section, "unknown = 1\n")
        foreign = self._write(config_dir / "foreign.toml", "unknown = 1\n")
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError) as caught:
            self.DomainConfig.fetch_global()
        notes = " ".join(caught.value.__notes__)
        tm.ok(str(section) in notes)
        tm.ok(str(foreign) in notes)
        tm.ok("domain.yaml" not in notes)

    def test_rejected_overlay_envelope_is_named(
        self, config_dir: Path, tmp_path: Path
    ) -> None:
        """The explicit envelope is cited when its value replaces a user section's."""
        self._domain(tmp_path / "xdg" / "tests")
        overlay = self._write(
            config_dir / "override.toml",
            '[Domain.layouts.nibo_base]\napproved = "text"\n',
        )
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError) as caught:
            self.DomainConfig.fetch_global()
        notes = " ".join(caught.value.__notes__)
        tm.ok(str(overlay) in notes)
        tm.ok("nibo-base.toml" not in notes)

    def test_rejected_list_item_names_the_file_that_adds_it(
        self, config_dir: Path
    ) -> None:
        """Lists concatenate, so the position of an item tells its own file."""
        self._write(config_dir / "a.yaml", "first: 1\nsecond: 1\nitems: [1]\n")
        added = self._write(config_dir / "b.toml", 'items = ["text"]\n')
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError) as caught:
            self.FlatConfig.fetch_global()
        notes = " ".join(caught.value.__notes__)
        tm.ok(str(added) in notes)
        tm.ok("a.yaml" not in notes)

    def test_rejected_environment_value_blames_no_file(self, config_dir: Path) -> None:
        """An environment value outranks every file, and stays out of the note."""
        self._write(config_dir / "a.yaml", "first: 1\nsecond: 1\nitems: [1]\n")
        with (
            u.Tests.env_vars_context(env_vars={"FLEXT_CONFIG_FIRST": "private-text"}),
            flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError) as caught,
        ):
            self.FlatConfig.fetch_global()
        notes = " ".join(caught.value.__notes__)
        tm.ok("environment" in notes)
        tm.ok("a.yaml" not in notes)
        tm.ok("private-text" not in notes)

    def test_rejected_union_branch_blames_the_environment(
        self, config_dir: Path
    ) -> None:
        """A union names its branch in the location, yet the supplier is the same."""

        class UnionConfig(FlextConfig):
            """Config whose value admits two types."""

            limit: int | date

        self._write(config_dir / "a.yaml", "limit: 1\n")
        with (
            u.Tests.env_vars_context(env_vars={"FLEXT_CONFIG_LIMIT": "text"}),
            flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError) as caught,
        ):
            UnionConfig.fetch_global()
        notes = " ".join(caught.value.__notes__)
        tm.ok("environment" in notes)
        tm.ok("a.yaml" not in notes)

    def test_rejected_root_names_every_file_and_no_environment(
        self, config_dir: Path
    ) -> None:
        """A rule over the whole root is owed by the files that compose it."""

        class RootConfig(TestsFlextCoreConfigTomlSections.FlatConfig):
            """Config whose rule spans two fields."""

            @m.model_validator(mode="after")
            def _require_order(self) -> Self:
                """Reject a pair out of order.

                Returns:
                    The validated config.

                Raises:
                    ValueError: If the first value is not below the second.

                """
                if self.first >= self.second:
                    msg = "first must be below second"
                    raise ValueError(msg)
                return self

        self._write(config_dir / "a.yaml", "first: 2\nitems: []\n")
        self._write(config_dir / "b.toml", "second = 1\n")
        with flext_infra.FlextInfraTestRunner.nodes.raises(m.ValidationError) as caught:
            RootConfig.fetch_global()
        notes = " ".join(caught.value.__notes__)
        tm.ok("a.yaml" in notes)
        tm.ok("b.toml" in notes)
        tm.ok("environment" not in notes)

    def test_every_temporal_scalar_keeps_its_type(self, config_dir: Path) -> None:
        """Date-times and times leave the source as native values too."""
        path = self._write(
            config_dir / "times.toml",
            "moment = 2026-03-01T10:30:00Z\nclock = 10:30:00\n",
        )
        loaded = FlextStrictYamlConfigSource(FlextConfig, yaml_file=path)()
        tm.that(loaded["moment"], eq=datetime(2026, 3, 1, 10, 30, tzinfo=UTC))
        tm.that(loaded["clock"], eq=time(10, 30))

    def test_linked_section_directory_is_a_source(
        self, config_dir: Path, tmp_path: Path
    ) -> None:
        """A link out of ``config/`` feeds its section; a link back adds nothing."""
        self._domain(config_dir)
        layouts = config_dir / "Domain" / "layouts"
        layouts.rename(tmp_path / "linked")
        layouts.symlink_to(tmp_path / "linked", target_is_directory=True)
        for name in ("back", "again"):
            (layouts / name).symlink_to(layouts, target_is_directory=True)
        loaded = self.DomainConfig()
        tm.that(loaded.Domain.layouts.nibo_base.approved, eq=date(2026, 3, 1))

    def test_declared_filenames_ignore_a_neighbour_toml(self, config_dir: Path) -> None:
        """An explicit election never widens to a TOML beside it."""
        self._write(config_dir / "convert.yaml", "reply: declared\n")
        self._write(config_dir / "neighbour.toml", "unknown = 1\n")
        tm.that(self.DeclaredConfig().reply, eq="declared")


__all__: list[str] = ["TestsFlextCoreConfigTomlSections"]
