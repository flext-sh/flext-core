"""Behavioral tests for c — the public production constants facade.

These tests assert the OBSERVABLE public contract of the constants facade:
semantic range invariants (MIN < MAX), StrEnum wire-value semantics that
callers rely on for routing/serialization, the parser token tables and the
public validation patterns. They do NOT poke private internals or restate the
facade's member list.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import enum
import re

import flext_infra

from tests import c, tm, u


class TestsFlextConstantsNew:
    """Observable public-contract behavior over the c facade."""

    @staticmethod
    def test_validation_error_catches_pydantic_v2_failures() -> None:
        """The constants facade catches the real Pydantic validation contract."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            u.int_adapter().validate_python("invalid")

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("domain", "valid"),
        [
            ("namespace", True),
            ("tenant-1.internal", True),
            ("Tenant.EXAMPLE", True),
            ("a" * 63, True),
            ("a" * 64, False),
            ("-namespace", False),
            ("namespace-", False),
            ("namespace..internal", False),
            ("audit.invalid/", False),
            ("audit.invalid?region=external", False),
            ("audit.invalid#fragment", False),
            ("user@audit.invalid", False),
            ("namespace with spaces", False),
        ],
    )
    def test_dns_domain_pattern_bounds_labels(domain: str, *, valid: bool) -> None:
        """DNS labels cannot introduce URI authority or query delimiters."""
        tm.that(re.fullmatch(c.PATTERN_DNS_DOMAIN, domain) is not None, eq=valid)

    # ----------------------------------------------------------------- ranges
    @staticmethod
    def test_port_range_invariant() -> None:
        """MIN_PORT < MAX_PORT within valid TCP range."""
        tm.that(c.MIN_PORT, gt=0)
        tm.that(c.MAX_PORT, lte=65535)
        tm.that(c.MIN_PORT, lt=c.MAX_PORT)

    @staticmethod
    def test_timeout_range_invariant() -> None:
        """MIN <= DEFAULT <= MAX for timeout seconds."""
        tm.that(c.MIN_TIMEOUT_SECONDS, gt=0)
        tm.that(c.DEFAULT_TIMEOUT_SECONDS, gte=c.MIN_TIMEOUT_SECONDS)
        tm.that(c.MAX_TIMEOUT_SECONDS, gt=c.DEFAULT_TIMEOUT_SECONDS)

    @staticmethod
    def test_page_size_range_invariant() -> None:
        """MIN <= DEFAULT <= MAX for page sizes."""
        tm.that(c.MIN_PAGE_SIZE, gt=0)
        tm.that(c.DEFAULT_PAGE_SIZE, gte=c.MIN_PAGE_SIZE)
        tm.that(c.MAX_PAGE_SIZE, gte=c.DEFAULT_PAGE_SIZE)

    @staticmethod
    def test_retry_range_invariant() -> None:
        """MIN_RETRIES <= DEFAULT_RETRIES <= MAX_RETRIES."""
        tm.that(c.MIN_RETRIES, lte=c.DEFAULT_RETRIES)
        tm.that(c.DEFAULT_RETRIES, lte=c.MAX_RETRIES)

    # -------------------------------------------------- StrEnum wire semantics
    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "domain_enum",
        [
            c.Status,
            c.HealthStatus,
            c.ErrorDomain,
            c.LogLevel,
            c.Environment,
            c.HandlerType,
            c.SerializationFormat,
            c.BackoffStrategy,
            c.ParserCase,
        ],
    )
    def test_domain_enums_are_string_valued_for_routing(
        domain_enum: type[enum.Enum],
    ) -> None:
        """Every routing enum is a StrEnum whose str() equals its wire value.

        Callers serialize these members to strings and compare against raw wire
        tokens, so ``str(member) == member.value`` is a load-bearing contract.
        """
        tm.ok(issubclass(domain_enum, enum.StrEnum))
        members = list(domain_enum)
        tm.that(bool(members), eq=True, msg=f"{domain_enum.__name__} is empty")
        for member in members:
            tm.ok(isinstance(member, str))
            tm.that(str(member), eq=member.value)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "domain_enum",
        [c.Status, c.ErrorDomain, c.LogLevel, c.Environment, c.SerializationFormat],
    )
    def test_domain_enum_value_lookup_roundtrips(
        domain_enum: type[enum.StrEnum],
    ) -> None:
        """A caller can reconstruct any member from its public wire value."""
        for member in domain_enum:
            tm.that(domain_enum(member.value), eq=member)

    @staticmethod
    def test_error_domain_string_conversion_returns_value() -> None:
        """ErrorDomain.__str__ returns enum value for routing semantics."""
        tm.that(str(c.ErrorDomain.VALIDATION), eq=c.ErrorDomain.VALIDATION.value)

    # ----------------------------------------------------- parser token tables
    @staticmethod
    def test_boolean_truthy_and_falsy_sets_are_disjoint() -> None:
        """A token can never be simultaneously truthy and falsy."""
        truthy = set(c.PARSER_BOOLEAN_TRUTHY)
        falsy = set(c.PARSER_BOOLEAN_FALSY)
        tm.ok(bool(truthy))
        tm.ok(bool(falsy))
        tm.ok(truthy.isdisjoint(falsy))

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "token",
        sorted(c.PARSER_BOOLEAN_TRUTHY | c.PARSER_BOOLEAN_FALSY),
    )
    def test_boolean_tokens_are_lowercase_and_spaceless(token: str) -> None:
        """Validation token sets remain normalized (lowercase, no whitespace)."""
        tm.that(token, eq=token.lower())
        tm.ok(" " not in token)

    # -------------------------------------------------- identifier regex rules
    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("raw_app_id", "normalized"), c.Tests.FORMAT_APP_ID_CASES
    )
    def test_app_id_cases_match_core_identifier_regex(
        raw_app_id: str,
        normalized: str,
    ) -> None:
        """Shared flat test cases must produce accepted identifiers.

        Identifiers are accepted by core regex rules.
        """
        _ = raw_app_id
        tm.ok(bool(c.PATTERN_IDENTIFIER_LOWERCASE_RE.fullmatch(normalized)))

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("raw", "expected"), c.Tests.SAFE_STRING_VALID_CASES
    )
    def test_safe_string_valid_cases_align_with_parser_tokens(
        raw: str,
        expected: str,
    ) -> None:
        """Flat string fixtures exercise parser-ready normalized values."""
        _ = raw
        has_inner_space = " " in expected
        tm.that(
            bool(c.PATTERN_IDENTIFIER_WITH_UNDERSCORE_RE.fullmatch(expected)),
            eq=not has_inner_space,
        )

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("raw", "reason"), c.Tests.SAFE_STRING_INVALID_CASES
    )
    def test_safe_string_invalid_cases_do_not_match_identifier_regex(
        raw: str | None,
        reason: str,
    ) -> None:
        """Invalid fixture values should fail core identifier matching."""
        candidate = "" if raw is None else raw.strip()
        tm.that(
            bool(c.PATTERN_IDENTIFIER_WITH_UNDERSCORE_RE.fullmatch(candidate)),
            eq=False,
            msg=reason,
        )

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "version",
        [
            "0.12.0",
            "0.12.0.rc0",
            "1.2.3a1",
            "1.2.3b2",
            "1.2.3.dev4",
            "1.2.3.post5",
            "1.2.3-rc.1",
            "1.2.3+linux.x86_64",
        ],
    )
    def test_version_pattern_accepts_semver_and_pep440(version: str) -> None:
        """Version validation accepts published and normalized metadata forms."""
        tm.ok(bool(c.PATTERN_SEMVER_RE.fullmatch(version)))

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "version",
        ["1.2", "1.2.3rc", "1.2.3+", "1.2.3..rc0", "1.2.3-"],
    )
    def test_version_pattern_rejects_incomplete_versions(version: str) -> None:
        """Version validation rejects incomplete prerelease and local segments."""
        tm.fail(bool(c.PATTERN_SEMVER_RE.fullmatch(version)))

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "distinguished_name",
        [
            "CN=John Doe",
            "CN=John Doe, OU=People, DC=example, DC=com",
            "uid=user-123,dc=example",
        ],
    )
    def test_ldap_dn_pattern_accepts_complete_components(
        distinguished_name: str,
    ) -> None:
        """LDAP DN validation accepts complete comma-delimited components."""
        tm.ok(bool(c.PATTERN_LDAP_DN_RE.fullmatch(distinguished_name)))

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        "distinguished_name",
        ["", "=value", "CN=", "CN=   ", "CN=value,", "1CN=value"],
    )
    def test_ldap_dn_pattern_rejects_incomplete_components(
        distinguished_name: str,
    ) -> None:
        """LDAP DN validation rejects missing names, values, and components."""
        tm.fail(bool(c.PATTERN_LDAP_DN_RE.fullmatch(distinguished_name)))

    @staticmethod
    def test_ldap_dn_pattern_rejects_adversarial_component_chain() -> None:
        """LDAP DN validation rejects the CodeQL adversarial shape."""
        adversarial = "A=+" + ",A=+ " * 256 + ",A="
        tm.fail(bool(c.PATTERN_LDAP_DN_RE.fullmatch(adversarial)))
