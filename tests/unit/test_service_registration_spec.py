"""Behavioral tests for the container bootstrap registration spec.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_infra import FlextInfraTestRunner

from tests import FlextContainer, c, e, m, tm
from tests._utilities.service_registration_spec import (
    TestsFlextUtilitiesServiceRegistrationSpec,
)

if TYPE_CHECKING:
    from tests import p


class TestsFlextServiceRegistrationSpecOwner:
    """The spec validates its declarations; the container registers them."""

    @staticmethod
    def test_spec_rejects_non_mapping_services() -> None:
        """A service collection that is not a mapping fails validation."""
        with FlextInfraTestRunner.nodes.raises(c.ValidationError):
            _ = m.ServiceRegistrationSpec.model_validate({"services": ["invalid"]})

    @staticmethod
    def test_spec_rejects_non_callable_factory() -> None:
        """A factory declaration that is not callable fails validation."""
        with FlextInfraTestRunner.nodes.raises(c.ValidationError):
            _ = m.ServiceRegistrationSpec.model_validate({
                "factories": {"factory": "not-callable"},
            })

    @staticmethod
    def test_container_registers_the_declared_raw_values(
        clean_container: p.Container,
    ) -> None:
        """Services, factories and resources declared by a spec all resolve."""
        container = FlextContainer(
            registration=m.ServiceRegistrationSpec(
                services={"service": "value"},
                factories={
                    "factory": TestsFlextUtilitiesServiceRegistrationSpec.factory
                },
                resources={
                    "resource": TestsFlextUtilitiesServiceRegistrationSpec.factory
                },
            ),
        )

        tm.ok(container is clean_container)
        tm.that(sorted(container.names()), eq=["factory", "resource", "service"])
        tm.ok(container.resolve("service"), eq="value")
        tm.ok(container.resolve("factory"), eq="factory-value")
        tm.ok(container.resolve("resource"), eq="factory-value")

    @staticmethod
    def test_spec_rejects_a_prebuilt_record_as_a_factory() -> None:
        """A spec declares raw values only; a registration record is not one."""
        record = m.FactoryRegistration(
            name="factory", factory=TestsFlextUtilitiesServiceRegistrationSpec.factory
        )

        with FlextInfraTestRunner.nodes.raises(c.ValidationError):
            _ = m.ServiceRegistrationSpec.model_validate({
                "factories": {"factory": record},
            })

    @staticmethod
    def test_container_rejects_spec_redeclaring_a_registered_name(
        clean_container: p.Container,
    ) -> None:
        """Applying a spec to a container that holds its names raises."""
        spec = m.ServiceRegistrationSpec(services={"service": "value"})
        _ = clean_container.bind("service", "first")

        with FlextInfraTestRunner.nodes.raises(e.ValidationError, match="service"):
            _ = FlextContainer(registration=spec)

        tm.ok(clean_container.resolve("service"), eq="first")

    @staticmethod
    def test_model_declares_no_registration_behavior() -> None:
        """The Pydantic model exposes only declarative schema members."""
        behavior_names = {
            "validate_services",
            "validate_factories",
            "validate_resources",
            "_norm_callable_reg",
        }

        tm.ok(behavior_names.isdisjoint(m.ServiceRegistrationSpec.__dict__))
