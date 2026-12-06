"""Base-decoding regressions for the service-operation listing.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

from tests import FlextService, c, lazy, tm, u

if TYPE_CHECKING:
    from pathlib import Path

    from tests import p


class TestsFlextCoreServiceOperationListingBases:
    """Generic bases retain their indices and never execute computed expressions."""

    @staticmethod
    def test_service_root_is_a_linearization_stop() -> None:
        """The service root is retained once without decoding its bases."""
        stop = (FlextService.__module__, FlextService.__qualname__)
        tm.that(lazy.class_linearization((stop,), stop=stop), eq=(stop,))

    @staticmethod
    @c.Tests.MARK.parametrize(
        "qualname",
        ["GenericService", "GenericPairService", "CapturedGenericService"],
    )
    def test_pep695_subscripted_bases_match_live_operations(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        qualname: str,
    ) -> None:
        """Single, paired and captured parameters preserve listing parity."""
        package = f"service_listing_bases_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.generic_service"
        with tm.scope(python_paths=[str(tmp_path)]):
            listing = u.service_operation_listing(module_path, qualname)
            tm.fail(module_path in sys.modules)
            tm.that([operation.name for operation in listing], eq=["ping"])
            service_type = getattr(importlib.import_module(module_path), qualname)
            live = u.service_operations(service_type)
            tm.that(
                [(o.name, o.public_name, o.summary) for o in listing],
                eq=[(o.name, o.public_name, o.summary) for o in live],
            )

    @staticmethod
    @c.Tests.MARK.parametrize(
        "container",
        ["Container", "DeletedBeforeContainer", "LateShadowContainer"],
    )
    def test_nested_pep695_base_matches_live_operations(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        container: str,
    ) -> None:
        """A nested generic service resolves class-dictionary lookups without import."""
        package = f"service_listing_nested_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.generic_service"
        with tm.scope(python_paths=[str(tmp_path)]):
            listing = u.service_operation_listing(module_path, f"{container}.Service")
            tm.fail(module_path in sys.modules)
            tm.that([operation.name for operation in listing], eq=["ping"])
            service_type = getattr(
                importlib.import_module(module_path),
                container,
            ).Service
            live = u.service_operations(service_type)
            tm.that(
                [(o.name, o.public_name, o.summary) for o in listing],
                eq=[(o.name, o.public_name, o.summary) for o in live],
            )

    @staticmethod
    @c.Tests.MARK.parametrize(
        "qualname",
        [
            "ShadowedContainer.Service",
            "DeletedShadowContainer.Service",
            "ConditionalShadowContainer.Service",
            "LoopShadowContainer.Service",
        ],
    )
    def test_class_local_base_does_not_resolve_to_global_service(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        qualname: str,
    ) -> None:
        """Local bindings and control flow cannot silently select the global base."""
        package = f"service_listing_shadowed_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.generic_service"
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(TypeError, match="cannot be listed without import"):
                u.service_operation_listing(module_path, qualname)
            tm.fail(module_path in sys.modules)

    @staticmethod
    @c.Tests.MARK.parametrize(
        "qualname", ["ComputedService", "ComputedAttributeService"]
    )
    def test_computed_subscript_is_rejected_without_import(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        qualname: str,
    ) -> None:
        """An inner CALL cannot be mistaken for the class-construction CALL."""
        package = f"service_listing_computed_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.computed_generic_service"
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(TypeError, match="cannot be listed without import"):
                u.service_operation_listing(module_path, qualname)
            tm.fail(module_path in sys.modules)
