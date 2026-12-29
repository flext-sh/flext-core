"""Service-operation listing read from the real loaded class.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

from flext_infra import FlextInfraTestRunner

from tests import tm, u

if TYPE_CHECKING:
    from pathlib import Path

    from tests import p


class TestsFlextCoreServiceOperationListing:
    """The listing equals the execution level and comes from the real class."""

    @staticmethod
    def test_listing_matches_operations_of_the_loaded_class(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Names and summaries match ``u.service_operations``; the owner is imported."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.service"
        with tm.scope(python_paths=[str(tmp_path)]):
            listing = u.service_operation_listing(module_path, "ListingService")
            tm.ok(module_path in sys.modules)
            service = importlib.import_module(module_path).ListingService
            live = u.service_operations(service)
            tm.that(
                [(o.name, o.public_name, o.summary) for o in listing],
                eq=[(o.name, o.public_name, o.summary) for o in live],
            )
            names = [o.name for o in listing]
            tm.that(names, eq=["fetch_items", "inherited", "status"])
            tm.that(listing[0].public_name, eq="fetch-items")
            tm.that(listing[2].summary, eq="Report readiness.")

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.parametrize(
        ("module", "service", "names"),
        [
            ("alias_op_service", "AliasOpService", ["run_report"]),
            ("shadow_child", "ShadowChild", ["kept"]),
            ("facade_service", "FacadeService", ["ping"]),
            ("facade_child", "FacadeChild", ["ping", "pong"]),
            (
                "decorated_service",
                "DecoratedService",
                ["plain", "read_job", "run_job"],
            ),
        ],
    )
    def test_facade_base_and_decorated_members(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        module: str,
        service: str,
        names: list[str],
    ) -> None:
        """Facade-subscripted bases resolve; decorated non-operations are dropped."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.{module}"
        with tm.scope(python_paths=[str(tmp_path)]):
            listing = u.service_operation_listing(module_path, service)
            live = u.service_operations(
                getattr(importlib.import_module(module_path), service),
            )
            tm.that([o.name for o in listing], eq=names)
            tm.that(
                [(o.name, o.summary) for o in listing],
                eq=[(o.name, o.summary) for o in live],
            )


__all__: list[str] = ["TestsFlextCoreServiceOperationListing"]
