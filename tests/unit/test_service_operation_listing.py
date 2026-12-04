"""Bytecode listing of service operations, ``u.service_operation_listing``.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

import pytest

from tests import tm, u

if TYPE_CHECKING:
    from pathlib import Path

    from tests import p


class TestsFlextCoreServiceOperationListing:
    """The listing equals the execution level and never imports the service."""

    @staticmethod
    def test_listing_matches_operations_without_import(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Names and summaries match ``u.service_operations``; module stays unloaded."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.service"
        with tm.scope(python_paths=[str(tmp_path)]):
            listing = u.service_operation_listing(module_path, "ListingService")
            tm.fail(module_path in sys.modules)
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
    @pytest.mark.parametrize(
        ("module", "service", "names"),
        [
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
        """Facade-subscripted bases decode; decorated non-operations are dropped."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.{module}"
        with tm.scope(python_paths=[str(tmp_path)]):
            listing = u.service_operation_listing(module_path, service)
            tm.fail(module_path in sys.modules)
            tm.fail(f"{package}.facade_service" in sys.modules)
            live = u.service_operations(
                getattr(importlib.import_module(module_path), service),
            )
            tm.that([o.name for o in listing], eq=names)
            tm.that(
                [(o.name, o.summary) for o in listing],
                eq=[(o.name, o.summary) for o in live],
            )
