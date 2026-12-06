"""Regression coverage for service-operation listing without imports.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING, get_protocol_members

from tests import c, lazy, p, tm, u

if TYPE_CHECKING:
    from pathlib import Path


class TestsFlextCoreServiceOperationListingRegressions:
    """Descriptor filtering, shadowing and invalid service declarations."""

    @staticmethod
    def test_function_metadata_is_not_a_decorator(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Annotations, defaults and decorator arguments do not exclude functions."""
        package = f"listing_metadata_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.operation_regressions"
        with tm.scope(python_paths=[str(tmp_path)]):
            operations = lazy.class_operations(
                module_path,
                "AnnotationMembers",
                excluded=c.NON_OPERATION_DECORATORS,
            )
            tm.that(
                operations,
                eq=(
                    ("annotated", "Keep a property annotation."),
                    ("defaulted", "Keep a staticmethod default."),
                    ("positional", "Keep a decorator argument."),
                    ("keyword", "Keep a decorator keyword."),
                ),
            )
            tm.fail(module_path in sys.modules)

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("qualname", "names"),
        [
            ("AliasedService", ["keyword", "positional"]),
            ("ShadowService", ["run"]),
            ("DeletedBindingService", ["run"]),
            ("AliasedOperationsService", ["alias", "exposed", "run"]),
        ],
    )
    def test_listing_respects_aliases_and_shadowed_bindings(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        qualname: str,
        names: list[str],
    ) -> None:
        """Aliases and non-function overrides match live discovery."""
        package = f"listing_bindings_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.operation_regressions"
        with tm.scope(python_paths=[str(tmp_path)]):
            listing = u.service_operation_listing(module_path, qualname)
            tm.fail(module_path in sys.modules)
            service = getattr(importlib.import_module(module_path), qualname)
            operations = u.service_operations(service)
            tm.that([item.name for item in listing], eq=names)
            tm.that(
                [(item.name, item.public_name, item.summary) for item in listing],
                eq=[
                    (item.name, item.public_name, item.summary)
                    for item in operations
                ],
            )

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("module", "qualname", "message"),
        [
            ("operation_regressions", "PlainWorker", c.ERR_SERVICE_NOT_A_SERVICE),
            ("operation_regressions", "EmptyService", c.ERR_SERVICE_NO_OPERATIONS),
            (
                "operation_regressions",
                "UndecodableService",
                c.ERR_SERVICE_LISTING_UNDECODABLE,
            ),
            (
                "control_flow_service",
                "ConditionalService",
                c.ERR_SERVICE_LISTING_UNDECODABLE,
            ),
            (
                "control_flow_service",
                "ExceptionalService",
                c.ERR_SERVICE_LISTING_UNDECODABLE,
            ),
        ],
    )
    def test_invalid_service_fails_without_import(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        module: str,
        qualname: str,
        message: str,
    ) -> None:
        """Invalid service catalogues raise the typed error without import effects."""
        package = f"listing_invalid_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.{module}"
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(TypeError) as raised:
                u.service_operation_listing(module_path, qualname)
            tm.that(
                str(raised.value),
                eq=message.format(
                    service=qualname,
                    module=module_path,
                    members=", ".join(
                        sorted(
                            get_protocol_members(p.Service) & vars(p.Service).keys(),
                        ),
                    ),
                ),
            )
            tm.fail(module_path in sys.modules)
