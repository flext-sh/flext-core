"""Bytecode listing of service operations, ``u.service_operation_listing``.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from flext_core.lazy import lazy
from tests import c, m, tm, u

if TYPE_CHECKING:
    from tests import p


class TestsFlextCoreServiceOperationListing:
    """The listing equals the execution level and never imports the service."""

    LAZY_PROBE = """
import json
import sys

root, package = sys.argv[1:]
sys.path.insert(0, root)
from flext_core import lazy, u

lazy.load(f"{package}.lazy_bases")
listing = u.service_operation_listing(f"{package}.lazy_child", "LazyChild")
imported = sorted(name for name in sys.modules if name.split(".")[0] == package)
live = u.service_operations(lazy.load(f"{package}.lazy_child").LazyChild)
print(json.dumps({
    "imported": imported,
    "listing": [o.name for o in listing],
    "live": [o.name for o in live],
}))
"""

    @staticmethod
    def test_lazy_package_base_loads_only_package_inits(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A base re-exported by a lazy package imports no fixture module body."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        output: p.Cli.CommandOutput = tm.ok(
            u.Cli.run_raw(
                [
                    sys.executable,
                    "-c",
                    TestsFlextCoreServiceOperationListing.LAZY_PROBE,
                    str(tmp_path),
                    package,
                ],
                cwd=Path(__file__).resolve().parents[2],
                options=m.Cli.ProcessOptions(remove_env_keys=("PYTHONPATH",)),
            ),
        )
        tm.that(u.Cli.process_succeeded(output.outcome), eq=True, msg=output.stderr)
        record = json.loads(output.stdout)
        tm.that(record["imported"], eq=[package, f"{package}.lazy_bases"])
        tm.that(record["listing"], eq=["child_op", "lazy_op"])
        tm.that(record["listing"], eq=record["live"])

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
            service = lazy.load(module_path).ListingService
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
    @c.Tests.MARK.parametrize(
        ("module", "service", "names"),
        [
            ("facade_service", "FacadeService", ["ping"]),
            ("facade_child", "FacadeChild", ["ping", "pong"]),
            (
                "decorated_service",
                "DecoratedService",
                ["plain", "read_job", "run_job"],
            ),
            ("root_service", "RootService", ["root_op"]),
            ("root_child", "RootChild", ["child_op", "root_op"]),
            ("generic_service", "GenericService", ["generic_op"]),
            ("nested_index_service", "NestedIndexService", ["nested_op"]),
            ("shadow_child", "ShadowChild", ["kept"]),
            ("alias_service", "AliasService", ["plain"]),
            ("cell_generic_service", "CellGenericService", ["cell_op"]),
            ("cache_service", "CacheService", ["plain"]),
            ("override_service", "OverrideService", ["root_op"]),
            ("comprehension_service", "ComprehensionService", ["run"]),
            ("classvar_service", "ClassVarAliasService", ["run"]),
            ("classvar_service", "FieldDefaultService", ["plain"]),
            ("imported_alias_service", "ImportedAliasService", ["plain"]),
            ("classmethod_child", "ClassmethodChild", ["child_op"]),
            ("alias_op_service", "AliasOpService", ["run_report"]),
            ("alias_base_service", "AliasBaseService", ["based"]),
            ("self_named_service", "RootService", ["own_op", "root_op"]),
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
                getattr(lazy.load(module_path), service),
            )
            tm.that([o.name for o in listing], eq=names)
            tm.that(
                [(o.name, o.summary) for o in listing],
                eq=[(o.name, o.summary) for o in live],
            )

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("module", "service", "message"),
        [
            ("metaclass_service", "MetaclassService", "not decodable"),
            ("computed_index_service", "ComputedIndexService", "not decodable"),
            ("local_base_service", "LocalBaseService", "not decodable"),
            ("missing_base_service", "MissingBaseService", "not decodable"),
            ("plain_class", "PlainClass", "is not a service"),
        ],
    )
    def test_undecodable_or_non_service_raises_without_import(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        module: str,
        service: str,
        message: str,
    ) -> None:
        """A class the decoder cannot read or that is no service raises, unimported."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.{module}"
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(TypeError, match=message) as caught:
                u.service_operation_listing(module_path, service)
            tm.fail(module_path in sys.modules)
            # An undecodable statement chains the decoding failure as cause.
            tm.that(
                caught.value.__cause__ is not None,
                eq=message == "not decodable",
            )

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("module", "service", "defect"),
        [
            ("undocumented_service", "UndocumentedService", "docstring"),
            ("async_service", "AsyncService", "async"),
            ("generic_op_service", "GenericOpService", "generic"),
            ("empty_service", "EmptyService", "empty"),
        ],
    )
    def test_operation_rule_raises_on_both_paths(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        module: str,
        service: str,
        defect: str,
    ) -> None:
        """A rule the execution level enforces raises the same defect unimported."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.{module}"
        message = {
            "docstring": c.ERR_SERVICE_OPERATION_DOCSTRING,
            "async": c.ERR_SERVICE_OPERATION_ASYNC,
            "generic": c.ERR_SERVICE_OPERATION_GENERIC,
            "empty": c.ERR_SERVICE_NO_OPERATIONS.format(
                service=service,
                module=module_path,
            ),
        }[defect]
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(TypeError, match=re.escape(message)):
                u.service_operation_listing(module_path, service)
            tm.fail(module_path in sys.modules)
            with u.Tests.raises(TypeError, match=re.escape(message)):
                u.service_operations(getattr(lazy.load(module_path), service))

    @staticmethod
    def test_unknown_decorator_raises_naming_decorator_and_method(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A decorator in neither decorator set makes the listing raise, unimported."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.unknown_decorator_service"
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(
                TypeError,
                match=r"not decodable.*decorator traced.*UnknownDecoratorService\.run",
            ):
                u.service_operation_listing(module_path, "UnknownDecoratorService")
            tm.fail(module_path in sys.modules)

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("module", "service", "expected"),
        [
            (
                "module_alias_member_service",
                "ModuleAliasMemberService",
                (r"ModuleAliasMemberService\.shared", ["plain"]),
            ),
            (
                "registry_decorator_service",
                "RegistryDecoratorService",
                (r"reg\.handler.*RegistryDecoratorService\.size", ["plain"]),
            ),
        ],
    )
    def test_unclassifiable_member_raises_where_import_lists(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        module: str,
        service: str,
        expected: tuple[str, list[str]],
    ) -> None:
        """A member the bytecode cannot classify raises; it never lists another set."""
        member, names = expected
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.{module}"
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(TypeError, match=f"not decodable.*{member}"):
                u.service_operation_listing(module_path, service)
            tm.fail(module_path in sys.modules)
            live = u.service_operations(getattr(lazy.load(module_path), service))
            tm.that([o.name for o in live], eq=names)

    @staticmethod
    def _assert_listing_refused(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        target: tuple[str, str],
        reason: str,
        names: list[str],
    ) -> None:
        """Listing raises the typed error naming ``reason``; import lists ``names``."""
        module, service = target
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.{module}"
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(
                TypeError,
                match=f"not decodable.*{service}.*{reason}",
            ) as caught:
                u.service_operation_listing(module_path, service)
            tm.fail(module_path in sys.modules)
            tm.that(caught.value.__cause__ is not None, eq=True)
            if not names:
                # Only an alias survives: identity is the defining name.
                with u.Tests.raises(TypeError, match="declares no operation"):
                    u.service_operations(getattr(lazy.load(module_path), service))
                return
            live = u.service_operations(getattr(lazy.load(module_path), service))
            tm.that([o.name for o in live], eq=names)

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("service", "member", "names"),
        [
            ("FlagService", "maybe", ["run"]),
            ("TypeCheckingService", "typed", ["run"]),
            ("MatchService", "matched", ["run"]),
            ("ChoiceService", "chosen", ["chosen"]),
        ],
    )
    def test_conditional_binding_raises(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        service: str,
        member: str,
        names: list[str],
    ) -> None:
        """A member bound inside a jump span raises; import binds it or not."""
        TestsFlextCoreServiceOperationListing._assert_listing_refused(
            fixture_tree,
            tmp_path,
            ("conditional_service", service),
            rf"\.{member} is bound on a conditional path",
            names,
        )

    @staticmethod
    def test_conditional_statement_binding_raises(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A member bound inside ``try``/``except`` raises; import binds it."""
        TestsFlextCoreServiceOperationListing._assert_listing_refused(
            fixture_tree,
            tmp_path,
            ("statement_service", "StatementService"),
            r"\.limit is bound on a conditional path",
            ["run"],
        )

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("target", "reason", "names"),
        [
            (
                ("local_decorator_service", "QueryService"),
                r"\.size is bound by a module-level statement .* origin",
                ["plain"],
            ),
            (
                ("local_decorator_service", "LocalCacheService"),
                r"\.counted is bound by a module-level statement .* origin",
                ["counted"],
            ),
            (
                ("classvar_service", "ClassVarModuleService"),
                r"\.shared is a ClassVar assignment of the name _shared",
                ["plain"],
            ),
        ],
    )
    def test_module_bound_decorator_or_classvar_raises(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        target: tuple[str, str],
        reason: str,
        names: list[str],
    ) -> None:
        """A local decorator or ``ClassVar`` of a module name raises; import lists."""
        TestsFlextCoreServiceOperationListing._assert_listing_refused(
            fixture_tree,
            tmp_path,
            target,
            reason,
            names,
        )

    @staticmethod
    def test_rebound_base_name_raises(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """A base name imported then rebound raises; import follows the rebinding."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.rebound_base_service"
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(
                TypeError,
                match=r"not decodable.*base Base of module .* is bound more than once",
            ) as caught:
                u.service_operation_listing(module_path, "ReboundService")
            tm.fail(module_path in sys.modules)
            tm.that(caught.value.__cause__ is not None, eq=True)
            live = u.service_operations(lazy.load(module_path).ReboundService)
            tm.that([o.name for o in live], eq=["other", "own"])

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("service", "member", "names"),
        [
            ("GoneService", "gone", ["run"]),
            ("AliasDelService", "run", []),
            ("PropertyDelService", "size", ["size"]),
        ],
    )
    def test_deleted_member_raises(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        service: str,
        member: str,
        names: list[str],
    ) -> None:
        """A ``del`` in the class body raises; import lists what survives it."""
        TestsFlextCoreServiceOperationListing._assert_listing_refused(
            fixture_tree,
            tmp_path,
            ("deleted_service", service),
            rf"\.{member} is deleted",
            names,
        )

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("service", "reason"),
        [
            ("LocalsService", r"reads its namespace through locals\(\)"),
            ("FrameService", "stores into a subscript other than __annotations__"),
            ("AttributeService", "writes the attribute marker"),
            ("DelAttrService", "writes the attribute __kwdefaults__"),
            ("SetattrService", "calls a function at line .* applies no decorator"),
            ("DefaultCallService", "calls a function at line .* applies no decorator"),
        ],
    )
    def test_dynamic_namespace_write_raises(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
        service: str,
        reason: str,
    ) -> None:
        """A namespace write through a mapping raises; import binds the alias."""
        TestsFlextCoreServiceOperationListing._assert_listing_refused(
            fixture_tree,
            tmp_path,
            ("dynamic_service", service),
            reason,
            ["run"],
        )

    @staticmethod
    def test_default_value_naming_a_decorator_stays_listed(
        fixture_tree: p.Tests.FixtureTree,
        tmp_path: Path,
    ) -> None:
        """Only decorator expressions exclude; a default load never does."""
        package = f"service_listing_{tmp_path.name.replace('-', '_')}"
        fixture_tree("lazy-service-listing", destination=tmp_path / package)
        module_path = f"{package}.default_service"
        with tm.scope(python_paths=[str(tmp_path)]):
            listing = u.service_operation_listing(module_path, "DefaultService")
            tm.that([o.name for o in listing], eq=["run"])
            tm.fail(module_path in sys.modules)
