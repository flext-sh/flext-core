"""Only ``h.handler``/``h.query`` declare a service operation (ADR-028 D20 item 7).

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import pkgutil
import re
import sys
from typing import TYPE_CHECKING

import flext_core
from flext_core.lazy import lazy
from tests import c, tm, u

if TYPE_CHECKING:
    from pathlib import Path


class TestsFlextCoreServiceOperationDeclaration:
    """Listing and execution level expose exactly the handler-declared methods."""

    HEADER = (
        "from __future__ import annotations\n"
        "from flext_core import h, p, r\n"
        "from flext_core.service import FlextService\n"
    )
    DECLARED = (
        HEADER
        + """
class DeclaredService(FlextService[bool]):
    \"\"\"Service with declared and undeclared public methods.\"\"\"

    @h.query()
    def status(self) -> p.Result[bool]:
        \"\"\"Report readiness.\"\"\"
        return r[bool].ok(value=True)

    @h.handler(command=None)
    def refresh(self) -> p.Result[bool]:
        \"\"\"Refresh the state.\"\"\"
        return r[bool].ok(value=True)

    def helper(self) -> p.Result[bool]:
        \"\"\"Undeclared public method.\"\"\"
        return r[bool].ok(value=True)


class Outer:
    \"\"\"Holder of a nested service.\"\"\"

    class Inner(FlextService[bool]):
        \"\"\"Nested service.\"\"\"

        @h.query()
        def nested_op(self) -> p.Result[bool]:
            \"\"\"Run the nested operation.\"\"\"
            return r[bool].ok(value=True)

        def nested_helper(self) -> p.Result[bool]:
            \"\"\"Undeclared nested method.\"\"\"
            return r[bool].ok(value=True)


class AliasedService(FlextService[bool]):
    \"\"\"Service binding a declared operation under a second name.\"\"\"

    @h.query()
    def status(self) -> p.Result[bool]:
        \"\"\"Report readiness.\"\"\"
        return r[bool].ok(value=True)

    report = status


class OwnerService(FlextService[bool]):
    \"\"\"Service declaring an operation.\"\"\"

    @h.query()
    def run(self) -> p.Result[bool]:
        \"\"\"Run the operation.\"\"\"
        return r[bool].ok(value=True)


class BorrowerService(FlextService[bool]):
    \"\"\"Service binding another class's operation under the same name.\"\"\"

    run = OwnerService.run


class UndeclaredService(FlextService[bool]):
    \"\"\"Service whose public methods declare no handler.\"\"\"

    def plain(self) -> p.Result[bool]:
        \"\"\"Undeclared public method.\"\"\"
        return r[bool].ok(value=True)
"""
    )
    LOCAL_DECORATOR = (
        HEADER
        + """
def local(func):
    return func


class LocalDecoratorService(FlextService[bool]):
    \"\"\"Service with a locally defined decorator.\"\"\"

    @local
    @h.query()
    def status(self) -> p.Result[bool]:
        \"\"\"Report readiness.\"\"\"
        return r[bool].ok(value=True)
"""
    )

    @staticmethod
    def _module(tmp_path: Path, name: str, source: str) -> str:
        package = f"declared_{tmp_path.name.replace('-', '_')}"
        (tmp_path / package).mkdir()
        (tmp_path / package / "__init__.py").write_text("")
        (tmp_path / package / f"{name}.py").write_text(source)
        return f"{package}.{name}"

    @staticmethod
    @c.Tests.MARK.parametrize(
        ("qualname", "names"),
        [
            ("DeclaredService", ["refresh", "status"]),
            ("Outer.Inner", ["nested_op"]),
            ("AliasedService", ["status"]),
        ],
    )
    def test_only_declared_methods_are_operations(
        tmp_path: Path,
        qualname: str,
        names: list[str],
    ) -> None:
        """Both levels list the decorated methods and never the plain ones."""
        cls = TestsFlextCoreServiceOperationDeclaration
        module_path = cls._module(tmp_path, "declared", cls.DECLARED)
        with tm.scope(python_paths=[str(tmp_path)]):
            listing = u.service_operation_listing(module_path, qualname)
            tm.fail(module_path in sys.modules)
            service = lazy.load(module_path)
            for part in qualname.split("."):
                service = getattr(service, part)
            live = u.service_operations(service)
        tm.that([o.name for o in listing], eq=names)
        tm.that(
            [(o.name, o.public_name, o.summary) for o in listing],
            eq=[(o.name, o.public_name, o.summary) for o in live],
        )

    @staticmethod
    def test_service_without_declared_method_has_no_operations(
        tmp_path: Path,
    ) -> None:
        """Undecorated public methods leave the service without operations."""
        cls = TestsFlextCoreServiceOperationDeclaration
        module_path = cls._module(tmp_path, "undeclared", cls.DECLARED)
        expected = re.escape(
            c.ERR_SERVICE_NO_OPERATIONS.format(
                service="UndeclaredService", module=module_path
            )
        )
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(TypeError, match=expected):
                u.service_operation_listing(module_path, "UndeclaredService")
            tm.fail(module_path in sys.modules)
            with u.Tests.raises(TypeError, match=expected):
                u.service_operations(lazy.load(module_path).UndeclaredService)

    @staticmethod
    def test_operation_borrowed_from_another_class_is_not_declared(
        tmp_path: Path,
    ) -> None:
        """A function defined by another class names no operation of the borrower."""
        cls = TestsFlextCoreServiceOperationDeclaration
        module_path = cls._module(tmp_path, "borrowed", cls.DECLARED)
        expected = re.escape(
            c.ERR_SERVICE_NO_OPERATIONS.format(
                service="BorrowerService", module=module_path
            )
        )
        refusal = re.escape(
            c.ERR_SERVICE_LISTING_UNDECODABLE.partition("({reason})")[0].format(
                service="BorrowerService", module=module_path
            )
        )
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(TypeError, match=expected):
                u.service_operations(lazy.load(module_path).BorrowerService)
            with u.Tests.raises(TypeError, match=refusal):
                u.service_operation_listing(module_path, "BorrowerService")
            owner = lazy.load(module_path).OwnerService
            tm.that([o.name for o in u.service_operations(owner)], eq=["run"])

    @staticmethod
    def test_local_decorator_is_a_typed_refusal(tmp_path: Path) -> None:
        """A locally defined decorator cannot be decided and is refused."""
        cls = TestsFlextCoreServiceOperationDeclaration
        module_path = cls._module(tmp_path, "local", cls.LOCAL_DECORATOR)
        prefix = c.ERR_SERVICE_LISTING_UNDECODABLE.partition("({reason})")[0]
        expected = re.escape(
            prefix.format(service="LocalDecoratorService", module=module_path)
        )
        with tm.scope(python_paths=[str(tmp_path)]):
            with u.Tests.raises(TypeError, match=expected) as caught:
                u.service_operation_listing(module_path, "LocalDecoratorService")
            tm.fail(module_path in sys.modules)
        tm.that(isinstance(caught.value.__cause__, TypeError), eq=True)

    @staticmethod
    def _flext_core_services() -> list[tuple[str, str]]:
        """Find every service class defined at module level in flext_core.

        Returns:
            The sorted ``(module, class name)`` of each service below the root.

        """
        root = lazy.load("flext_core.service").FlextService
        found: set[tuple[str, str]] = set()
        for info in pkgutil.walk_packages(flext_core.__path__, "flext_core."):
            module = lazy.load(info.name)
            for name, member in vars(module).items():
                if not isinstance(member, type) or not issubclass(member, root):
                    continue
                # Parametrized generics ("Base[x]") are not defined classes.
                if member is root or member.__qualname__ != name or "[" in name:
                    continue
                if member.__module__ == info.name:
                    found.add((info.name, name))
        return sorted(found)

    def test_listing_parity_on_flext_core_services(self) -> None:
        """Every flext_core service lists as executed or raises the typed refusal."""
        services = self._flext_core_services()
        tm.that(len(services), gt=0)
        for module_path, qualname in services:
            self._assert_parity(module_path, qualname)

    @staticmethod
    def _assert_parity(module_path: str, qualname: str) -> None:
        service = getattr(lazy.load(module_path), qualname)
        try:
            live = [(o.name, o.summary) for o in u.service_operations(service)]
        except TypeError as error:
            live = str(error)
        refusal = c.ERR_SERVICE_LISTING_UNDECODABLE.partition("({reason})")[0]
        try:
            listing = [
                (o.name, o.summary)
                for o in u.service_operation_listing(module_path, qualname)
            ]
        except TypeError as error:
            listing = str(error)
        if listing != live:
            tm.that(
                str(listing).startswith(
                    refusal.format(service=qualname, module=module_path)
                ),
                eq=True,
                msg=str(listing),
            )
