"""An operation borrowed from another class is not declared (ADR-028 D20 item 7).

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import flext_infra

from tests import c, lazy, tm, u

if TYPE_CHECKING:
    from pathlib import Path


class TestsFlextCoreServiceOperationDeclaration:
    """Discovery exposes only the class's own declared methods."""

    BORROWED = (
        "from __future__ import annotations\n"
        "from flext_core import h, p, r\n"
        "from flext_core.service import FlextService\n"
        """

class OwnerService(FlextService[bool]):
    \"\"\"Service declaring an operation.\"\"\"

    @h.query()
    def run(self) -> p.Result[bool]:
        \"\"\"Run the operation.\"\"\"
        return r[bool].ok(value=True)


class BorrowerService(FlextService[bool]):
    \"\"\"Service binding another class's operation under the same name.\"\"\"

    run = OwnerService.run
"""
    )

    @staticmethod
    def test_operation_borrowed_from_another_class_is_not_declared(
        tmp_path: Path,
    ) -> None:
        """A function defined by another class names no operation of the borrower."""
        cls = TestsFlextCoreServiceOperationDeclaration
        package = f"declared_{tmp_path.name.replace('-', '_')}"
        (tmp_path / package).mkdir()
        (tmp_path / package / "__init__.py").write_text("")
        (tmp_path / package / "borrowed.py").write_text(cls.BORROWED)
        module_path = f"{package}.borrowed"
        expected = re.escape(
            c.ERR_SERVICE_NO_OPERATIONS.format(
                service="BorrowerService", module=module_path
            )
        )
        with tm.scope(python_paths=[str(tmp_path)]):
            with flext_infra.FlextInfraTestRunner.nodes.raises(
                TypeError, match=expected
            ):
                u.service_operations(lazy.load(module_path).BorrowerService)
            owner = lazy.load(module_path).OwnerService
            tm.that([o.name for o in u.service_operations(owner)], eq=["run"])
