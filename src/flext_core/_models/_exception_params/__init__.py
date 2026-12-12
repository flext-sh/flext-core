# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core. Models. Exception Params package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core._models._exception_params.base import FlextModelsExceptionParamsBase
    from flext_core._models._exception_params.operation_errors import (
        FlextModelsExceptionParamsOperationErrors,
    )
    from flext_core._models._exception_params.service_errors import (
        FlextModelsExceptionParamsServiceErrors,
    )


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "FlextModelsExceptionParamsBase": ".base",
    "FlextModelsExceptionParamsOperationErrors": ".operation_errors",
    "FlextModelsExceptionParamsServiceErrors": ".service_errors",
}
__all__ = (
    "FlextModelsExceptionParamsBase",
    "FlextModelsExceptionParamsOperationErrors",
    "FlextModelsExceptionParamsServiceErrors",
)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
