# AUTO-GENERATED FILE — Regenerate with: make check
"""Flext Core. Models. Project Metadata package.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from flext_core.lazy import install_lazy_exports

if TYPE_CHECKING:
    from flext_core._models._project_metadata.aggregates import (
        FlextModelsProjectMetadataAggregates,
    )
    from flext_core._models._project_metadata.contract import (
        FlextModelsProjectMetadataContract,
    )
    from flext_core._models._project_metadata.document import (
        FlextModelsProjectMetadataDocument,
    )
    from flext_core._models._project_metadata.fields import (
        FlextModelsProjectMetadataFields,
    )
    from flext_core._models._project_metadata.ingress import (
        FlextModelsPyprojectIngressContract,
    )


_LAZY_IMPORTS: dict[str, str | tuple[str, str]] = {
    "FlextModelsProjectMetadataAggregates": ".aggregates",
    "FlextModelsProjectMetadataContract": ".contract",
    "FlextModelsProjectMetadataDocument": ".document",
    "FlextModelsProjectMetadataFields": ".fields",
    "FlextModelsPyprojectIngressContract": ".ingress",
}
__all__ = (
    "FlextModelsProjectMetadataAggregates",
    "FlextModelsProjectMetadataContract",
    "FlextModelsProjectMetadataDocument",
    "FlextModelsProjectMetadataFields",
    "FlextModelsPyprojectIngressContract",
)

install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)
