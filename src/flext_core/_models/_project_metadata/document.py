"""Project metadata model parts.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field

from flext_core._models._project_metadata import (
    FlextModelsProjectMetadataAggregates,
    FlextModelsProjectMetadataContract,
    FlextModelsPyprojectIngressContract,
)


class FlextModelsProjectMetadataDocument(FlextModelsProjectMetadataAggregates):
    """Validated TOML document sub-tables and canonical domain aggregate."""

    class PyprojectTool(
        FlextModelsPyprojectIngressContract.FlextModelsPyprojectIngressContract
    ):
        """Owned subset of the top-level ``[tool]`` table."""

        flext: Annotated[
            FlextModelsProjectMetadataAggregates.ProjectToolFlext,
            Field(
                default_factory=FlextModelsProjectMetadataAggregates.ProjectToolFlext,
                description="Validated FLEXT project policy",
            ),
        ] = Field(default_factory=FlextModelsProjectMetadataAggregates.ProjectToolFlext)

    class ProjectMetadata(
        FlextModelsProjectMetadataContract.FlextModelsProjectMetadataContract
    ):
        """Canonical project metadata retaining exact validated source objects."""

        root: Annotated[Path, Field(description="Project root")]
        package_name: Annotated[str, Field(min_length=1, description="Import package")]
        class_stem: Annotated[str, Field(min_length=1, description="Class stem")]
        project: Annotated[
            FlextModelsProjectMetadataAggregates.Project,
            Field(description="Exact validated PEP 621 project object"),
        ]
        flext: Annotated[
            FlextModelsProjectMetadataAggregates.ProjectToolFlext,
            Field(description="Exact validated tool.flext object"),
        ]


__all__: list[str] = ["FlextModelsProjectMetadataDocument"]
