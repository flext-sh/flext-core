"""Runtime bootstrap option resolution.

Houses :meth:`resolve_runtime_options`. Split from ``model_runtime.py`` so each
layer stays under the 200-LOC cap while the runtime DSL keeps composing via MRO
inheritance.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import p
from flext_core._models import FlextModelsService


class FlextUtilitiesModelOptions:
    """Bootstrap-options resolver — RuntimeBootstrapOptions normalization."""

    @classmethod
    def resolve_runtime_options(
        cls,
        source: p.RuntimeBootstrapProvider
        | p.RuntimeBootstrapOptions
        | p.MixinsInfrastructure
        | None = None,
    ) -> p.RuntimeBootstrapOptions:
        """Resolve the runtime options an options model or a component declares.

        A component contributes the options its service base declares through
        ``p.RuntimeBootstrapProvider`` and its own runtime seeds; a seed set on
        the instance wins over the declared value. Every value is validated by
        ``FlextModelsService.RuntimeBootstrapOptions``, so a non-conforming port raises
        ``ValidationError`` here instead of reaching the runtime.

        Returns:
            The resulting ``p.RuntimeBootstrapOptions``.

        Raises:
            TypeError: If the runtime bootstrap source has no supported contract.

        """
        match source:
            case None:
                return FlextModelsService.RuntimeBootstrapOptions()
            case FlextModelsService.RuntimeBootstrapOptions():
                return source
            case p.MixinsInfrastructure():
                declared = (
                    FlextModelsService.RuntimeBootstrapOptions.model_validate(
                        source.runtime_bootstrap_options(),
                        from_attributes=True,
                    )
                    if isinstance(source, p.RuntimeBootstrapProvider)
                    else FlextModelsService.RuntimeBootstrapOptions()
                )
                seeds = FlextModelsService.RuntimeBootstrapOptions(
                    settings=source.runtime_settings,
                    settings_type=source.settings_type,
                    settings_overrides=source.settings_overrides,
                    context=source.initial_context,
                )
                return FlextModelsService.RuntimeBootstrapOptions.model_validate({
                    **dict(declared),
                    **{name: value for name, value in seeds if value is not None},
                })
            case _:
                msg = f"unknown runtime bootstrap source: {source!r}"
                raise TypeError(msg)


__all__: list[str] = ["FlextUtilitiesModelOptions"]
