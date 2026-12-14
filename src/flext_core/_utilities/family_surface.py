"""Published FLEXT family-surface derivation from the lazy export contract.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import functools
import importlib.metadata
import inspect
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import flext_core
from flext_core import _utilities

if TYPE_CHECKING:
    from collections.abc import Sequence


class FlextUtilitiesFamilySurface:
    """Derive the published FLEXT family surface at runtime.

    Membership grammar (declared, never enumerated): a distribution whose
    normalized name starts with ``c.NAMESPACE_FAMILY_PREFIX`` — or that
    declares a requirement on one — is a family member when its root package
    publishes the lazy export contract (``__all__`` plus ``_LAZY_IMPORTS``).
    The prefix and the requirement edge only narrow discovery; the published
    contract is the structural proof, so every current and future member is
    covered with zero per-member registration. A consumer facade that
    publishes the contract (a Pattern-A project composing the family through
    facade classes) is discovered by its dependency edge, so its facade
    classes count as family facades and subclassing a family facade there is
    the sanctioned shape. The first import failure escapes — broken installs
    are defects, never skips.
    """

    @staticmethod
    def _distribution_in_family_discovery(
        distribution_name: str,
        requirement_names: Sequence[str],
    ) -> bool:
        """Return True when a distribution is a family discovery candidate.

        A candidate either carries the family prefix in its own normalized
        name or declares a requirement on one; discovery is membership's
        narrow gate, and the published lazy export contract remains the
        structural proof a candidate must still pass.

        Returns:
            True when the distribution name or one requirement carries the
            family prefix.

        """
        return distribution_name.startswith(
            flext_core.c.NAMESPACE_FAMILY_PREFIX,
        ) or any(
            requirement.startswith(flext_core.c.NAMESPACE_FAMILY_PREFIX)
            for requirement in requirement_names
        )

    @staticmethod
    def _distribution_import_root(
        distribution: importlib.metadata.Distribution,
        normalized_name: str,
    ) -> str:
        """Resolve an elected distribution from its own installed metadata.

        Returns:
            The declared or inferred importable root for the distribution.

        """
        declared = (distribution.read_text("top_level.txt") or "").split()
        if declared:
            return declared[0]
        roots = {
            root
            for path in distribution.files or ()
            if path.parts
            and (
                root := path.parts[0]
                if len(path.parts) > 1
                else (inspect.getmodulename(path) or path.name)
            ).isidentifier()
        }
        return (
            normalized_name
            if normalized_name in roots
            else min(roots, default=normalized_name)
        )

    @staticmethod
    def family_discovery_candidates() -> tuple[tuple[str, str], ...]:
        """Elect installed roots inspected before their family contract is known.

        Returns:
            Normalized distribution names paired with their native import names.

        """
        candidates: list[tuple[str, str]] = []
        # Deferred: this module loads inside the package init chain; the
        # sibling is imported at call time to avoid a re-entrant cycle.

        for dist in _utilities.FlextUtilitiesProjectMetadata.installed_distributions():
            raw_name = dist.metadata["Name"] or ""
            name = raw_name.lower().replace("-", "_")
            if FlextUtilitiesFamilySurface._distribution_in_family_discovery(
                name,
                _utilities.FlextUtilitiesProjectMetadata.distribution_requirement_names(
                    dist
                ),
            ):
                candidates.append((
                    name,
                    FlextUtilitiesFamilySurface._distribution_import_root(dist, name),
                ))
        return tuple(candidates)

    @staticmethod
    @functools.lru_cache(maxsize=1)
    def _surface_snapshot() -> tuple[
        tuple[
            str,
            frozenset[str],
            Mapping[str, tuple[str, str] | str],
        ],
        ...,
    ]:
        """Import every family root once and snapshot its published contract.

        Returns:
            The immutable family-root contracts and their published exports.

        Raises:
            RuntimeError: If family-surface derivation found no distribution publishing
                the lazy export contract (family prefix or dependency edge).

        """
        snapshot: list[
            tuple[
                str,
                frozenset[str],
                Mapping[str, tuple[str, str] | str],
            ]
        ] = []
        for (
            name,
            module_name,
        ) in FlextUtilitiesFamilySurface.family_discovery_candidates():
            module = flext_core.lazy.load(module_name)
            published = getattr(module, "__all__", None)
            raw_map = vars(module).get("_LAZY_IMPORTS")
            if published is None or raw_map is None:
                continue
            normalized = flext_core.lazy.normalize_map(module.__name__, raw_map)
            snapshot.append((
                name,
                frozenset(published),
                MappingProxyType(dict(normalized)),
            ))
        if len(snapshot) < flext_core.c.FAMILY_SURFACE_MIN_PUBLISHED:
            msg = (
                "family-surface derivation found no distribution publishing "
                "the lazy export contract under prefix "
                f"{flext_core.c.NAMESPACE_FAMILY_PREFIX!r} or a "
                "requirement edge to it"
            )
            raise RuntimeError(msg)
        return tuple(snapshot)

    @staticmethod
    def project_alias_owners() -> Mapping[
        str,
        tuple[str, ...],
    ]:
        """Map family package name to the declaration aliases it publishes.

        Derived from each root's ``__all__`` intersected with the
        declaration aliases derived from ``c.NAMESPACE_LAYER_NAMES`` —
        replacing the frozen per-member roster with per-package truth.

        Returns:
            The resulting ``Mapping[str, tuple[str, ...]]``.

        """
        declaration = tuple(
            name[0].lower() for name in flext_core.c.NAMESPACE_LAYER_NAMES
        )
        owners = {
            name: tuple(alias for alias in declaration if alias in published)
            for name, published, _ in (FlextUtilitiesFamilySurface._surface_snapshot())
        }
        return MappingProxyType(owners)

    @staticmethod
    def _lazy_suffix(module_path: str) -> str:
        name = module_path.rsplit(".", 1)[-1]
        if name == "typings":
            return "Types"
        return "".join(part[:1].upper() + part[1:] for part in name.split("_") if part)

    @staticmethod
    @functools.cache
    def lazy_alias_suffixes(package_name: str) -> tuple[tuple[str, str, str], ...]:
        """Read package lazy exports; import failures retain their original cause.

        Returns:
            ``(alias, module_path, family_suffix)`` for every one-letter alias.

        """
        package = flext_core.lazy.load(package_name)
        published = vars(package).get("_LAZY_IMPORTS")
        if published is None:
            return ()
        lazy_imports = flext_core.lazy.normalize_map(package.__name__, published)
        return tuple(
            (
                alias,
                module_path,
                FlextUtilitiesFamilySurface._lazy_suffix(module_path),
            )
            for alias, entry in lazy_imports.items()
            if len(alias) == 1 and alias.islower()
            for module_path in (entry if isinstance(entry, str) else entry[0],)
        )

    @staticmethod
    def runtime_alias_names(package_name: str) -> frozenset[str]:
        """Return runtime alias names derived from generated lazy exports.

        Returns:
            Runtime alias names derived from generated lazy exports.

        """
        return frozenset(
            alias
            for alias, _, _ in FlextUtilitiesFamilySurface.lazy_alias_suffixes(
                package_name,
            )
        )

    @staticmethod
    def facade_module_names(package_name: str) -> frozenset[str]:
        """Return local facade module names derived from generated lazy exports.

        Returns:
            Local facade module names derived from generated lazy exports.

        """
        return frozenset(
            module_path.rsplit(".", 1)[-1]
            for (
                _,
                module_path,
                suffix,
            ) in FlextUtilitiesFamilySurface.lazy_alias_suffixes(package_name)
            if module_path.split(".", 1)[0] == package_name
            and suffix in {"Constants", "Models", "Protocols", "Types", "Utilities"}
        )


__all__: list[str] = ["FlextUtilitiesFamilySurface"]
