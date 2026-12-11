"""Service with a metaclass keyword, never decodable.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from flext_core import h, p, r, s


class MetaclassService(s[bool], metaclass=type(s[bool])):
    """Service whose class statement passes a keyword."""

    @h.query()
    def meta_op(self) -> p.Result[bool]:
        """Run the metaclass operation."""
        return r[bool].ok(value=True)


__all__: list[str] = ["MetaclassService"]
