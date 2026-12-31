"""Utilities for relocated helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import tracemalloc


class TestsFlextUtilitiesContainerMemory:
    """Utilities for relocated helpers."""

    @staticmethod
    def get_memory_usage() -> int:
        """Get the memory this process allocated since tracing started, in bytes.

        ``tracemalloc`` counts only allocations made while tracing, so the
        measurement is immune to objects left by other tests and to host load;
        counting ``gc.get_objects()`` measured global process state instead. No
        collection is forced either: a full one walks the heap of the whole test
        session, and garbage left by the traced operations only raises the figure
        that the budget limits.

        Returns:
        Memory usage in bytes (traced).

        """
        return tracemalloc.get_traced_memory()[0]


__all__: list[str] = ["TestsFlextUtilitiesContainerMemory"]
