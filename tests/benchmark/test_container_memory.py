"""Memory usage benchmarks for FlextContainer.

This module provides benchmarks for memory usage of container operations to
establish baseline memory metrics before optimizations. Benchmarks measure:
- Memory usage of container singleton
- Memory leaks in resources
- Lifecycle of factories and resources
- Memory optimization opportunities

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import gc
import tracemalloc
from contextlib import contextmanager
from typing import TYPE_CHECKING

import flext_infra

from tests import FlextContainer, tm

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


@contextmanager
def traced_memory() -> Generator[Callable[[], int]]:
    """Trace the memory allocated in this block, apart from the rest of the suite.

    ``tracemalloc`` counts only allocations made while tracing. Freezing the
    objects that already exist keeps each later collection to the objects of
    this block: without it, every reading scans the heap of the whole collected
    suite, so the cost of the test grows with the number of tests.

    Yields:
        A reader of the bytes allocated in this block and still in use.

    """
    was_tracing = tracemalloc.is_tracing()
    gc.collect()
    gc.freeze()
    try:
        tracemalloc.start()
        baseline = _live_traced_bytes()
        yield lambda: _live_traced_bytes() - baseline
    finally:
        if not was_tracing:
            tracemalloc.stop()
        gc.unfreeze()


def _live_traced_bytes() -> int:
    """Collect garbage, then read the traced memory still in use.

    Returns:
        Traced memory in bytes.

    """
    gc.collect()
    return tracemalloc.get_traced_memory()[0]


class TestsFlextContainerMemory:
    """Memory usage benchmarks for container operations."""

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.benchmark
    def test_memory_with_services() -> None:
        """Benchmark memory usage with registered services."""
        container = FlextContainer.shared()
        with traced_memory() as read_growth:
            for i in range(100):
                _ = container.bind(f"service_{i}", f"value_{i}")
            growth = read_growth()
        permitted_growth_bytes = 5_000_000
        tm.that(
            growth,
            lt=permitted_growth_bytes,
            msg="Registering 100 services must stay within the memory budget",
        )

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.benchmark
    def test_memory_with_factories() -> None:
        """Benchmark memory usage with registered factories."""
        container = FlextContainer.shared()

        def make_factory(captured_i: int) -> Callable[[], str]:
            """Create factory function that captures i in closure.

            Returns:
                The resulting ``Callable[[], str]``.

            """
            return lambda: f"value_{captured_i}"

        with traced_memory() as read_growth:
            for i in range(100):
                _ = container.factory(f"factory_{i}", make_factory(i))
            growth = read_growth()
        permitted_growth_bytes = 5_000_000
        tm.that(
            growth,
            lt=permitted_growth_bytes,
            msg="Registering 100 factories must stay within the memory budget",
        )

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.benchmark
    def test_memory_leak_detection() -> None:
        """Detect memory retained by repeated resource lifecycles.

        One lifecycle runs before the measurement: the first use in a process
        loads modules and fills type caches once, which is not a leak.
        """

        def run_lifecycle() -> None:
            """Bind ten services and clear the shared container."""
            container = FlextContainer.shared()
            for i in range(10):
                _ = container.bind(f"service_{i}", f"value_{i}")
            container.clear()

        run_lifecycle()
        with traced_memory() as read_growth:
            for _ in range(10):
                run_lifecycle()
            growth = read_growth()
        permitted_growth_bytes = 1_000_000
        tm.that(
            growth,
            lt=permitted_growth_bytes,
            msg=f"Potential memory leak: {growth} bytes increase",
        )
