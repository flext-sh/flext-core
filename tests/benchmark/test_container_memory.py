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

import tracemalloc
from typing import TYPE_CHECKING

from flext_infra import FlextInfraTestRunner

from tests import FlextContainer, tm
from tests._utilities.container_memory import TestsFlextUtilitiesContainerMemory

if TYPE_CHECKING:
    from collections.abc import Callable


class TestsFlextContainerMemory:
    """Memory usage benchmarks for container operations."""

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.benchmark
    def test_memory_with_services() -> None:
        """Benchmark memory usage with registered services."""
        container = FlextContainer.shared()
        tracemalloc.start()
        try:
            initial_memory = TestsFlextUtilitiesContainerMemory.get_memory_usage()
            for i in range(100):
                _ = container.bind(f"service_{i}", f"value_{i}")
            after_registration = TestsFlextUtilitiesContainerMemory.get_memory_usage()
        finally:
            tracemalloc.stop()
        permitted_growth_bytes = 5_000_000
        tm.that(
            after_registration - initial_memory,
            lt=permitted_growth_bytes,
            msg="Registering 100 services must stay within the memory budget",
        )

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.benchmark
    def test_memory_with_factories() -> None:
        """Benchmark memory usage with registered factories."""
        container = FlextContainer.shared()
        tracemalloc.start()

        def make_factory(captured_i: int) -> Callable[[], str]:
            """Create factory function that captures i in closure.

            Returns:
                The resulting ``Callable[[], str]``.

            """
            return lambda: f"value_{captured_i}"

        try:
            initial_memory = TestsFlextUtilitiesContainerMemory.get_memory_usage()
            for i in range(100):
                _ = container.factory(f"factory_{i}", make_factory(i))
            after_registration = TestsFlextUtilitiesContainerMemory.get_memory_usage()
        finally:
            tracemalloc.stop()
        permitted_growth_bytes = 5_000_000
        tm.that(
            after_registration - initial_memory,
            lt=permitted_growth_bytes,
            msg="Registering 100 factories must stay within the memory budget",
        )

    @staticmethod
    @FlextInfraTestRunner.nodes.mark.benchmark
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
        tracemalloc.start()
        try:
            initial_memory = TestsFlextUtilitiesContainerMemory.get_memory_usage()
            for _ in range(10):
                run_lifecycle()
            final_memory = TestsFlextUtilitiesContainerMemory.get_memory_usage()
        finally:
            tracemalloc.stop()
        memory_increase = final_memory - initial_memory
        permitted_growth_bytes = 100_000
        tm.that(
            memory_increase,
            lt=permitted_growth_bytes,
            msg=f"Potential memory leak: {memory_increase} bytes increase",
        )
