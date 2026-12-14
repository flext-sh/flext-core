"""Behavioral tests for the FlextUtilities cached TypeAdapter factory contract.

Exercises the public ``u.*`` surface only: adapter factories validate/reject
runtime data, memoize per-class, honor strict-vs-lax coercion, and preserve the
documented tiered ``Primitives subset Scalar subset Container`` invariant.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import flext_infra

from tests import c, t, tm, u


class TestsFlextCoreTypingsNew:
    """Tests for ``FlextCoreTypingsNew``."""

    @staticmethod
    def test_json_value_adapter_accepts_nested_json() -> None:
        """json_value_adapter validates arbitrarily nested JSON payloads."""
        payload: t.JsonValue = {"k": [1, 2, "x", True, None]}
        result = u.json_value_adapter().validate_python(payload)
        tm.that(result, eq=payload)

    @staticmethod
    def test_adapter_factory_is_memoized() -> None:
        """Repeated factory calls return the identical cached adapter."""
        tm.ok(u.json_value_adapter() is u.json_value_adapter())

    @staticmethod
    def test_primitives_adapter_accepts_scalar_value() -> None:
        """primitives_adapter accepts a bare primitive value."""
        tm.that(u.primitives_adapter().validate_python(5), eq=5)

    @staticmethod
    def test_primitives_adapter_rejects_collection() -> None:
        """primitives_adapter rejects a non-primitive collection."""
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            u.primitives_adapter().validate_python([1])

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("valid", "invalid"), [(7, "7"), (0, 1.5)]
    )
    def test_int_adapter_is_strict(valid: int, invalid: t.Scalar) -> None:
        """int_adapter accepts real ints and rejects coercible non-ints."""
        tm.that(u.int_adapter().validate_python(valid), eq=valid)
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            u.int_adapter().validate_python(invalid)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize("bad", [5, b"bytes"])
    def test_str_adapter_rejects_non_str(bad: t.Scalar) -> None:
        """str_adapter is strict: non-string inputs are rejected."""
        tm.that(u.str_adapter().validate_python("hi"), eq="hi")
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            u.str_adapter().validate_python(bad)

    @staticmethod
    def test_binary_content_adapter_accepts_bytes() -> None:
        """binary_content_adapter validates raw bytes payloads."""
        tm.that(u.binary_content_adapter().validate_python(b"abc"), eq=b"abc")

    @staticmethod
    def test_string_set_adapter_deduplicates() -> None:
        """string_set_adapter produces a de-duplicated set of strings."""
        tm.that(u.string_set_adapter().validate_python(["a", "a", "b"]), eq={"a", "b"})

    @staticmethod
    def test_scalar_mapping_adapter_accepts_mixed_scalars() -> None:
        """scalar_mapping_adapter validates str-keyed scalar mappings."""
        data = {"a": 1, "b": "x"}
        tm.that(u.scalar_mapping_adapter().validate_python(data), eq=data)

    @staticmethod
    def test_json_list_adapter_accepts_heterogeneous_items() -> None:
        """json_list_adapter validates lists of heterogeneous JSON values."""
        data: t.JsonList = [1, "a", None]
        tm.that(u.json_list_adapter().validate_python(data), eq=data)

    @staticmethod
    @flext_infra.FlextInfraTestRunner.nodes.mark.parametrize(
        ("valid", "invalid"), [(1, 0), (8080, 70000)]
    )
    def test_port_number_adapter_enforces_range(valid: int, invalid: int) -> None:
        """port_number_adapter accepts in-range ports and rejects out-of-range."""
        tm.that(u.port_number_adapter().validate_python(valid), eq=valid)
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            u.port_number_adapter().validate_python(invalid)

    @staticmethod
    def test_hostname_str_adapter_rejects_empty() -> None:
        """hostname_str_adapter accepts a hostname and rejects the empty string."""
        tm.that(u.hostname_str_adapter().validate_python("localhost"), eq="localhost")
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            u.hostname_str_adapter().validate_python("")

    @staticmethod
    def test_enum_type_adapter_accepts_strenum_class() -> None:
        """enum_type_adapter validates StrEnum subclasses as type values."""
        tm.that(
            u.enum_type_adapter().validate_python(c.Tests.Color) is c.Tests.Color,
            eq=True,
        )

    @staticmethod
    def test_str_sequence_adapter_preserves_order() -> None:
        """str_sequence_adapter validates ordered string sequences."""
        adapter = u.str_sequence_adapter()
        tm.that(adapter.validate_python(["a", "b"]), eq=["a", "b"])
        tm.ok(adapter is u.str_sequence_adapter())
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            adapter.validate_python(["a", 1])

    @staticmethod
    def test_strict_str_tuple_adapter_rejects_coercion() -> None:
        """strict_str_tuple_adapter accepts only a real tuple of strings."""
        adapter = u.strict_str_tuple_adapter()
        tm.that(adapter.validate_python(("\n", "\r\n")), eq=("\n", "\r\n"))
        tm.ok(adapter is u.strict_str_tuple_adapter())
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            adapter.validate_python(["\n"])
        with flext_infra.FlextInfraTestRunner.nodes.raises(c.ValidationError):
            adapter.validate_python(("\n", 1))

    @staticmethod
    def test_bool_adapter_accepts_bool() -> None:
        """bool_adapter validates boolean values."""
        flag = True
        tm.ok(u.bool_adapter().validate_python(flag))

    @staticmethod
    def test_tiered_scalar_hierarchy_is_a_subset_chain() -> None:
        """Primitives subset Scalar subset Container runtime-type invariant holds."""
        primitives = set(c.PRIMITIVES_TYPES)
        scalar = set(c.SCALAR_TYPES)
        container = set(c.CONTAINER_TYPES)
        tm.ok(primitives <= scalar)
        tm.ok(scalar <= container)
