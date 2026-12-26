"""FlextConstantsBase - core primitive constants (SSOT, MRO facade for base scalars).

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import ClassVar


class FlextConstantsBase:
    """SSOT for base primitive constants used across the workspace."""

    NAME: ClassVar[str] = "FLEXT"
    ZERO: ClassVar[int] = 0
    REGISTRY_KEY_SEPARATOR: ClassVar[str] = "::"

    # Inferred tuple members preserve isinstance narrowing for consumers of c.
    NUMERIC_TYPES: ClassVar = (int, float)
    PRIMITIVES_TYPES: ClassVar = (str, *NUMERIC_TYPES, bool)
    SEQUENCE_PAIR_TYPES: ClassVar = (list, tuple)
    STR_BYTES_TYPES: ClassVar = (str, bytes)
    STR_BINARY_TYPES: ClassVar = (*STR_BYTES_TYPES, bytearray)
    SCALAR_TYPES: ClassVar = (*PRIMITIVES_TYPES, datetime)
    PAYLOAD_LEAF_TYPES: ClassVar = (*SCALAR_TYPES, date, Decimal)
    CONTAINER_TYPES: ClassVar = (*PAYLOAD_LEAF_TYPES, Path)
    CONTAINER_AND_COLLECTION_TYPES: ClassVar = (*CONTAINER_TYPES, list, dict, tuple)

    PERCENTAGE_MULTIPLIER: ClassVar[int] = 100
    MILLISECONDS_MULTIPLIER: ClassVar[int] = 1000
    MICROSECONDS_MULTIPLIER: ClassVar[int] = 1000000

    LOCALHOST: ClassVar[str] = "localhost"
    LOOPBACK_IP: ClassVar[str] = "127.0.0.1"
    MIN_PORT: ClassVar[int] = 1
    MAX_PORT: ClassVar[int] = 65535
    MAX_HOSTNAME_LENGTH: ClassVar[int] = 253
    LDAP_PORT: ClassVar[int] = 389
    LDAPS_PORT: ClassVar[int] = 636
    HTTP_PORT: ClassVar[int] = 80
    HTTPS_PORT: ClassVar[int] = 443
    HTTP_ALT_PORT: ClassVar[int] = 8080
    POSTGRES_PORT: ClassVar[int] = 5432
    REDIS_PORT: ClassVar[int] = 6379
    GRPC_PORT: ClassVar[int] = 50051
    ORACLE_PORT: ClassVar[int] = 1521

    HTTP_STATUS_MIN: ClassVar[int] = 100
    HTTP_STATUS_MAX: ClassVar[int] = 599

    FIRST_PAGE_INDEX: ClassVar[int] = 1
    DEFAULT_PAGE_SIZE: ClassVar[int] = 10
    MAX_PAGE_SIZE: ClassVar[int] = 1000
    MIN_PAGE_SIZE: ClassVar[int] = 1

    DEFAULT_BACKOFF_MULTIPLIER: ClassVar[float] = 2.0
    DEFAULT_SIZE: ClassVar[int] = 1000
    MS_PER_SECOND: ClassVar[int] = MILLISECONDS_MULTIPLIER
    MAX_ITEMS: ClassVar[int] = 10000
    DEFAULT_EMPTY_STRING: ClassVar[str] = ""
    DEFAULT_METADATA_SCHEMA_VERSION: ClassVar[str] = "1.0.0"


__all__: tuple[str, ...] = ("FlextConstantsBase",)
