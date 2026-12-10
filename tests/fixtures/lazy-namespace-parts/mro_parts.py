"""Overlapping parts sharing one base, resolved in C3 order."""

from __future__ import annotations


class MroBase:
    SHARED = "base"
    INHERITED_ONLY = "base-only"


class MroOne(MroBase):
    FIRST = "one"


class MroTwo(MroBase):
    SHARED = "two"
    FIRST = "two"
