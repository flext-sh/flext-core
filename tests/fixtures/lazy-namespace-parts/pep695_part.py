"""PEP 695 generic part with a type alias and a public method."""

from __future__ import annotations


class Pep695Part[T]:
    type Alias = int

    def double(self, value: int) -> int:
        return value * 2


class Pep695Base:
    INHERITED = "inherited"


class Pep695Child[T](Pep695Base):
    OWN = "own"
