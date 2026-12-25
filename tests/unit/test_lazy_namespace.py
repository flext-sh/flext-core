"""A facade composed by MRO loads only the part that declares the name read.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import sleep
from typing import TYPE_CHECKING, cast

import pytest
from flext_infra import FlextInfraTestRunner

from flext_core import FlextLazy
from tests import tm

if TYPE_CHECKING:
    from collections.abc import Callable, Sized
    from pathlib import Path

PARTS = {
    "base": "class Base:\n    Y = 0\n    BASE = 'base'\n",
    "one": (
        "from {package} import Base\n\n\nclass One(Base):\n    ONE = 1\n\n"
        "    @classmethod\n    def who(cls):\n        return cls.__name__\n"
    ),
    "two": "from {package} import Base\n\n\nclass Two(Base):\n    Y = 2\n    TWO = 2\n",
    "first": "class First:\n    A = 'first'\n",
    "second": "class Second:\n    A = 'second'\n    B = 'second'\n",
    "third": "class Third:\n    B = 'third'\n    C = 'third'\n",
    "probe": (
        "from {package} import Second, Third\n"
        "from {package}.facade import Facade\n\n"
        "READ = (Facade.C, Facade.B, Facade.A)\n"
    ),
    "strict": (
        "class Refusal(Exception):\n    pass\n\n\n"
        "class Marks:\n    def __getattr__(self, name):\n"
        "        if name.startswith('_'):\n            raise AttributeError(name)\n"
        "        raise Refusal(name)\n\n\n"
        "class Strict:\n    MARKS = Marks()\n    STRICT = 'strict'\n"
    ),
    "outer": "class Outer:\n    class Inner:\n        DEEP = 'deep'\n",
    "low": (
        "from time import sleep\n\n"
        "from flext_core import FlextLazyNamespaceMeta, lazy_namespace\n\n\n"
        "class Low(metaclass=FlextLazyNamespaceMeta):\n    LOW = 'low'\n\n\n"
        "sleep(0.05)\n"
        "lazy_namespace(Low, (({package!r}, 'Two'),))\n"
    ),
    "heir": (
        "from {package} import First, Low\n\n\n"
        "class Heir(Low, First):\n    HEIR = 'heir'\n"
    ),
    "caller": (
        "class Caller:\n    def hail(self):\n"
        "        return 'caller ' + super().hail()\n\n"
        "    @classmethod\n    def kind(cls):\n"
        "        return 'caller ' + super().kind()\n"
    ),
    "answer": (
        "class Answer:\n    def hail(self):\n        return 'answer'\n\n"
        "    @classmethod\n    def kind(cls):\n        return 'answer'\n"
    ),
    "special": (
        "class Special:\n    def __init__(self, size=3):\n        self.size = size\n\n"
        "    def __len__(self):\n        return self.size\n\n"
        "    def __call__(self):\n        return 'called'\n\n"
        "    def __init_subclass__(cls, **options):\n"
        "        super().__init_subclass__(**options)\n        cls.HOOKED = True\n"
    ),
    "broken": "class Broken:\n    BAD = 1\n\n\n1 / 0\n",
    "model": (
        "from flext_core import m\n\n\nclass Options(m.BaseModel):\n    size: int = 3\n"
    ),
}
EXPORTS = {
    "Base": ".base",
    "One": ".one",
    "Two": ".two",
    "First": ".first",
    "Second": ".second",
    "Third": ".third",
    "Outer": ".outer",
    "Strict": ".strict",
    "Low": ".low",
    "Heir": ".heir",
    "Caller": ".caller",
    "Answer": ".answer",
    "Special": ".special",
    "Broken": ".broken",
    "Options": ".model",
}
FACADE = """
from flext_core import FlextLazyNamespaceMeta, lazy_namespace


class Facade(metaclass=FlextLazyNamespaceMeta):
    OWN = "own"


lazy_namespace(Facade, tuple(({package!r}, name) for name in {names!r}))
"""


def _read(target: object, name: str) -> object:
    """Read a member no static type of a generated facade declares.

    Returns:
        The member's value.

    """
    return getattr(target, name)


def _use(cls: type, case: str) -> object:
    """Use ``cls`` once, in a way Python resolves without asking its metaclass.

    Returns:
        What the use answers.

    """
    build = cast("Callable[..., object]", cls)
    match case:
        case "super" | "super-class":
            owner, name = (build(), "hail") if case == "super" else (cls, "kind")
            return cast("Callable[[], object]", _read(owner, name))()
        case "init":
            return _read(build(5), "size")
        case "len":
            return len(cast("Sized", build()))
        case "call":
            return cast("Callable[[], object]", build())()
        case "init-subclass":
            return _read(type(cls)("Heir", (cls,), {}), "HOOKED")
        case _:
            return {"hail", "kind"} <= {*dir(cls)} & {*dir(build())}


class TestsFlextCoreLazyNamespace:
    """Lookup, inheritance and failures answer as native inheritance does."""

    @staticmethod
    def _facade(tmp_path: Path, tag: str, *names: str) -> tuple[type, str]:
        package = f"facade_{tag}_{tmp_path.name.replace('-', '_')}"
        root = tmp_path / package
        root.mkdir()
        for name, body in PARTS.items():
            (root / f"{name}.py").write_text(
                body.replace("{package!r}", repr(package)).replace(
                    "{package}", package
                ),
                encoding="utf-8",
            )
        (root / "facade.py").write_text(
            FACADE.format(package=package, names=names), encoding="utf-8"
        )
        (root / "__init__.py").write_text(
            "from flext_core.lazy import install_lazy_exports\n\n"
            f"_LAZY_IMPORTS = {EXPORTS!r}\n"
            "install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)\n",
            encoding="utf-8",
        )
        importlib.invalidate_caches()
        found: type = importlib.import_module(f"{package}.facade").Facade
        return found, package

    @staticmethod
    def _parts(package: str) -> set[str]:
        return {
            name.rpartition(".")[2]
            for name in sys.modules
            if name.startswith(f"{package}.")
        } - {"facade"}

    def test_declaring_and_missing_names_load_no_part(self, tmp_path: Path) -> None:
        """Neither the declaration nor an unknown name imports a part."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "open", "One", "Two")
            tm.that(vars(facade)["OWN"], eq="own")
            tm.fail(hasattr(facade, "UNKNOWN"))
            tm.that(self._parts(package), eq=set())

    def test_first_read_loads_the_owner_and_the_second_nothing(
        self, tmp_path: Path
    ) -> None:
        """Only the owner and what it inherits are imported, once."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "read", "One", "Two")
            tm.that(_read(facade, "TWO"), eq=2)
            tm.that(self._parts(package), eq={"base", "two"})
            tm.that(_read(facade, "TWO"), eq=2)
            tm.that(self._parts(package), eq={"base", "two"})

    def test_lookup_follows_c3_and_not_depth_first(self, tmp_path: Path) -> None:
        """``Two.Y`` precedes ``Base.Y`` even when ``One`` is loaded first."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "order", "One", "Two")
            tm.that(_read(facade, "ONE"), eq=1)
            tm.that(_read(facade, "Y"), eq=2)
            tm.that(
                [base.__name__ for base in facade.__mro__[:4]],
                eq=["Facade", "One", "Two", "Base"],
            )
            tm.that(cast("Callable[[], str]", _read(facade, "who"))(), eq="Facade")

    def test_a_part_loaded_elsewhere_is_a_base_of_the_facade(
        self, tmp_path: Path
    ) -> None:
        """``issubclass`` is true before the facade itself is ever read.

        ``Two`` comes along because its ``Y`` precedes the one ``One`` inherits.
        """
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "subclass", "One", "Two")
            part: type = importlib.import_module(package).One
            tm.ok(issubclass(facade, part))
            tm.ok(isinstance(facade(), part))
            tm.that(_read(facade, "Y"), eq=2)
            tm.that(self._parts(package), eq={"base", "one", "two"})

    def test_subclass_and_instance_read_the_same_member(self, tmp_path: Path) -> None:
        """A consumer class, alone or followed by another base, keeps C3."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "heir", "One", "Two")
            later = type("Later", (), {"Y": "later", "ONLY": "later"})
            heir = type(facade)("Heir", (facade, later), {})
            tm.that(_read(heir, "Y"), eq=2)
            tm.that(_read(heir, "ONLY"), eq="later")
            tm.that(_read(heir(), "ONE"), eq=1)

    def test_a_waiting_part_still_hides_the_parts_after_it(
        self, tmp_path: Path
    ) -> None:
        """While the package imports, ``Third`` never answers for ``Second``."""
        with tm.scope(python_paths=[str(tmp_path)]):
            _, package = self._facade(tmp_path, "waiting", "First", "Second", "Third")
            probe = importlib.import_module(f"{package}.probe")
            tm.that(_read(probe, "READ"), eq=("third", "second", "first"))

    def test_classes_of_one_name_keep_their_own_members(self, tmp_path: Path) -> None:
        """A second class under the same name is not read as the first."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "first", "One", "Two")
            other, _ = self._facade(tmp_path, "again", "One", "Two")
            bases = [type("Later", (), {name: "later"}) for name in ("TWO", "ONE")]
            heirs = [
                type(part)("Heir", (part, base), {})
                for part, base in zip((facade, other), bases, strict=True)
            ]
            tm.that([_read(heirs[0], "TWO"), _read(heirs[1], "ONE")], eq=[2, 1])

    @staticmethod
    def test_readers_agree_on_the_names_of_repeated_classes() -> None:
        """Threads give one class one name and two classes two names."""
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            with ThreadPoolExecutor(4) as pool:
                for _ in range(400):
                    engine, start = FlextLazy(), Barrier(4)
                    twins = [type("Twin", (), {}) for _ in range(2)]

                    def name(
                        klass: type, engine: FlextLazy = engine, start: Barrier = start
                    ) -> tuple[str, str]:
                        start.wait()
                        return engine.node(klass)

                    names = list(pool.map(name, twins * 2))
                    tm.that(names[:2], eq=names[2:])
                    tm.that(len(set(names)), eq=2)
        finally:
            sys.setswitchinterval(interval)

    def test_a_name_bound_again_names_the_class_it_holds_now(
        self, tmp_path: Path
    ) -> None:
        """The class a module replaced stops sharing the name of the new one."""
        with tm.scope(python_paths=[str(tmp_path)]):
            _, package = self._facade(tmp_path, "again", "Two")
            module = importlib.import_module(f"{package}.two")
            engine, first = FlextLazy(), cast("type", _read(module, "Two"))
            plain = engine.node(first)
            second = type("Two", (), {"__module__": module.__name__})
            vars(module)["Two"] = second
            tm.that(engine.node(second), eq=plain)
            tm.fail(engine.node(first) == plain)

    def test_a_part_may_store_a_value_that_rejects_unknown_names(
        self, tmp_path: Path
    ) -> None:
        """The engine reads no attribute the stored value did not declare."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "strict", "Strict", "Two")
            tm.that(_read(facade, "STRICT"), eq="strict")
            tm.that(_read(facade(), "TWO"), eq=2)

    def test_a_class_nested_in_an_export_is_a_part(self, tmp_path: Path) -> None:
        """``Outer.Inner`` is found through the export of ``Outer``."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "nested", "Outer.Inner", "Two")
            tm.that(_read(facade, "DEEP"), eq="deep")
            tm.that(self._parts(package), eq={"outer"})
            tm.fail(hasattr(facade, "Inner"))

    def test_a_facade_is_a_part_of_another(self, tmp_path: Path) -> None:
        """``Heir`` inherits a facade and one more class; the order is native."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "low", "Heir", "Low", "One")
            tm.that(
                [_read(facade, name) for name in ("A", "HEIR")], eq=["first", "heir"]
            )
            tm.that([_read(facade, name) for name in ("Y", "ONE")], eq=[2, 1])
            tm.that(
                [base.__name__ for base in facade.__mro__[:7]],
                eq=["Facade", "Heir", "Low", "Two", "One", "Base", "First"],
            )

    def test_a_reader_waits_for_a_facade_still_importing(self, tmp_path: Path) -> None:
        """A thread that finds ``Low`` before its parts still reads them."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "importing", "Low")
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(importlib.import_module, f"{package}.low")
                while not hasattr(sys.modules.get(f"{package}.low"), "Low"):
                    sleep(0.001)
                tm.that(_read(facade, "TWO"), eq=2)
                pending.result()

    def test_a_model_inherits_a_facade(self, tmp_path: Path) -> None:
        """A pydantic model followed by a facade validates and reads parts."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "model", "One", "Two")
            options: type = importlib.import_module(package).Options
            service = type(options)("Service", (options, facade), {})
            value = service(size="4")
            tm.that([value.size, value.TWO, service.ONE], eq=[4, 2, 1])

    @pytest.mark.parametrize(
        "case", ["super", "super-class", "init", "len", "call", "init-subclass", "dir"]
    )
    def test_a_first_use_answers_as_native_inheritance(
        self, tmp_path: Path, case: str
    ) -> None:
        """What Python never asks the metaclass for answers before any other read."""
        names = ("Caller", "Answer", "Special")
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "behavior", *names)
            used = _use(facade, case)
            parts = importlib.import_module(package)
            bases = tuple(cast("type", _read(parts, name)) for name in names)
            tm.that(used == _use(type("Native", bases, {}), case), eq=True)

    def test_a_failing_part_keeps_its_own_error(self, tmp_path: Path) -> None:
        """The part's error escapes on every read; other parts still work."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "broken", "Broken", "Two")
            for _attempt in range(2):
                with FlextInfraTestRunner.nodes.raises(ZeroDivisionError):
                    _read(facade, "BAD")
            tm.that(_read(facade, "TWO"), eq=2)

    def test_an_unknown_part_and_an_eager_base_are_rejected(
        self, tmp_path: Path
    ) -> None:
        """A part the package does not export never falls back to a wider import."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "unknown", "Absent")
            with FlextInfraTestRunner.nodes.raises(ImportError, match="Absent"):
                _read(facade, "ANY")


__all__: list[str] = ["TestsFlextCoreLazyNamespace"]
