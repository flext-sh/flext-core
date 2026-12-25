"""A facade composed by MRO loads only the part that declares the name read.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import importlib
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from operator import attrgetter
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
    "cycle_base": (
        "class CycleBase:\n    @classmethod\n    def kind(cls):\n"
        "        return 'base ' + super().kind()\n"
    ),
    "cycle": (
        "from {package} import CycleBase\n\n\n"
        "class Cycle(CycleBase):\n    LABEL = 'cycle'\n"
    ),
    "cycle_answer": (
        "class CycleAnswer:\n    LABEL = 'answer'\n\n    @classmethod\n"
        "    def kind(cls):\n        return 'answer'\n"
    ),
    "builder": (
        "class Builder:\n    def __new__(cls, *values):\n"
        "        made = super().__new__(cls)\n        made.values = values\n"
        "        return made\n"
    ),
    "tagged": (
        "class Tagged:\n    def __init_subclass__(cls, tag='none', **options):\n"
        "        super().__init_subclass__(**options)\n        cls.TAG = tag\n"
    ),
    "announced": (
        "SEEN = []\n\n\nclass Announced:\n    NAME = None\n\n"
        "    def __init_subclass__(cls, **options):\n"
        "        super().__init_subclass__(**options)\n"
        "        SEEN.append(cls.__name__)\n"
        "        if SEEN == ['Facade']:\n            raise ValueError('hook')\n"
        "        cls.NAME = cls.__name__\n"
    ),
    "made": (
        "from {package} import Builder\n\n\nclass Made(Builder):\n"
        "    def __len__(self):\n        return 1\n"
    ),
    "inside": (
        "from {package}.facade import Facade\n\n\nclass Inside(Facade):\n"
        "    def __new__(cls):\n        return super().__new__(cls)\n"
    ),
    "marked": ("from typing import final\n\n\n@final\nclass Marked:\n    SLOT = 1\n"),
    "open_proxy": (
        "class Proxy:\n    def __getattr__(self, name):\n        return Proxy()\n\n\n"
        "class OpenProxy:\n    PROXY = Proxy()\n    OPEN = 'open'\n"
    ),
    "handed": (
        "class Handed:\n    @classmethod\n    def kind(cls):\n"
        "        return 'handed ' + getattr(super(), 'kind', lambda: 'lost')()\n"
    ),
    "typed": (
        "from typing import TYPE_CHECKING\n\n\nclass Typed:\n"
        "    if TYPE_CHECKING:\n        BASE = 'typed'\n"
    ),
    "slotted": "class Slotted:\n    __slots__ = ('held',)\n    SLOT = 1\n",
    "computed": "class Computed:\n    __slots__ = ['held']\n    SLOT = 1\n",
    "empty": "class Empty:\n    __slots__ = ()\n    EMPTY = 'empty'\n",
    "generic": "class Typical[T]:\n    TYPICAL = 'typical'\n",
    "derived": (
        "from {package} import Base, Typical\n\n\n"
        "class Derived[T](Typical[T], Base):\n    DERIVED = 'derived'\n"
    ),
    "managed": (
        "class Managed:\n    @property\n    def held(self):\n"
        "        return vars(self).get('kept')\n\n    @held.setter\n"
        "    def held(self, value):\n        vars(self)['kept'] = value * 2\n\n"
        "    @held.deleter\n    def held(self):\n"
        "        vars(self)['kept'] = 'gone'\n"
    ),
    "listed": (
        "CALLS = []\nSEEN = []\n\n\nclass Listed:\n    NAME = None\n\n"
        "    def __init_subclass__(cls, **options):\n"
        "        super().__init_subclass__(**options)\n"
        "        while CALLS:\n            CALLS.pop()()\n"
        "        SEEN.append(cls.__name__)\n        cls.NAME = cls.__name__\n"
    ),
    "listed_heir": (
        "from {package}.facade import Facade\n\n\nclass ListedHeir(Facade):\n    pass\n"
    ),
    "inner": (
        "from flext_core import FlextLazyNamespaceMeta, lazy_namespace\n\n\n"
        "class Inner(metaclass=FlextLazyNamespaceMeta):\n    pass\n\n\n"
        "lazy_namespace(Inner, (({package!r}, 'Listed'),))\n"
    ),
    "witness": (
        "from {package}.facade import Facade\n\nBUILT = 'values' in vars(Facade())\n"
        "\n\nclass Witness:\n    def __len__(self):\n        return 1\n"
    ),
    "late": (
        "class Late:\n    def __init__(self, size):\n        self.size = size\n\n\n"
        "from {package}.facade import Facade\n\nMADE = Facade(5)\n"
    ),
    "twice": (
        "FIRST = True\nif FIRST:\n\n    class Twice:\n        RAN = 'first'\n\n"
        "else:\n\n    class Twice:\n        LOST = 'second'\n"
    ),
    "chosen": (
        "from {package} import First, Second\n\nCHOSEN = True\nif CHOSEN:\n\n"
        "    class Chosen(Second):\n        pass\n\n"
        "else:\n\n    class Chosen(First):\n        pass\n\n\n"
        "class Picked(Chosen):\n    PICKED = 'picked'\n"
    ),
    "top": (
        "from {package} import Tagged\n\n\nclass Top(Tagged):\n    TOP = None\n\n"
        "    def __init_subclass__(cls, **options):\n"
        "        super().__init_subclass__(**options)\n        cls.TOP = 'top'\n"
    ),
    "joined": (
        "from {package} import Second\nfrom {package}.facade import Facade\n\n\n"
        "class Plain(Second):\n    pass\n\n\n"
        "class Joined(Plain, Facade):\n    pass\n\n\nREAD = Joined.A\n"
    ),
    "speaker": (
        "from flext_core import FlextLazyNamespaceMeta, lazy_namespace\n\n\n"
        "class Speaker(metaclass=FlextLazyNamespaceMeta):\n    @classmethod\n"
        "    def kind(cls):\n        return 'speaker ' + super().kind()\n\n\n"
        "lazy_namespace(Speaker, (({package!r}, 'Answer'),))\n"
    ),
    "number": "NUMBER = 3\n",
    "broken": "class Broken:\n    BAD = 1\n\n\n1 / 0\n",
    "model": (
        "from flext_core import m\n\n\nclass Options(m.BaseModel):\n    size: int = 3\n"
    ),
    "loose": (
        "from flext_core import m\n\n\nclass Loose(m.BaseModel):\n"
        "    model_config = m.ConfigDict(extra='allow')\n"
    ),
    # The form the generator writes: one view for Python, one for the type checker.
    "dual": (
        "from typing import TYPE_CHECKING\n\nif not TYPE_CHECKING:\n"
        "    from flext_core import FlextLazyNamespaceMeta, lazy_namespace\n\n"
        "    class Dual(metaclass=FlextLazyNamespaceMeta):\n"
        "        class Group(metaclass=FlextLazyNamespaceMeta):\n"
        "            pass\n\n"
        "    lazy_namespace(Dual.Group, (({package!r}, 'Second'),))\n"
        "    lazy_namespace(Dual, (({package!r}, 'Two'),))\n"
        "else:\n    from {package} import Second, Two\n\n"
        "    class Dual(Two):\n        class Group(Second):\n            pass\n"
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
    "Low": ".low",
    "Heir": ".heir",
    "Caller": ".caller",
    "Answer": ".answer",
    "Special": ".special",
    "Broken": ".broken",
    "CycleBase": ".cycle_base",
    "Cycle": ".cycle",
    "CycleAnswer": ".cycle_answer",
    "Builder": ".builder",
    "Tagged": ".tagged",
    "Announced": ".announced",
    "Made": ".made",
    "Inside": ".inside",
    "Marked": ".marked",
    "OpenProxy": ".open_proxy",
    "Handed": ".handed",
    "Typed": ".typed",
    "Slotted": ".slotted",
    "Options": ".model",
    "Loose": ".loose",
    "Dual": ".dual",
    "Computed": ".computed",
    "Empty": ".empty",
    "Typical": ".generic",
    "Derived": ".derived",
    "Managed": ".managed",
    "Listed": ".listed",
    "Inner": ".inner",
    "Witness": ".witness",
    "Late": ".late",
    "Twice": ".twice",
    "Picked": ".chosen",
    "Top": ".top",
    "NUMBER": ".number",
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


class _FacadePackages:
    """Write a package of parts and import the facade that inherits some."""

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


class TestsFlextCoreLazyNamespace(_FacadePackages):
    """Lookup and inheritance answer as native inheritance does."""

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
            del sys.modules[f"{package}.facade"]
            later: type = importlib.import_module(f"{package}.facade").Facade
            tm.ok(issubclass(later, part))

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

    @pytest.mark.parametrize(
        ("names", "expected"),
        [
            (("Dual", "One"), {"TWO": 2, "Y": 2, "ONE": 1}),
            (("Dual.Group", "First"), {"B": "second", "A": "second"}),
        ],
    )
    def test_a_generated_facade_is_a_part_of_another(
        self, tmp_path: Path, names: tuple[str, ...], expected: dict[str, object]
    ) -> None:
        """A class declared once more for the type checker is read as loaded."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, names[1].lower(), *names)
            tm.that({name: _read(facade, name) for name in expected}, eq=expected)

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

    def test_a_model_loads_only_the_part_it_reads(self, tmp_path: Path) -> None:
        """Pydantic asks the class, so nothing needs to be loaded before."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "reads", "First", "Managed")
            options: type = importlib.import_module(package).Options
            value = type(options)("Service", (options, facade), {})(size="4")
            tm.that([value.size, hasattr(value, "absent")], eq=[4, False])
            tm.that(self._parts(package), eq={"model"})
            value.held = 2
            tm.that([value.held, "held" in vars(value)], eq=[4, False])
            tm.that(self._parts(package), eq={"model", "managed"})

    def test_an_extra_of_a_model_does_not_hide_a_part(self, tmp_path: Path) -> None:
        """Pydantic answers an extra without asking the class; the part is first."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "extra", "Two")
            loose: type = importlib.import_module(package).Loose
            value = type(loose)("Service", (loose, facade), {})(TWO="extra", other=5)
            tm.that([value.TWO, value.other], eq=[2, 5])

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

    @pytest.mark.parametrize(
        ("names", "read", "expected"),
        [
            # ``CycleBase`` needs ``CycleAnswer``, which ``Cycle`` still hides.
            (("Cycle", "CycleAnswer"), ("LABEL", "kind"), ["cycle", "base answer"]),
            # ``getattr(super(), name, default)`` never answers the default.
            (("Handed", "Answer"), ("kind",), ["handed answer"]),
            # A name stored for the type checker belongs to the next class.
            (("Typed", "Base"), ("BASE",), ["base"]),
            # A member may answer every attribute with another such object.
            (("OpenProxy",), ("OPEN",), ["open"]),
        ],
    )
    def test_the_first_read_already_has_the_native_answer(
        self,
        tmp_path: Path,
        names: tuple[str, ...],
        read: tuple[str, ...],
        expected: list[str],
    ) -> None:
        """No read needs another one before it."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, names[0].lower(), *names)
            found = [_read(facade, name) for name in read]
            tm.that(
                [value() if callable(value) else value for value in found], eq=expected
            )

    def test_an_instance_loads_only_the_special_methods(self, tmp_path: Path) -> None:
        """Building one needs no part that stores ordinary names."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "plain", "One", "Two")
            tm.that(isinstance(facade(), facade), eq=True)
            tm.that(self._parts(package), eq=set())


class TestsFlextCoreLazyNamespaceCreation(_FacadePackages):
    """Classes and instances are created, or refused, as natively."""

    def test_a_cooperative_new_runs_once(self, tmp_path: Path) -> None:
        """A part and an heir that call ``super().__new__`` build one object."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "new", "Builder", "Two")

            def build(cls: type, *values: int) -> object:
                return cast("Callable[..., object]", _read(facade, "__new__"))(
                    cls, *values
                )

            heir = type(facade)("Heir", (facade,), {"__new__": build})
            for cls in (facade, heir):
                made = cast("Callable[..., object]", cls)(1, 2)
                tm.that(_read(made, "values"), eq=(1, 2))

    def test_a_class_of_the_package_builds_its_facade(self, tmp_path: Path) -> None:
        """``Made`` imports ``Builder``, and ``Inside`` is a class of the package."""
        with tm.scope(python_paths=[str(tmp_path)]):
            _, package = self._facade(tmp_path, "inside", "Made", "One")
            inside: type = importlib.import_module(package).Inside
            tm.that(len(cast("Callable[[], Sized]", inside)()), eq=1)

    def test_class_options_reach_the_hook_of_a_part(self, tmp_path: Path) -> None:
        """The facade runs the hook without options, its heir with them."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "tagged", "Tagged")
            tm.that(_read(facade, "TAG"), eq="none")
            heir = cast("Callable[..., type]", type(facade))(
                "Heir", (facade,), {}, tag="given"
            )
            tm.that(_read(heir, "TAG"), eq="given")

    def test_a_hook_that_fails_is_owed_again(self, tmp_path: Path) -> None:
        """No part answers before the hook of the facade succeeds."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "announced", "Announced")
            with FlextInfraTestRunner.nodes.raises(ValueError, match="hook"):
                _read(facade, "NAME")
            tm.that(_read(facade, "NAME"), eq="Facade")

    def test_a_waiting_reader_runs_the_hook_that_failed(self, tmp_path: Path) -> None:
        """The thread that waited for a failing hook runs it and reads."""
        with tm.scope(python_paths=[str(tmp_path)]), ThreadPoolExecutor(1) as pool:
            facade, package = self._facade(tmp_path, "retried", "Listed", "Two")
            pending: list[Future[object]] = []

            def fail() -> None:
                pending.append(pool.submit(_read, facade, "TWO"))
                sleep(0.05)
                message = "hook"
                raise ValueError(message)

            calls = _read(importlib.import_module(f"{package}.listed"), "CALLS")
            cast("list[Callable[[], None]]", calls).append(fail)
            with FlextInfraTestRunner.nodes.raises(ValueError, match="hook"):
                _read(facade, "NAME")
            tm.that([pending[0].result(5), _read(facade, "NAME")], eq=[2, "Facade"])

    def test_a_hook_waits_for_the_hook_of_another_facade(self, tmp_path: Path) -> None:
        """Two facades hold no lock in common while their hooks run."""
        with tm.scope(python_paths=[str(tmp_path)]), ThreadPoolExecutor(1) as pool:
            facade, package = self._facade(tmp_path, "asking", "Listed")
            other, _ = self._facade(tmp_path, "asked", "Listed")
            found: list[object] = []
            calls = _read(importlib.import_module(f"{package}.listed"), "CALLS")
            cast("list[Callable[[], None]]", calls).append(
                lambda: found.append(pool.submit(_read, other, "NAME").result(5))
            )
            tm.that([_read(facade, "NAME"), *found], eq=["Facade", "Facade"])

    def test_a_hook_may_import_a_module_that_reads_its_facade(
        self, tmp_path: Path
    ) -> None:
        """A thread that is importing never waits for the hook of another."""
        with tm.scope(python_paths=[str(tmp_path)]), ThreadPoolExecutor(1) as pool:
            facade, package = self._facade(
                tmp_path, "importing", "Listed", "First", "Second", "Third"
            )
            pending: list[Future[object]] = []
            probe = f"{package}.probe"

            def import_probe() -> None:
                pending.append(pool.submit(importlib.import_module, probe))
                sleep(0.05)
                importlib.import_module(probe)

            calls = _read(importlib.import_module(f"{package}.listed"), "CALLS")
            cast("list[Callable[[], None]]", calls).append(import_probe)
            tm.that(_read(facade, "NAME"), eq="Facade")
            tm.that(
                _read(pending[0].result(5), "READ"), eq=("third", "second", "first")
            )

    def test_a_failed_hook_leaves_no_special_method_out(self, tmp_path: Path) -> None:
        """An instance made by a hook that fails does not count as complete."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "making", "Listed", "Special")

            def fail() -> None:
                _use(facade, "len")
                message = "hook"
                raise ValueError(message)

            calls = _read(importlib.import_module(f"{package}.listed"), "CALLS")
            cast("list[Callable[[], None]]", calls).append(fail)
            with FlextInfraTestRunner.nodes.raises(ValueError, match="hook"):
                _read(facade, "NAME")
            tm.that([_use(facade, "len"), _read(facade, "HOOKED")], eq=[3, True])

    @pytest.mark.parametrize(
        ("names", "path", "expected"),
        [
            # ``Joined`` inherits ``Second`` before the facade ever loads it.
            (("First", "Second"), "joined.READ", "first"),
            (("Late",), "late.MADE.size", 5),
            (("Twice",), "facade.Facade.RAN", "first"),
            (("Picked",), "facade.Facade.B", "second"),
            # ``Top`` imports ``Tagged``, whose hook must not run for it.
            (("Top", "Two"), "facade.Facade.TOP", "top"),
        ],
    )
    def test_a_module_of_the_package_reads_as_natively(
        self, tmp_path: Path, names: tuple[str, ...], path: str, expected: object
    ) -> None:
        """A module that uses the facade while it is imported sees it whole."""
        module, _, members = path.partition(".")
        with tm.scope(python_paths=[str(tmp_path)]):
            _, package = self._facade(tmp_path, module, *names)
            read = importlib.import_module(f"{package}.{module}")
            tm.that(attrgetter(members)(read), eq=expected)

    def test_the_body_of_a_facade_reads_a_part_through_super(
        self, tmp_path: Path
    ) -> None:
        """``super`` in the facade itself continues to an unread part."""
        with tm.scope(python_paths=[str(tmp_path)]):
            _, package = self._facade(tmp_path, "speaker")
            speaker: type = importlib.import_module(f"{package}.speaker").Speaker
            tm.that(_use(speaker, "super-class"), eq="speaker answer")

    def test_a_refused_heir_leaves_its_facade_whole(self, tmp_path: Path) -> None:
        """A class with no consistent order changes nothing for the others."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "refused", "First", "Second")
            second: type = importlib.import_module(package).Second
            with FlextInfraTestRunner.nodes.raises(TypeError) as refused:
                type(facade)("Refused", (second, facade), {})
            tm.that([_read(facade, "A"), _read(facade, "B")], eq=["first", "second"])
            tm.that(str(refused.value), has="order")

    @pytest.mark.parametrize(
        ("name", "seen"),
        [
            ("Listed", ["Facade", "ListedHeir"]),
            ("Inner", ["Inner", "Facade", "ListedHeir"]),
        ],
    )
    def test_hooks_run_in_the_order_of_inheritance(
        self, tmp_path: Path, name: str, seen: list[str]
    ) -> None:
        """An heir imported by its path runs the hook after what it inherits."""
        with tm.scope(python_paths=[str(tmp_path)]):
            _, package = self._facade(tmp_path, name.lower(), name)
            importlib.import_module(f"{package}.listed_heir")
            listed = importlib.import_module(f"{package}.listed")
            tm.that(_read(listed, "SEEN"), eq=seen)

    def test_an_assignment_reaches_the_property_of_a_part(self, tmp_path: Path) -> None:
        """Setting and deleting an unread property runs its functions."""
        with tm.scope(python_paths=[str(tmp_path)]):
            made = self._facade(tmp_path, "managed", "Managed")[0]()
            freed = self._facade(tmp_path, "freed", "Managed")[0]()
            name = "held"
            setattr(made, name, 2)
            delattr(freed, name)
            tm.that([_read(made, name), _read(freed, name)], eq=[4, "gone"])

    def test_a_part_that_builds_waits_for_the_special_methods(
        self, tmp_path: Path
    ) -> None:
        """An instance made while ``Witness`` loads is not one of ``Builder``."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, "witness", "Builder", "Witness")
            builder: type = importlib.import_module(package).Builder
            tm.ok(issubclass(facade, builder))
            witness = importlib.import_module(f"{package}.witness")
            tm.that(_read(witness, "BUILT"), eq=False)

    @pytest.mark.parametrize(
        ("names", "read"),
        [
            (("First", "Empty"), ("EMPTY", "A")),
            (("First", "Typical"), ("TYPICAL", "A")),
            (("Derived", "Two"), ("DERIVED", "TWO")),
        ],
    )
    def test_the_layout_does_not_depend_on_the_first_read(
        self, tmp_path: Path, names: tuple[str, ...], read: tuple[str, ...]
    ) -> None:
        """Parts without a layout of their own join in any order."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, names[1].lower(), *names)
            found = [_read(facade, name) for name in read]
            parts = importlib.import_module(package)
            bases = tuple(cast("type", _read(parts, name)) for name in names)
            native = type("Native", bases, {})
            tm.that(found, eq=[_read(native, name) for name in read])
            tm.that(set(native.__mro__[1:]) <= set(facade.__mro__), eq=True)
            tm.that(
                vars(facade).get("__parameters__"),
                eq=vars(native).get("__parameters__"),
            )

    def test_a_part_published_by_another_package_is_a_base(
        self, tmp_path: Path
    ) -> None:
        """A package may export the class another one declares."""
        with tm.scope(python_paths=[str(tmp_path)]):
            _, package = self._facade(tmp_path, "owner", "Two")
            other = tmp_path / f"{package}_other"
            other.mkdir()
            (other / "__init__.py").write_text(
                "from flext_core.lazy import install_lazy_exports\n\n"
                f"_LAZY_IMPORTS = {{'Two': '{package}.two'}}\n"
                "install_lazy_exports(__name__, globals(), _LAZY_IMPORTS)\n",
                encoding="utf-8",
            )
            (other / "facade.py").write_text(
                FACADE.format(package=other.name, names=("Two",)), encoding="utf-8"
            )
            importlib.invalidate_caches()
            facade: type = importlib.import_module(f"{other.name}.facade").Facade
            part: type = importlib.import_module(package).Two
            tm.ok(issubclass(facade, part))

    def test_a_foreign_getattr_does_not_hide_a_part(self, tmp_path: Path) -> None:
        """An heir's ``__getattr__`` answers only what no part declares."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "getattr", "Two")

            def answer(_self: object, name: str) -> str:
                return name

            made = type(facade)("Heir", (facade,), {"__getattr__": answer})()
            tm.that([_read(made, "TWO"), _read(made, "other")], eq=[2, "other"])

    def test_a_failing_part_keeps_its_own_error(self, tmp_path: Path) -> None:
        """The part's error escapes on every read; other parts still work."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, _ = self._facade(tmp_path, "broken", "Broken", "Two")
            for _attempt in range(2):
                with FlextInfraTestRunner.nodes.raises(ZeroDivisionError):
                    _read(facade, "BAD")
            tm.that(_read(facade, "TWO"), eq=2)

    @pytest.mark.parametrize(
        ("name", "message"),
        [
            ("Absent", "Absent"),
            ("Slotted", "base of Facade"),
            ("Marked", "decorator"),
            ("Computed", "__slots__|base of Facade"),
            ("NUMBER", "not a class"),
        ],
    )
    def test_a_part_that_cannot_be_a_base_is_rejected(
        self, tmp_path: Path, name: str, message: str
    ) -> None:
        """An export that is missing or has another layout has no substitute."""
        with tm.scope(python_paths=[str(tmp_path)]):
            facade, package = self._facade(tmp_path, name.lower(), name)
            for _loaded in range(2):
                with FlextInfraTestRunner.nodes.raises(ImportError, match=message):
                    _read(facade, "SLOT")
                if name in EXPORTS:
                    # The answer is the same once its module is loaded.
                    importlib.import_module(f"{package}{EXPORTS[name]}")
            # The other exports of its package still load.
            tm.that(importlib.import_module(package).Two.TWO, eq=2)


__all__: list[str] = [
    "TestsFlextCoreLazyNamespace",
    "TestsFlextCoreLazyNamespaceCreation",
]
