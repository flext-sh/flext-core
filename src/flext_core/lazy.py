"""PEP 562 lazy export helpers.

Copyright (c) 2026 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import builtins
import dis
import inspect
import itertools
from types import CodeType
from typing import TYPE_CHECKING

from flext_core.flextlazy_attribute import FlextLazyAttribute
from flext_core.flextlazy_exports import FlextLazyExports
from flext_core.flextlazy_member import FlextLazyMember
from flext_core.flextlazy_namespace import (
    LAZY_STATE,
    FlextLazyNamespaceMeta,
    FlextModelMeta,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence, Set as AbstractSet


class FlextLazy(FlextLazyExports):
    """Public lazy export facade."""

    def class_members(self, module_path: str, qualname: str) -> tuple[str, ...]:
        """Return the member names a class body stores, decoded without import.

        Returns:
            The non-dunder member names in binding order.

        """
        return self._class_members(module_path, qualname)

    def class_operations(
        self,
        module_path: str,
        qualname: str,
        *,
        declaring: AbstractSet[tuple[str, str]],
        transparent: AbstractSet[tuple[str, str]],
        excluded: AbstractSet[tuple[str, str]],
    ) -> tuple[tuple[str, CodeType], ...]:
        """Return the public functions a class body declares, decoded without import.

        A function statement runs from its first decorator line, the code's
        ``co_firstlineno`` read through the line table, to the name it
        stores. Its decorators are the statement's top-level loads, one per
        call applied after the function is made; the stack depth is counted
        inside that statement only, so no earlier body statement shifts it.
        Later loads are defaults and annotations. Each decorator is an
        ``(origin, name)`` pair: a bare name follows the module's ``from``
        imports and ``name = other`` aliases to a declared pair, or to
        ``builtins`` when its module never binds it; an attribute is
        ``(head origin, attribute)``, or the accessor of a property of the
        same body. A member counts when its last binding is such a function
        carrying a ``declaring`` decorator and otherwise only ``transparent``
        ones; a function without a ``declaring`` decorator, an ``excluded``
        decorator, an annotated field or an alias of a member bound earlier
        in the body (an operation is identified by its defining name) drops
        it.

        Returns:
            ``(name, code)`` per public function in declaration order: the
            function body, or the type-parameter scope of a generic function.

        Raises:
            TypeError: When the class is mutated at module level or
                decorated, a public function carries a decorator in none of
                ``declaring``, ``transparent`` and ``excluded`` or bound by a
                module-level
                statement, a decorator head is bound more than once or
                conditionally, or a public name is bound by any other
                expression.

        """
        body, _ = self._class_statement(module_path, qualname)
        if self._module_bindings(module_path).get(
            qualname.partition(".")[0], (False, False, False)
        )[2]:
            msg = (
                f"class {qualname} is mutated by a module-level attribute store, "
                f"delete, setattr or delattr of {module_path}; only class "
                "bodies are decodable"
            )
            raise TypeError(msg)
        if self._class_decorated(module_path, qualname):
            msg = (
                f"class {qualname} is decorated; only undecorated class "
                "statements are decodable"
            )
            raise TypeError(msg)
        units = self._line_units(body)
        annotations = self._annotations(body, units)
        self._static_namespace(qualname, body, units, annotations.keys())
        statements = self._function_statements(
            module_path,
            qualname,
            body,
            units,
            frozenset((*declaring, *transparent, *excluded)),
        )
        annotated = dict(annotations.values())
        # ``None`` marks a member decoded as no operation; a name absent from
        # ``decoded`` has an unknown status.
        decoded: dict[str, CodeType | None] = {}
        stored = set[str]()
        for index, (opcode, argument, _) in enumerate(units):
            if opcode != dis.opmap["STORE_NAME"]:
                continue
            name = body.co_names[argument]
            if index in statements:
                code, labels = statements[index]
                unknown = sorted(labels - declaring - transparent - excluded)
                if unknown:
                    msg = (
                        f"decorator {'.'.join(unknown[0])} of method "
                        f"{qualname}.{name} is neither an operation nor a "
                        "non-operation decorator"
                    )
                    raise TypeError(msg)
                known, status = (
                    True,
                    code if labels & declaring and not labels & excluded else None,
                )
            else:
                previous = units[index - 1]
                known, status = self._stored_status(
                    module_path,
                    f"{qualname}.{name}",
                    body.co_names[previous[1]]
                    if previous[0] == dis.opmap["LOAD_NAME"]
                    else None,
                    (decoded, stored),
                    annotated,
                )
            decoded.pop(name, None)
            stored.add(name)
            if known:
                decoded[name] = status
        return tuple((name, code) for name, code in decoded.items() if code is not None)

    def _function_statements(
        self,
        module_path: str,
        qualname: str,
        body: CodeType,
        units: Sequence[tuple[int, int, int | None]],
        declared: AbstractSet[tuple[str, str]],
    ) -> dict[int, tuple[CodeType | None, frozenset[tuple[str, str]]]]:
        """Decode the public function and nested class statements of a body.

        Returns:
            ``{store index: (function code or None for a class, labels)}``.

        """
        op = dis.opmap
        closing = {op["CALL"], op["CALL_KW"], op["CALL_FUNCTION_EX"]}
        statements: dict[int, tuple[CodeType | None, frozenset[tuple[str, str]]]] = {}
        properties = set[str]()
        for index, (opcode, argument, _) in enumerate(units):
            code = body.co_consts[argument] if opcode == op["LOAD_CONST"] else None
            if not isinstance(code, CodeType):
                continue
            store = next(
                position
                for position in range(index, len(units))
                if units[position][0] == op["STORE_NAME"]
            )
            name = body.co_names[units[store][1]]
            if not code.co_flags & inspect.CO_OPTIMIZED:
                # A nested class statement binds a type, never an operation.
                if code.co_qualname == f"{qualname}.{name}":
                    statements[store] = (None, frozenset())
                continue
            generic = code.co_name == f"{self.generic_scope_prefix}{name}>"
            if not self._public_function(code, qualname, name, generic=generic):
                continue
            start = next(
                position
                for position in range(index, -1, -1)
                if not position or (units[position - 1][2] or 0) < code.co_firstlineno
            )
            applied = sum(unit[0] in closing for unit in units[index:store])
            labels = frozenset(
                self._decorator_label(
                    module_path,
                    f"{qualname}.{name}",
                    decorator,
                    properties=properties,
                    declared=declared,
                )
                for decorator in self._decorators(body, units[start:index])[
                    : applied - int(generic)
                ]
            )
            if ("builtins", "property") in labels:
                properties.add(name)
            else:
                properties.discard(name)
            statements[store] = (code, labels)
        return statements

    @staticmethod
    def _annotations(
        body: CodeType, units: Sequence[tuple[int, int, int | None]]
    ) -> dict[int, tuple[str, bool]]:
        """Return the names an annotated assignment stores into ``__annotations__``.

        The annotation is the load just before ``__annotations__``. A
        constant string, as ``from __future__ import annotations`` compiles
        every annotation, is a ``ClassVar`` when its head names ``ClassVar``;
        any other annotation expression cannot be read and may be one.

        Returns:
            ``{STORE_SUBSCR index: (annotated member name, possibly ClassVar)}``
            of the class body.

        """
        op = dis.opmap
        annotations: dict[int, tuple[str, bool]] = {}
        for index, (load, constant, subscript) in enumerate(
            zip(units[1:], units[2:], units[3:], strict=False), start=1
        ):
            if not (
                load[0] == op["LOAD_NAME"]
                and body.co_names[load[1]] == "__annotations__"
                and constant[0] == op["LOAD_CONST"]
                and subscript[0] == op["STORE_SUBSCR"]
            ):
                continue
            opcode, argument, _ = units[index - 1]
            annotation = (
                body.co_consts[argument] if opcode == op["LOAD_CONST"] else None
            )
            annotations[index + 2] = (
                body.co_consts[constant[1]],
                not isinstance(annotation, str)
                or annotation.strip("'\" ").partition("[")[0].rpartition(".")[2]
                == "ClassVar",
            )
        return annotations

    @staticmethod
    def _static_namespace(
        qualname: str,
        body: CodeType,
        units: Sequence[tuple[int, int, int | None]],
        annotations: AbstractSet[int],
    ) -> None:
        """Reject a class body whose namespace bytecode cannot prove.

        The body may bind names only by plain stores that run exactly once:
        no ``del``, no attribute store or delete, no subscript store other
        than an annotation, no subscript delete, no read of
        ``locals``/``vars``/``globals``, no call other than a decorator
        application (``_applied_calls``), and no ``STORE_NAME`` or
        ``MAKE_FUNCTION`` between a jump and its target (either direction)
        or inside a ``co_exceptiontable`` range. A jump spanning no binding,
        as an inlined comprehension or a conditional expression, is kept.

        Raises:
            TypeError: Naming the class, the member and the reason.

        """
        op = dis.opmap
        for index, (opcode, argument, line) in enumerate(units):
            if opcode == op["DELETE_NAME"]:
                reason = f"member {qualname}.{body.co_names[argument]} is deleted"
            elif opcode == op["LOAD_NAME"] and body.co_names[argument] in {
                "locals",
                "vars",
                "globals",
            }:
                reason = (
                    f"class {qualname} reads its namespace through "
                    f"{body.co_names[argument]}() at line {line}"
                )
            elif opcode in {op["STORE_ATTR"], op["DELETE_ATTR"]}:
                reason = (
                    f"class {qualname} writes the attribute "
                    f"{body.co_names[argument]} at line {line}"
                )
            elif opcode == op["STORE_SUBSCR"] and index not in annotations:
                reason = (
                    f"class {qualname} stores into a subscript other than "
                    f"__annotations__ at line {line}"
                )
            elif opcode == op["DELETE_SUBSCR"]:
                reason = f"class {qualname} deletes a subscript at line {line}"
            else:
                continue
            msg = f"{reason}; only unconditional name bindings are decodable"
            raise TypeError(msg)
        FlextLazy._refuse_calls(qualname, body, units)
        if not body.co_exceptiontable and not any(
            unit[0] in dis.hasjump for unit in units
        ):
            return
        instructions = list(dis.get_instructions(body))
        spans = FlextLazy._conditional_spans(body, instructions)
        binding = {op["STORE_NAME"], op["MAKE_FUNCTION"]}
        for previous, instruction in itertools.pairwise(instructions):
            if instruction.opcode not in binding or not any(
                start <= instruction.offset < end for start, end in spans
            ):
                continue
            # ``MAKE_FUNCTION`` directly follows the load of its code object.
            member = (
                previous.argval.co_name
                if isinstance(previous.argval, CodeType)
                else instruction.argval
            )
            msg = (
                f"member {qualname}.{member} is bound on a conditional path at "
                f"line {instruction.line_number}; only unconditional name "
                "bindings are decodable"
            )
            raise TypeError(msg)

    @staticmethod
    def _calls() -> frozenset[int]:
        """Return the opcodes of an explicit call.

        Returns:
            ``CALL``, ``CALL_KW`` and ``CALL_FUNCTION_EX``.

        """
        op = dis.opmap
        return frozenset((op["CALL"], op["CALL_KW"], op["CALL_FUNCTION_EX"]))

    @staticmethod
    def _refuse_calls(
        qualname: str, body: CodeType, units: Sequence[tuple[int, int, int | None]]
    ) -> None:
        """Reject a class body calling anything but a decorator application.

        Raises:
            TypeError: Naming the class, the line and the reason.

        """
        applied = FlextLazy._applied_calls(body, units)
        for index, (opcode, _, line) in enumerate(units):
            if opcode in FlextLazy._calls() and index not in applied:
                msg = (
                    f"class {qualname} calls a function at line {line} that "
                    "applies no decorator; only decorator applications are "
                    "decodable"
                )
                raise TypeError(msg)

    @staticmethod
    def _applied_calls(
        body: CodeType, units: Sequence[tuple[int, int, int | None]]
    ) -> frozenset[int]:
        """Return the calls of a class body that apply a decorator.

        A ``def`` or ``class`` statement runs from its first decorator line,
        the code's ``co_firstlineno``, to the name it stores. After its code
        object is loaded, each call that leaves the stack no deeper than it
        was there applies a decorator, builds the class or calls a generic
        scope; a call in a base leaves it deeper. Before it, the statement's
        first top-level expressions, one per decorator, are the decorator
        expressions; a call there counts only when it ends one of them (no
        later load consumes its result), as ``h.handler(command=...)`` does.
        A call in a default, a base or any other statement counts never.

        Returns:
            The unit indexes of those calls.

        """
        op, calls = dis.opmap, FlextLazy._calls()
        applied = set[int]()
        for index, (opcode, argument, _) in enumerate(units):
            code = body.co_consts[argument] if opcode == op["LOAD_CONST"] else None
            if not isinstance(code, CodeType) or (
                code.co_name.startswith("<")
                and not code.co_name.startswith(FlextLazy.generic_scope_prefix)
            ):
                continue
            store = next(
                position
                for position in range(index, len(units))
                if units[position][0] == op["STORE_NAME"]
            )
            start = next(
                position
                for position in range(index, -1, -1)
                if not position or (units[position - 1][2] or 0) < code.co_firstlineno
            )
            depth = base = 0
            depths, trailing = list[tuple[int, int]](), list[int]()
            for position in range(start, store):
                unit, value, _ = units[position]
                if position == index:
                    base = depth
                depth += dis.stack_effect(
                    unit, value if unit >= dis.HAVE_ARGUMENT else None
                )
                if position < index:
                    depths.append((position, depth))
                elif unit in calls and depth <= base:
                    trailing.append(position)
            decorators = len(trailing) - int(
                not code.co_flags & inspect.CO_OPTIMIZED
                or code.co_name.startswith(FlextLazy.generic_scope_prefix)
            )
            applied.update(trailing)
            # A call ends a top-level expression when no later load of the
            # prefix consumes its result; the first ones are the decorators.
            floor = base
            for position, after in reversed(depths):
                if units[position][0] in calls and after <= min(floor, decorators):
                    applied.add(position)
                floor = min(floor, after)
        return frozenset(applied)

    @staticmethod
    def _conditional_spans(
        code: CodeType, instructions: Sequence[dis.Instruction]
    ) -> list[tuple[int, int]]:
        """Return the byte ranges of ``code`` that may run other than once.

        Returns:
            ``(start, end)`` per exception-handler range and per jump, from
            the jump to its target in either direction, ``end`` exclusive.

        """
        return FlextLazy._handler_spans(code) + [
            (instruction.offset + 1, instruction.jump_target)
            if instruction.jump_target > instruction.offset
            else (instruction.jump_target, instruction.offset)
            for instruction in instructions
            if instruction.opcode in dis.hasjump
        ]

    def _single_binding(
        self, module_path: str, name: str, role: str, *, own: str | None = None
    ) -> bool:
        """Require at most one unconditional module-level binding of ``name``.

        The store of the module-level class statement ``own`` is not counted:
        its bases are evaluated before that statement binds its name.

        Returns:
            Whether ``module_path`` binds ``name`` at all.

        Raises:
            TypeError: When the module binds ``name`` more than once or on a
                conditional path, so its value cannot be read statically.

        """
        facts = self._module_bindings(module_path, own=own).get(name)
        if facts is None:
            return False
        if facts[0]:
            return True
        msg = (
            f"{role} {name} of module {module_path} is bound more than once "
            "or on a conditional path; only one unconditional binding is decodable"
        )
        raise TypeError(msg)

    def _module_bindings(
        self, module_path: str, *, own: str | None = None
    ) -> Mapping[str, tuple[bool, bool, bool]]:
        """Return the module-level name bindings of ``module_path``, decoded once.

        With ``own``, the store that ends the module-level class statement
        ``own`` (the first store of its name after the load of its body, or
        of its PEP 695 scope) is left out, and the result is not cached.

        Returns:
            ``{name: (single, constant, mutated)}`` per name a ``STORE_NAME``
            binds: ``single`` when it is bound once and outside every
            conditional span, ``constant`` when that store follows the load
            of a constant other than a code object, ``mutated`` when a
            module-level ``STORE_ATTR``/``DELETE_ATTR`` targets an attribute
            chain headed by the name. A target that is no such chain, or any
            module-level ``setattr``/``delattr`` reference, marks every name.

        """
        cached = self.binding_cache.get(module_path)
        if cached is not None and own is None:
            return cached
        code = self._module_code(module_path)
        instructions = list(dis.get_instructions(code))
        spans = self._conditional_spans(code, instructions)
        skipped = (
            None
            if own is None
            else self._class_store_offset(module_path, own, code, instructions)
        )
        facts: dict[str, tuple[bool, bool]] = {}
        mutated = set[str]()
        unknown = False
        for index, instruction in enumerate(instructions):
            if instruction.opname in {"STORE_ATTR", "DELETE_ATTR"}:
                # The target object is the chain loaded just before the store.
                head = next(
                    earlier
                    for earlier in reversed(instructions[:index])
                    if earlier.opname not in {"LOAD_ATTR", "EXTENDED_ARG"}
                )
                if head.opname == "LOAD_NAME":
                    mutated.add(head.argval)
                else:
                    unknown = True
            elif instruction.opname in {"LOAD_NAME", "LOAD_ATTR"} and (
                instruction.argval in {"setattr", "delattr"}
            ):
                unknown = True
            if instruction.opname != "STORE_NAME" or instruction.offset == skipped:
                continue
            name = instruction.argval
            previous = instructions[index - 1]
            facts[name] = (
                name not in facts
                and not any(start <= instruction.offset < end for start, end in spans),
                previous.opname == "LOAD_CONST"
                and not isinstance(previous.argval, CodeType),
            )
        bindings = {
            name: (*fact, unknown or name in mutated) for name, fact in facts.items()
        }
        if own is None:
            self.binding_cache[module_path] = bindings
        return bindings

    def _class_store_offset(
        self,
        module_path: str,
        own: str,
        code: CodeType,
        instructions: Sequence[dis.Instruction],
    ) -> int:
        """Return the offset of the store that ends the class statement ``own``.

        Returns:
            The offset of the first ``STORE_NAME`` of ``own`` after the load of
            its class body, or of its PEP 695 scope, in the module ``code``.

        """
        body, scope = self._class_statement(module_path, own)
        anchor = body if scope is code else scope
        loaded = next(
            instruction.offset
            for instruction in instructions
            if instruction.opname == "LOAD_CONST" and instruction.argval is anchor
        )
        return next(
            instruction.offset
            for instruction in instructions
            if instruction.offset > loaded
            and instruction.opname == "STORE_NAME"
            and instruction.argval == own
        )

    @staticmethod
    def _handler_spans(code: CodeType) -> list[tuple[int, int]]:
        """Return the byte ranges ``co_exceptiontable`` protects.

        Each entry is four varints (start, length, target, depth with lasti)
        in units of two bytes; a varint is big-endian 6-bit chunks, bit 6
        set on every chunk but the last, bit 7 marking an entry's first byte.

        Returns:
            ``(start, end)`` byte offsets per entry, ``end`` exclusive.

        """
        values, value = list[int](), 0
        for byte in code.co_exceptiontable:
            value = value << 6 | byte & 0x3F
            if not byte & 0x40:
                values.append(value)
                value = 0
        return [
            (2 * start, 2 * (start + length))
            for start, length in zip(values[::4], values[1::4], strict=True)
        ]

    def _stored_status(
        self,
        module_path: str,
        member: str,
        source: str | None,
        body: tuple[Mapping[str, CodeType | None], AbstractSet[str]],
        annotated: Mapping[str, bool],
    ) -> tuple[bool, CodeType | None]:
        """Classify a member stored by no function or class statement.

        An annotated assignment is a field default, no operation, unless its
        annotation may be a ``ClassVar``, which keeps a bare name's value in
        the class namespace: an alias of a member of the body or a
        module-level constant is then no operation. An alias of a member
        bound earlier in the body is no operation either, since an operation
        is identified by its defining name (ADR-028 D20 item 7); a private
        name stays unknown.

        Returns:
            ``(known, operation code or None)``.

        Raises:
            TypeError: When a public name is bound by any other expression,
                or a ``ClassVar`` assignment's value is a bare name that is
                neither a member of the body nor a module-level constant.

        """
        name = member.rpartition(".")[2]
        decoded, stored = body
        if name in annotated:
            if not annotated[name] or source is None or name.startswith("_"):
                return True, None
            if source in decoded or (
                source not in stored
                and self._module_bindings(module_path).get(source, ())[:2]
                == (True, True)
            ):
                return True, None
            msg = (
                f"member {member} is a ClassVar assignment of the name {source}, "
                "which is neither a member of the class nor a module-level constant"
            )
            raise TypeError(msg)
        if source in decoded:
            return True, None
        if name.startswith("_"):
            return False, None
        msg = (
            f"member {member} is bound by an expression that is neither a "
            "function, an annotated field nor an alias of a member of the "
            "same class"
        )
        raise TypeError(msg)

    def _decorator_label(
        self,
        module_path: str,
        member: str,
        decorator: tuple[str, str | None],
        *,
        properties: AbstractSet[str],
        declared: AbstractSet[tuple[str, str]],
    ) -> tuple[str, str]:
        """Return the ``(origin, name)`` pair one decorator is classified by.

        The head must be bound at most once, unconditionally, in its module.
        A bare name follows ``from`` imports and ``name = other`` aliases
        until it reaches a ``declared`` pair; a name its module never binds,
        looked up there, is ``builtins``. An attribute is ``(head origin,
        attribute)`` when declared, or the ``property`` accessor
        ``setter``/``getter``/``deleter`` of a member decoded as a property
        of the same class body.

        Returns:
            The decorator's ``(origin, name)``.

        Raises:
            TypeError: When the head is bound more than once or conditionally,
                a bare name is bound by any other module-level statement or
                imported from a module that does not bind it, or an attribute
                decorator is not declared.

        """
        head, attribute = decorator
        self._single_binding(module_path, head, "decorator")
        if attribute is None:
            return self._bare_decorator_origin(module_path, member, head, declared)
        if attribute in {"setter", "getter", "deleter"} and head in properties:
            return "builtins", "property"
        origin = self._module_imports(module_path).get(head) or self._binding_origin(
            module_path, head
        )
        if (origin, attribute) not in declared:
            msg = (
                f"decorator {head}.{attribute} of method {member} is no declared "
                "attribute decorator"
            )
            raise TypeError(msg)
        return origin, attribute

    def _bare_decorator_origin(
        self,
        module_path: str,
        member: str,
        name: str,
        declared: AbstractSet[tuple[str, str]],
    ) -> tuple[str, str]:
        """Follow a bare decorator name to its declared ``(origin, name)``.

        Returns:
            The first declared ``from`` import route on the chain, or
            ``("builtins", name)`` when the name is looked up in a module that
            never binds it.

        Raises:
            TypeError: When the chain ends on a module-level ``def``,
                ``class`` or other assignment, or on an import from a module
                that does not bind the name.

        """
        decorator, seen, looked_up = name, set[tuple[str, str]](), True
        while (module_path, name) not in seen:
            seen.add((module_path, name))
            route = self._import_route(module_path, name)
            if route is not None and route in declared:
                return route
            if route is not None:
                (module_path, name), looked_up = route, False
            elif name in (aliases := self._module_aliases(module_path)):
                name, looked_up = aliases[name], True
            else:
                break
        bound = self._single_binding(module_path, name, "decorator")
        if looked_up and not bound and hasattr(builtins, name):
            return "builtins", name
        msg = (
            f"decorator {decorator} of method {member} is bound by a module-level "
            f"statement of {module_path} that is no declared decorator origin"
        )
        raise TypeError(msg)

    def _module_imports(self, module_path: str) -> dict[str, str]:
        """Return the names a module binds by a plain ``import`` statement.

        Returns:
            ``{bound name: top-level module}`` per ``import x [as y]``.

        """
        code = self._module_code(module_path)
        units, op = self._units(code), dis.opmap
        return {
            code.co_names[stored]: code.co_names[source].partition(".")[0]
            for (load, source), (store, stored) in itertools.pairwise(units)
            if load == op["IMPORT_NAME"] and store == op["STORE_NAME"]
        }

    def _line_units(self, code: CodeType) -> list[tuple[int, int, int | None]]:
        """Return ``code``'s instructions with the source line of each.

        Returns:
            ``(opcode, argument, line)`` per instruction, from the line table.

        """
        lines = {
            offset: line
            for start, end, line in code.co_lines()
            for offset in range(start, end, 2)
        }
        return [
            (opcode, argument, lines.get(offset))
            for offset, opcode, argument in self._offset_units(code)
        ]

    @staticmethod
    def _decorators(
        body: CodeType, units: Sequence[tuple[int, int, int | None]]
    ) -> list[tuple[str, str | None]]:
        """Return the top-level loads of one function statement's prefix.

        Returns:
            ``(head name, last attribute or None)`` per expression, in source
            order.

        """
        op = dis.opmap
        decorators = list[tuple[str, str | None]]()
        depth = 0
        for opcode, argument, _ in units:
            top = depth == len(decorators)
            if top and opcode == op["LOAD_NAME"]:
                decorators.append((body.co_names[argument], None))
            elif top and decorators and opcode == op["LOAD_ATTR"]:
                decorators[-1] = (decorators[-1][0], body.co_names[argument >> 1])
            depth += dis.stack_effect(
                opcode, argument if opcode >= dis.HAVE_ARGUMENT else None
            )
        return decorators

    def class_linearization(
        self,
        parts: Sequence[tuple[str, str]],
        *,
        stop: tuple[str, str] | None = None,
    ) -> tuple[tuple[str, str], ...] | None:
        """Return the C3 order of ``class X(*parts)`` decoded without import.

        Returns:
            The order ``class_resolution_order`` decodes, or ``None`` when a
            class statement or base cannot be decoded.

        """
        try:
            return self.class_resolution_order(parts, stop=stop)
        except (
            AttributeError,
            ImportError,
            LookupError,
            OSError,
            StopIteration,
            SyntaxError,
            TypeError,
        ):
            return None

    def class_resolution_order(
        self,
        parts: Sequence[tuple[str, str]],
        *,
        stop: tuple[str, str] | None = None,
        strict: bool = False,
    ) -> tuple[tuple[str, str], ...]:
        """Return the C3 order of ``class X(*parts)`` decoded without import.

        Every node is a decoded class statement. Builtin bases end a chain and
        are left out of the order; so does the ``stop`` class, whose own
        statement is never decoded.

        A class that is its own base or a base resolving to no class
        statement raises ``LookupError``; an undecodable statement raises
        the decoder's ``TypeError``, ``AttributeError`` or ``ImportError``.
        With ``strict``, a module-level base name bound more than once or
        conditionally also raises ``TypeError``.

        Returns:
            The ``(module, qualname)`` classes in resolution order.

        """
        orders: dict[tuple[str, str], list[tuple[str, str]]] = {}
        active: set[tuple[str, str]] = set()

        def linearize(node: tuple[str, str]) -> list[tuple[str, str]]:
            if node in active:
                msg = f"class {node[0]}.{node[1]} is its own base"
                raise LookupError(msg)
            if node not in orders:
                active.add(node)
                bases = [
                    base
                    for base in (
                        self._class_node(*node, path, strict=strict)
                        for path in (() if node == stop else self._class_bases(*node))
                    )
                    if base is not None
                ]
                orders[node] = [
                    node,
                    *self.c3_merge([*(linearize(base) for base in bases), bases]),
                ]
                active.discard(node)
            return orders[node]

        nodes = list(parts)
        return tuple(self.c3_merge([*(linearize(node) for node in nodes), nodes]))

    @staticmethod
    def _public_function(
        code: CodeType, qualname: str, name: str, *, generic: bool
    ) -> bool:
        """Return whether ``code`` is a public function of the class named ``name``.

        Returns:
            Whether ``code`` is the body, or with ``generic`` the type-parameter
            scope, of a public function ``name`` declared in ``qualname``.

        """
        return (
            (generic or code.co_name == name)
            and bool(code.co_flags & inspect.CO_OPTIMIZED)
            and code.co_qualname == f"{qualname}.{code.co_name}"
            and not name.startswith("_")
        )

    @staticmethod
    def c3_merge[N](sequences: Sequence[Sequence[N]]) -> list[N]:
        """Merge base linearizations by the C3 rule ``type`` applies.

        Returns:
            The merged order.

        Raises:
            TypeError: When the sequences admit no consistent order.

        """
        merged: list[N] = []
        pending = [list(sequence) for sequence in sequences if sequence]
        while pending:
            head = next(
                (
                    sequence[0]
                    for sequence in pending
                    if not any(sequence[0] in other[1:] for other in pending)
                ),
                None,
            )
            if head is None:
                msg = "lazy parts admit no consistent method resolution order"
                raise TypeError(msg)
            merged.append(head)
            pending = [
                rest
                for sequence in pending
                if (rest := sequence[1:] if sequence[0] == head else sequence)
            ]
        return merged

    def _class_node(
        self,
        module_path: str,
        qualname: str,
        base: tuple[str, ...],
        *,
        strict: bool,
    ) -> tuple[str, str] | None:
        """Resolve one decoded base to the class statement that defines it.

        A name a module binds by no class statement is followed through its
        ``from`` import, its ``name = other`` alias (a facade alias such as
        ``s``) or, in a package, its lazy export map; only that package's
        ``__init__`` is loaded, never the module defining the base. With
        ``strict``, a module-level base name must have one unconditional
        binding, the statement of ``qualname`` itself not counted
        (``_single_binding`` raises ``TypeError`` otherwise).

        Returns:
            The base's ``(module, qualname)``, or ``None`` for a builtin.

        Raises:
            LookupError: When the base is bound by no class statement, no
                followable binding and no builtin.

        """
        head, *path = base
        scope = qualname.rpartition(".")[0]
        classes = self._module_classes(module_path)
        local = next(
            (
                name
                for name in (f"{scope}.{head}" if scope else "", head)
                if name in classes and name != qualname
            ),
            None,
        )
        if strict and local != f"{scope}.{head}":
            own = qualname if head == qualname else None
            self._single_binding(module_path, head, "base", own=own)
        if local is not None:
            return module_path, ".".join((local, *path))
        route = self._import_route(module_path, head)
        if route is None and head in (aliases := self._module_aliases(module_path)):
            route = module_path, aliases[head]
        if route is None:
            if path or not isinstance(getattr(builtins, head, None), type):
                msg = f"class {module_path}.{qualname} names an undecodable base {head}"
                raise LookupError(msg)
            return None
        target, name = route
        seen = {route}
        while name not in self._module_classes(target):
            route = self._import_route(target, name)
            if route is None and name in (aliases := self._module_aliases(target)):
                route = target, aliases[name]
            if route is None and self._is_package(target):
                entry = self._child_map(target).get(name)
                route = (entry, name) if isinstance(entry, str) else entry
            if route is None or route in seen:
                msg = f"base {target}.{name} is not a decodable class statement"
                raise LookupError(msg)
            seen.add(route)
            target, name = route
        return target, ".".join((name, *path))


def lazy_namespace(cls: type, parts: Sequence[tuple[str, str]]) -> type:
    """Declare the class-body parts that ``cls`` resolves its members from.

    Returns:
        ``cls`` carrying ``__lazy_parts__``.

    Raises:
        TypeError: When the metaclass of ``cls`` does not resolve lazy parts.

    """
    if not issubclass(type(cls), FlextLazyNamespaceMeta):
        msg = f"{cls.__qualname__} metaclass is not FlextLazyNamespaceMeta"
        raise TypeError(msg)
    for base in cls.__mro__[1:]:
        for name in vars(base).get("__lazy_bound__", ()):
            if name in vars(base):
                delattr(base, name)
        if "__lazy_bound__" in vars(base):
            base.__lazy_bound__ = set()
    cls.__lazy_misses__ = set()
    cls.__lazy_parts__ = tuple(parts)
    return cls


lazy = FlextLazy()
"""Shared ``FlextLazy`` singleton used by package-level lazy exports."""
LAZY_STATE["loader"] = lazy
build_lazy_import_map = lazy.build_map
"""Convenience alias for building flat lazy import maps."""
lazy_getattr = lazy.get
"""Resolve a requested package export through its declared lazy import map."""
lazy_member = lazy.member
"""Convenience alias for declaring one lazy member descriptor."""
resolve_lazy_members = lazy.resolve_members
"""Convenience alias for resolving lazy member names."""
cleanup_submodule_namespace = lazy.cleanup
"""Remove submodule bindings that shadow declared package exports."""
normalize_lazy_imports = lazy.normalize_map
"""Normalize declared lazy imports into the canonical import-map model."""
merge_lazy_imports = lazy.merge
"""Combine lazy import maps through the shared lazy-export owner."""
install_lazy_exports = lazy.install
"""Convenience alias for installing lazy exports into a module."""
defer_lazy_instances = lazy.defer_instances
"""Publish configuration roots as stand-ins built on first attribute read."""
defer_lazy_bases = lazy.defer_bases
"""Deprecated: stand-in bases are resolved at run time; regenerate callers."""

__all__ = (
    "FlextLazy",
    "FlextLazyAttribute",
    "FlextLazyMember",
    "FlextLazyNamespaceMeta",
    "FlextModelMeta",
    "build_lazy_import_map",
    "cleanup_submodule_namespace",
    "defer_lazy_bases",
    "defer_lazy_instances",
    "install_lazy_exports",
    "lazy",
    "lazy_getattr",
    "lazy_member",
    "lazy_namespace",
    "merge_lazy_imports",
    "normalize_lazy_imports",
    "resolve_lazy_members",
)
