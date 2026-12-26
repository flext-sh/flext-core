"""Pydantic v2 constrained and specialized types exported via FlextTypes.

Including: StrictStr, EmailStr, UUID*, HttpUrl, PositiveInt, etc.

Architecture: Abstraction boundary - typings layer

Type aliases use PEP 695 `type` statements for concrete and generic aliases.
Runtime callables remain plain attributes.

Copyright (c) 2025 FLEXT Team. All rights reserved.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from types import GenericAlias, NoneType, UnionType
from typing import (
    TYPE_CHECKING,
    Annotated,
    TypeAliasType,
    TypedDict,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

import pydantic
import pydantic_core
import typing_extensions
from pydantic import JsonValue, json_schema as pydantic_json_schema
from pydantic_core import core_schema

from flext_core import FlextLazy
from flext_core._constants import FlextConstantsValidation

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Never

    from flext_core import FlextSettingsConfig, p


class FlextTypesPydantic:
    """Constrained and specialized types: strict types, URL types, numeric types, etc.

    **NEVER import pydantic directly outside flext-core/src/.**
    Use t.* instead.
    """

    # String constraints
    type ConfigDict = pydantic.ConfigDict
    if TYPE_CHECKING:
        type SettingsConfigDict = FlextSettingsConfig.SettingsConfigDict
        type PydanticBaseSettings = FlextSettingsConfig.BaseSettings
        type PydanticBaseSettingsSource = FlextSettingsConfig.PydanticBaseSettingsSource

    else:
        type SettingsConfigDict = FlextLazy.deprecated_export(
            "t.SettingsConfigDict", "FlextSettingsConfig.SettingsConfigDict"
        )
        type PydanticBaseSettings = FlextLazy.deprecated_export(
            "t.PydanticBaseSettings", "FlextSettingsConfig.BaseSettings"
        )
        type PydanticBaseSettingsSource = FlextLazy.deprecated_export(
            "t.PydanticBaseSettingsSource",
            "FlextSettingsConfig.PydanticBaseSettingsSource",
        )
    type ComputedFieldInfo = pydantic.fields.ComputedFieldInfo
    type FieldInfo = pydantic.fields.FieldInfo
    type StrictStr = pydantic.StrictStr
    type EmailStr = pydantic.EmailStr
    type NameEmail = pydantic.NameEmail

    # Validation exception for annotation positions; the runtime class stays
    # on the m/c facades for except/isinstance (TypeAliasType is not catchable).
    type ValidationError = pydantic.ValidationError

    # Numeric constraints. The upstream ``con*`` factories are discouraged for
    # removal in Pydantic 3 (pydantic/types.py:167-174@v2.14.1); constraints are
    # ``Annotated[..., m.Field(...)]`` / ``StringConstraints`` aliases instead.
    type PositiveInt = pydantic.PositiveInt
    type NonNegativeInt = pydantic.NonNegativeInt
    type NegativeInt = pydantic.NegativeInt
    type NonPositiveInt = pydantic.NonPositiveInt
    type PositiveFloat = pydantic.PositiveFloat
    type NonNegativeFloat = pydantic.NonNegativeFloat
    type NegativeFloat = pydantic.NegativeFloat
    type NonPositiveFloat = pydantic.NonPositiveFloat
    type FiniteFloat = pydantic.FiniteFloat
    type ByteSize = pydantic.ByteSize

    # Strict types
    type StrictInt = pydantic.StrictInt
    type StrictFloat = pydantic.StrictFloat
    type StrictBool = pydantic.StrictBool
    type StrictBytes = pydantic.StrictBytes

    # Date and time types
    type AwareDatetime = pydantic.AwareDatetime
    type NaiveDatetime = pydantic.NaiveDatetime
    type FutureDate = pydantic.FutureDate
    type FutureDatetime = pydantic.FutureDatetime
    type PastDate = pydantic.PastDate
    type PastDatetime = pydantic.PastDatetime

    # URL and network types
    type AnyUrl = pydantic.AnyUrl
    type AnyHttpUrl = pydantic.AnyHttpUrl
    type AnyWebsocketUrl = pydantic.AnyWebsocketUrl
    type HttpUrl = pydantic.HttpUrl
    type WebsocketUrl = pydantic.WebsocketUrl
    type FileUrl = pydantic.FileUrl
    type FtpUrl = pydantic.FtpUrl
    type PostgresDsn = pydantic.PostgresDsn
    type MySQLDsn = pydantic.MySQLDsn
    type MariaDBDsn = pydantic.MariaDBDsn
    type CockroachDsn = pydantic.CockroachDsn
    type ClickHouseDsn = pydantic.ClickHouseDsn
    type MongoDsn = pydantic.MongoDsn
    type KafkaDsn = pydantic.KafkaDsn
    type RedisDsn = pydantic.RedisDsn
    type SnowflakeDsn = pydantic.SnowflakeDsn
    type NatsDsn = pydantic.NatsDsn

    # File system types
    type FilePath = pydantic.FilePath
    type DirectoryPath = pydantic.DirectoryPath
    type NewPath = pydantic.NewPath
    type SocketPath = pydantic.SocketPath

    # UUID types
    type UUID1 = pydantic.UUID1
    type UUID3 = pydantic.UUID3
    type UUID4 = pydantic.UUID4
    type UUID5 = pydantic.UUID5
    type UUID6 = pydantic.UUID6
    type UUID7 = pydantic.UUID7
    type UUID8 = pydantic.UUID8

    # Binary and encoding types
    type Base64Str = pydantic.Base64Str
    type Base64Bytes = pydantic.Base64Bytes
    type Base64UrlStr = pydantic.Base64UrlStr
    type Base64UrlBytes = pydantic.Base64UrlBytes
    type EncodedStr = pydantic.EncodedStr
    type EncodedBytes = pydantic.EncodedBytes

    # JSON and special types: generic type forms recognized by pydantic.
    type Json[T] = pydantic.Json[T]
    # JsonValue is also module-level so beartype can resolve forward references
    # emitted from aliases that flow through this class namespace. The class
    # member republishes the module-level pydantic alias: a divergent
    # redefinition here shadowed pydantic.JsonValue through every composed
    # facade with mutually incompatible unrollings (abstract Mapping/Sequence
    # here vs pydantic's concrete dict/list/tuple), so pydantic remains the
    # single source of truth for the JSON type surface.
    type JsonValue = pydantic.JsonValue
    type BaseModelType = pydantic.BaseModel
    # Payload unions admit existing models without constructing BaseModel from data.
    type BaseModelInstance = pydantic.InstanceOf[pydantic.BaseModel]
    # PEP 695 aliases, never bare class-scope assignments: a bare
    # ``BaseModel = pydantic.BaseModel`` is a variable to mypy, so it is not
    # valid as a type and breaks isinstance narrowing (mypy [unreachable]).
    type BaseModel = pydantic.BaseModel
    type TypeAdapter[T] = pydantic.TypeAdapter[T]
    type ImportString[T] = pydantic.ImportString[T]
    type InstanceOf[T] = pydantic.InstanceOf[T]
    type InstanceOfSequence[T] = pydantic.InstanceOf[Sequence[T]]
    type Secret[T] = pydantic.Secret[T]
    type SecretBytes = pydantic.SecretBytes

    class SecretStr(pydantic.SecretStr):
        """Secret string type, constructible and usable in annotations."""

    # IP types
    type IPvAnyAddress = pydantic.IPvAnyAddress
    type IPvAnyInterface = pydantic.IPvAnyInterface
    type IPvAnyNetwork = pydantic.IPvAnyNetwork

    # Constraint helper types (runtime markers / classes)
    StringConstraints = pydantic.StringConstraints
    UrlConstraints = pydantic.UrlConstraints

    # Validation error payload types
    type ErrorDetails = pydantic_core.ErrorDetails
    type ErrorType = core_schema.ErrorType
    type ErrorTypeInfo = pydantic_core.ErrorTypeInfo
    type InitErrorDetails = pydantic_core.InitErrorDetails

    # Annotation validators and serializers (runtime markers placed in
    # ``Annotated`` metadata); t owns every annotation marker type.
    AfterValidator = pydantic.AfterValidator
    BeforeValidator = pydantic.BeforeValidator
    PlainValidator = pydantic.PlainValidator
    WrapValidator = pydantic.WrapValidator
    PlainSerializer = pydantic.PlainSerializer
    WrapSerializer = pydantic.WrapSerializer
    GetPydanticSchema = pydantic.GetPydanticSchema

    # Annotation and alias helper types (runtime markers / classes)
    AliasGenerator = pydantic.AliasGenerator
    AliasChoices = pydantic.AliasChoices
    AliasPath = pydantic.AliasPath
    Discriminator = pydantic.Discriminator
    Tag = pydantic.Tag
    ValidateAs = pydantic.ValidateAs
    WithJsonSchema = pydantic.WithJsonSchema
    # PEP 695 generic aliases (as ``Port`` below): a class-attribute re-binding
    # is never a type alias for mypy, which then reads every use as ``Any``.
    type SkipJsonSchema[X] = pydantic_json_schema.SkipJsonSchema[X]
    type SerializeAsAny[X] = pydantic.SerializeAsAny[X]
    AllowInfNan = pydantic.AllowInfNan
    Strict = pydantic.Strict
    FailFast = pydantic.FailFast

    class DocumentInputContext[MetadataT](TypedDict):
        """Typed source selection and separately validated operational metadata."""

        kind: FlextConstantsValidation.ValidationInputKind
        metadata: MetadataT

    @staticmethod
    def _document_input_schema(
        source: type | GenericAlias | TypeAliasType,
        *,
        handler: pydantic.GetCoreSchemaHandler,
    ) -> core_schema.CoreSchema:
        """Decode an elected document representation before its strict schema.

        The SDK composes tuple arity/items and enum membership after the source
        grammar. Ordinary Python construction never selects that grammar.

        Returns:
            The original domain schema with source-context decoding.

        Raises:
            TypeError: The annotation is not an enum or tuple contract.

        """
        domain = handler(source)
        resolved = handler.resolve_ref_schema(domain)
        codec: core_schema.CoreSchema
        if resolved["type"] == "tuple":
            items = FlextTypesPydantic._document_input_tuple_items(resolved)
            codec = core_schema.union_schema(
                [
                    core_schema.is_instance_schema(tuple),
                    core_schema.no_info_after_validator_function(
                        tuple if items is None else items,
                        core_schema.list_schema(strict=True),
                    ),
                ],
                mode="left_to_right",
            )
        elif resolved["type"] == "enum":
            adapter = pydantic.TypeAdapter(resolved["cls"])
            codec = core_schema.union_schema(
                [
                    core_schema.is_instance_schema(resolved["cls"]),
                    core_schema.no_info_after_validator_function(
                        partial(adapter.validate_strings, strict=True),
                        core_schema.str_schema(strict=True),
                    ),
                ],
                mode="left_to_right",
            )
        else:
            message = "DocumentInput requires an enum or tuple annotation"
            raise TypeError(message)
        decoder = pydantic_core.SchemaValidator(codec)

        def decode(
            value: p.GuardInput, info: core_schema.ValidationInfo
        ) -> p.GuardInput:
            """Decode only the context elected by the document entry owner.

            Returns:
                The original input or its source-decoded representation.

            """
            # pydantic-core passes the context untyped; it is typed once here.
            context: Mapping[str, p.GuardInput] | None = info.context
            return (
                decoder.validate_python(value, strict=True)
                if isinstance(context, Mapping)
                and context.get("kind")
                is FlextConstantsValidation.ValidationInputKind.DOCUMENT
                else value
            )

        return core_schema.json_or_python_schema(
            json_schema=domain,
            python_schema=core_schema.with_info_before_validator_function(
                decode, domain
            ),
        )

    @staticmethod
    def _document_input_item(
        resolved: core_schema.CoreSchema,
    ) -> core_schema.CoreSchema | None:
        """Return the document decoder of one resolved item schema, if any.

        Returns:
            The item decoder, or ``None`` when the item needs no decoding.

        """
        if resolved["type"] == "enum":
            adapter = pydantic.TypeAdapter(resolved["cls"])
            return core_schema.no_info_after_validator_function(
                partial(adapter.validate_strings, strict=True),
                core_schema.str_schema(strict=True),
            )
        if resolved["type"] == "tuple":
            items = FlextTypesPydantic._document_input_tuple_items(resolved)
            if items is None:
                return None
            return core_schema.no_info_after_validator_function(
                items, core_schema.list_schema(strict=True)
            )
        return None

    @staticmethod
    def _document_input_tuple_items(
        resolved: core_schema.CoreSchema,
    ) -> Callable[[Sequence[p.GuardInput]], tuple[p.GuardInput, ...]] | None:
        """Decode the items of one document tuple by their resolved schemas.

        Returns:
            The item decoder, or ``None`` when no item needs decoding.

        """
        schemas = resolved.get("items_schema")
        if not isinstance(schemas, list):
            return None
        variadic = resolved.get("variadic_item_index")
        variadic_index = variadic if isinstance(variadic, int) else None
        decoders: list[pydantic_core.SchemaValidator | None] = []
        for schema in schemas:
            codec = FlextTypesPydantic._document_input_item(schema)
            decoders.append(
                None if codec is None else pydantic_core.SchemaValidator(codec)
            )
        if not any(decoders):
            return None

        def decode_items(values: Sequence[p.GuardInput]) -> tuple[p.GuardInput, ...]:
            """Decode each document item with its declared position's schema.

            Returns:
                The decoded items in declaration order.

            """
            decoded: list[p.GuardInput] = []
            for position, value in enumerate(values):
                index = variadic_index if variadic_index is not None else position
                decoder = decoders[index] if index < len(decoders) else None
                decoded.append(
                    value
                    if decoder is None
                    else decoder.validate_python(value, strict=True)
                )
            return tuple(decoded)

        return decode_items

    type DocumentInput[ValueT] = Annotated[
        ValueT,
        pydantic.GetPydanticSchema(
            lambda source, handler: FlextTypesPydantic._document_input_schema(
                source, handler=handler
            )
        ),
    ]

    # A port target as pydantic hands it over: a class, a PEP 695 alias (from
    # ``typing`` or ``typing_extensions`` — pydantic's own aliases such as
    # ``JsonValue`` are ``typing_extensions.TypeAliasType``, a different class
    # on Python 3.13), a type parameter, a generic or union form, or None.
    type PortTarget = (
        type
        | TypeVar
        | TypeAliasType
        | typing_extensions.TypeAliasType
        | GenericAlias
        | UnionType
        | None
    )

    @staticmethod
    def _port_parameter_schema(
        target: TypeVar,
        bound: Mapping[TypeVar, PortTarget],
    ) -> core_schema.CoreSchema:
        """Resolve a generic parameter's declared instance contract.

        Returns:
            The bound contract's schema, or a validator requiring specialization.

        """
        resolve = FlextTypesPydantic.port_instance_schema
        if target in bound:
            return resolve(bound[target], bound)
        if target.has_default():
            return resolve(target.__default__, bound)
        if target.__constraints__:
            return core_schema.union_schema([
                resolve(constraint, bound) for constraint in target.__constraints__
            ])
        if target.__bound__ is not None:
            return resolve(target.__bound__, bound)

        def require_specialization(_value: p.AttributeProbe) -> Never:
            """Reject a concrete value without a declared dependency contract.

            Raises:
                ValueError: The generic port has not been specialized.

            """
            message = f"Dependency port {target} requires specialization"
            raise ValueError(message)

        return core_schema.no_info_plain_validator_function(require_specialization)

    @staticmethod
    def _model_schema_owner(owner: type | TypeAliasType) -> bool:
        """Return whether ``owner`` names models only: one class or a union alias.

        A union alias may carry ``Annotated`` metadata (its discriminator) and
        nest further union aliases; every member must be a Pydantic model class.

        Returns:
            Whether the owner's native schema is built from model classes only.

        """
        if isinstance(owner, type):
            return issubclass(owner, pydantic.BaseModel)
        if not isinstance(owner, (TypeAliasType, typing_extensions.TypeAliasType)):
            return False
        value = owner.__value__
        if get_origin(value) is Annotated:
            value = get_args(value)[0]
        return get_origin(value) in {Union, UnionType} and all(
            FlextTypesPydantic._model_schema_owner(member) for member in get_args(value)
        )

    @staticmethod
    def schema_for_model(
        model: Callable[[], type[p.BaseModel] | TypeAliasType],
    ) -> pydantic.GetPydanticSchema:
        """Delegate a protocol payload to its native model schema, resolved lazily.

        The owner is a zero-argument callable returning the model class, or the
        alias of a union of model classes (a discriminated union keeps its
        ``Annotated`` discriminator). It is called when the schema is
        generated, never when the annotation is evaluated, so a field may name
        a sibling through its holder class while that holder's body is still
        executing: the field stays complete at class creation and subclasses in
        other modules inherit it unchanged.

        Returns:
            Native metadata preserving the models' validation and serialization.

        """

        def generate(
            _source: type | GenericAlias | TypeAliasType,
            handler: pydantic.GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            """Generate the owner's native schema when the field schema is built.

            Returns:
                The resolved owner's native core schema.

            Raises:
                PydanticUndefinedAnnotation: The owner names a holder that is
                    not bound yet, so Pydantic defers the schema.
                TypeError: The owner resolves to neither a Pydantic model class
                    nor an alias of a union of them.

            """
            try:
                owner = model if isinstance(model, type) else model()
            except NameError as error:
                raise pydantic.errors.PydanticUndefinedAnnotation(
                    name=error.name, message=str(error)
                ) from error
            if not FlextTypesPydantic._model_schema_owner(owner):
                message = (
                    "payload schema owner must be a Pydantic model class or an "
                    "alias of a union of them"
                )
                raise TypeError(message)
            return handler.generate_schema(owner)

        return pydantic.GetPydanticSchema(generate)

    @staticmethod
    def port_instance_schema(
        target: PortTarget,
        bound: Mapping[TypeVar, PortTarget] | None = None,
    ) -> core_schema.CoreSchema:
        """Resolve a port target to the ``isinstance`` schema pydantic runs.

        Pydantic's ``InstanceOf`` needs one class and does not see through
        PEP 695 aliases (``t.LoggingWriteCompletion``, ``p.*`` aliases). This
        resolves aliases (substituting ``bound`` type parameters of an
        enclosing generic alias), generic origins, ``Annotated`` and unions to
        the classes ``isinstance`` accepts, so no model needs
        ``arbitrary_types_allowed``.

        A generic declaration may retain an unresolved parameter, but cannot
        validate a concrete port until specialization, a declared default,
        constraints or a bound supplies its instance contract.

        Returns:
            The ``is_instance``/``none``/``union`` core schema for ``target``.

        """
        scope = bound or {}
        origin = get_origin(target)
        args = get_args(target)
        resolve = FlextTypesPydantic.port_instance_schema
        schema: core_schema.CoreSchema
        if isinstance(target, TypeVar):
            schema = FlextTypesPydantic._port_parameter_schema(target, scope)
        elif isinstance(target, (TypeAliasType, typing_extensions.TypeAliasType)):
            schema = resolve(target.__value__, scope)
        elif isinstance(origin, (TypeAliasType, typing_extensions.TypeAliasType)):
            parameters = {
                parameter: scope.get(arg, arg)
                for parameter, arg in zip(origin.__type_params__, args, strict=False)
                if isinstance(parameter, TypeVar)
            }
            schema = resolve(origin.__value__, {**scope, **parameters})
        elif origin in {Union, UnionType}:
            schema = core_schema.union_schema([resolve(arg, scope) for arg in args])
        elif origin is Annotated:
            schema = resolve(args[0], scope)
        elif target is None or target is NoneType:
            schema = core_schema.none_schema()
        else:
            schema = core_schema.is_instance_schema(origin or target)
        return schema

    # Dependency port: a field typed by a class, normally a
    # ``@runtime_checkable`` Protocol from ``p``, or an alias over such classes.
    # ``port_instance_schema`` validates the value with ``isinstance`` on
    # construction and on assignment; the port never enters the JSON Schema.
    # Declare the field with ``m.Field(exclude=True, description=...)``:
    # field-level metadata cannot live inside a type alias.
    type Port[P] = pydantic_json_schema.SkipJsonSchema[
        Annotated[
            P,
            pydantic.GetPydanticSchema(
                lambda source, _handler: FlextTypesPydantic.port_instance_schema(source)
            ),
        ]
    ]


__all__: list[str] = ["FlextTypesPydantic", "JsonValue"]
