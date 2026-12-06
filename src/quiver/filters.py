"""Metadata filter expressions (a small, Mongo-style query language).

Grammar::

    filter   := {field: value}                      equality
              | {field: {op: operand, ...}}         ops: $eq $ne $gt $gte $lt $lte $in $nin
              | {"$and": [filter, ...]} | {"$or": [filter, ...]} | {"$not": filter}

Multiple keys in one object are AND-ed. ``field`` may be a dotted path into nested
objects. A comparison against a missing field is false, except ``$ne``/``$nin`` which
match it (same as MongoDB). Booleans never compare equal to numbers (``True != 1``).

Filters are parsed once into an immutable tree, so malformed input fails fast with
:class:`InvalidFilterError` before any search work happens.
"""

import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from quiver.errors import InvalidFilterError

Payload = Mapping[str, Any]
_MISSING = object()

_RANGE_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "$gt": operator.gt,
    "$gte": operator.ge,
    "$lt": operator.lt,
    "$lte": operator.le,
}


class Filter(Protocol):
    def matches(self, payload: Payload) -> bool: ...


def _lookup(payload: Payload, path: tuple[str, ...]) -> Any:
    value: Any = payload
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return _MISSING
        value = value[key]
    return value


def _strict_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return bool(a == b)


@dataclass(frozen=True)
class Eq:
    path: tuple[str, ...]
    value: Any

    def matches(self, payload: Payload) -> bool:
        found = _lookup(payload, self.path)
        return found is not _MISSING and _strict_equal(found, self.value)


@dataclass(frozen=True)
class In:
    path: tuple[str, ...]
    values: tuple[Any, ...]

    def matches(self, payload: Payload) -> bool:
        found = _lookup(payload, self.path)
        return found is not _MISSING and any(_strict_equal(found, v) for v in self.values)


@dataclass(frozen=True)
class Range:
    path: tuple[str, ...]
    op: str
    value: float | str

    def matches(self, payload: Payload) -> bool:
        found = _lookup(payload, self.path)
        if isinstance(self.value, str):
            comparable = isinstance(found, str)
        else:
            comparable = isinstance(found, int | float) and not isinstance(found, bool)
        return comparable and _RANGE_OPS[self.op](found, self.value)


@dataclass(frozen=True)
class Not:
    inner: Filter

    def matches(self, payload: Payload) -> bool:
        return not self.inner.matches(payload)


@dataclass(frozen=True)
class And:
    parts: tuple[Filter, ...]

    def matches(self, payload: Payload) -> bool:
        return all(p.matches(payload) for p in self.parts)


@dataclass(frozen=True)
class Or:
    parts: tuple[Filter, ...]

    def matches(self, payload: Payload) -> bool:
        return any(p.matches(payload) for p in self.parts)


def parse_filter(expr: Any) -> Filter:
    """Compile a JSON filter expression into a :class:`Filter` tree."""
    if not isinstance(expr, Mapping) or not expr:
        raise InvalidFilterError("a filter must be a non-empty object")
    parts = [_parse_key(key, value) for key, value in expr.items()]
    return parts[0] if len(parts) == 1 else And(tuple(parts))


def _parse_key(key: Any, value: Any) -> Filter:
    if not isinstance(key, str) or not key:
        raise InvalidFilterError(f"invalid filter key {key!r}")
    if key in ("$and", "$or"):
        if not isinstance(value, list) or not value:
            raise InvalidFilterError(f"{key} expects a non-empty list of filters")
        parts = tuple(parse_filter(v) for v in value)
        return And(parts) if key == "$and" else Or(parts)
    if key == "$not":
        return Not(parse_filter(value))
    if key.startswith("$"):
        raise InvalidFilterError(f"unknown logical operator {key!r}")
    path = tuple(key.split("."))
    if isinstance(value, Mapping) and any(str(k).startswith("$") for k in value):
        conds = [_parse_operator(path, op, operand) for op, operand in value.items()]
        return conds[0] if len(conds) == 1 else And(tuple(conds))
    return Eq(path, _scalar(value))


def _parse_operator(path: tuple[str, ...], op: Any, operand: Any) -> Filter:
    if op == "$eq":
        return Eq(path, _scalar(operand))
    if op == "$ne":
        return Not(Eq(path, _scalar(operand)))
    if op in ("$in", "$nin"):
        if not isinstance(operand, list):
            raise InvalidFilterError(f"{op} expects a list")
        clause = In(path, tuple(_scalar(v) for v in operand))
        return clause if op == "$in" else Not(clause)
    if op in _RANGE_OPS:
        if isinstance(operand, bool) or not isinstance(operand, int | float | str):
            raise InvalidFilterError(f"{op} expects a number or string")
        return Range(path, op, operand)
    raise InvalidFilterError(f"unknown comparison operator {op!r}")


def _scalar(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise InvalidFilterError(f"filter values must be scalars, got {type(value).__name__}")
