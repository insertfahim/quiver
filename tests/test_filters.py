from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from quiver.errors import InvalidFilterError
from quiver.filters import parse_filter

DOC = {"lang": "en", "year": 2021, "score": 0.5, "draft": False, "meta": {"src": "arxiv"}}


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ({"lang": "en"}, True),
        ({"lang": "de"}, False),
        ({"meta.src": "arxiv"}, True),
        ({"year": {"$gte": 2021, "$lt": 2022}}, True),
        ({"year": {"$gt": 2021}}, False),
        ({"lang": {"$in": ["de", "en"]}}, True),
        ({"lang": {"$nin": ["de", "en"]}}, False),
        ({"missing": {"$ne": 1}}, True),
        ({"missing": 1}, False),
        ({"missing": {"$gt": 1}}, False),
        ({"draft": 0}, False),  # booleans never equal numbers
        ({"draft": False}, True),
        ({"year": {"$gt": "a"}}, False),  # type-mismatched range never matches
        ({"$or": [{"lang": "de"}, {"year": 2021}]}, True),
        ({"$and": [{"lang": "en"}, {"year": 1999}]}, False),
        ({"$not": {"lang": "en"}}, False),
        ({"lang": "en", "year": 2021}, True),
    ],
)
def test_filter_semantics(expr: dict[str, Any], expected: bool) -> None:
    assert parse_filter(expr).matches(DOC) is expected


@pytest.mark.parametrize(
    "expr",
    [
        {},
        [],
        {"$and": []},
        {"$xor": [{"a": 1}]},
        {"a": {"$regex": "x"}},
        {"a": {"$in": 3}},
        {"a": {"$gt": True}},
        {"a": {"$gt": [1]}},
        {"a": [1, 2]},
    ],
)
def test_malformed_filters_fail_fast(expr: Any) -> None:
    with pytest.raises(InvalidFilterError):
        parse_filter(expr)


scalars = st.one_of(st.integers(-5, 5), st.sampled_from(["x", "y", "z"]), st.booleans())
payloads = st.dictionaries(st.sampled_from(["a", "b", "c"]), scalars, max_size=3)
fields = st.sampled_from(["a", "b", "c"])


@st.composite
def leaf_filters(draw: st.DrawFn) -> dict[str, Any]:
    field = draw(fields)
    kind = draw(st.sampled_from(["eq", "ne", "in", "gt", "lte"]))
    if kind == "eq":
        return {field: draw(scalars)}
    if kind == "ne":
        return {field: {"$ne": draw(scalars)}}
    if kind == "in":
        return {field: {"$in": draw(st.lists(scalars, max_size=3))}}
    op = "$gt" if kind == "gt" else "$lte"
    return {field: {op: draw(st.integers(-5, 5))}}


filters = st.recursive(
    leaf_filters(),
    lambda inner: st.one_of(
        st.builds(lambda xs: {"$and": xs}, st.lists(inner, min_size=1, max_size=3)),
        st.builds(lambda xs: {"$or": xs}, st.lists(inner, min_size=1, max_size=3)),
        st.builds(lambda x: {"$not": x}, inner),
    ),
    max_leaves=6,
)


def _reference(expr: dict[str, Any], doc: dict[str, Any]) -> bool:
    """Independent, deliberately naive interpreter used as the oracle."""
    (key, val), *rest = expr.items()
    assert not rest
    if key == "$and":
        return all(_reference(e, doc) for e in val)
    if key == "$or":
        return any(_reference(e, doc) for e in val)
    if key == "$not":
        return not _reference(val, doc)
    present = key in doc
    got = doc.get(key)

    def same(a: Any, b: Any) -> bool:
        return type(a) is type(b) and a == b if bool in (type(a), type(b)) else a == b

    if not isinstance(val, dict):
        return present and same(got, val)
    ((op, arg),) = val.items()
    numeric = present and type(got) is int
    return {
        "$ne": lambda: not (present and same(got, arg)),
        "$in": lambda: present and any(same(got, a) for a in arg),
        "$gt": lambda: numeric and got > arg,
        "$lte": lambda: numeric and got <= arg,
    }[op]()


@given(expr=filters, doc=payloads)
def test_filter_matches_reference_interpreter(expr: dict[str, Any], doc: dict[str, Any]) -> None:
    assert parse_filter(expr).matches(doc) == _reference(expr, doc)
