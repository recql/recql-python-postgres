"""Pushdown capability matrix tests (Part 7.4)."""

from __future__ import annotations

import pytest

from recql.errors import ExecuteError
from recql_postgres.pushdown import (
    POSTGRES_PUSHDOWN,
    PrefilterShape,
    assert_pushdown_or_raise,
    classify_prefilter,
    supports_prefilter,
)


def test_matrix_covers_all_retrieve_types():
    expected = {
        "filter",
        "candidate_attributes",
        "column_order",
        "text_search",
        "similarity",
        "candidate_ids",
    }
    assert set(POSTGRES_PUSHDOWN) == expected


def test_classify_shapes():
    assert classify_prefilter(None) is PrefilterShape.NONE
    assert classify_prefilter("category = 'electronics'") is PrefilterShape.EQUALITY
    assert classify_prefilter("price BETWEEN 10 AND 20") is PrefilterShape.RANGE
    assert classify_prefilter("id IN ('a','b')") is PrefilterShape.IN_LIST
    assert classify_prefilter("name LIKE '%x%'") is PrefilterShape.LIKE
    assert classify_prefilter("haversine_distance(a,b,c,d) < 5") is PrefilterShape.FUNCTION


def test_similarity_fails_closed_on_any_where():
    assert supports_prefilter("similarity", None)
    assert not supports_prefilter("similarity", "category = 'x'")
    with pytest.raises(ExecuteError, match="fail closed"):
        assert_pushdown_or_raise("similarity", "category = 'x'")


def test_column_order_allows_equality_rejects_range():
    assert supports_prefilter("column_order", "category = 'electronics'")
    assert not supports_prefilter("column_order", "price > 100")
    with pytest.raises(ExecuteError, match="fail closed"):
        assert_pushdown_or_raise("column_order", "price > 100")


def test_filter_allows_arbitrary():
    assert supports_prefilter("filter", "price > 100 AND array_has(tags, 'a')")


@pytest.mark.asyncio
async def test_executor_fail_closed_similarity_where():
    from recql.bind import bind
    from recql.execute import execute
    from recql.plugins.mock import mock_registry
    from recql.yaml_query import query_input_to_rank_query_config

    # Mock supports_where=False for similarity path via custom registry
    reg = mock_registry({"uv": [("a", 1.0)]}, supports_where=False)
    cfg = query_input_to_rank_query_config(
        {
            "type": "rank",
            "retrieve": [
                {
                    "type": "similarity",
                    "embedding_ref": "als",
                    "query_encoder": {
                        "type": "precomputed_user",
                        "input_user_id": "$user_id",
                    },
                    "name": "uv",
                    "where": "category = 'x'",
                    "limit": 10,
                }
            ],
            "limit": 5,
        }
    )
    with pytest.raises(ExecuteError, match="fail closed|not supported"):
        await execute(bind(cfg, params={"user_id": "u"}), reg)
