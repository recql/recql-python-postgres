"""Lexical backend + encoder unit tests."""

from __future__ import annotations

import pytest

from recql.encode import FakeTextEncoder, encode_query, get_encoder
from recql_postgres.lexical import lexical_settings_from_catalog
from recql.rerank import JaccardReranker, get_reranker, score_rerank


def test_lexical_settings_from_catalog():
    class Cat:
        raw = {
            "index": {
                "lexical_search": {"enabled": False, "backend": "tsvector"}
            }
        }

    s = lexical_settings_from_catalog(Cat())
    assert s["enabled"] is False
    assert s["backend"] == "tsvector"


def test_fake_encoder_deterministic():
    enc = FakeTextEncoder(dims=8)
    a = encode_query("hello", encoder=enc)
    b = encode_query("hello", encoder=enc)
    assert a == b
    assert len(a) == 8


def test_get_encoder_fake_backend():
    enc = get_encoder(backend="fake", dims=4)
    assert len(enc.encode("x")) == 4


def test_encoder_warm_and_pool_reuse():
    a = get_encoder(backend="fake", dims=8, warm=True)
    b = get_encoder(backend="fake", dims=8, warm=True)
    assert a is b
    a.warm()  # idempotent


def test_warm_encoders_for_catalog():
    from recql.catalog import load_engine_catalog
    from recql.encode import catalog_query_encoder_specs, warm_encoders_for_catalog

    cat = load_engine_catalog(
        {
            "name": "t",
            "index": {
                "embeddings": [
                    {
                        "name": "content_embedding",
                        "dims": 8,
                        "encoder": {
                            "type": "hugging_face",
                            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                        },
                    }
                ]
            },
        }
    )
    specs = catalog_query_encoder_specs(cat)
    assert len(specs) == 1
    # CI uses fake backend — warm without downloading HF
    warmed = warm_encoders_for_catalog(cat, backend="fake", dims=8)
    assert len(warmed) == 1
    assert warmed[0].encode("q")


def test_rerank_jaccard_fallback():
    r = get_reranker("cross_encoder", prefer_real=False)
    assert isinstance(r, JaccardReranker)
    assert score_rerank("colbert_v2", "space movie", "space") > 0.0


@pytest.mark.asyncio
async def test_resolve_lexical_auto_without_extension():
    class FakeConn:
        async def fetchrow(self, *_a, **_k):
            return None

    from recql_postgres.lexical import resolve_lexical_backend

    cap = await resolve_lexical_backend(FakeConn(), preference="auto")
    assert cap.backend == "tsvector"
    assert cap.extension_present is False

    forced = await resolve_lexical_backend(
        FakeConn(), preference="auto", enabled=False
    )
    assert forced.backend == "tsvector"
