"""Postgres testbed — seeds demo data, exposes ``recql_testbed`` for core suite."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from recql.catalog import load_engine_catalog
from recql.testing import RecqlTestbed, SQL_BACKEND_FEATURES


DSN = os.environ.get(
    "RECQL_PG_DSN",
    "postgres://recql:recql@127.0.0.1:55436/recql",
)

_ENGINE_CANDIDATES = [
    Path(os.environ["RECQL_ENGINE"]) if os.environ.get("RECQL_ENGINE") else None,
    Path(__file__).resolve().parents[1] / "testdata" / "engine.yaml",
]


def _resolve_engine() -> Path:
    for p in _ENGINE_CANDIDATES:
        if p is not None and p.is_file():
            return p
    try:
        import examples.generator.postgres as pg_gen

        eng = Path(pg_gen.__file__).resolve().parent / "engine.yaml"
        if eng.is_file():
            return eng
    except ImportError:
        pass
    pytest.skip(
        "engine.yaml not found — install recql-playground or set RECQL_ENGINE "
        "(see README)"
    )


@pytest.fixture(scope="session")
async def recql_testbed():
    try:
        import asyncpg
    except ImportError:
        pytest.skip("asyncpg missing")

    try:
        pool = await asyncpg.create_pool(DSN, min_size=1, max_size=4, timeout=2)
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
    except Exception:
        pytest.skip("Postgres unavailable — run `make up` in this repo")

    try:
        from examples.generator.catalog import build_demo_catalog
        from examples.generator.postgres.load import load_catalog
    except ImportError:
        await pool.close()
        pytest.skip("recql-playground required for seeding")

    catalog_demo = build_demo_catalog(
        dims=8,
        with_als=True,
        with_lgbm=True,
        max_movies=100,
        max_ratings=4000,
        als_max_users=50,
        als_max_items=150,
        als_steps=5,
    )
    async with pool.acquire() as conn:
        await load_catalog(conn, catalog_demo)

    engine_path = _resolve_engine()
    catalog = load_engine_catalog(engine_path)
    from recql_postgres import open_registry

    registry = await open_registry(catalog=catalog, pool=pool)

    class _PgTestbed(RecqlTestbed):
        async def popular_item_ids(self, limit: int):
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT item_id FROM items "
                    "ORDER BY _derived_popular_rank ASC NULLS LAST, item_id ASC "
                    f"LIMIT {int(limit)}"
                )
            return [str(r["item_id"]) for r in rows]

    bed = _PgTestbed(
        backend="postgres",
        registry=registry,
        catalog=catalog,
        dims=8,
        popular_rank_column="_derived_popular_rank",
        features=SQL_BACKEND_FEATURES,
    )
    yield bed
    await pool.close()
