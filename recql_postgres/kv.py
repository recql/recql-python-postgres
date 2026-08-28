"""Postgres pagination KV — table/columns from ``DataBindings.pagination_kv``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from recql.catalog.bindings import PaginationKvBinding
from recql.plugins.base import KvStore


class PostgresKvStore(KvStore):
    def __init__(self, pool, *, binding: PaginationKvBinding | None = None) -> None:
        self.pool = pool
        self.binding = binding or PaginationKvBinding()
        self._ensured = False

    async def _ensure(self, conn) -> None:
        if self._ensured:
            return
        if self.binding.ensure_table:
            from recql_postgres.schema import pagination_seen_ddl

            await conn.execute(pagination_seen_ddl(self.binding))
        self._ensured = True

    async def load_seen(self, key: str) -> set[str]:
        b = self.binding
        async with self.pool.acquire() as conn:
            await self._ensure(conn)
            rows = await conn.fetch(
                f"""
                SELECT {b.item_id_column} AS item_id FROM {b.from_sql}
                WHERE {b.key_column} = $1 AND {b.expires_at_column} > now()
                """,
                key,
            )
        return {str(r["item_id"]) for r in rows}

    async def remember(self, key: str, ids: list[str], ttl: int) -> None:
        if not ids:
            return
        b = self.binding
        expires = datetime.now(timezone.utc) + timedelta(seconds=int(ttl))
        async with self.pool.acquire() as conn:
            await self._ensure(conn)
            await conn.executemany(
                f"""
                INSERT INTO {b.from_sql}
                  ({b.key_column}, {b.item_id_column}, {b.expires_at_column})
                VALUES ($1, $2, $3)
                ON CONFLICT ({b.key_column}, {b.item_id_column}) DO UPDATE
                  SET {b.expires_at_column} = EXCLUDED.{b.expires_at_column}
                """,
                [(key, iid, expires) for iid in ids],
            )
