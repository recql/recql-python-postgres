"""Postgres online helpers — operational DDL from bindings (no fixed names).

Customer entity DDL is application-owned. Online plugin may only ensure
operational tables (pagination KV) when ``PaginationKvBinding.ensure_table``.
"""

from __future__ import annotations

from recql.catalog.bindings import PaginationKvBinding


def pagination_seen_ddl(kv: PaginationKvBinding | None = None) -> str:
    b = kv or PaginationKvBinding()
    return f"""
CREATE TABLE IF NOT EXISTS {b.from_sql} (
  {b.key_column} TEXT NOT NULL,
  {b.item_id_column} TEXT NOT NULL,
  {b.expires_at_column} TIMESTAMPTZ NOT NULL,
  PRIMARY KEY ({b.key_column}, {b.item_id_column})
);
"""


async def ensure_operational_tables(conn, *, kv: PaginationKvBinding | None = None) -> None:
    """Create RecQL operational tables when bindings allow."""
    binding = kv or PaginationKvBinding()
    if binding.ensure_table:
        await conn.execute(pagination_seen_ddl(binding))
    from recql.artifacts import ensure_artifact_registry

    await ensure_artifact_registry(conn)
