"""Postgres backend package."""

from __future__ import annotations

from typing import Any

from recql.plugins.base import PluginRegistry
from recql_postgres import dialect as _dialect  # noqa: F401 — register SQL dialect
from recql_postgres.registry import postgres_registry
from recql_postgres.schema import ensure_operational_tables

__all__ = [
    "ensure_operational_tables",
    "open_registry",
    "postgres_registry",
]


async def open_registry(
    *,
    catalog=None,
    pool=None,
    connection=None,
    plugin_cfg: dict[str, Any] | None = None,
    **kwargs: Any,
) -> PluginRegistry:
    """Entry-point adapter for ``recql.backends`` (called by core factory)."""
    handle = pool or connection
    if handle is None:
        raise ValueError("postgres backend requires pool= or connection=")
    return await postgres_registry(
        handle, catalog=catalog, plugin_cfg=plugin_cfg, **kwargs
    )
