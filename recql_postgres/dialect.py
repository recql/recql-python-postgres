"""Postgres SQL dialect — asyncpg ``$1`` binds + JSONB entity fragments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TYPE_CHECKING

from recql.plugins.dialect import (
    NamedBindDialect,
    _common_select_tail,
    _iter_order_columns,
    register_sql_dialect,
)

if TYPE_CHECKING:
    from recql.catalog.bindings import EntityTableBinding


class PostgresDialect(NamedBindDialect):
    def select_entity_columns(
        self, binding: "EntityTableBinding", *, alias: str = "e"
    ) -> str:
        if binding.attrs_json_column:
            attrs_sql = f"{alias}.{binding.attrs_json_column} AS attrs"
        elif binding.attribute_columns:
            pairs = ", ".join(
                f"'{c}', {alias}.{c}" for c in binding.attribute_columns
            )
            extra = [f"{alias}.{c}" for c in binding.attribute_columns]
            attrs_sql = f"jsonb_build_object({pairs}) AS attrs"
            parts = _common_select_tail(binding, alias=alias, attrs_sql=attrs_sql)
            parts = [parts[0], *extra, *parts[1:]]
            return ", ".join(parts)
        else:
            attrs_sql = f"to_jsonb({alias}) - '{binding.id_column}' AS attrs"
        return ", ".join(_common_select_tail(binding, alias=alias, attrs_sql=attrs_sql))

    def order_by_sql(
        self,
        binding: "EntityTableBinding",
        columns: list[Any],
        *,
        alias: str = "e",
    ) -> str:
        parts: list[str] = []
        for cname, asc, nulls_first in _iter_order_columns(columns):
            direction = "ASC" if asc else "DESC"
            nulls = "NULLS FIRST" if nulls_first else "NULLS LAST"
            if cname in (
                binding.popular_rank_column,
                "_derived_popular_rank",
                "derived_popular_rank",
            ):
                col = binding.popular_rank_column or cname
                parts.append(f"{alias}.{col} {direction} {nulls}")
            elif cname in (binding.created_at_column, "created_at"):
                col = binding.created_at_column or cname
                parts.append(f"{alias}.{col} {direction} {nulls}")
            elif binding.attrs_json_column:
                parts.append(
                    f"({alias}.{binding.attrs_json_column}->>'{cname}') {direction} {nulls}"
                )
            else:
                parts.append(f"{alias}.{cname} {direction} {nulls}")
        return ", ".join(parts)

    def render_entity_by_ids(
        self, renderer: Any, binding: "EntityTableBinding", ids: list[str]
    ) -> tuple[str, list[Any]]:
        return renderer.render(
            "entity_by_ids",
            structural=renderer.entity_structural(binding),
            binds={"ids": ids},
            entity=binding,
        )


DIALECT = register_sql_dialect(
    PostgresDialect(
        name="postgres",
        placeholder=lambda i: f"${i}",
        queries_path=Path(__file__).resolve().parent / "queries.yaml",
        aliases=("postgresql", "pg"),
    ),
    "postgresql",
    "pg",
)


def register():
    """Entry-point hook for ``recql.dialects`` (dialect already registered on import)."""
    return DIALECT
