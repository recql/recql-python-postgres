"""Assemble the Postgres PluginRegistry (retrievers, scorers, filters, KV)."""

from __future__ import annotations

from typing import Any

from recql.catalog.bindings import DataBindings, bindings_from_catalog, default_fixture_bindings
from recql.encode import get_encoder, warm_encoders_for_catalog
from recql.plugins.base import PluginRegistry
from recql.plugins.mock import MockExpressionFilter, MockScorer
from recql.plugins.sql_common import (
    AsyncpgExecutor,
    SqlPrebuiltFilter,
    TemplateCandidateIdsRetriever,
    TemplateColumnOrderRetriever,
    TemplateFilterRetriever,
)
from recql_postgres.kv import PostgresKvStore
from recql_postgres.lexical import lexical_settings_from_catalog
from recql_postgres.pushdown import assert_pushdown_or_raise, supports_prefilter
from recql_postgres.retrievers import PostgresSimilarityRetriever, PostgresTextSearchRetriever
from recql_postgres.scorer import PostgresModelScorer


def _dims_from_catalog(catalog, *, default: int = 8) -> int:
    if catalog is None:
        return default
    embeddings = getattr(catalog, "embeddings", None) or {}
    for preferred in ("content_embedding", "title_embedding"):
        emb = embeddings.get(preferred)
        if emb is not None and getattr(emb, "dims", None):
            return int(emb.dims)
    for emb in embeddings.values():
        if getattr(emb, "dims", None):
            return int(emb.dims)
    return default


async def postgres_registry(
    pool,
    *,
    catalog=None,
    plugin_cfg: dict[str, Any] | None = None,
    dims: int | None = None,
    bindings: DataBindings | None = None,
    encode_backend: str | None = None,
    lexical_backend: str | None = None,
    lexical_enabled: bool | None = None,
    warm_models: bool = True,
    **_kwargs: Any,
) -> PluginRegistry:
    """Build Postgres plugin registry; optionally warm ranking models from catalog."""
    if plugin_cfg is None and catalog is not None:
        from recql.plugins.factory import plugin_config
        plugin_cfg = plugin_config(catalog, "postgres")
    cfg = dict(plugin_cfg or {})
    if dims is None:
        dims = _dims_from_catalog(catalog, default=8)
    if encode_backend is None:
        encode_backend = str(cfg.get("encode_backend") or "fake")
    if lexical_backend is None:
        lexical_backend = str(cfg.get("lexical_backend") or "auto")
    if lexical_enabled is None and "lexical_enabled" in cfg:
        lexical_enabled = cfg["lexical_enabled"]

    resolved = bindings or (
        bindings_from_catalog(catalog, backend="postgres") if catalog is not None else default_fixture_bindings(backend="postgres")
    )
    lex = lexical_settings_from_catalog(catalog)
    if lexical_enabled is None:
        lexical_enabled = lex["enabled"]
    if lexical_backend == "auto":
        lexical_backend = lex["backend"]

    warmed = warm_encoders_for_catalog(catalog, backend=encode_backend, dims=dims)
    encoder = warmed[0] if warmed else get_encoder(backend=encode_backend, dims=dims, warm=True)
    ex = AsyncpgExecutor(pool)
    col = TemplateColumnOrderRetriever(
        ex,
        default_backend="postgres",
        assert_pushdown=assert_pushdown_or_raise,
        supports_prefilter_fn=supports_prefilter,
    )
    filt = TemplateFilterRetriever(
        ex,
        default_backend="postgres",
        assert_pushdown=None,  # postgres filter historically allowed free-form WHERE
        supports_prefilter_fn=lambda _t, _e: True,
        default_where="TRUE",
    )
    ids = TemplateCandidateIdsRetriever(
        ex, default_backend="postgres", supports_prefilter_fn=supports_prefilter,
        emit_missing_ids=True,
    )
    text = PostgresTextSearchRetriever(
        pool,
        dims=dims,
        encoder=encoder,
        lexical_backend=lexical_backend,
        lexical_enabled=lexical_enabled,
        bindings=resolved,
    )
    sim = PostgresSimilarityRetriever(pool, dims=dims, bindings=resolved)
    model_scorer = PostgresModelScorer(pool, catalog=catalog, bindings=resolved)
    registry = PluginRegistry(
        retrievers={
            "column_order": col,
            "filter": filt,
            "candidate_ids": ids,
            "candidate_attributes": filt,
            "text_search": text,
            "similarity": sim,
        },
        scorers={"score_ensemble": model_scorer, "passthrough": MockScorer()},
        reorderers={},
        filters={
            "expression": MockExpressionFilter(),
            "prebuilt": SqlPrebuiltFilter(ex, bindings=resolved, default_backend="postgres"),
            "truncate": MockExpressionFilter(),
        },
        kv=PostgresKvStore(pool, binding=resolved.pagination_kv),
    )
    registry._recql_bindings = resolved  # type: ignore[attr-defined]
    registry._recql_catalog = catalog  # type: ignore[attr-defined]
    registry._recql_encoder = encoder  # type: ignore[attr-defined]
    registry._recql_encoders = warmed  # type: ignore[attr-defined]
    registry._recql_plugin_cfg = cfg  # type: ignore[attr-defined]
    registry._recql_model_scorer = model_scorer  # type: ignore[attr-defined]
    registry._recql_db = pool  # type: ignore[attr-defined]
    if warm_models and catalog is not None and catalog.models:
        try:
            await model_scorer.warm()
        except Exception:
            pass
    return registry
