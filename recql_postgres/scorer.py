"""Postgres model scorer — warmed LightGBM boosters; predict-only on the hot path."""

from __future__ import annotations

import json
from typing import Any

from recql.artifacts import (
    check_feature_spec_compat,
    pins_from_deployment,
    resolve_version,
)
from recql.catalog.bindings import DataBindings, ModelStoreBinding, default_fixture_bindings
from recql.errors import ExecuteError
from recql.execute.merge import Candidate
from recql.expr import ExpressionScorer
from recql.plugins.base import Scorer
from recql.scoring import load_lgbm_booster, predict_lgbm, click_through_rate_features


class LoadedModel:
    """Deserialized ranking model ready for inference."""

    __slots__ = ("name", "version", "booster", "feature_spec")

    def __init__(
        self,
        *,
        name: str,
        version: str,
        booster: Any,
        feature_spec: dict[str, Any],
    ) -> None:
        self.name = name
        self.version = version
        self.booster = booster
        self.feature_spec = feature_spec


class PostgresModelScorer(Scorer):
    """ScoreEnsemble: named value_model → warmed LightGBM; else expression eval.

    Boosters are loaded once via ``warm()`` (or lazily on first score) and kept
    in ``_loaded``. Scoring never re-parses the blob.
    """

    def __init__(
        self,
        pool,
        *,
        catalog=None,
        bindings: DataBindings | None = None,
    ) -> None:
        self.pool = pool
        self.catalog = catalog
        self.bindings = bindings or (
            catalog.bindings() if catalog is not None else default_fixture_bindings(backend="postgres")
        )
        self._expr = ExpressionScorer()
        self._loaded: dict[tuple[str, str], LoadedModel] = {}

    def _store(self) -> ModelStoreBinding:
        return self.bindings.models

    def _pinned_version(self, name: str) -> str:
        pins = pins_from_deployment(
            self.catalog.deployment if self.catalog is not None else None
        )
        return resolve_version(name, pins, fallback="v1")

    async def warm(self, names: list[str] | None = None) -> list[str]:
        """Load boosters for catalog (or given) model names into ``_loaded``.

        Call when building the plugin registry from engine YAML so query-time
        scoring only runs ``predict``.
        """
        if names is None:
            names = list(self.catalog.models.keys()) if self.catalog is not None else []
        warmed: list[str] = []
        for name in names:
            version = self._pinned_version(name)
            await self._ensure_loaded(name, version)
            warmed.append(f"{name}@{version}")
        return warmed

    async def _fetch_row(self, name: str, version: str):
        store = self._store()
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT {store.blob_column} AS blob,
                       {store.feature_spec_column} AS feature_spec,
                       version
                FROM {store.from_sql}
                WHERE {store.name_column}=$1 AND version=$2
                LIMIT 1
                """,
                name,
                version,
            )
            if row is None:
                row = await conn.fetchrow(
                    f"""
                    SELECT {store.blob_column} AS blob,
                           {store.feature_spec_column} AS feature_spec,
                           version
                    FROM {store.from_sql}
                    WHERE {store.name_column}=$1
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    name,
                )
        return row

    async def _ensure_loaded(self, name: str, version: str) -> LoadedModel:
        key = (name, version)
        hit = self._loaded.get(key)
        if hit is not None:
            return hit
        row = await self._fetch_row(name, version)
        if row is None or row["blob"] is None:
            raise ExecuteError(
                f"missing ranking model artifact: {name} version={version}"
            )
        if str(row["version"]) != version:
            raise ExecuteError(
                f"model version pin mismatch for {name}: "
                f"wanted {version}, found {row['version']}"
            )
        spec = row["feature_spec"] or {}
        if isinstance(spec, str):
            spec = json.loads(spec)
        booster = load_lgbm_booster(bytes(row["blob"]))
        loaded = LoadedModel(
            name=name,
            version=version,
            booster=booster,
            feature_spec=dict(spec),
        )
        self._loaded[key] = loaded
        return loaded

    async def score_many(
        self, plan: Any, candidates: list[Candidate], ctx: dict[str, Any]
    ) -> list[float]:
        vm = getattr(plan, "value_model", None) or ""
        if vm and all(c.isalnum() or c == "_" for c in vm):
            version = self._pinned_version(vm)
            model = await self._ensure_loaded(vm, version)
            expected = None
            if self.catalog is not None:
                m = self.catalog.model(vm)
                if m is not None:
                    expected = (m.raw or {}).get("feature_spec")
            check_feature_spec_compat(expected, model.feature_spec)
            feats = [click_through_rate_features(c) for c in candidates]
            return predict_lgbm(model.booster, feats)

        return await self._expr.score_many(plan, candidates, ctx)
