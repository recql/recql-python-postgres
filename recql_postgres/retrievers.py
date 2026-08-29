"""Postgres retriever plugins — similarity/text stay here; template CRUD in sql_common."""

from __future__ import annotations

from typing import Any

from recql.catalog.bindings import DataBindings
from recql.catalog.query_templates import QueryRenderer
from recql.errors import ExecuteError
from recql.execute.merge import Candidate, RetrieveBag
from recql.language import ast as A
from recql.plugins.base import RetrieveRequest, Retriever
from recql.plugins.sql_common import attrs_dict, bindings_for_request, resolve_param
from recql_postgres.pushdown import assert_pushdown_or_raise, supports_prefilter

_attrs = attrs_dict
_resolve_param = resolve_param


def _bindings(req: RetrieveRequest) -> DataBindings:
    return bindings_for_request(req, default_backend="postgres")


class PostgresTextSearchRetriever(Retriever):
    def __init__(
        self,
        pool,
        *,
        dims: int = 8,
        encoder=None,
        lexical_backend: str = "auto",
        lexical_enabled: bool | None = None,
        bindings: DataBindings | None = None,
    ) -> None:
        self.pool = pool
        self.dims = dims
        self.encoder = encoder
        self.lexical_backend = lexical_backend
        self.lexical_enabled = lexical_enabled
        self._resolved_lexical = None
        self.bindings = bindings

    def supports_prefilter(self, expr: A.Expr | str | None) -> bool:
        return supports_prefilter("text_search", expr)

    async def _get_lexical_cap(self, conn):
        if self._resolved_lexical is not None:
            return self._resolved_lexical
        from recql_postgres.lexical import resolve_lexical_backend

        self._resolved_lexical = await resolve_lexical_backend(
            conn,
            preference=self.lexical_backend,  # type: ignore[arg-type]
            enabled=self.lexical_enabled,
        )
        return self._resolved_lexical

    async def retrieve(self, req: RetrieveRequest) -> RetrieveBag:
        step = req.step
        name = getattr(step, "name", None) or "text_search"
        limit = int(getattr(step, "limit", 100) or 100)
        q = _resolve_param(getattr(step, "input_text_query", ""), req.params)
        mode = step.mode
        mtype = getattr(mode, "type", None) or (
            mode.get("type") if isinstance(mode, dict) else None
        )
        where = getattr(step, "where", None)
        if where is not None:
            assert_pushdown_or_raise("text_search", where)

        if req.catalog is not None:
            from recql_postgres.lexical import lexical_settings_from_catalog

            settings = lexical_settings_from_catalog(req.catalog)
            self.lexical_backend = settings["backend"]
            if settings["enabled"] is not None:
                self.lexical_enabled = settings["enabled"]

        bindings = self.bindings or _bindings(req)
        renderer = QueryRenderer(bindings)
        items = bindings.entity(req.entity_type)
        ref = getattr(mode, "text_embedding_ref", None) or (
            mode.get("text_embedding_ref") if isinstance(mode, dict) else None
        )

        if mtype == "vector":
            from recql.encode import encode_query, vector_literal

            emb = bindings.embedding_store_for(
                str(ref or "content_embedding"), req.entity_type
            )
            qvec = encode_query(str(q), encoder=self.encoder)
            emb_structural, emb_binds = renderer.embedding_structural(
                emb,
                embedding_name=str(ref) if emb.name_column else None,
                entity_type=req.entity_type if emb.entity_type_column else None,
            )
            structural = {**renderer.entity_structural(items), **emb_structural}
            sql, args = renderer.render(
                "embedding_vector_search",
                structural=structural,
                binds={"query_vector": vector_literal(qvec), "limit": limit, **emb_binds},
                store=emb,
            )
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(sql, *args)
            cands = [
                Candidate(
                    id=str(r["entity_id"]),
                    retrieval_score=float(r["score"]),
                    attributes=_attrs(r["attrs"]),
                )
                for r in rows
            ]
            return RetrieveBag(name=str(name), candidates=cands)

        async with self.pool.acquire() as conn:
            cap = await self._get_lexical_cap(conn)
            if cap.backend == "pg_textsearch":
                rows = await self._lexical_pg_textsearch(conn, renderer, items, str(q), limit)
            else:
                rows = await self._lexical_tsvector(conn, renderer, items, str(q), limit)
        cands = [
            Candidate(
                id=str(r["entity_id"]),
                retrieval_score=float(r["score"]),
                attributes=_attrs(r["attrs"]),
            )
            for r in rows
        ]
        return RetrieveBag(name=str(name), candidates=cands)

    async def _lexical_pg_textsearch(self, conn, renderer, items, q: str, limit: int):
        try:
            rows = await self._lexical_tsvector(conn, renderer, items, q, limit)
            if rows:
                return rows
        except Exception:
            pass
        return await self._lexical_tsvector(conn, renderer, items, q, limit)

    async def _lexical_tsvector(self, conn, renderer, items, q: str, limit: int):
        structural = renderer.entity_structural(items)
        if items.search_tsv_column:
            try:
                sql, args = renderer.render(
                    "lexical_tsvector",
                    structural=structural,
                    binds={"query_text": q, "limit": limit},
                    entity=items,
                )
                rows = await conn.fetch(sql, *args)
                if rows:
                    return rows
            except Exception:
                pass
        sql, args = renderer.render(
            "lexical_ilike_fallback",
            structural=structural,
            binds={"query_text": f"%{q}%", "limit": limit},
            entity=items,
        )
        return await conn.fetch(sql, *args)


class PostgresSimilarityRetriever(Retriever):
    def __init__(self, pool, *, dims: int = 8, bindings: DataBindings | None = None) -> None:
        self.pool = pool
        self.dims = dims
        self.bindings = bindings

    def supports_prefilter(self, expr: A.Expr | str | None) -> bool:
        return supports_prefilter("similarity", expr)

    async def retrieve(self, req: RetrieveRequest) -> RetrieveBag:
        step = req.step
        name = getattr(step, "name", None) or "similarity"
        where = getattr(step, "where", None)
        if where is not None:
            assert_pushdown_or_raise("similarity", where)
        limit = int(getattr(step, "limit", 100) or 100)
        emb_ref = step.embedding_ref
        enc = step.query_encoder
        etype = getattr(enc, "type", None)
        bindings = self.bindings or _bindings(req)
        renderer = QueryRenderer(bindings)
        items = bindings.entity(req.entity_type)
        emb = bindings.embedding_store_for(str(emb_ref or "als"), req.entity_type)
        emb_name = str(emb_ref) if emb.name_column else None

        async with self.pool.acquire() as conn:
            qvec = None
            if etype == "precomputed_user":
                uid = str(_resolve_param(enc.input_user_id, req.params))
                emb = bindings.embedding_store_for(str(emb_ref or "als"), "user")
                lookup_structural, lookup_binds = renderer.embedding_structural(
                    emb,
                    embedding_name=emb_name,
                    entity_type="user" if emb.entity_type_column else None,
                )
                sql, args = renderer.render(
                    "embedding_lookup",
                    structural=lookup_structural,
                    binds={"entity_id": uid, **lookup_binds},
                    store=emb,
                )
                row = await conn.fetchrow(sql, *args)
                if row is None:
                    return RetrieveBag(name=str(name), candidates=[])
                qvec = row["embedding"]
            elif etype == "precomputed_item":
                iid = str(_resolve_param(enc.input_item_id, req.params))
                emb = bindings.embedding_store_for(str(emb_ref or "als"), "item")
                lookup_structural, lookup_binds = renderer.embedding_structural(
                    emb,
                    embedding_name=emb_name,
                    entity_type="item" if emb.entity_type_column else None,
                )
                sql, args = renderer.render(
                    "embedding_lookup",
                    structural=lookup_structural,
                    binds={"entity_id": iid, **lookup_binds},
                    store=emb,
                )
                row = await conn.fetchrow(sql, *args)
                if row is None:
                    return RetrieveBag(name=str(name), candidates=[])
                qvec = row["embedding"]
            else:
                raise ExecuteError(f"encoder type {etype} not implemented yet")

            search_emb = bindings.embedding_store_for(str(emb_ref or "als"), req.entity_type)
            search_name = str(emb_ref) if search_emb.name_column else None
            search_structural, search_binds = renderer.embedding_structural(
                search_emb,
                embedding_name=search_name,
                entity_type=req.entity_type if search_emb.entity_type_column else None,
            )
            structural = {**renderer.entity_structural(items), **search_structural}
            sql, args = renderer.render(
                "embedding_similarity_search",
                structural=structural,
                binds={"query_vector": qvec, "limit": limit, **search_binds},
                store=search_emb,
            )
            rows = await conn.fetch(sql, *args)
        cands = [
            Candidate(
                id=str(r["entity_id"]),
                retrieval_score=float(r["score"]),
                attributes=_attrs(r["attrs"]),
            )
            for r in rows
        ]
        return RetrieveBag(name=str(name), candidates=cands)

