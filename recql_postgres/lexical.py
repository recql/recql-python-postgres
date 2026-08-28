"""Optional lexical backends: pg_textsearch (BM25) or tsvector fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

LexicalBackend = Literal["auto", "pg_textsearch", "tsvector"]


@dataclass
class LexicalCapability:
    backend: Literal["pg_textsearch", "tsvector"]
    extension_present: bool
    notes: str = ""


async def detect_pg_textsearch(conn) -> bool:
    row = await conn.fetchrow(
        """
        SELECT 1 AS ok
        FROM pg_extension
        WHERE extname = 'pg_textsearch'
        """
    )
    return row is not None


async def resolve_lexical_backend(
    conn,
    *,
    preference: LexicalBackend = "auto",
    enabled: bool | None = None,
) -> LexicalCapability:
    """Resolve which lexical path to use.

    ``enabled=False`` forces tsvector even if pg_textsearch is installed.
    ``preference='pg_textsearch'`` requires the extension (raises if missing).
    ``auto`` uses pg_textsearch when present and not disabled.
    """
    present = await detect_pg_textsearch(conn)
    if enabled is False:
        return LexicalCapability(
            backend="tsvector",
            extension_present=present,
            notes="pg_textsearch disabled by config",
        )
    if preference == "tsvector":
        return LexicalCapability(
            backend="tsvector",
            extension_present=present,
            notes="lexical_backend=tsvector",
        )
    if preference == "pg_textsearch":
        if not present:
            from recql.errors import ExecuteError

            raise ExecuteError(
                "lexical_backend=pg_textsearch requested but extension is not installed"
            )
        return LexicalCapability(
            backend="pg_textsearch",
            extension_present=True,
            notes="forced pg_textsearch",
        )
    # auto
    if present and enabled is not False:
        return LexicalCapability(
            backend="pg_textsearch",
            extension_present=True,
            notes="auto: extension present",
        )
    return LexicalCapability(
        backend="tsvector",
        extension_present=present,
        notes="auto: falling back to tsvector",
    )


def lexical_settings_from_catalog(catalog: Any | None) -> dict[str, Any]:
    """Read optional lexical knobs from engine YAML.

    Supported shapes::

        index:
          lexical_search:
            enabled: true|false          # master switch for pg_textsearch
            backend: auto|pg_textsearch|tsvector
    """
    if catalog is None:
        return {"enabled": None, "backend": "auto"}
    index = (getattr(catalog, "raw", None) or {}).get("index") or {}
    lex = index.get("lexical_search") or {}
    if not isinstance(lex, dict):
        return {"enabled": None, "backend": "auto"}
    backend = str(lex.get("backend") or "auto").lower()
    if backend not in ("auto", "pg_textsearch", "tsvector"):
        backend = "auto"
    enabled = lex.get("enabled", lex.get("pg_textsearch"))
    if isinstance(enabled, str):
        enabled = enabled.lower() in ("1", "true", "yes", "on")
    return {"enabled": enabled, "backend": backend}
