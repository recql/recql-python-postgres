# recql-postgres

Standalone RecQL backend for PostgreSQL. Install only if you use Postgres.

## Install

```bash
pip install "recql @ git+https://github.com/recql/recql-python-core.git"
pip install "recql-postgres @ git+https://github.com/recql/recql-python-postgres.git"
```

## Conformance tests

Runs the **shared** suite from core (`recql.testing.conformance`) against this backend.

```bash
# Recommended — Postgres + suite in Docker
make test-conformance-docker

# Or on the host
pip install -e ../recql-python-core -e . -e ../recql-playground
make up && make test-conformance
```

Host port defaults to **55436** (`PG_PORT`) so it does not collide with
playground Postgres on 55435. Inside Compose the DSN still uses `postgres:5432`.

`tests/unit/` holds Postgres-only helpers (lexical / pushdown).
