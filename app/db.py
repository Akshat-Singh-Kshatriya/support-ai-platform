"""PostgreSQL connection. Uses DATABASE_URL, or a private server in ./pgdata."""
import os
from functools import lru_cache
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@lru_cache
def database_url() -> str:
    if url := os.getenv("DATABASE_URL"):  # empty means "use the private server"
        return url
    import pixeltable_pgserver  # PostgreSQL + pgvector shipped as a Python package
    return pixeltable_pgserver.get_server(ROOT / "pgdata", cleanup_mode=None).get_uri()


@lru_cache
def _ensure_schema() -> None:
    with psycopg.connect(database_url(), autocommit=True) as conn:
        conn.execute((ROOT / "app" / "schema.sql").read_text(encoding="utf8"))


def connect() -> psycopg.Connection:
    """Open a connection. `with connect() as db:` commits on success and closes."""
    _ensure_schema()
    conn = psycopg.connect(database_url(), row_factory=dict_row)
    register_vector(conn)
    return conn
