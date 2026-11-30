"""Async engine/session management."""
import os

from sqlalchemy import event, inspect, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.db.models import Base


# Columns added after the first release. create_all() does not alter existing
# tables, so add them in place (additive only; safe on SQLite and PostgreSQL).
_ADDED_COLUMNS = {
    "requests": {
        "streamed": "BOOLEAN DEFAULT FALSE",
        "ttft_ms": "FLOAT",
    },
}


def _add_missing_columns(sync_conn) -> None:
    insp = inspect(sync_conn)
    tables = set(insp.get_table_names())
    for table, cols in _ADDED_COLUMNS.items():
        if table not in tables:
            continue
        existing = {c["name"] for c in insp.get_columns(table)}
        for name, ddl in cols.items():
            if name not in existing:
                sync_conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))


def _sqlite_pragmas(dbapi_conn, _record) -> None:
    """Make SQLite usable under concurrent requests.

    Found by load testing: with the default rollback journal, concurrent request
    records serialised on the write lock (p99 ~5.6 s = SQLite's busy timeout at 8
    concurrent clients). WAL lets readers proceed during writes and makes commits
    cheap; synchronous=NORMAL is the recommended durability level for WAL.
    """
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA synchronous=NORMAL")
    cur.execute("PRAGMA busy_timeout=5000")
    cur.close()


class Database:
    def __init__(self, url: str):
        if url.startswith("sqlite"):
            # Make sure the directory for the SQLite file exists.
            path = url.split("///", 1)[-1]
            if path and path != ":memory:":
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.url = url
        self.engine: AsyncEngine = create_async_engine(url, pool_pre_ping=True)
        if url.startswith("sqlite"):
            event.listen(self.engine.sync_engine, "connect", _sqlite_pragmas)
        self.sessionmaker = async_sessionmaker(self.engine, expire_on_commit=False, class_=AsyncSession)

    async def create_all(self) -> None:
        # Schema is created directly from the ORM models. For a long-lived
        # deployment, switch to Alembic migrations (see README "Limitations").
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            await conn.run_sync(_add_missing_columns)

    async def ping(self) -> bool:
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def dispose(self) -> None:
        await self.engine.dispose()
