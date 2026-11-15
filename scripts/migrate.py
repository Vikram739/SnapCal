"""Apply migrations/*.sql in order, once each. Run: python -m scripts.migrate"""

import asyncio
import os
from pathlib import Path

import asyncpg
from dotenv import load_dotenv

from app.db import split_url

MIGRATIONS = Path(__file__).resolve().parent.parent / "migrations"


async def connect(raw_url: str) -> asyncpg.Connection:
    url, args = split_url(raw_url)
    dsn = url.set(drivername="postgresql").render_as_string(hide_password=False)
    return await asyncpg.connect(dsn, **args)


async def migrate(raw_url: str) -> list[str]:
    conn = await connect(raw_url)
    try:
        await conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY)")
        done = {r["name"] for r in await conn.fetch("SELECT name FROM schema_migrations")}
        applied = []
        for path in sorted(MIGRATIONS.glob("*.sql")):
            if path.name in done:
                continue
            async with conn.transaction():
                await conn.execute(path.read_text())
                await conn.execute("INSERT INTO schema_migrations VALUES ($1)", path.name)
            applied.append(path.name)
        return applied
    finally:
        await conn.close()


if __name__ == "__main__":
    load_dotenv()
    print("applied:", asyncio.run(migrate(os.environ["DATABASE_URL"])) or "nothing new")
