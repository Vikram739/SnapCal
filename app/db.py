"""Async engine setup, including hosted Postgres URLs such as Neon."""

from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine


def split_url(raw: str) -> tuple[URL, dict]:
    """Return an asyncpg URL and connect args. libpq-only options are not valid for asyncpg."""
    url = make_url(raw)
    sslmode = url.query.get("sslmode")
    url = url.difference_update_query(["sslmode", "channel_binding"])
    url = url.set(drivername="postgresql+asyncpg")
    args: dict = {}
    if sslmode and sslmode != "disable":
        args["ssl"] = sslmode
    if "-pooler" in (url.host or ""):
        args["statement_cache_size"] = 0
    return url, args


def make_engine(raw_url: str, **kwargs) -> AsyncEngine:
    url, args = split_url(raw_url)
    # After a sleep the old connections are dead: give up quickly instead of hanging.
    args |= {"timeout": 20, "command_timeout": 30}
    # hide_parameters keeps user data out of error messages and logs.
    return create_async_engine(
        url, connect_args=args, pool_pre_ping=True, hide_parameters=True, **kwargs
    )


def make_sessions(engine: AsyncEngine) -> async_sessionmaker:
    return async_sessionmaker(engine, expire_on_commit=False)
