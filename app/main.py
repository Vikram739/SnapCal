"""FastAPI app: /health, the Telegram webhook, and polling for local use."""

import asyncio
import hmac
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from telegram import Update
from telegram.request import BaseRequest

from app.bot import ALLOWED_UPDATES, build_bot, resume
from app.config import Settings, load_settings
from app.db import make_engine, make_sessions
from app.llm import LLM
from app.pipeline import Pipeline
from app.rag import Embedder, FastEmbedder

log = logging.getLogger("snapcal")


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # These log full request URLs, and Telegram URLs contain the bot token.
    for name in ("httpx", "httpx2", "httpcore", "telegram"):
        logging.getLogger(name).setLevel(logging.WARNING)


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    llm_http: httpx.AsyncClient | None = None,
    telegram_request: BaseRequest | None = None,
) -> FastAPI:
    setup_logging()
    settings = settings or load_settings()
    engine = make_engine(settings.database_url, pool_size=3, max_overflow=2)
    llm = LLM(settings, llm_http)
    pipeline = Pipeline(settings, make_sessions(engine), llm, embedder or FastEmbedder())
    bot = build_bot(settings, pipeline, telegram_request) if settings.telegram_bot_token else None
    if bot and not settings.polling and not (settings.webhook_secret and settings.base_url):
        raise RuntimeError("webhook mode needs WEBHOOK_SECRET and PUBLIC_URL")
    tasks: set[asyncio.Task] = set()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if bot is None:
            log.warning("TELEGRAM_BOT_TOKEN is not set: the bot is off, only /health works")
        else:
            await pipeline.forget_old_updates()
            await bot.initialize()
            await resume(bot.bot, bot.bot_data)
            if settings.polling:
                await bot.start()
                await bot.updater.start_polling(allowed_updates=ALLOWED_UPDATES)
            else:
                await bot.bot.set_webhook(
                    f"{settings.base_url}/telegram/webhook",
                    secret_token=settings.webhook_token,
                    allowed_updates=ALLOWED_UPDATES,
                )
        yield
        if tasks:
            await asyncio.wait(tasks, timeout=20)
        if bot is not None:
            if settings.polling:
                await bot.updater.stop()
            # Photos in work stay in the queue and start again after the restart.
            background = [*bot.bot_data["work"], *bot.bot_data["watchers"]]
            for task in background:
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            if settings.polling:
                await bot.stop()
            await bot.shutdown()
        await llm.close()
        await engine.dispose()

    app = FastAPI(title="SnapCal", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.pipeline, app.state.bot, app.state.tasks = pipeline, bot, tasks

    @app.get("/health")
    async def health() -> dict:
        # No database call: health checks would keep the free database awake all day.
        return {"status": "ok", "bot": "on" if bot else "off"}

    @app.post("/telegram/webhook")
    async def webhook(
        request: Request, x_telegram_bot_api_secret_token: str = Header(default="")
    ) -> dict:
        if bot is None or settings.polling:
            raise HTTPException(404)
        sent = x_telegram_bot_api_secret_token.encode()
        if not hmac.compare_digest(sent, settings.webhook_token.encode()):
            raise HTTPException(403)
        try:
            update = Update.de_json(await request.json(), bot.bot)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise HTTPException(400) from error
        task = asyncio.create_task(bot.process_update(update))
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return {"ok": True}

    return app
