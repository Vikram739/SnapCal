import asyncio
import hashlib
import json
import math
import os
import re
from types import SimpleNamespace

import asyncpg
import httpx
import pytest
from telegram.error import TimedOut
from telegram.request import BaseRequest

from app.config import EMBEDDING_DIM, Settings
from app.main import create_app
from scripts.migrate import connect, migrate

SERVER = os.environ.get("TEST_DATABASE_URL", "postgresql://snapcal:snapcal@localhost:5432/snapcal")
USER, STRANGER = 111, 222
# fdc_id, description, kcal, protein, fat, carbs per 100 g
FOODS = [
    (1, "Egg, whole, cooked, fried", 196.0, 13.6, 14.8, 0.83),
    (2, "Egg, whole, cooked, scrambled", 149.0, 9.99, 11.0, 1.61),
    (3, "Rice, white, boiled", 130.0, 2.69, 0.28, 28.2),
    (4, "Bananas, raw", 89.0, 1.09, 0.33, 22.8),
    (5, "Bread, white", 266.0, 8.85, 3.33, 49.4),
    (6, "Cheese, cheddar", 403.0, 22.9, 33.3, 3.1),
    (9001, "Salad dressing, ranch", 430.0, 1.3, 44.5, 5.9),
    (9002, "Salad dressing, italian", 240.0, 0.4, 21.1, 12.1),
    (168199, "Plantains, green, fried", 309.0, 1.5, 11.8, 49.2),
    (171413, "Oil, olive, salad or cooking", 884.0, 0.0, 100.0, 0.0),
    (171314, "Butter, Clarified butter (ghee)", 900.0, 0.0, 100.0, 0.0),
    (173412, "Butter oil, anhydrous", 876.0, 0.28, 99.5, 0.0),
    (173410, "Butter, salted", 717.0, 0.85, 81.1, 0.06),
    # The real case: five entries with higher similarity hid the right ones.
    (171514, "Chicken breast tenders, breaded, cooked, microwaved", 252.0, 16.4, 12.9, 17.6),
    (174608, "Chicken breast, roll, oven-roasted", 134.0, 14.6, 7.65, 1.79),
    (171515, "Chicken breast tenders, breaded, uncooked", 263.0, 14.7, 15.8, 15.0),
    (172957, "Bratwurst, chicken, cooked", 176.0, 19.4, 10.3, 0.0),
    (5062, "Chicken, broilers or fryers, breast, meat only, raw", 120.0, 22.5, 2.62, 0.0),
    (
        171477,
        "Chicken, broilers or fryers, breast, meat only, cooked, roasted",
        165.0,
        31.02,
        3.57,
        0,
    ),
]


class FakeEmbedder:
    """Bag of words: shared words give a high cosine similarity."""

    async def embed(self, texts):
        return [self.one(t) for t in texts]

    @staticmethod
    def one(text):
        vector = [0.0] * EMBEDDING_DIM
        for word in set(re.findall(r"[a-z]+", text.lower())):
            digest = hashlib.md5(word.encode()).digest()
            vector[int.from_bytes(digest[:4]) % EMBEDDING_DIM] = 1.0
        size = math.sqrt(sum(vector)) or 1.0
        return [v / size for v in vector]


class FakeLLM:
    """HTTP level fake, so the real openai client and app.llm code run."""

    def __init__(self):
        self.answers = []
        self.requests = []
        self.http = httpx.AsyncClient(transport=httpx.MockTransport(self.handle))

    def handle(self, request):
        self.requests.append(json.loads(request.content) | {"host": request.url.host})
        answer = self.answers.pop(0)
        if callable(answer):
            answer = answer(self.requests[-1])
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx.Response):
            return answer
        text = answer if isinstance(answer, str) else json.dumps(answer)
        body = {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ],
        }
        return httpx.Response(200, json=body)


class FakeTelegram(BaseRequest):
    def __init__(self):
        self.calls = []
        self.refuse = set()
        self.timeouts = 0
        self.cause = httpx.ConnectTimeout("no connection")

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    @property
    def read_timeout(self):
        return 5

    async def do_request(self, url, method, request_data=None, **kwargs):
        if "/file/" in url:
            return 200, b"\xff\xd8" + url.rsplit("/", 1)[1].encode()
        name = url.rsplit("/", 1)[1]
        data = request_data.parameters if request_data else {}
        self.calls.append((name, data))
        if name == "sendMessage" and self.timeouts:
            self.timeouts -= 1
            if isinstance(self.cause, httpx.ConnectTimeout):
                self.calls.pop()  # never left, so the user did not get it
            raise TimedOut from self.cause
        if name in self.refuse:
            return 400, b'{"ok": false, "error_code": 400, "description": "query is too old"}'
        result = True
        if name == "getMe":
            result = {"id": 9, "is_bot": True, "first_name": "b", "username": "b"}
        elif name == "getFile":
            file_id = data["file_id"]
            result = {"file_id": file_id, "file_unique_id": "u", "file_path": file_id}
        elif name == "sendMessage":
            chat = {"id": data["chat_id"], "type": "private"}
            result = {"message_id": len(self.calls), "date": 0, "chat": chat, "text": data["text"]}
        elif name == "editMessageReplyMarkup":
            result = {"message_id": 1, "date": 0, "chat": {"id": USER, "type": "private"}}
        return 200, json.dumps({"ok": True, "result": result}).encode()

    @property
    def sent(self):
        return [data for name, data in self.calls if name == "sendMessage"]


@pytest.fixture
def make_settings(monkeypatch):
    monkeypatch.setenv("KEY_A", "a")
    monkeypatch.setenv("KEY_B", "b")

    def make(providers=1, **values):
        chain = [
            {
                "name": f"p{n}",
                "base_url": f"https://p{n}.test/v1",
                "api_key_env": key,
                "vision_model": "vision",
                "text_model": "text",
            }
            for n, key in list(enumerate(["KEY_A", "KEY_B"], 1))[:providers]
        ]
        base = dict(
            database_url="postgresql://x:x@localhost/x",
            telegram_bot_token="1:test",
            allowed_telegram_user_ids=f"{USER}",
            polling=False,
            webhook_secret="test-secret-0123456789",
            public_url="https://snapcal.test",
            timezone="America/New_York",
            confidence_threshold=0.75,
            match_threshold=0.9,
            llm_max_wait_seconds=65,
            providers=chain,
        )
        return Settings(**(base | values))

    return make


@pytest.fixture(scope="session")
def database_url():
    url = SERVER.rsplit("/", 1)[0] + "/snapcal_test"

    async def prepare():
        admin = await connect(SERVER)
        await admin.execute("DROP DATABASE IF EXISTS snapcal_test WITH (FORCE)")
        await admin.execute("CREATE DATABASE snapcal_test")
        await admin.close()
        assert await migrate(url) and not await migrate(url)
        conn = await connect(url)
        await conn.executemany(
            "INSERT INTO foods VALUES ($1, $2, $3, $4, $5, $6, $7::text::vector)",
            [(*food, json.dumps(FakeEmbedder.one(food[1]))) for food in FOODS],
        )
        await conn.execute(
            "INSERT INTO food_portions (fdc_id, description, gram_weight)"
            " VALUES (1, 'cup', 136), (1, 'large', 46),"
            " (3, 'cup', 158), (171413, 'tablespoon', 13.5), (171413, 'tsp', 4.5),"
            " (173412, 'tbsp', 12.8), (173410, 'tbsp', 14.2)"
        )
        await conn.close()

    try:
        asyncio.run(prepare())
    except (OSError, asyncpg.CannotConnectNowError):
        pytest.skip("Postgres is not running: docker compose up -d --wait")
    return url


@pytest.fixture
async def world(database_url, make_settings, monkeypatch):
    """The whole app with a real database, a fake LLM server and a fake Telegram server."""
    db = await connect(database_url)
    await db.execute("TRUNCATE users, meals, meal_items, processed_updates, photo_jobs CASCADE")
    monkeypatch.setattr("app.bot.RETRY_WAITS", [0, 0, 0])
    monkeypatch.setattr("app.bot.DB_WAITS", [0, 0])
    settings = make_settings(database_url=database_url)
    llm, telegram = FakeLLM(), FakeTelegram()
    app = create_app(settings, FakeEmbedder(), llm.http, telegram)
    counter = iter(range(1, 1000))

    async with app.router.lifespan_context(app):
        web = httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test")

        work = app.state.bot.bot_data["work"]

        async def settle():
            while app.state.tasks or work:
                await asyncio.gather(*app.state.tasks, *work)

        async def push(body, update_id=None, token=settings.webhook_token):
            response = await web.post(
                "/telegram/webhook",
                json={"update_id": update_id or next(counter)} | body,
                headers={"X-Telegram-Bot-Api-Secret-Token": token},
            )
            await settle()
            return response

        def message(user, **extra):
            who = {"id": user, "is_bot": False, "first_name": "t"}
            chat = {"id": user, "type": "private"}
            return {"message_id": 1, "date": 1, "chat": chat, "from": who} | extra

        async def text(value, user=USER, **kwargs):
            extra = {"text": value}
            if value.startswith("/"):
                size = len(value.split()[0])
                extra["entities"] = [{"type": "bot_command", "offset": 0, "length": size}]
            return await push({"message": message(user, **extra)}, **kwargs)

        async def photo(file_id, user=USER, **kwargs):
            sizes = [
                {"file_id": f, "file_unique_id": f, "width": w, "height": w}
                for f, w in (("small", 90), (file_id, 1280), ("middle", 320))
            ]
            return await push({"message": message(user, photo=sizes)}, **kwargs)

        async def press(data, user=USER):
            who = {"id": user, "is_bot": False, "first_name": "t"}
            query = {"id": "1", "from": who, "chat_instance": "1", "data": data}
            return await push({"callback_query": query | {"message": message(USER, text="x")}})

        yield SimpleNamespace(
            app=app, db=db, llm=llm, telegram=telegram, web=web, settings=settings,
            settle=settle, text=text, photo=photo, press=press, bot=app.state.bot.bot,
            bot_data=app.state.bot.bot_data,
        )  # fmt: skip
        await web.aclose()
    await db.close()
