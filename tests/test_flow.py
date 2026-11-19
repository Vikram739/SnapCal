"""The nine photo steps through the real webhook, pipeline, openai client and Postgres."""

import asyncio
import base64
import json

import httpx
import pytest

from app.bot import close_unanswered, resume
from app.main import create_app
from evals.run_eval import load_cases, run
from tests.conftest import STRANGER, USER, FakeEmbedder, FakeLLM, FakeTelegram

pytestmark = pytest.mark.integration


def food(name, grams, confidence=0.9, method="", count=None):
    return dict(
        name=name, cooking_method=method, countable=count is not None, count=count or 1,
        est_grams=grams, confidence=confidence,
    )  # fmt: skip


def found(*items):
    return {"items": list(items)}


def review(*grams, missed=()):
    entries = [{"index": i, "est_grams": g, "confidence": 0.9} for i, g in enumerate(grams)]
    return {"missed": list(missed), "grams": entries}


NOTHING_MISSED = review()


RICE = food("rice, white", 200, method="boiled")


def buttons(message):
    markup = message["reply_markup"]
    markup = json.loads(markup) if isinstance(markup, str) else markup
    return {b["text"]: b["callback_data"] for row in markup["inline_keyboard"] for b in row}


def photos(request):
    parts = [p for p in request["messages"][1]["content"] if p["type"] == "image_url"]
    return [
        base64.b64decode(p["image_url"]["url"].split(",")[1])[2:].decode(errors="ignore")
        for p in parts
    ]


async def test_full_flow(world):
    await world.text("/target 2000")
    await world.text("/plate 27")
    world.llm.answers = [
        found(food("fried egg", 70, count=2), food("rice, white", 200, 0.5, "boiled")),
        NOTHING_MISSED,
        {"item_0": 1},
    ]
    assert (await world.photo("photo-1")).status_code == 200

    # Steps 2 and 3: largest size, plate size in the prompt, one vision call.
    first = world.llm.requests[0]
    assert first["model"] == "vision" and photos(first) == ["photo-1"]
    assert "27 cm" in first["messages"][1]["content"][0]["text"]
    # Step 6 for the egg: weak similarity, so the text model picks an id and sees no numbers.
    pick = world.llm.requests[2]
    assert pick["model"] == "text"
    options = pick["response_format"]["json_schema"]["schema"]["properties"]
    assert list(options) == ["item_0"] and len(options["item_0"]["enum"]) == 5
    assert "196" not in json.dumps(pick)
    # Step 5: low confidence asks, and nothing counts yet.
    # First what was found, then the question.
    assert world.telegram.sent[-2]["text"] == (
        "I found:\n- fried egg: about 92 g\n- rice, white: about 200 g\n"
        "I need to check 2 things with you."
    )
    question = world.telegram.sent[-1]
    assert "reply_parameters" in question
    options = buttons(question)
    assert list(options) == ["150 g", "200 g", "250 g", "Type grams", "Skip, use your best guesses"]
    assert question["text"] == (
        "How many grams of rice, white? My best guess is 200 g.\n2 questions left for this meal."
    )
    await world.text("/today")
    assert "Today: 0 kcal" in world.telegram.sent[-1]["text"]

    await world.press(options["150 g"])
    await world.press(buttons(world.telegram.sent[-1])["None"])  # the egg was fried
    # Egg: 2 * 46 g USDA portion, not the 70 g from the model. Rice: strong match, no LLM call.
    assert len(world.llm.requests) == 3
    assert await world.db.fetchval("SELECT count(*) FROM photo_jobs") == 0
    assert world.telegram.sent[-1]["text"] == (
        "fried egg: 92 g, 180 kcal, 13 g protein\n"
        "rice, white: 150 g, 195 kcal, 4 g protein\n\n"
        "Meal: 375 kcal, 17 g protein\n"
        "Today: 375 kcal, 17 g protein\n"
        "Remaining: 1625 kcal"
    )
    # Step 8
    meal = await world.db.fetchrow("SELECT * FROM meals")
    assert (meal["file_id"], meal["status"], meal["confirmed"]) == ("photo-1", "done", False)
    assert meal["embedding"] is not None
    rows = await world.db.fetch("SELECT * FROM meal_items ORDER BY id")
    assert [(r["fdc_id"], r["grams"], r["user_confirmed"]) for r in rows] == [
        (1, 92, False),
        (3, 150, True),
    ]
    assert rows[0]["kcal"] == pytest.approx(180.32) and rows[1]["carbs"] == pytest.approx(42.3)
    # Step 9, and a second press of the old button changes nothing.
    reply = world.telegram.sent[-1]
    await world.press(options["250 g"])
    assert "already answered" in world.telegram.sent[-1]["text"]
    assert await world.db.fetchval("SELECT max(grams) FROM meal_items") == 150
    await world.press(buttons(reply)["Confirm"])
    assert await world.db.fetchval("SELECT confirmed FROM meals")


async def test_grilled_chicken_breast_gets_a_plain_cooked_entry(world):
    world.llm.answers = [
        found(food("chicken breast", 150, method="grilled")),
        NOTHING_MISSED,
        {"item_0": 171477},
    ]
    await world.photo("p")
    prompt = world.llm.requests[2]["messages"][1]["content"]
    ids = [int(line.split(":")[0]) for line in prompt.split("Candidates:\n")[1].splitlines()]
    assert 171477 in ids[:2]  # plain, cooked and roasted: near the top of what the LLM may pick
    assert 5062 not in ids[: ids.index(171477)]  # the raw entry never comes first
    assert "chicken breast: 150 g, 248 kcal, 47 g protein" in world.telegram.sent[-1]["text"]


def auto_review(request):
    """Answer with 111 g per listed item, but only when references were sent."""
    count = request["messages"][1]["content"][0]["text"].count(", count ")
    return review(*[111] * count) if len(photos(request)) > 1 else NOTHING_MISSED


async def test_only_top_two_similar_confirmed_meals_are_references(world, monkeypatch):
    monkeypatch.setattr("app.llm.stitch", lambda past: b"\xff\xd8" + b"+".join(p[2:] for p in past))
    cheese = food("cheese, cheddar", 30)
    for name, item in [("rice-a", RICE), ("rice-b", RICE), ("cheese", cheese), ("open", RICE)]:
        world.llm.answers = [found(item), auto_review]
        await world.photo(name)
        if name != "open":
            await world.press(buttons(world.telegram.sent[-1])["Confirm"])
        if name == "cheese":  # rice meals are not similar, so they are not sent
            assert photos(world.llm.requests[-1]) == ["cheese"]
    world.llm.requests.clear()
    world.llm.answers = [found(RICE), review(170)]
    await world.photo("now")
    second = world.llm.requests[1]
    assert photos(second)[0] == "now" and len(photos(second)) == 2
    assert sorted(photos(second)[1].replace("\xff\xd8", "").split("+")) == ["rice-a", "rice-b"]
    assert "rice, white 200 g" in json.dumps(second)
    assert "rice, white: 170 g, 221 kcal" in world.telegram.sent[-1]["text"]


async def test_second_look_adds_missed_foods_once(world):
    extra = [food("bananas, raw", 100), food("white rice", 50)]
    world.llm.answers = [found(RICE), review(missed=extra)]
    await world.photo("p")
    text = world.telegram.sent[-1]["text"]
    assert "bananas, raw: 100 g, 89 kcal" in text and text.count("rice") == 1


async def test_second_look_is_skipped_when_tokens_are_short(world):
    llm = world.app.state.pipeline.llm
    llm._budget[("p1", "vision")] = (1000.0, 8000.0, llm._clock())
    world.llm.answers = [found(RICE)]
    await world.photo("p")
    assert len(world.llm.requests) == 1
    assert "Meal: 260 kcal" in world.telegram.sent[-1]["text"]


async def test_usda_name_is_used_for_the_search(world):
    item = food("ande ki bhurji", 100) | {"usda_name": "egg, whole, cooked, scrambled"}
    world.llm.answers = [found(item), NOTHING_MISSED]
    await world.photo("p")
    assert "ande ki bhurji: 100 g, 149 kcal" in world.telegram.sent[-1]["text"]


async def test_wait_is_announced_and_limit_is_enforced(world, monkeypatch):
    llm = world.app.state.pipeline.llm
    real = asyncio.sleep
    monkeypatch.setattr(llm, "_sleep", lambda seconds: real(0))
    monkeypatch.setattr(llm, "_clock", iter(range(0, 10_000, 5)).__next__)
    limited = httpx.Response(429, headers={"retry-after": "29"}, json={})
    world.llm.answers = [limited, found(RICE), NOTHING_MISSED]
    await world.photo("p")
    texts = [m["text"] for m in world.telegram.sent]
    assert any(t.startswith("The free AI limit for this minute is used up") for t in texts)
    assert "Meal: 260 kcal" in texts[-1]


async def test_time_limit_then_try_again(world, monkeypatch):
    pipeline = world.app.state.pipeline
    real = pipeline.handle_photo

    async def stuck(*args):
        await asyncio.sleep(60)

    monkeypatch.setattr(pipeline, "handle_photo", stuck)
    world.bot_data["photo_seconds"] = 0.05
    await world.photo("p")
    assert "It took longer than" in world.telegram.sent[-1]["text"]
    retry = buttons(world.telegram.sent[-1])["Try again"]
    monkeypatch.setattr(pipeline, "handle_photo", real)
    world.bot_data["photo_seconds"] = 60
    world.llm.answers = [found(RICE), NOTHING_MISSED]
    await world.press(retry)
    assert "Meal: 260 kcal" in world.telegram.sent[-1]["text"]
    await world.press(retry)
    assert "already in work or finished" in world.telegram.sent[-1]["text"]
    assert await world.db.fetchval("SELECT count(*) FROM meals") == 1


async def test_interrupted_photo_goes_on_after_a_restart(world):
    await world.text("/today")
    insert = "INSERT INTO photo_jobs (user_id, file_id, message_id, status, attempts) VALUES "
    await world.db.execute(insert + "(111, 'p', 7, 'running', 1)")
    world.llm.answers = [found(RICE), NOTHING_MISSED]
    await resume(world.bot, world.bot_data)
    await world.settle()
    assert "Meal: 260 kcal" in world.telegram.sent[-1]["text"]
    assert await world.db.fetchval("SELECT count(*) FROM photo_jobs") == 0
    await world.db.execute(insert + "(111, 'p', 7, 'running', 2)")  # no endless restarts
    await resume(world.bot, world.bot_data)
    await world.settle()
    assert "stopped twice" in world.telegram.sent[-1]["text"]
    assert "Try again" in buttons(world.telegram.sent[-1])


UNSURE = food("rice, white", 200, 0.2, "boiled")


async def test_question_buttons_survive_a_restart(world, database_url):
    world.llm.answers = [found(UNSURE), NOTHING_MISSED]
    await world.photo("p")
    question = buttons(world.telegram.sent[-1])
    telegram = FakeTelegram()
    app = create_app(world.settings, FakeEmbedder(), FakeLLM().http, telegram)
    async with app.router.lifespan_context(app):  # a second process with empty memory
        assert telegram.sent == []  # the question is not repeated
        data = app.state.bot.bot_data
        assert len(data["watchers"]) == 1
        outcome = await app.state.pipeline.set_grams(
            USER, int(question["150 g"].split(":")[1]), 150, from_button=True
        )
    assert "rice, white: 150 g, 195 kcal" in outcome.text


async def test_no_answer_ends_with_a_result(world):
    world.llm.answers = [found(UNSURE), NOTHING_MISSED]
    await world.photo("p")
    meal = await world.db.fetchval("SELECT id FROM meals")
    for task in list(world.bot_data["watchers"]):
        task.cancel()
    world.bot_data["deadlines"][meal] = 0
    await close_unanswered(world.bot, world.bot_data, USER, meal)
    assert "used my best guesses" in world.telegram.sent[-2]["text"]
    assert "Meal: 260 kcal" in world.telegram.sent[-1]["text"]


async def test_skip_button_uses_the_guesses(world):
    world.llm.answers = [found(UNSURE, food("bananas, raw", 100, 0.2)), NOTHING_MISSED]
    await world.photo("p")
    await world.press(buttons(world.telegram.sent[-1])["Skip, use your best guesses"])
    assert "Meal: 349 kcal" in world.telegram.sent[-1]["text"]


async def test_maybe_delivered_question_is_not_sent_twice(world):
    """The real case: Telegram got the question, then the Mac slept and the answer was lost."""
    world.llm.answers = [found(UNSURE), NOTHING_MISSED]
    real = world.telegram.do_request

    async def drop_after_question(url, method, request_data=None, **kwargs):
        text = (request_data.parameters if request_data else {}).get("text", "")
        if text.startswith("How many grams") and not world.telegram.cause_used:
            world.telegram.cause_used = True
            world.telegram.cause = httpx.ReadTimeout("connection lost")
            world.telegram.timeouts = 1
        return await real(url, method, request_data, **kwargs)

    world.telegram.cause_used = False
    world.telegram.do_request = drop_after_question
    await world.photo("p")
    texts = [m["text"] for m in world.telegram.sent]
    assert sum(t.startswith("How many grams") for t in texts) == 1
    assert "connection to Telegram dropped" in texts[-1]
    await world.press(buttons(world.telegram.sent[-1])["Show it"])
    assert "150 g" in buttons(world.telegram.sent[-1])


async def test_vague_name_asks_for_the_food(world):
    dressing = food("dressing", 20) | {"usda_name": "ranch dressing"}
    world.llm.answers = [found(RICE, dressing), NOTHING_MISSED, {"item_0": 9001}]
    await world.photo("p")
    assert "- dressing: about 20 g" in world.telegram.sent[-2]["text"]
    assert world.telegram.sent[-1]["text"].startswith("Which dressing is it?")
    options = buttons(world.telegram.sent[-1])
    foods = [label for label, data in options.items() if data.startswith("pick:")]
    assert len(foods) == 3 and foods[0] == "Salad dressing, ranch (430 kcal/100 g)"
    await world.press(options["Salad dressing, italian (240 kcal/100 g)"])
    assert "Salad dressing, italian: 20 g, 48 kcal" in world.telegram.sent[-1]["text"]
    assert "Meal: 308 kcal" in world.telegram.sent[-1]["text"]


async def test_options_never_look_the_same(world):
    await world.db.execute(
        "INSERT INTO foods SELECT 9003, description, kcal, protein, fat, carbs, embedding "
        "FROM foods WHERE fdc_id = 9001"
    )
    world.llm.answers = [found(food("dressing", 20)), NOTHING_MISSED, {"item_0": 9003}]
    await world.photo("p")
    labels = [k for k, v in buttons(world.telegram.sent[-1]).items() if v.startswith("pick:")]
    assert len(labels) == len(set(labels)) and "Salad dressing, ranch (430 kcal/100 g)" in labels


async def test_wrong_name_is_replaced_not_counted_twice(world):
    """The real case: plantain listed as tofu, then plantain added as a missed food."""
    plantain = food("bananas, raw", 90)
    answer = review(missed=[plantain]) | {"wrong": [{"index": 1, "item": plantain}]}
    world.llm.answers = [found(RICE, food("cheddar cheese", 80)), answer]
    await world.photo("p")
    text = world.telegram.sent[-1]["text"]
    assert "cheddar" not in text and text.count("bananas") == 1
    assert "Meal: 340 kcal" in text


async def test_vague_name_can_be_typed(world):
    world.llm.answers = [
        found(food("sauce", 20) | {"usda_name": "ranch dressing"}),
        NOTHING_MISSED,
        {"item_0": 9001},
    ]
    await world.photo("p")
    await world.text("cheddar")
    await world.press(buttons(world.telegram.sent[-1])["Cheese, cheddar (403 kcal/100 g)"])
    assert "Cheese, cheddar: 20 g, 81 kcal" in world.telegram.sent[-1]["text"]


async def test_second_photo_of_the_same_plate_is_pointed_out(world):
    world.llm.answers = [found(RICE), NOTHING_MISSED] * 2
    await world.photo("a")
    assert "same meal" not in world.telegram.sent[-1]["text"]
    await world.photo("b")
    assert "looks like the same meal" in world.telegram.sent[-1]["text"]


async def test_help_shows_the_current_target(world):
    await world.text("/start")
    assert "now not set" in world.telegram.sent[-1]["text"]
    await world.text("/target 1800")
    await world.text("/start")
    text = world.telegram.sent[-1]["text"]
    assert "(now 1800 kcal)" in text and "2000" not in text


async def test_second_photo_is_queued_until_the_first_is_finished(world):
    world.llm.answers = [found(UNSURE), NOTHING_MISSED]
    await asyncio.gather(world.photo("a"), world.photo("b"))
    texts = [m["text"] for m in world.telegram.sent]
    assert sum(t.startswith("Looking at your meal") for t in texts) == 1
    assert sum("is queued" in t for t in texts) == 1
    first = photos(world.llm.requests[0])[0]
    assert len(world.llm.requests) == 2  # the second photo waits for the open question
    await world.photo("c")
    assert "answer the open question" in world.telegram.sent[-1]["text"]

    question = next(m for m in world.telegram.sent if m["text"].startswith("How many grams"))
    world.llm.answers = [found(RICE), NOTHING_MISSED] * 2
    await world.press(buttons(question)["200 g"])
    order = [photos(r)[0] for r in world.llm.requests[::2]]
    assert order == [first, "b" if first == "a" else "a", "c"]
    assert await world.db.fetchval("SELECT count(*) FROM meals WHERE status = 'done'") == 3
    assert await world.db.fetchval("SELECT count(*) FROM photo_jobs") == 0


async def test_errors_say_what_failed(world, monkeypatch):
    pipeline = world.app.state.pipeline

    async def bug(*args):
        raise RuntimeError("secret detail")

    async def no_database(*args):
        raise OSError("secret host")

    monkeypatch.setattr(pipeline, "handle_photo", bug)
    await world.photo("p")
    assert (
        "I could not finish this photo. I hit a bug (RuntimeError)"
        in world.telegram.sent[-1]["text"]
    )
    monkeypatch.setattr(pipeline, "today", no_database)
    await world.text("/today")
    assert world.telegram.sent[-1]["text"] == (
        "I could not handle that message. My database did not answer. Please try it again."
    )
    monkeypatch.setattr(pipeline, "claim_job", no_database)
    await world.photo("p")
    assert "stay in the queue" in world.telegram.sent[-1]["text"]
    monkeypatch.setattr(pipeline, "is_new_update", no_database)
    await world.text("/today")
    assert "could not read your message" in world.telegram.sent[-1]["text"]
    sent = json.dumps(world.telegram.sent)
    assert "secret" not in sent and "Something went wrong" not in sent


async def test_number_answers_the_question_without_a_button(world):
    items = [food("rice, white", 200, 0.2, "boiled"), food("bananas, raw", 90, 0.2)]
    world.llm.answers = [found(*items), NOTHING_MISSED]
    await world.photo("p")
    assert "2 questions left" in world.telegram.sent[-1]["text"]
    await world.text("100")
    assert "bananas, raw" in world.telegram.sent[-1]["text"]
    await world.text("100")
    assert "Meal: 219 kcal" in world.telegram.sent[-1]["text"]


async def test_type_grams_and_bad_input(world):
    world.llm.answers = [found(food("rice, white", 200, 0.2, "boiled")), NOTHING_MISSED]
    await world.photo("p")
    await world.press(buttons(world.telegram.sent[-1])["Type grams"])
    await world.text("lots")
    assert "number" in world.telegram.sent[-1]["text"]
    await world.text("100 g")
    assert "rice, white: 100 g, 130 kcal" in world.telegram.sent[-1]["text"]


async def test_late_button_still_works(world):
    """After a cold start Telegram can refuse the button acknowledgement."""
    world.llm.answers = [found(food("rice, white", 200, 0.2, "boiled")), NOTHING_MISSED]
    await world.photo("p")
    world.telegram.refuse = {"answerCallbackQuery", "editMessageReplyMarkup"}
    await world.press(buttons(world.telegram.sent[-1])["150 g"])
    assert "rice, white: 150 g, 195 kcal" in world.telegram.sent[-1]["text"]


async def test_failed_sends_are_repeated(world):
    world.llm.answers = [found(food("rice, white", 200, 0.2, "boiled")), NOTHING_MISSED]
    world.telegram.timeouts = 2
    await world.photo("p")
    assert "150 g" in buttons(world.telegram.sent[-1])


async def test_edit_grams_and_food(world):
    world.llm.answers = [found(RICE), NOTHING_MISSED]
    await world.photo("p")
    reply = buttons(world.telegram.sent[-1])
    await world.press(reply["Confirm"])
    await world.press(reply["Edit"])
    item = buttons(world.telegram.sent[-1])["rice, white, 200 g"]
    await world.press(item)
    change = buttons(world.telegram.sent[-1])
    await world.press(change["Change grams"])
    await world.text("300")
    assert "Meal: 390 kcal" in world.telegram.sent[-1]["text"]
    assert not await world.db.fetchval("SELECT confirmed FROM meals")

    await world.press(change["Change food"])
    await world.press(buttons(world.telegram.sent[-1])["Type another name"])
    await world.text("cheddar")
    await world.press(buttons(world.telegram.sent[-1])["Cheese, cheddar (403 kcal/100 g)"])
    assert "Cheese, cheddar: 300 g, 1209 kcal" in world.telegram.sent[-1]["text"]
    assert "Today: 1209 kcal" in world.telegram.sent[-1]["text"]
    assert len(world.llm.requests) == 2  # edits never call the LLM


async def test_duplicate_update_and_text_make_no_llm_call(world):
    world.llm.answers = [found(RICE), NOTHING_MISSED]
    await world.photo("p", update_id=5000)
    await world.photo("p", update_id=5000)
    await world.text("hello")
    assert len(world.llm.requests) == 2
    assert await world.db.fetchval("SELECT count(*) FROM meals") == 1
    assert "/target" in world.telegram.sent[-1]["text"]


async def test_webhook_answers_before_the_work_is_done(world, monkeypatch):
    release = asyncio.Event()

    async def slow(*args):
        await release.wait()

    monkeypatch.setattr(world.app.state.pipeline, "handle_photo", slow)
    who = {"id": USER, "is_bot": False, "first_name": "t"}
    size = {"file_id": "p", "file_unique_id": "p", "width": 1, "height": 1}
    message = {"message_id": 1, "date": 1, "from": who, "photo": [size]}
    message["chat"] = {"id": USER, "type": "private"}
    response = await asyncio.wait_for(
        world.web.post(
            "/telegram/webhook",
            json={"update_id": 1, "message": message},
            headers={"X-Telegram-Bot-Api-Secret-Token": world.settings.webhook_token},
        ),
        timeout=2,
    )
    assert response.status_code == 200
    release.set()
    await world.settle()


async def test_security(world):
    assert (await world.text("/today", token="wrong")).status_code == 403
    await world.photo("p", user=STRANGER)
    assert world.telegram.sent == [] and world.llm.requests == []
    assert await world.db.fetchval("SELECT count(*) FROM processed_updates") == 0
    name, data = next(c for c in world.telegram.calls if c[0] == "setWebhook")
    assert data["url"] == "https://snapcal.test/telegram/webhook"
    assert data["secret_token"] == world.settings.webhook_token
    pipeline = world.app.state.pipeline
    world.llm.answers = [found(RICE), NOTHING_MISSED]
    await world.photo("p")
    item = await world.db.fetchval("SELECT id FROM meal_items")
    meal = await world.db.fetchval("SELECT id FROM meals")
    assert await pipeline.set_grams(STRANGER, item, 1) is None
    assert await pipeline.set_food(STRANGER, item, 1) is None
    assert not await pipeline.confirm(STRANGER, meal)


async def test_day_boundary_undo_and_validation(world):
    world.llm.answers = [found(RICE), NOTHING_MISSED] * 2
    await world.photo("old")
    await world.db.execute("UPDATE meals SET created_at = now() - interval '26 hours'")
    await world.photo("new")
    assert "Today: 260 kcal" in world.telegram.sent[-1]["text"]
    assert "send /target" in world.telegram.sent[-1]["text"]
    await world.text("/undo")
    assert await world.db.fetchval("SELECT file_id FROM meals") == "old"
    await world.text("/undo")
    await world.text("/undo")
    assert "no meal" in world.telegram.sent[-1]["text"]
    await world.text("/target -5")
    await world.text("/plate 900")
    assert await world.db.fetchval("SELECT daily_target_kcal FROM users") is None


async def test_llm_failure_is_graceful(world):
    world.llm.answers = ["bad", "bad"]
    await world.photo("p")
    assert "could not be read" in world.telegram.sent[-1]["text"]
    world.llm.answers = [found()]
    await world.photo("p")
    assert "could not find any food" in world.telegram.sent[-1]["text"]
    world.llm.answers = [found(food("egg", 50)), NOTHING_MISSED, "bad", "bad"]  # step 6 fails
    await world.photo("p")
    assert await world.db.fetchval("SELECT count(*) FROM meals") == 0


async def test_health(world):
    assert (await world.web.get("/health")).json()["status"] == "ok"


async def test_eval_runs_steps_3_to_7(world):
    world.llm.answers = [
        found(food("bananas, raw", 100, count=1)), NOTHING_MISSED,
        found(food("fried egg", 70, count=2)), NOTHING_MISSED, {"item_0": 1},
    ]  # fmt: skip
    report = await run(world.app.state.pipeline, load_cases())
    assert report["items"] == 2 and report["missed"] == 0 and report["extra"] == 0
    assert report["grams_mae"] == pytest.approx(9)  # the banana has no USDA piece here
    assert report["kcal_mae"] < 9
    assert await world.db.fetchval("SELECT count(*) FROM meals WHERE user_id = $1", USER) == 0


PLANTAIN = food("plantains, green, fried", 80, method="fried")
YELLOW_RICE = food("rice, white", 200, method="boiled") | {"name": "yellow rice"}


async def ask_fat(world, *items):
    """Send a photo and return the oil question."""
    world.llm.answers = [found(*items), NOTHING_MISSED, {"item_0": 3}]
    await world.photo("p")
    return world.telegram.sent[-1]


async def test_oil_is_its_own_line(world):
    question = await ask_fat(world, YELLOW_RICE)
    assert world.telegram.sent[-2]["text"].startswith("I found:\n- yellow rice: about 200 g")
    assert question["text"].startswith("Oil, ghee or butter on your plate?")
    names = ["None", "1 tsp", "2 tsp", "1 tbsp", "2 tbsp", "Type amount"]
    assert list(buttons(question)) == names
    await world.text("/today")
    assert "Today: 0 kcal" in world.telegram.sent[-1]["text"]
    await world.press(buttons(question)["2 tbsp"])
    kinds = buttons(world.telegram.sent[-1])
    assert list(kinds) == ["Oil", "Ghee", "Butter"]
    await world.press(kinds["Oil"])
    text = world.telegram.sent[-1]["text"]
    assert "oil: 2 tbsp (27 g), 239 kcal\n" in text and "Meal: 499 kcal" in text
    # Old buttons do not add it a second time.
    await world.press(kinds["Oil"])
    await world.press(buttons(question)["2 tbsp"])
    assert "already answered" in world.telegram.sent[-1]["text"]
    assert await world.db.fetchval("SELECT count(*) FROM meal_items") == 2


@pytest.mark.parametrize(
    ("kind", "line"),
    [("Ghee", "ghee: 1 tsp (4 g), 38 kcal"), ("Butter", "butter: 1 tsp (5 g), 34 kcal")],
)
async def test_teaspoon_of_ghee_and_butter(world, kind, line):
    question = await ask_fat(world, YELLOW_RICE)
    await world.press(buttons(question)["1 tsp"])
    await world.press(buttons(world.telegram.sent[-1])[kind])
    assert line in world.telegram.sent[-1]["text"]


async def test_last_oil_answer_comes_first(world):
    await ask_fat(world, YELLOW_RICE)
    await world.press(buttons(world.telegram.sent[-1])["Type amount"])
    await world.text("3")  # spoons or grams?
    assert "with its unit" in world.telegram.sent[-1]["text"]
    await world.text("1.5 tbsp")
    await world.text("Ghee")
    assert "ghee: 1.5 tbsp (19 g), 173 kcal" in world.telegram.sent[-1]["text"]

    again = buttons(await ask_fat(world, YELLOW_RICE))
    assert list(again)[:3] == ["1.5 tbsp", "None", "1 tsp"]
    await world.press(again["1.5 tbsp"])
    assert next(iter(buttons(world.telegram.sent[-1]))) == "Ghee"
    await world.press(buttons(world.telegram.sent[-1])["Butter"])

    last = buttons(await ask_fat(world, YELLOW_RICE))
    await world.press(last["2 tsp"])
    assert list(buttons(world.telegram.sent[-1])) == ["Butter", "Oil", "Ghee"]
    await world.press(buttons(world.telegram.sent[-1])["Butter"])
    assert next(iter(buttons(await ask_fat(world, YELLOW_RICE)))) == "2 tsp"


async def test_food_with_fat_in_usda_is_left_out_of_the_question(world):
    question = await ask_fat(world, PLANTAIN, YELLOW_RICE, food("bananas, raw", 50, method="raw"))
    assert question["text"] == (
        "Oil, ghee or butter on your plate?\n"
        "Count only what went into: yellow rice.\n"
        "Do not count it for: plantains, green, fried. The fat is already included."
    )


async def test_no_oil_question_without_need(world):
    for items in ([RICE], [PLANTAIN], [PLANTAIN, food("bananas, raw", 50, method="raw")]):
        world.llm.answers = [found(*items), NOTHING_MISSED]
        await world.photo("p")
        assert "Meal: " in world.telegram.sent[-1]["text"]


async def test_oil_question_survives_a_restart_and_times_out(world):
    await ask_fat(world, YELLOW_RICE)
    meal = await world.db.fetchval("SELECT id FROM meals")
    for task in list(world.bot_data["watchers"]):
        task.cancel()
    await asyncio.sleep(0)
    world.bot_data["deadlines"].clear()
    await resume(world.bot, world.bot_data)
    assert meal in world.bot_data["deadlines"]
    await world.press(f"fat:{meal}:1")
    await world.press(f"show:{meal}")
    assert world.telegram.sent[-1]["text"] == "Which one is it?"
    world.bot_data["deadlines"][meal] = 0
    await close_unanswered(world.bot, world.bot_data, USER, meal)
    text = world.telegram.sent[-1]["text"]
    assert "Meal: 260 kcal" in text and "Cooking fat is not counted" in text


async def test_strangers_meal_gets_no_oil(world):
    await ask_fat(world, YELLOW_RICE)
    meal = await world.db.fetchval("SELECT id FROM meals")
    pipeline = world.app.state.pipeline
    assert await pipeline.answer_fat(STRANGER, meal, "amount", "2 tbsp") is None
    assert await pipeline.fat_options(STRANGER, meal) == ()
    assert await pipeline.add_item(STRANGER, meal, "rice 100 g") is None


async def open_add_item(world):
    world.llm.answers = [found(RICE), NOTHING_MISSED]
    await world.photo("p")
    reply = buttons(world.telegram.sent[-1])
    await world.press(reply["Confirm"])
    await world.press(reply["Edit"])
    edit = world.telegram.sent[-1]
    await world.press(buttons(edit)["Add item"])
    assert world.telegram.sent[-1]["text"].startswith("Send the food and the amount")


@pytest.mark.parametrize(
    ("typed", "line", "total"),
    [
        ("oil 2 tbsp", "oil: 2 tbsp (27 g), 239 kcal", 499),
        ("cheese, cheddar 50 g", "cheese, cheddar: 50 g, 202 kcal, 11 g protein", 462),
        ("1 cup rice, white, boiled", "rice, white, boiled: 1 cup (158 g), 205 kcal", 465),
    ],
)
async def test_add_item(world, typed, line, total):
    await open_add_item(world)
    await world.text(typed)
    text = world.telegram.sent[-1]["text"]
    assert line in text and f"Meal: {total} kcal" in text and f"Today: {total} kcal" in text
    assert not await world.db.fetchval("SELECT confirmed FROM meals")
    await world.text("hello")  # done: text is help again
    assert world.telegram.sent[-1]["text"].startswith("Send me a photo")


async def test_add_item_uses_the_text_model_and_explains_bad_input(world):
    await open_add_item(world)
    await world.text("fried egg")
    assert "a food and an amount" in world.telegram.sent[-1]["text"]
    world.llm.answers = [{"item_0": 1}]
    await world.text("1 tbsp fried egg")
    assert "USDA has no weight for 1 tbsp of fried egg" in world.telegram.sent[-1]["text"]
    world.llm.answers = [{"item_0": 1}]
    await world.text("2 fried eggs")
    assert "fried eggs: 2 (92 g), 180 kcal, 13 g protein" in world.telegram.sent[-1]["text"]


async def test_vague_added_item_asks_which_food(world):
    await open_add_item(world)
    world.llm.answers = [{"item_0": 9001}]
    await world.text("dressing 20 g")
    assert world.telegram.sent[-1]["text"].startswith("Which dressing is it?")
    await world.press(buttons(world.telegram.sent[-1])["Salad dressing, italian (240 kcal/100 g)"])
    assert "Salad dressing, italian: 20 g, 48 kcal" in world.telegram.sent[-1]["text"]
    assert "Meal: 308 kcal" in world.telegram.sent[-1]["text"]


async def test_changed_grams_replace_the_spoons(world):
    await open_add_item(world)
    await world.text("oil 2 tbsp")
    await world.press(buttons(world.telegram.sent[-1])["Edit"])
    await world.press(buttons(world.telegram.sent[-1])["oil, 27 g"])
    await world.press(buttons(world.telegram.sent[-1])["Change grams"])
    await world.text("10")
    assert "oil: 10 g, 88 kcal" in world.telegram.sent[-1]["text"]
