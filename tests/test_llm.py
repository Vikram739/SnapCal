from io import BytesIO

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from app.llm import (
    LLM,
    FoundFoods,
    FoundItem,
    GramItem,
    LLMError,
    Review,
    clean_json,
    on_wait,
    stitch,
    wait_text,
    zoom,
)
from tests.conftest import FakeLLM

ITEM = dict(name="egg", cooking_method="", countable=True, count=1, est_grams=50, confidence=0.9)
FOUND = {"items": [ITEM]}


@pytest.fixture
def setup(make_settings):
    def make(*answers, **settings):
        fake = FakeLLM()
        fake.answers = list(answers)
        llm = LLM(make_settings(**settings), fake.http)
        llm.slept = []
        now = [0.0]

        async def sleep(seconds):
            llm.slept.append(seconds)
            now[0] += seconds

        llm._sleep, llm._clock = sleep, lambda: now[0]
        return llm, fake

    return make


def limited(seconds):
    return httpx.Response(429, headers={"retry-after": str(seconds)}, json={})


@pytest.mark.parametrize(
    "text", ['{"a": 1}', '```json\n{"a": 1}\n```', '<think>{"b": 2}</think> {"a": 1}']
)
def test_clean_json(text):
    assert clean_json(text) == '{"a": 1}'


async def test_call_settings(setup):
    llm, fake = setup(FOUND)
    assert (await llm.find_foods(b"x", 27))[0].name == "egg"
    request = fake.requests[0]
    assert request["temperature"] == 0
    assert request["response_format"] == {"type": "json_object"}
    assert "27 cm" in request["messages"][1]["content"][0]["text"]


async def test_one_repair_then_success(setup):
    llm, fake = setup("not json", FOUND)
    assert len(await llm.find_foods(b"x", None)) == 1
    assert "not valid" in fake.requests[1]["messages"][-1]["content"]


async def test_one_repair_then_failure(setup):
    llm, fake = setup("bad", "bad", FOUND)
    with pytest.raises(LLMError, match="could not be read"):
        await llm.find_foods(b"x", None)
    assert len(fake.requests) == 2


async def test_provider_json_error_counts_as_invalid(setup):
    llm, _ = setup(httpx.Response(400, json={"error": {"code": "json_validate_failed"}}), FOUND)
    assert len(await llm.find_foods(b"x", None)) == 1


@pytest.mark.parametrize(
    "failure", [limited(5), httpx.Response(503, json={}), httpx.ReadTimeout("slow")]
)
async def test_fallback_to_next_provider(setup, failure, caplog):
    caplog.set_level("INFO", "snapcal.llm")
    llm, fake = setup(failure, FOUND, providers=2)
    await llm.find_foods(b"x", None)
    assert [r["host"] for r in fake.requests] == ["p1.test", "p2.test"]
    assert "answered by p2" in caplog.text
    assert llm.slept == []


async def test_limited_provider_is_skipped_until_retry_after(setup):
    llm, fake = setup(limited(30), FOUND, FOUND, providers=2)
    await llm.find_foods(b"x", None)
    await llm.find_foods(b"x", None)
    assert [r["host"] for r in fake.requests] == ["p1.test", "p2.test", "p2.test"]


async def test_single_provider_waits_for_retry_after(setup):
    llm, _ = setup(limited(20), FOUND)
    await llm.find_foods(b"x", None)
    assert sum(llm.slept) == pytest.approx(20, abs=0.2)


async def test_long_retry_after_fails_at_once(setup):
    llm, _ = setup(limited(3600))
    with pytest.raises(LLMError, match="limit is used up"):
        await llm.find_foods(b"x", None)
    assert llm.slept == []


async def test_endless_errors_stop(setup):
    llm, fake = setup(*[httpx.Response(500, json={})] * 200)
    with pytest.raises(LLMError, match="not answering"):
        await llm.find_foods(b"x", None)
    assert len(fake.requests) <= 7  # waits double, so an outage does not eat the daily requests


async def test_picks_are_one_constrained_call(setup):
    llm, fake = setup({"item_0": 99, "item_1": 3}, {"item_0": 2, "item_1": 3})
    assert await llm.pick_foods([("egg", [(1, "a"), (2, "b")]), ("rice", [(3, "c")])]) == [2, 3]
    schema = fake.requests[0]["response_format"]["json_schema"]
    assert schema["strict"] and schema["schema"]["properties"]["item_0"]["enum"] == [1, 2]
    assert len(fake.requests) == 2  # the second one is the repair


async def test_review_needs_every_index_with_references(setup):
    entry = {"index": 0, "est_grams": 60, "confidence": 0.9}
    llm, fake = setup({"missed": [], "grams": []}, {"missed": [], "grams": [entry]})
    review = await llm.review(b"x", [FoundItem(**ITEM)], [(b"y", [("egg", 50)])])
    assert review.grams[0].est_grams == 60 and len(fake.requests) == 2


def photo(width, height):
    out = BytesIO()
    Image.new("RGB", (width, height), "red").save(out, "JPEG")
    return out.getvalue()


async def test_references_share_one_image(setup):
    """Each image costs 2048 tokens, whatever its size."""
    entry = {"index": 0, "est_grams": 60, "confidence": 0.9}
    llm, fake = setup({"missed": [], "grams": [entry]})
    past = [(photo(1280, 720), [("egg", 50)]), (photo(720, 1280), [("rice", 150)])]
    await llm.review(photo(10, 10), [FoundItem(**ITEM)], past)
    parts = fake.requests[0]["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "image_url", "image_url"]
    assert "meal 1: egg 50 g; meal 2: rice 150 g" in parts[0]["text"]
    assert Image.open(BytesIO(stitch([p for p, _ in past]))).size == (1138 + 360 + 10, 640)


async def test_every_wait_is_announced(setup):
    llm, _ = setup(limited(20), FOUND)
    heard = []

    async def listen(seconds, limited):
        heard.append((round(seconds), limited))

    token = on_wait.set(listen)
    await llm.find_foods(b"x", None)
    on_wait.reset(token)
    assert heard == [(20, True)]


async def test_token_budget_is_read_from_headers(setup):
    llm, _ = setup(FOUND)
    assert llm.can_look_twice()
    headers = {"x-ratelimit-remaining-tokens": "1000", "x-ratelimit-limit-tokens": "8000"}
    llm._note_budget(("p1", "vision"), headers)
    assert not llm.can_look_twice()
    await llm._sleep(30)  # 4000 tokens come back
    assert llm.can_look_twice()


def test_zoom_crops_wide_photos_only():
    assert Image.open(BytesIO(zoom(photo(1280, 720)))).size == (1280, 1280)
    assert zoom(photo(1280, 1140)) == photo(1280, 1140)


def test_wait_text():
    assert (wait_text(29.4), wait_text(600)) == ("29 seconds", "10 minutes")


@pytest.mark.parametrize("key", ["kcal", "calories", "protein", "fat", "carbs"])
def test_llm_can_not_return_nutrients(key):
    with pytest.raises(ValidationError):
        FoundFoods.model_validate({"items": [ITEM | {key: 1}]})
    with pytest.raises(ValidationError):
        Review.model_validate({"missed": [ITEM | {key: 1}], "grams": []})
    with pytest.raises(ValidationError):
        Review.model_validate(
            {"missed": [], "grams": [{"index": 0, "est_grams": 1, "confidence": 1, key: 1}]}
        )
    assert all(key not in shape.model_fields for shape in (FoundItem, GramItem, Review))
