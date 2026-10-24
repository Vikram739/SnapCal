"""LLM access: provider fallback chain, validated JSON output and one repair retry."""

import asyncio
import base64
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from io import BytesIO
from typing import Literal

import httpx
import openai
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, RootModel

from app.config import Provider, Settings
from app.prompts import (
    FIND_FOODS,
    GRAMS_WITH_REFERENCES,
    GRAMS_WITHOUT_REFERENCES,
    PICK_FOODS,
    REPAIR,
    REVIEW,
    plate_hint,
)

log = logging.getLogger("snapcal.llm")
DEFAULT_RETRY_SECONDS = 2.0
SECOND_LOOK_TOKENS = 3200  # one image (2048), the prompt and a short answer
# Called before every wait with the seconds and whether it is a rate limit (not an outage).
on_wait: ContextVar[Callable[[float, bool], Awaitable[None]] | None] = ContextVar(
    "on_wait", default=None
)


class LLMError(Exception):
    """The message is safe to show to the user."""


class Output(BaseModel):
    # Extra keys are rejected, so nutrient numbers can never enter through an LLM answer.
    model_config = ConfigDict(extra="forbid")


class FoundItem(Output):
    name: str = Field(min_length=1, max_length=80)
    usda_name: str = Field(default="", max_length=80)
    cooking_method: str = Field(default="", max_length=40)
    countable: bool
    count: int = Field(ge=1, le=100)
    est_grams: float = Field(gt=0, le=5000)
    confidence: float = Field(ge=0, le=1)


class FoundFoods(Output):
    seen: list[str] = Field(default=[], max_length=40)  # a scan of the photo, makes lists complete
    items: list[FoundItem] = Field(max_length=25)


class GramItem(Output):
    index: int
    est_grams: float = Field(gt=0, le=5000)
    confidence: float = Field(ge=0, le=1)


class Correction(Output):
    index: int
    item: FoundItem


class Review(Output):
    seen: list[str] = Field(default=[], max_length=40)
    wrong: list[Correction] = Field(default=[], max_length=15)
    missed: list[FoundItem] = Field(max_length=15)
    grams: list[GramItem]


class FoodPicks(RootModel[dict[str, int]]):
    """item_N -> fdc_id. The exact keys and ids are checked against the candidates."""


def clean_json(text: str) -> str:
    """Drop reasoning tags and code fences around a JSON object."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else text


def image_part(photo: bytes) -> dict:
    mime = "image/png" if photo.startswith(b"\x89PNG") else "image/jpeg"
    data = base64.b64encode(photo).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def stitch(photos: list[bytes]) -> bytes:
    """Put photos side by side: the rate limit counts images, not pixels."""
    images = [Image.open(BytesIO(p)).convert("RGB") for p in photos]
    images = [i.resize((max(1, round(i.width * 640 / i.height)), 640)) for i in images]
    sheet = Image.new("RGB", (sum(i.width for i in images) + 10 * (len(images) - 1), 640), "white")
    left = 0
    for image in images:
        sheet.paste(image, (left, 0))
        left += image.width + 10
    out = BytesIO()
    sheet.save(out, "JPEG", quality=85)
    return out.getvalue()


def zoom(photo: bytes) -> bytes:
    """Center square of a wide or tall photo, so the plate fills the view of the second look."""
    try:
        image = Image.open(BytesIO(photo)).convert("RGB")
    except OSError:  # not readable here: let the provider decide
        return photo
    side = min(image.size)
    if max(image.size) < side * 1.2:
        return photo
    left, top = (image.width - side) // 2, (image.height - side) // 2
    out = BytesIO()
    image.crop((left, top, left + side, top + side)).resize((1280, 1280)).save(
        out, "JPEG", quality=85
    )
    return out.getvalue()


def wait_text(seconds: float) -> str:
    if seconds < 90:
        return f"{max(round(seconds), 1)} seconds"
    return f"{round(seconds / 60)} minutes"


def retry_after(error: Exception, default: float) -> float:
    response = getattr(error, "response", None)
    try:
        return max(float(response.headers["retry-after"]), 0.0)
    except (AttributeError, KeyError, ValueError):
        return default


class LLM:
    def __init__(self, settings: Settings, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._chain: list[tuple[Provider, openai.AsyncOpenAI]] = []
        for provider in settings.providers:
            key = os.environ.get(provider.api_key_env)
            if not key:
                log.warning(
                    "provider %s skipped: %s is not set", provider.name, provider.api_key_env
                )
                continue
            client = openai.AsyncOpenAI(
                api_key=key,
                base_url=provider.base_url,
                timeout=settings.llm_timeout_seconds,
                max_retries=0,
                http_client=http_client,
            )
            self._chain.append((provider, client))
        self._budget: dict[tuple[str, str], tuple[float, float, float]] = {}
        self._blocked_until: dict[tuple[str, str], float] = {}
        self._sleep = asyncio.sleep
        self._clock = time.monotonic

    def _note_budget(self, slot: tuple[str, str], headers) -> None:
        try:
            left = float(headers["x-ratelimit-remaining-tokens"])
            size = float(headers["x-ratelimit-limit-tokens"])
        except (KeyError, ValueError):
            return
        self._budget[slot] = (left, size, self._clock())

    def can_look_twice(self) -> bool:
        """True when a second look fits into this minute's tokens, so it causes no wait."""
        for provider, _ in self._chain:
            slot = (provider.name, provider.vision_model)
            if slot not in self._budget:
                return True
            left, size, noted = self._budget[slot]
            if left + size * (self._clock() - noted) / 60 >= SECOND_LOOK_TOKENS:
                return True
        return False

    async def close(self) -> None:
        for _, client in self._chain:
            await client.close()

    async def _ask(self, kind: Literal["vision", "text"], messages: list, fmt: dict) -> str:
        """Try each provider in order. If all are limited, wait for the first one to free up."""
        if not self._chain:
            raise LLMError("No AI provider is configured.")
        deadline = self._clock() + self._settings.llm_max_wait_seconds
        backoff, limited = DEFAULT_RETRY_SECONDS, False
        while True:
            for provider, client in self._chain:
                model = provider.vision_model if kind == "vision" else provider.text_model
                extra = provider.vision_extra if kind == "vision" else provider.text_extra
                slot = (provider.name, model)
                if self._blocked_until.get(slot, 0) > self._clock():
                    continue
                try:
                    response = await client.chat.completions.with_raw_response.create(
                        model=model,
                        messages=messages,
                        temperature=0,
                        max_completion_tokens=self._settings.llm_max_output_tokens,
                        response_format=fmt,
                        extra_body=extra,
                    )
                except (
                    openai.RateLimitError,
                    openai.InternalServerError,
                    openai.APIConnectionError,  # includes timeouts
                ) as error:
                    limited = isinstance(error, openai.RateLimitError)
                    delay = retry_after(error, backoff)
                    self._blocked_until[slot] = self._clock() + delay
                    log.warning("%s failed: %s, wait %.0fs", slot, type(error).__name__, delay)
                    continue
                except (openai.BadRequestError, openai.UnprocessableEntityError):
                    log.warning("%s rejected the request or its own JSON", slot)
                    return ""  # handled as invalid JSON: one retry, then a clear failure
                except openai.APIStatusError as error:
                    log.error("%s returned status %s", slot, error.status_code)
                    raise LLMError("The AI service refused the request.") from error
                self._note_budget(slot, response.headers)
                answer = response.parse()
                usage = answer.usage
                log.info(
                    "answered by %s (%s), %s tokens in, %s out",
                    provider.name,
                    model,
                    usage.prompt_tokens if usage else "?",
                    usage.completion_tokens if usage else "?",
                )
                text = (answer.choices[0].message.content or "") if answer.choices else ""
                if self._settings.log_content:
                    log.info("raw answer: %s", " ".join(text.split()))
                return text
            slots = [
                (p.name, p.vision_model if kind == "vision" else p.text_model)
                for p, _ in self._chain
            ]
            ready = min(self._blocked_until[slot] for slot in slots)
            if ready > deadline or self._clock() >= deadline:
                left = wait_text(max(ready - self._clock(), 60))
                if limited:
                    raise LLMError(f"The free AI limit is used up. Please try again in {left}.")
                raise LLMError("The AI service is not answering. Please try again later.")
            backoff *= 2  # an outage must not eat the daily requests
            pause = max(ready - self._clock(), 0) + 0.1
            notify = on_wait.get()
            if notify:
                await notify(pause, limited)
                pause = max(ready - self._clock(), 0) + 0.1
            log.info("waiting %.0fs for the AI limit", pause)
            await self._sleep(pause)

    async def ask_json[T: BaseModel](
        self,
        kind: Literal["vision", "text"],
        system: str,
        content: str | list,
        shape: type[T],
        check: Callable[[T], None] | None = None,
        fmt: dict | None = None,
    ) -> T:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        for attempt in range(2):
            raw = await self._ask(kind, messages, fmt or {"type": "json_object"})
            try:
                value = shape.model_validate_json(clean_json(raw))
                if check:
                    check(value)
                return value
            except ValueError as error:  # pydantic.ValidationError is a ValueError
                log.warning("invalid JSON from the model, attempt %d", attempt + 1)
                if raw:
                    messages.append({"role": "assistant", "content": raw})
                reason = str(error)[:500] if raw else "it was empty or not JSON"
                messages.append({"role": "user", "content": REPAIR.format(error=reason)})
        raise LLMError("The AI answer could not be read.")

    async def find_foods(self, photo: bytes, plate_cm: float | None) -> list[FoundItem]:
        content = [{"type": "text", "text": plate_hint(plate_cm)}, image_part(photo)]
        return (await self.ask_json("vision", FIND_FOODS, content, FoundFoods)).items

    async def review(
        self,
        photo: bytes,
        items: list[FoundItem],
        references: list[tuple[bytes, list[tuple[str, float]]]],
    ) -> Review:
        """One call for missed foods, wrong names and, with past meals, better grams."""
        lines = [
            f"{i}: {item.name}, count {item.count}, {item.est_grams:.0f} g"
            for i, item in enumerate(items)
        ]
        task = GRAMS_WITHOUT_REFERENCES
        images = [image_part(await asyncio.to_thread(zoom, photo))]
        if references:
            meals = [", ".join(f"{n} {g:.0f} g" for n, g in known) for _, known in references]
            task = GRAMS_WITH_REFERENCES.format(
                known="; ".join(f"meal {i}: {meal}" for i, meal in enumerate(meals, 1))
            )
            past = [p for p, _ in references]
            sheet = await asyncio.to_thread(stitch, past) if len(past) > 1 else past[0]
            images.append(image_part(sheet))
        text = "List, answer as JSON:\n" + "\n".join(lines) + "\n" + task
        expected = list(range(len(items))) if references else []

        def check(answer: Review) -> None:
            if sorted(i.index for i in answer.grams) != expected:
                raise ValueError(f"grams needs exactly these indexes: {expected}")
            if any(not 0 <= w.index < len(items) for w in answer.wrong):
                raise ValueError(f"wrong needs an index from 0 to {len(items) - 1}")

        content = [{"type": "text", "text": text}, *images]
        return await self.ask_json("vision", REVIEW, content, Review, check)

    async def pick_foods(self, foods: list[tuple[str, list[tuple[int, str]]]]) -> list[int]:
        """One constrained call for all foods: the schema only allows each item's candidates."""
        allowed = {
            f"item_{i}": [fdc_id for fdc_id, _ in options] for i, (_, options) in enumerate(foods)
        }
        schema = {
            "type": "object",
            "properties": {k: {"type": "integer", "enum": ids} for k, ids in allowed.items()},
            "required": list(allowed),
            "additionalProperties": False,
        }
        fmt = {
            "type": "json_schema",
            "json_schema": {"name": "food_picks", "strict": True, "schema": schema},
        }

        def check(picks: FoodPicks) -> None:
            if picks.root.keys() != allowed.keys():
                raise ValueError(f"the keys must be exactly {list(allowed)}")
            for key, fdc_id in picks.root.items():
                if fdc_id not in allowed[key]:
                    raise ValueError(f"{key} must be one of {allowed[key]}")

        content = "\n\n".join(
            f"item_{i}: {name}\nCandidates:\n" + "\n".join(f"{n}: {text}" for n, text in options)
            for i, (name, options) in enumerate(foods)
        )
        picks = await self.ask_json("text", PICK_FOODS, content, FoodPicks, check, fmt)
        return [picks.root[key] for key in allowed]
