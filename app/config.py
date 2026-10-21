"""All settings. Values come from the environment or a local .env file."""

import hashlib
from typing import Annotated
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


class Provider(BaseModel):
    name: str
    base_url: str
    api_key_env: str
    vision_model: str
    text_model: str
    vision_extra: dict = Field(default_factory=dict)
    text_extra: dict = Field(default_factory=dict)


GROQ = Provider(
    name="groq",
    base_url="https://api.groq.com/openai/v1",
    api_key_env="GROQ_API_KEY",
    vision_model="qwen/qwen3.8-27b",
    text_model="openai/gpt-oss-120b",
    vision_extra={"reasoning_effort": "none"},
    text_extra={"reasoning_effort": "low"},
)


class Settings(BaseSettings):
    database_url: str
    telegram_bot_token: str = ""
    allowed_telegram_user_ids: Annotated[frozenset[int], NoDecode] = frozenset()
    polling: bool = False
    webhook_secret: str = ""
    public_url: str = ""
    render_external_url: str = ""
    timezone: str = "America/New_York"
    confidence_threshold: float = Field(default=0.75, ge=0, le=1)
    match_threshold: float = Field(default=0.88, ge=0, le=1)
    llm_timeout_seconds: float = Field(default=60, gt=0)
    llm_max_wait_seconds: float = Field(default=65, ge=0)
    llm_max_output_tokens: int = Field(default=2000, gt=0)
    reference_threshold: float = Field(default=0.88, ge=0, le=1)
    photo_timeout_seconds: float = Field(default=180, gt=0)
    question_timeout_minutes: float = Field(default=30, gt=0)
    min_question_kcal: float = Field(default=40, ge=0)
    log_content: bool = False  # logs LLM answers and bot messages: for local debugging only
    providers: list[Provider] = [GROQ]

    @field_validator("allowed_telegram_user_ids", mode="before")
    @classmethod
    def split_ids(cls, value):
        if isinstance(value, str):
            return frozenset(int(part) for part in value.split(",") if part.strip())
        return value

    @field_validator("webhook_secret")
    @classmethod
    def long_enough(cls, value: str) -> str:
        if value and len(value) < 16:
            raise ValueError("WEBHOOK_SECRET needs at least 16 characters")
        return value

    @field_validator("timezone")
    @classmethod
    def known_timezone(cls, value: str) -> str:
        ZoneInfo(value)
        return value

    @property
    def webhook_token(self) -> str:
        """Telegram accepts only A-Z a-z 0-9 _ - here, so send a hash of the secret."""
        return hashlib.sha256(self.webhook_secret.encode()).hexdigest()

    @property
    def base_url(self) -> str:
        return (self.public_url or self.render_external_url).rstrip("/")


def load_settings() -> Settings:
    load_dotenv()
    return Settings()
