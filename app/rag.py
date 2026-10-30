"""Retrieval: embeddings, USDA food search and similar past meals (pgvector, cosine)."""

import asyncio
import threading
from dataclasses import dataclass, replace
from typing import Protocol

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import EMBEDDING_DIM, EMBEDDING_MODEL
from app.models import Food, FoodPortion, Meal
from app.nutrition import Portion, food_fit

POOL = 60  # entries per search before the rerank


class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedder:
    """Local ONNX model. Loaded on first use, then reused."""

    def __init__(self) -> None:
        self._model = None
        self._lock = threading.Lock()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(EMBEDDING_MODEL, threads=1, enable_cpu_mem_arena=False)
            vectors = [v.tolist() for v in self._model.embed(texts, batch_size=16)]
        if any(len(v) != EMBEDDING_DIM for v in vectors):
            raise RuntimeError("embedding size does not match the database")
        return vectors

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed, texts)


@dataclass(frozen=True)
class Candidate:
    fdc_id: int
    description: str
    similarity: float  # cosine, 0 to 1
    kcal: float = 0.0  # per 100 g
    score: float = 0.0  # similarity plus the food_fit bonus
    clean: bool = True  # see nutrition.Fit


def rerank(name: str, cooking_method: str, found: list[Candidate]) -> list[Candidate]:
    """Embeddings barely separate cooked from raw or plain from breaded, so add word rules."""
    ranked = []
    for c in found:
        fit = food_fit(name, cooking_method, c.description)
        ranked.append(replace(c, score=c.similarity + fit.bonus, clean=fit.clean))
    return sorted(ranked, key=lambda c: -c.score)


async def search_foods(
    session: AsyncSession, vector: list[float], name: str, cooking_method: str = "", limit: int = 5
) -> list[Candidate]:
    """Hybrid search: closest vectors plus entries with every word of the name, then rerank."""
    distance = Food.embedding.cosine_distance(vector)
    nearest = (
        select(Food.fdc_id, Food.description, distance, Food.kcal).order_by(distance).limit(POOL)
    )
    has_words = func.to_tsvector(text("'english'"), Food.description).op("@@")(
        func.plainto_tsquery(text("'english'"), name)
    )
    await session.execute(text(f"SET LOCAL hnsw.ef_search = {POOL}"))
    rows = {row[0]: row for row in await session.execute(nearest)}
    # "+ 0" skips the HNSW index here: it would filter only its nearest rows and miss most matches.
    with_words = (
        select(Food.fdc_id, Food.description, distance, Food.kcal)
        .where(has_words)
        .order_by(distance + 0)
        .limit(POOL)
    )
    rows |= {row[0]: row for row in await session.execute(with_words)}
    found = [Candidate(i, label, 1 - dist, kcal) for i, label, dist, kcal in rows.values()]
    return rerank(name, cooking_method, found)[:limit]


async def portions_for(session: AsyncSession, fdc_id: int) -> list[Portion]:
    rows = await session.execute(
        select(FoodPortion.description, FoodPortion.gram_weight)
        .where(FoodPortion.fdc_id == fdc_id)
        .order_by(FoodPortion.id)
    )
    return [Portion(label, grams) for label, grams in rows]


async def similar_meals(
    session: AsyncSession, user_id: int, vector: list[float], min_similarity: float, limit: int = 2
) -> list[Meal]:
    """Only the user's own CONFIRMED meals, and only when they are really similar."""
    distance = Meal.embedding.cosine_distance(vector)
    rows = await session.execute(
        select(Meal, distance)
        .where(Meal.confirmed, Meal.user_id == user_id)
        .order_by(distance)
        .limit(limit)
    )
    return [meal for meal, far in rows if 1 - far >= min_similarity]


if __name__ == "__main__":  # used at build time to download the model into the cache
    print("embedding size:", len(asyncio.run(FastEmbedder().embed(["warm up"]))[0]))
