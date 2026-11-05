"""Measure grams and kcal error of steps 3 to 7 on evals/images.

Run: python -m evals.run_eval   (needs a seeded database and a provider key)
Each NAME.jpg or NAME.png has a NAME.json: {"items": [{"name": str, "grams": n, "kcal": n}]}
"""

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from app.config import load_settings
from app.db import make_engine, make_sessions
from app.llm import LLM, LLMError
from app.pipeline import Pipeline, Reference
from app.rag import FastEmbedder

IMAGES = Path(__file__).resolve().parent / "images"
SAME_FOOD = 0.6  # minimum name similarity to pair a prediction with the truth


@dataclass
class Case:
    name: str
    photo: bytes
    items: list[dict]


def load_cases(folder: Path = IMAGES) -> list[Case]:
    cases = []
    for path in sorted(folder.glob("*.json")):
        image = next(p for p in (path.with_suffix(".jpg"), path.with_suffix(".png")) if p.exists())
        cases.append(Case(path.stem, image.read_bytes(), json.loads(path.read_text())["items"]))
    return cases


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def percent(error: float, truth: float) -> float:
    return 100 * error / truth if truth else 0.0


async def run(pipeline: Pipeline, cases: list[Case]) -> dict:
    """Step 4 is leave-one-out: the other labelled cases play the confirmed past meals."""
    embed = pipeline.embedder.embed
    vectors = await embed([", ".join(i["name"] for i in c.items) for c in cases])
    grams, kcal, truth_grams, truth_kcal = [], [], [], []
    missed = extra = failed = 0
    for index, case in enumerate(cases):

        async def references(vector: list[float], index: int = index) -> list[Reference]:
            others = [(dot(vector, v), n) for n, v in enumerate(vectors) if n != index]
            limit = pipeline.settings.reference_threshold
            top = [cases[n] for score, n in sorted(others, reverse=True)[:2] if score >= limit]
            return [(c.photo, [(i["name"], i["grams"]) for i in c.items]) for c in top]

        predicted = []
        try:
            _, drafts = await pipeline.estimate(case.photo, None, references)
            for d in drafts:
                async with pipeline.sessions() as session:
                    result = await pipeline.nutrients(session, d.fdc_id, d.grams)
                predicted.append((d.name, d.grams, result.kcal))
        except LLMError as error:
            failed += 1
            print(f"{case.name}: failed, {error}")
        names = await embed([i["name"] for i in case.items] + [p[0] for p in predicted])
        split = len(case.items)
        pairs = sorted(
            (
                (dot(names[t], names[split + p]), t, p)
                for t in range(split)
                for p in range(len(predicted))
            ),
            reverse=True,
        )
        match: dict[int, int] = {}
        for score, t, p in pairs:
            if score >= SAME_FOOD and t not in match and p not in match.values():
                match[t] = p
        missed += split - len(match)
        extra += len(predicted) - len(match)
        for t, item in enumerate(case.items):
            # A missed food counts as zero grams and zero kcal.
            _, g, k = predicted[match[t]] if t in match else ("", 0.0, 0.0)
            grams.append(abs(g - item["grams"]))
            kcal.append(abs(k - item["kcal"]))
            truth_grams.append(item["grams"])
            truth_kcal.append(item["kcal"])
            print(
                f"{case.name}: {item['name']}: {g:.0f} g (truth {item['grams']}), "
                f"{k:.0f} kcal (truth {item['kcal']})"
            )
    count = len(grams)
    return {
        "items": count,
        "missed": missed,
        "extra": extra,
        "failed_photos": failed,
        "grams_mae": sum(grams) / count,
        "grams_percent_error": sum(map(percent, grams, truth_grams)) / count,
        "kcal_mae": sum(kcal) / count,
        "kcal_percent_error": sum(map(percent, kcal, truth_kcal)) / count,
    }


async def main() -> None:
    settings = load_settings()
    engine = make_engine(settings.database_url)
    llm = LLM(settings)
    report = await run(Pipeline(settings, make_sessions(engine), llm, FastEmbedder()), load_cases())
    await llm.close()
    await engine.dispose()
    for key, value in report.items():
        print(f"{key}: {value:.1f}" if isinstance(value, float) else f"{key}: {value}")


if __name__ == "__main__":
    asyncio.run(main())
