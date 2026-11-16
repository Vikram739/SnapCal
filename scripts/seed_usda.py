"""Load USDA FoodData Central foods into Postgres.

Run: python -m scripts.seed_usda            full load, safe to repeat
     python -m scripts.seed_usda --sample 50  dry run: parse and embed 50 foods, write nothing
"""

import argparse
import asyncio
import json
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv

from app.rag import FastEmbedder
from scripts.migrate import connect, migrate

# Links from https://fdc.nal.usda.gov/download-datasets
BASE = "https://fdc.nal.usda.gov/fdc-datasets/"
DATASETS = {
    "FoundationFoods": "FoodData_Central_foundation_food_json_2026-10-29.zip",
    "SRLegacyFoods": "FoodData_Central_sr_legacy_food_json_2018-04.zip",
}
# Nutrient id -> (name, unit). check_nutrient compares these with every record in the files.
NUTRIENTS = {
    1003: ("Protein", "g"),
    1004: ("Total lipid (fat)", "g"),
    1005: ("Carbohydrate, by difference", "g"),
    1008: ("Energy", "kcal"),
    2047: ("Energy (Atwater General Factors)", "kcal"),
    2048: ("Energy (Atwater Specific Factors)", "kcal"),
}
ENERGY_ORDER = (1008, 2048, 2047)
BATCH = 64


@dataclass
class FoodRow:
    fdc_id: int
    description: str
    kcal: float
    protein: float
    fat: float
    carbs: float
    portions: list[tuple[str, float]]


def check_nutrient(nutrient: dict) -> None:
    expected = NUTRIENTS[nutrient["id"]]
    found = (nutrient["name"], nutrient["unitName"].lower())
    if found != expected:
        raise ValueError(f"nutrient {nutrient['id']} is {found}, expected {expected}")


def parse_portion(raw: dict) -> tuple[str, float] | None:
    """Return (description, grams for ONE unit)."""
    unit = raw.get("measureUnit", {}).get("name", "")
    words = [unit if unit != "undetermined" else "", raw.get("modifier") or ""]
    description = " ".join(w.strip() for w in words if w.strip())
    grams, amount = raw.get("gramWeight") or 0, raw.get("amount") or 0
    if not description or grams <= 0 or amount <= 0:
        return None
    return description, grams / amount


def parse_food(raw: dict) -> FoodRow | None:
    """Return None when energy or a macro is missing: a gap is never filled with a guess."""
    amounts: dict[int, float] = {}
    for entry in raw.get("foodNutrients", []):
        nutrient = entry["nutrient"]
        if nutrient["id"] in NUTRIENTS and entry.get("amount") is not None:
            check_nutrient(nutrient)
            amounts[nutrient["id"]] = float(entry["amount"])
    energy = next((amounts[i] for i in ENERGY_ORDER if i in amounts), None)
    if energy is None or any(i not in amounts for i in (1003, 1004, 1005)):
        return None
    portions = [p for p in map(parse_portion, raw.get("foodPortions") or []) if p]
    return FoodRow(
        raw["fdcId"],
        raw["description"].strip(),
        energy,
        amounts[1003],
        amounts[1004],
        max(amounts[1005], 0.0),  # "by difference" can be slightly negative
        portions,
    )


def download(name: str) -> Path:
    folder = Path(tempfile.gettempdir()) / "snapcal-usda"
    folder.mkdir(exist_ok=True)
    path = folder / name
    if not path.exists():
        part = path.with_suffix(".part")
        with httpx.stream("GET", BASE + name, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with part.open("wb") as out:
                for chunk in response.iter_bytes():
                    out.write(chunk)
        part.rename(path)
    return path


def load_dataset(key: str) -> tuple[list[FoodRow], int]:
    with zipfile.ZipFile(download(DATASETS[key])) as archive:
        member = next(n for n in archive.namelist() if n.endswith(".json"))
        raw = [food for food in json.loads(archive.read(member))[key] if food]
    rows = [row for row in map(parse_food, raw) if row]
    return rows, len(raw) - len(rows)


async def save(database_url: str, rows: list[FoodRow], embedder: FastEmbedder) -> None:
    await migrate(database_url)
    conn = await connect(database_url)
    try:
        known = {
            r["fdc_id"]: r["description"]
            for r in await conn.fetch("SELECT fdc_id, description FROM foods")
        }
        new = [r for r in rows if known.get(r.fdc_id) != r.description]
        old = [r for r in rows if known.get(r.fdc_id) == r.description]
        print(f"new or renamed: {len(new)}, already embedded: {len(old)}")
        for start in range(0, len(new), BATCH):
            batch = new[start : start + BATCH]
            vectors = await embedder.embed([r.description for r in batch])
            await conn.executemany(
                """INSERT INTO foods VALUES ($1, $2, $3, $4, $5, $6, $7::text::vector)
                   ON CONFLICT (fdc_id) DO UPDATE SET description = EXCLUDED.description,
                   kcal = EXCLUDED.kcal, protein = EXCLUDED.protein, fat = EXCLUDED.fat,
                   carbs = EXCLUDED.carbs, embedding = EXCLUDED.embedding""",
                [
                    (r.fdc_id, r.description, r.kcal, r.protein, r.fat, r.carbs, json.dumps(v))
                    for r, v in zip(batch, vectors, strict=True)
                ],
            )
            if start % (BATCH * 20) == 0:
                print(f"embedded {start + len(batch)}/{len(new)}", flush=True)
        async with conn.transaction():
            await conn.executemany(
                "UPDATE foods SET kcal=$2, protein=$3, fat=$4, carbs=$5 WHERE fdc_id=$1",
                [(r.fdc_id, r.kcal, r.protein, r.fat, r.carbs) for r in old],
            )
            ids = [r.fdc_id for r in rows]
            await conn.execute("DELETE FROM food_portions WHERE fdc_id = ANY($1::bigint[])", ids)
            await conn.copy_records_to_table(
                "food_portions",
                columns=["fdc_id", "description", "gram_weight"],
                records=[(r.fdc_id, text, grams) for r in rows for text, grams in r.portions],
            )
    finally:
        await conn.close()


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, metavar="N", help="dry run on N foods, no writes")
    sample = parser.parse_args().sample
    load_dotenv()
    rows: list[FoodRow] = []
    for key in DATASETS:
        if sample and len(rows) >= sample:
            break
        found, skipped = load_dataset(key)
        print(f"{key}: {len(found)} usable, {skipped} skipped (missing energy or macros)")
        rows += found
    embedder = FastEmbedder()
    if sample:
        rows = rows[:sample]
        vectors = await embedder.embed([r.description for r in rows])
        for row in rows[:3]:
            print(row)
        print(f"dry run: {len(rows)} foods, {len(vectors)} vectors of {len(vectors[0])}, no writes")
        return
    await save(os.environ["DATABASE_URL"], rows, embedder)
    print(f"done: {len(rows)} foods, {sum(len(r.portions) for r in rows)} portions")


if __name__ == "__main__":
    asyncio.run(main())
