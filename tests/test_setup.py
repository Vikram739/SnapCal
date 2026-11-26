import re
from pathlib import Path

import pytest

from app.config import GROQ, Provider, Settings
from app.db import split_url
from scripts.seed_usda import parse_food

ROOT = Path(__file__).resolve().parent.parent


def test_hosted_database_url():
    url, args = split_url(
        "postgresql://u:p@a-pooler.b.neon.tech/d?sslmode=require&channel_binding=require"
    )
    assert url.drivername == "postgresql+asyncpg" and not url.query
    assert args == {"ssl": "require", "statement_cache_size": 0}


def test_settings(make_settings):
    assert make_settings(allowed_telegram_user_ids="1, 2").allowed_telegram_user_ids == {1, 2}
    assert re.fullmatch("[a-f0-9]{64}", make_settings(webhook_secret="a+/=" * 8).webhook_token)
    with pytest.raises(ValueError):
        make_settings(webhook_secret="short")


def test_env_example_lists_every_setting():
    lines = dict(
        line.split("=", 1)
        for line in (ROOT / ".env.example").read_text().splitlines()
        if "=" in line and not line.startswith("#")
    )
    names = {n.upper() for n in Settings.model_fields} | {GROQ.api_key_env}
    assert names <= set(lines)
    assert Provider.model_validate_json(lines["PROVIDERS"][1:-1]) == GROQ


def nutrient(number, name, unit, amount):
    return {"nutrient": {"id": number, "name": name, "unitName": unit}, "amount": amount}


MACROS = [
    nutrient(1003, "Protein", "g", 10),
    nutrient(1004, "Total lipid (fat)", "g", 5),
    nutrient(1005, "Carbohydrate, by difference", "g", -0.1),
]
GENERAL = nutrient(2047, "Energy (Atwater General Factors)", "kcal", 90)
SPECIFIC = nutrient(2048, "Energy (Atwater Specific Factors)", "kcal", 95)
ENERGY = nutrient(1008, "Energy", "kcal", 100)


@pytest.mark.parametrize(
    ("energy", "kcal"),
    [([GENERAL, SPECIFIC, ENERGY], 100), ([GENERAL, SPECIFIC], 95), ([GENERAL], 90)],
)
def test_seed_energy_fallback(energy, kcal):
    portion = {
        "measureUnit": {"name": "undetermined"},
        "modifier": "egg",
        "gramWeight": 100,
        "amount": 2,
    }
    raw = {
        "fdcId": 1,
        "description": "Egg",
        "foodNutrients": MACROS + energy,
        "foodPortions": [portion],
    }
    row = parse_food(raw)
    assert row.kcal == kcal and row.carbs == 0
    assert row.portions == [("egg", 50)]


def test_seed_never_guesses():
    assert parse_food({"fdcId": 1, "description": "x", "foodNutrients": MACROS}) is None
    wrong = nutrient(1008, "Energy", "kJ", 100)
    with pytest.raises(ValueError):
        parse_food({"fdcId": 1, "description": "x", "foodNutrients": [wrong]})
