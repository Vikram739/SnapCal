"""Rerank rules, with cosine values measured on the full USDA table."""

import pytest

from app.nutrition import food_fit, unit_weight, usda_name, words_of
from app.rag import Candidate, rerank

GRILLED = "Chicken, broiler or fryers, breast, skinless, boneless, meat only, cooked, grilled"
ROASTED = "Chicken, broilers or fryers, breast, meat only, cooked, roasted"
CHICKEN = [
    (0.850, "Chicken breast tenders, breaded, cooked, microwaved"),
    (0.830, "Chicken breast, roll, oven-roasted"),
    (0.826, "Chicken, wing, frozen, glazed, barbecue flavored, heated (microwave)"),
    (0.818, "Chicken breast tenders, breaded, uncooked"),
    (0.809, "Bratwurst, chicken, cooked"),
    (0.790, GRILLED),
    (0.770, ROASTED),
]


def order(name, method, pairs):
    found = [Candidate(i, text, similarity) for i, (similarity, text) in enumerate(pairs)]
    return [c.description for c in rerank(name, method, found)]


def test_grilled_chicken_breast_regression():
    assert order("chicken breast", "grilled", CHICKEN)[:2] == [GRILLED, ROASTED]


@pytest.mark.parametrize(
    ("name", "method", "good", "bad"),
    [
        ("broccoli", "steamed", "Broccoli, cooked, boiled, drained, without salt", "Broccoli, raw"),
        ("white rice", "boiled", "Rice, white, medium-grain, cooked", "Rice, white, puffed"),
        ("rice", "boiled", "Rice, brown, cooked", "Rice, brown, long-grain, dry"),
        ("carrot", "raw", "Carrots, raw", "Carrots, cooked, boiled, drained, without salt"),
        ("french fries", "", "Potatoes, french fried, all types", "McDONALD'S, french fries"),
        (
            "salmon",
            "baked",
            "Fish, salmon, pink, cooked, dry heat",
            "Salmon nuggets, breaded, heated",
        ),
    ],
)
def test_cooked_and_generic_win(name, method, good, bad):
    # The wrong entry gets the higher similarity, as embeddings often do.
    assert order(usda_name(name), method, [(0.85, bad), (0.80, good)])[0] == good


def test_a_processed_food_is_found_when_asked_for():
    pairs = [(0.80, "Chicken breast tenders, breaded, cooked"), (0.78, ROASTED)]
    assert order("breaded chicken tenders", "", pairs)[0].startswith("Chicken breast tenders")


def test_clean_is_needed_for_a_direct_match():
    assert not food_fit("mixed salad greens", "raw", "Mustard greens, raw").clean
    assert not food_fit("chicken breast", "grilled", CHICKEN[1][1]).clean
    assert food_fit("banana", "raw", "Bananas, raw").clean


def test_word_forms():
    assert words_of("Berries tomatoes eggs glass") == {"berry", "tomato", "egg", "glass"}
    assert usda_name("Cherry tomato") == "red ripe tomatoes"
    assert unit_weight("white rice", []) is None
