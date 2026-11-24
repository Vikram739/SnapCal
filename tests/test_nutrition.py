from datetime import UTC, datetime

import pytest

from app import nutrition as n
from app.nutrition import Nutrients, Portion


def test_math_is_per_100g_and_not_rounded():
    result = n.for_grams(46, Nutrients(196, 13.6, 14.8, 0.83))
    assert result.kcal == pytest.approx(90.16)
    assert result.protein == pytest.approx(6.256)
    assert result.fat == pytest.approx(6.808)
    assert result.carbs == pytest.approx(0.3818)


def test_total_and_remaining():
    eaten = n.total([Nutrients(100.4, 1, 2, 3), Nutrients(100.4, 1, 2, 3)])
    assert eaten == Nutrients(200.8, 2, 4, 6)
    assert n.show(eaten.kcal) == "201"  # rounding each part first would give 200
    assert n.remaining(2000, 200.8) == pytest.approx(1799.2)
    assert n.remaining(100, 150) == -50
    assert n.total([]) == Nutrients()


def test_confidence_branch():
    assert n.needs_question(0.74, 0.75, kcal=40, min_kcal=40)
    assert not n.needs_question(0.75, 0.75, kcal=400, min_kcal=40)
    assert not n.needs_question(0.1, 0.75, kcal=39, min_kcal=40)


def test_match_threshold():
    assert n.is_strong_match(0.88, 0.88)
    assert not n.is_strong_match(0.8799, 0.88)


def test_gram_options():
    assert n.gram_options(200) == [150, 200, 250]
    assert n.gram_options(1) == [1]
    assert n.gram_options(5000)[-1] == 5000


@pytest.mark.parametrize(
    ("text", "value"),
    [("150", 150), ("150 g", 150), ("12,5", 12.5), ("0", None), ("-5", None), ("9999", None),
     ("abc", None), ("nan", None), ("", None), ("1e3", None)],
)  # fmt: skip
def test_parse_number(text, value):
    assert n.parse_number(text, 1, 5000) == value


EGG = [
    Portion("cup (4.86 large eggs)", 50),
    Portion("medium", 44),
    Portion("extra large", 56),
    Portion("large", 50),
]


@pytest.mark.parametrize(
    ("name", "portions", "grams"),
    [
        ("fried egg", EGG, 50),
        (
            "banana",
            [Portion("cup, sliced", 150), Portion("large", 136), Portion("medium", 118)],
            118,
        ),
        ("bread slice", [Portion("oz", 28), Portion("slice", 29)], 29),
        ("cherry tomato", [Portion("medium whole", 123), Portion("cherry", 17)], 17),
        ("white rice", [Portion("cup", 158)], None),
        ("white rice", [], None),
    ],
)
def test_unit_weight(name, portions, grams):
    assert n.unit_weight(name, portions) == grams


def test_day_boundary_uses_local_midnight():
    start, end = n.day_bounds(datetime(2026, 7, 2, 3, 59, tzinfo=UTC), "America/New_York")
    assert (start, end) == (
        datetime(2026, 7, 1, 4, tzinfo=UTC),
        datetime(2026, 7, 2, 4, tzinfo=UTC),
    )
    start, _ = n.day_bounds(datetime(2026, 7, 2, 4, 0, tzinfo=UTC), "America/New_York")
    assert start == datetime(2026, 7, 2, 4, tzinfo=UTC)


def test_day_boundary_on_clock_change():
    start, end = n.day_bounds(datetime(2026, 11, 1, 12, tzinfo=UTC), "America/New_York")
    assert (end - start).total_seconds() == 25 * 3600


def test_countable_grams_ignores_a_very_different_piece():
    assert n.countable_grams(100, 46, 2) == 92
    assert n.countable_grams(100, 5.3, 3) == 100  # real case: thin slices for thick plantain
    assert n.countable_grams(100, None, 3) == 100


def test_is_listed():
    listed = ["green salad", "fried plantain", "cabbage"]
    assert n.is_listed("plantains", listed) and n.is_listed("salad", listed)
    assert not n.is_listed("carrot", listed)


@pytest.mark.parametrize(
    ("name", "usda"),
    [("Dal", "lentils"), ("roti", "chapati or roti bread"), ("paneer", "queso fresco cheese")],
)
def test_indian_names(name, usda):
    assert n.usda_name(name) == usda


@pytest.mark.parametrize(
    ("name", "vague"),
    [("dressing", True), ("brown curry", True), ("chutney", True), ("mixed sauce", True),
     ("chickpea curry", False), ("soy sauce", False), ("green salad", False), ("dal", False)],
)  # fmt: skip
def test_vague_names(name, vague):
    assert n.is_vague(name) is vague


def test_vague_core_drops_color_words():
    assert n.vague_core("brown sauce") == "sauce"
    assert n.vague_core("mixed vegetables") == "vegetables"
    assert n.vague_core("green") == "green"


def test_curry_offers_main_ingredients():
    assert n.dish_bases("brown curry")[0] == "lentils"
    assert n.dish_bases("sabzi")[0] == "potatoes"
    assert n.dish_bases("dressing") == ()


def test_only_ready_foods_are_options():
    assert not n.is_ready("Spices, curry powder", hot=False)
    assert not n.is_ready("Gravy, brown, dry", hot=n.is_hot_dish("gravy"))
    assert not n.is_ready("Lentils, raw", hot=n.is_hot_dish("brown curry"))
    assert n.is_ready("Lettuce, raw", hot=n.is_hot_dish("salad"))


def test_plain_entry():
    assert n.is_plain_entry("banana", "Bananas, raw")
    assert not n.is_plain_entry("banana", "Pepper, banana, raw")


def test_matches_disagree_only_when_it_matters():
    assert n.matches_disagree([130, 231], 150, 40)
    assert not n.matches_disagree([130, 150], 500, 40)  # close enough
    assert not n.matches_disagree([15, 27], 60, 40)  # a few kcal of tomato


def test_plain_rice_beats_glutinous_rice():
    plain = n.food_fit("white rice", "cooked", "Rice, white, long-grain, regular, cooked")
    sticky = n.food_fit("white rice", "cooked", "Rice, white, glutinous, unenriched, cooked")
    assert plain.bonus > sticky.bonus and not sticky.clean
