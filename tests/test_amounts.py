import pytest

from app import amounts as a
from app.nutrition import Portion


@pytest.mark.parametrize(
    ("text", "food"),
    [
        ("rice 150 g", ("rice", "150 g")),
        ("150g rice", ("rice", "150 g")),
        ("2 tbsp of peanut butter", ("peanut butter", "2 tbsp")),
        ("oil 1,5 tablespoons", ("oil", "1.5 tbsp")),
        ("1/2 cup dal", ("dal", "0.5 cup")),
        ("2 gulab jamun", ("gulab jamun", "2")),
        ("rice", None),
        ("150 g", None),
        ("0 g rice", None),
    ],
)
def test_parse_food(text, food):
    parsed = a.parse_food(text)
    assert (parsed and (parsed[0], str(parsed[1]))) == food


@pytest.mark.parametrize(
    ("text", "amount"),
    [("1.5 tbsp", "1.5 tbsp"), ("20 g", "20 g"), ("None", "none"), ("2", None), ("1 cup", None),
     ("900 g", None), ("oil", None)],
)  # fmt: skip
def test_parse_fat_amount(text, amount):
    assert a.parse_fat_amount(text) == amount


def test_amount_grams():
    spoon = [Portion("cup", 205), Portion("tbsp", 12.8)]
    assert a.amount_grams("ghee", a.Amount(1, "tbsp"), spoon) == 12.8
    assert a.amount_grams("ghee", a.Amount(3, "tsp"), spoon) == pytest.approx(12.8)
    assert a.amount_grams("x", a.Amount(1, "tbsp"), []) is None
    assert a.amount_grams("egg", a.Amount(60, "piece"), [Portion("large", 50)]) is None


def test_fat_name():
    assert a.fat_name("Cooking oil") == "oil" and a.fat_name("melted butter") == "butter"
    assert a.fat_name("peanut butter") is None and a.fat_name("coconut oil") is None


@pytest.mark.parametrize(
    ("name", "method", "cooked"),
    [("yellow rice", "boiled", True), ("white rice", "boiled", False), ("chicken curry", "", True),
     ("okra", "stir-fried", True), ("dal tadka", "boiled", True), ("broccoli", "steamed", False),
     ("onion", "sauteed", True)],
)  # fmt: skip
def test_cooked_in_fat(name, method, cooked):
    assert a.cooked_in_fat(name, method) is cooked


def test_fat_is_counted_once():
    plantain = a.Cooked("fried plantain", "fried", "Plantains, green, fried", 11.8)
    sprouts = a.Cooked("sprouts", "stir-fried", "Mung beans, cooked, stir-fried", 0.21)
    broccoli = a.Cooked("broccoli", "steamed", "Broccoli, cooked, boiled", 0.4)
    salad = a.Cooked("salad", "raw", "Lettuce, raw", 0.2)
    # Stir-fried sprouts have no fat in the USDA numbers, so they stay in the question.
    assert a.fat_scope([plantain, sprouts, broccoli, salad]) == (
        ["sprouts", "broccoli"],
        ["fried plantain"],
    )
    assert a.fat_scope([broccoli, salad]) == ([], [])
    assert a.fat_scope([plantain, salad]) == ([], ["fried plantain"])


def test_typed_food_is_cooked_unless_stated():
    assert a.typed_method("dal") == a.typed_method("rice") == "cooked"
    assert a.typed_method("raw chicken") == a.typed_method("banana") == ""
