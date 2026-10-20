"""Pure functions for typed amounts and cooking fat. Weights come from USDA portions only."""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from app.nutrition import MAX_GRAMS, MIN_GRAMS, Portion, unit_weight, words_of


@dataclass(frozen=True)
class Fat:
    fdc_id: int  # nutrients
    portion_id: int  # USDA entry with the spoon weights


# Checked in the USDA table. The ghee entry has no portions, so it uses those of butter oil.
FATS = {
    "oil": Fat(171413, 171413),  # Oil, olive: 884 kcal like all plant oils, tsp 4.5 g, tbsp 13.5 g
    "ghee": Fat(171314, 173412),  # Butter, Clarified butter (ghee); Butter oil, anhydrous: 12.8 g
    "butter": Fat(173410, 173410),  # Butter, salted: tbsp 14.2 g
}
NO_FAT = "none"
FAT_AMOUNTS = (NO_FAT, "1 tsp", "2 tsp", "1 tbsp", "2 tbsp")
MAX_PIECES = 20

_UNITS = {
    "g": ("g", "gram", "grams", "gm", "gms"),
    "tsp": ("tsp", "tsps", "teaspoon", "teaspoons"),
    "tbsp": ("tbsp", "tbsps", "tbs", "tablespoon", "tablespoons"),
    "cup": ("cup", "cups"),
    "piece": ("piece", "pieces", "pc", "pcs"),
}
_UNIT_OF = {word: unit for unit, words in _UNITS.items() for word in words}
_NUMBER = r"(?P<number>\d/\d|\d{1,4}(?:[.,]\d{1,2})?)"
_UNIT = rf"(?P<unit>{'|'.join(sorted(_UNIT_OF, key=len, reverse=True))})"
_AMOUNT = rf"{_NUMBER}\s*(?:{_UNIT}\b)?"


@dataclass(frozen=True)
class Amount:
    count: float
    unit: str  # g, tsp, tbsp, cup or piece

    def __str__(self) -> str:
        return f"{self.count:g}" + (f" {self.unit}" if self.unit != "piece" else "")


def _amount(match: re.Match) -> Amount | None:
    number = match["number"].replace(",", ".")
    if "/" in number:
        top, bottom = number.split("/")
        count = int(top) / int(bottom) if int(bottom) else 0
    else:
        count = float(number)
    unit = _UNIT_OF[match["unit"].lower()] if match["unit"] else "piece"
    return Amount(round(count, 2), unit) if count > 0 else None


def parse_amount(text: str) -> Amount | None:
    match = re.fullmatch(_AMOUNT, text.strip(), re.I)
    return _amount(match) if match else None


def parse_fat_amount(text: str) -> str | None:
    """ "1.5 tbsp", "20 g" or "none". A number alone could be spoons or grams, so it is refused."""
    if text.strip().lower() in ("0", "no", NO_FAT):
        return NO_FAT
    amount = parse_amount(text)
    if amount is None or amount.unit not in ("g", "tsp", "tbsp"):
        return None
    limit = 200 if amount.unit == "g" else 20
    return str(amount) if amount.count <= limit else None


def parse_food(text: str) -> tuple[str, Amount] | None:
    """Food and amount in either order: "rice 150 g", "2 tbsp of peanut butter", "2 eggs"."""
    text = " ".join(text.split())
    match = re.fullmatch(rf"{_AMOUNT}\s*(?:of\s+)?(?P<name>\D.*)", text, re.I) or re.fullmatch(
        rf"(?P<name>.*[^\d\s.,/:-])[\s,:-]+{_AMOUNT}", text, re.I
    )
    if not match or not 2 <= len(match["name"].strip()) <= 80 or re.search(r"\d", match["name"]):
        return None
    amount = _amount(match)
    return (match["name"].strip(), amount) if amount else None


def amount_grams(name: str, amount: Amount, portions: Iterable[Portion]) -> float | None:
    """Grams from USDA portion weights, or None when USDA has no weight for the unit."""
    portions = list(portions)

    def spoon(unit: str) -> float | None:
        for portion in portions:
            first = re.match(r"[a-z]+", portion.description.lower())
            if first and _UNIT_OF.get(first[0]) == unit:
                return portion.gram_weight
        return None

    if amount.unit == "g":
        weight = 1.0
    elif amount.unit == "piece":
        weight = unit_weight(name, portions) if amount.count <= MAX_PIECES else None
    else:
        weight = spoon(amount.unit)
        if weight is None and amount.unit == "tsp" and (tbsp := spoon("tbsp")):
            weight = tbsp / 3
    if weight is None or not MIN_GRAMS <= weight * amount.count <= MAX_GRAMS:
        return None
    return weight * amount.count


_EATEN_COOKED = words_of(
    "rice pasta noodle spaghetti lentil dal daal chickpea bean chicken beef pork lamb mutton "
    "turkey fish salmon shrimp potato quinoa"
)
_STATED = words_of("raw dry dried canned fried roasted grilled boiled baked steamed smoked")


def typed_method(name: str) -> str:
    """A typed "1 cup dal" is cooked: the raw entry has 3 times the kcal."""
    words = words_of(name)
    eaten_cooked = words & _EATEN_COOKED or cooked_in_fat(name, "")
    return "cooked" if eaten_cooked and not words & _STATED else ""


# Cooking fat

_FAT_WORDS = words_of(
    "fried fry sauteed saute sauted scrambled omelet omelette curry tadka tarka tempered masala "
    "sabzi sabji bhaji bhuna korma biryani pulao pulav pilaf dal daal sambar chole rajma"
)
# Rice that is made with oil, unlike plain white rice.
_OILY_RICE = words_of("yellow jeera lemon spanish mexican seasoned coconut oil ghee butter")
_COOKED = words_of("boiled steamed grilled roasted baked cooked stewed braised simmered poached")


def fat_name(name: str) -> str | None:
    """ "oil" for "cooking oil" or "olive oil", but nothing for "peanut butter"."""
    words = words_of(name) - words_of("cooking melted salted olive vegetable sunflower some extra")
    return next(iter(words)) if len(words) == 1 and words <= FATS.keys() else None


def cooked_in_fat(name: str, cooking_method: str) -> bool:
    words = words_of(f"{name} {cooking_method}")
    return bool(words & _FAT_WORDS) or ("rice" in words and bool(words & _OILY_RICE))


def includes_fat(description: str, fat_per_100g: float) -> bool:
    """True when the USDA numbers already hold the cooking fat.

    The words alone are not enough: stir-fried sprouts have 0.2 g of fat, so none was counted.
    """
    words = words_of(description)
    fatty = words & words_of("fried sauteed scrambled omelet oil butter ghee margarine paratha")
    return bool(fatty) and fat_per_100g >= 2


@dataclass(frozen=True)
class Cooked:
    name: str
    cooking_method: str
    description: str  # the matched USDA entry
    fat: float  # per 100 g


def fat_scope(items: Iterable[Cooked]) -> tuple[list[str], list[str]]:
    """(foods the oil question is for, foods whose USDA entry already includes fat).

    The first list is empty when nothing on the plate was cooked in fat: then do not ask.
    """
    items = list(items)
    included = [i for i in items if includes_fat(i.description, i.fat)]
    others = [
        i
        for i in items
        if i not in included
        and (cooked_in_fat(i.name, i.cooking_method) or words_of(i.cooking_method) & _COOKED)
    ]
    if not any(cooked_in_fat(i.name, i.cooking_method) for i in items):
        return [], []
    return [i.name for i in others], [i.name for i in included]
