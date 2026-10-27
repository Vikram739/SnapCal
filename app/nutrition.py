"""Pure functions: math, portions, thresholds, day boundary. No LLM output becomes a nutrient."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

MIN_GRAMS, MAX_GRAMS = 1, 5000


@dataclass(frozen=True)
class Nutrients:
    kcal: float = 0.0
    protein: float = 0.0
    fat: float = 0.0
    carbs: float = 0.0


@dataclass(frozen=True)
class Portion:
    description: str
    gram_weight: float  # grams for one unit


def for_grams(grams: float, per_100g: Nutrients) -> Nutrients:
    factor = grams / 100
    return Nutrients(
        per_100g.kcal * factor,
        per_100g.protein * factor,
        per_100g.fat * factor,
        per_100g.carbs * factor,
    )


def total(parts: Iterable[Nutrients]) -> Nutrients:
    parts = list(parts)
    return Nutrients(
        sum(p.kcal for p in parts),
        sum(p.protein for p in parts),
        sum(p.fat for p in parts),
        sum(p.carbs for p in parts),
    )


def remaining(target_kcal: float, eaten_kcal: float) -> float:
    return target_kcal - eaten_kcal


def show(value: float) -> str:
    """Round for display only."""
    return str(round(value))


def day_bounds(now: datetime, timezone: str) -> tuple[datetime, datetime]:
    """Start and end of the user's local day, in UTC. Handles 23 and 25 hour days."""
    zone = ZoneInfo(timezone)
    today = now.astimezone(zone).date()
    start = datetime.combine(today, time(), zone)
    end = datetime.combine(today + timedelta(days=1), time(), zone)
    return start.astimezone(UTC), end.astimezone(UTC)


def needs_question(confidence: float, threshold: float, kcal: float, min_kcal: float) -> bool:
    """Ask about uncertain foods, but not about a few slices of tomato."""
    return confidence < threshold and kcal >= min_kcal


def is_strong_match(similarity: float, threshold: float) -> bool:
    return similarity >= threshold


def gram_options(estimate: float) -> list[int]:
    """Button values: 75%, 100% and 125% of the estimate, without duplicates."""
    values = [round(estimate * 0.75), round(estimate), round(estimate * 1.25)]
    return sorted({min(max(v, MIN_GRAMS), MAX_GRAMS) for v in values})


def parse_number(text: str, low: float, high: float) -> float | None:
    match = re.fullmatch(r"\s*(\d{1,5}(?:[.,]\d{1,2})?)\s*(?:g|grams?|kcal|cm)?\s*", text, re.I)
    if not match:
        return None
    value = float(match[1].replace(",", "."))
    return value if low <= value <= high else None


# Portions that measure an amount, not one countable piece.
_AMOUNTS = set(
    "cup cups tbsp tablespoon tsp teaspoon oz ounce lb pound fl ml liter quart pint cubic inch "
    "serving servings racc container package packet can bottle recipe yield order".split()
)
_PIECES = set("slice piece each whole fruit item link patty fillet wing egg roll".split())
_SIZES = ("large", "medium", "small", "extra", "jumbo", "regular")


def words_of(text: str) -> set[str]:
    """Lower case words in a simple singular form."""
    words = set()
    for w in re.findall(r"[a-z]+", text.lower()):
        for ending, single in (("ies", "y"), ("oes", "o"), ("ss", "ss"), ("s", "")):
            if len(w) > 3 and w.endswith(ending):
                w = w[: -len(ending)] + single
                break
        words.add(w)
    return words


_METHODS = {
    "dry": set("grilled broiled roasted baked rotisserie barbecued toasted".split()),
    "wet": set("boiled steamed poached stewed braised simmered".split()),
    "fried": set("fried sauteed scrambled".split()),
}
_COOKED = set().union(*_METHODS.values()) | {"cooked", "heated", "microwaved"}
_RAW = {"raw", "uncooked", "unprepared", "unheated", "dry"}
_FILLER = set("a and the of in on with or style homemade fresh piece slice".split())
# Words of processed products. They only count against an entry when the name lacks them.
_PROCESSED = words_of(
    "breaded battered roll tender nugget snack chip babyfood restaurant fast flavor flavored "
    "glazed barbecue imitation meatless luncheon lunchmeat deli sliced canned frozen dried "
    "dehydrated powder mix packet sauce juice soup candy dessert bologna sausage bratwurst "
    "frankfurter stuffed sandwich entree fat-free prepackaged pickled puree pudding "
    "spread puffed glutinous"
)


# Everyday names that USDA files under other words.
_ALIASES = {
    "green salad": "green leaf lettuce",
    "garden salad": "green leaf lettuce",
    "salad": "green leaf lettuce",
    "mixed greens": "green leaf lettuce",
    "salad greens": "green leaf lettuce",
    "mixed salad greens": "green leaf lettuce",
    "cherry tomato": "red ripe tomatoes",
    "cherry tomatoes": "red ripe tomatoes",
    "yellow rice": "white rice",
    "rice": "white rice",
    "french fries": "french fried potatoes",
    "fries": "french fried potatoes",
    "oatmeal": "oats cereal",
    "porridge": "oats cereal",
    "basmati rice": "white rice",
    "jeera rice": "white rice",
    "roti": "chapati or roti bread",
    "chapati": "chapati or roti bread",
    "phulka": "chapati or roti bread",
    "naan": "naan bread",
    "dal": "lentils",
    "daal": "lentils",
    "raita": "plain whole milk yogurt",
    "curd": "plain whole milk yogurt",
    "paneer": "queso fresco cheese",
    "chole": "chickpeas",
    "chana masala": "chickpeas",
    "rajma": "kidney beans",
    "chutney": "salsa sauce",
    "milk": "whole milk, 3.25% milkfat",
    "toast": "toasted white bread",
    "tomato": "red ripe tomatoes",
    "fried banana": "fried plantains",
}


def usda_name(name: str) -> str:
    return _ALIASES.get(name.lower().strip(), name)


_VAGUE = words_of(
    "dressing sauce curry chutney gravy dip sabzi sabji masala soup stew spread topping side dish "
    "vegetable veg food item oil cream creamy mixed red green yellow brown white orange spicy sweet"
)


def is_vague(name: str) -> bool:
    """True for names like "dressing" or "brown curry" that fit very different foods."""
    words = words_of(name) - _FILLER - _COOKED - _RAW
    return bool(words) and words <= _VAGUE


_HOT = words_of("curry gravy soup stew masala sabzi sabji")
_LOOKS = words_of("mixed red green yellow brown white orange creamy spicy sweet")


def vague_core(name: str) -> str:
    """ "brown sauce" to "sauce": color words would find hash browns."""
    kept = [w for w in name.split() if not words_of(w) <= _LOOKS]
    return " ".join(kept) or name


# USDA has no curry or sabzi, so these main ingredients are the options.
_BASES = {
    "curry": ("lentils", "chickpeas", "chicken breast"),
    "masala": ("chickpeas", "chicken breast", "lentils"),
    "sabzi": ("potatoes", "cauliflower", "okra"),
    "sabji": ("potatoes", "cauliflower", "okra"),
}


def dish_bases(name: str) -> tuple[str, ...]:
    return next((_BASES[w] for w in sorted(words_of(name)) if w in _BASES), ())


def is_hot_dish(name: str) -> bool:
    return bool(words_of(name) & _HOT)


def is_ready(description: str, hot: bool) -> bool:
    """False for entries nobody eats as they are: spice powders, and dry or raw ones for a curry."""
    return not description.lower().startswith("spices,") and not (
        hot and words_of(description) & (_RAW | {"powder"})
    )


def is_plain_entry(name: str, description: str) -> bool:
    """ "banana" and "Bananas, raw": nothing to ask, unlike "Pepper, banana, raw"."""
    return words_of(name) == words_of(description.split(",")[0])


def matches_disagree(kcal_per_100g: list[float], grams: float, min_kcal: float) -> bool:
    """True when the choice between the top matches changes the meal in a way that matters."""
    low, high = min(kcal_per_100g), max(kcal_per_100g)
    return high > 1.5 * low and (high - low) * grams / 100 >= min_kcal


def countable_grams(estimate: float, unit: float | None, count: int) -> float:
    """The USDA piece weight, unless it describes a very different piece, such as a thin slice."""
    if unit is None or not 0.5 <= unit * count / estimate <= 2:
        return estimate
    return unit * count


def is_listed(name: str, listed: Iterable[str]) -> bool:
    """True when every word of the name is already part of a listed food, or the other way round."""
    words = words_of(name) - _COOKED - _RAW
    for other in listed:
        known = words_of(other) - _COOKED - _RAW
        if words and known and (words <= known or known <= words):
            return True
    return False


@dataclass(frozen=True)
class Fit:
    """How well a USDA description fits a food, beyond embedding similarity."""

    bonus: float
    clean: bool  # every word found, same cooked or raw state, not a processed product


def food_fit(name: str, cooking_method: str, description: str) -> Fit:
    asked = set(re.findall(r"[a-z]+", f"{name} {cooking_method}".lower()))
    text = description.lower().replace("dry heat", "roasted").replace("moist heat", "boiled")
    found = set(re.findall(r"[a-z]+", text))
    asked_words, found_words = words_of(" ".join(asked)), words_of(text)

    skip = _COOKED | _RAW | _FILLER
    wanted = {w for w in words_of(name) if w not in skip}
    # The main noun counts twice: "rice" in "yellow rice", "breast" in "chicken breast".
    main = re.split(r",| with ", name.lower())[0].split()
    head = {w for w in words_of(" ".join(main[-1:])) if w in wanted}
    size = len(wanted) + len(head)
    coverage = (len(wanted & found_words) + len(head & found_words)) / size if size else 1.0
    bonus = -0.25 * (1 - coverage)

    is_raw, is_cooked = bool(found & _RAW), bool(found & _COOKED)
    conflict = False
    if asked & _COOKED:
        conflict = is_raw
        same = any(asked & group and found & group for group in _METHODS.values())
        bonus += -0.15 if is_raw else (0.05 if is_cooked else 0) + (0.04 if same else 0)
    elif asked & _RAW:
        conflict = is_cooked
        bonus += -0.15 if is_cooked else 0.05 if is_raw else 0

    # "chicken nuggets" or "canned tuna" ask for a processed food, so nothing counts against it.
    processed = bool(found_words & _PROCESSED) and not asked_words & _PROCESSED
    # USDA writes brands in capitals, for example PILLSBURY or McDONALD'S.
    brands = {w.lower() for w in re.findall(r"[A-Z]{4,}", description)}
    branded = bool(brands) and not any(b in w for b in brands for w in asked)
    bonus -= 0.12 * processed + 0.12 * branded
    if "meat and skin" in text and "skin" not in asked:
        bonus -= 0.03
    if ", skin (" in text and "skin" not in asked:  # skin alone, without the meat
        bonus -= 0.2
    if "added solution" in text or re.search(r"with (added )?salt", text):
        bonus -= 0.03
    return Fit(bonus, coverage == 1 and not (conflict or processed or branded))


def unit_weight(name: str, portions: Iterable[Portion]) -> float | None:
    """USDA grams for one piece of a countable food, or None when no portion fits."""
    name_words = words_of(name)
    # USDA describes a standard egg as large; for other foods medium is the typical size.
    size = "large" if "egg" in name_words else "medium"
    ranked = []
    for order, portion in enumerate(portions):
        text = portion.description.lower()
        words = words_of(text)
        raw_words = set(re.findall(r"[a-z]+", text))
        if (words | raw_words) & _AMOUNTS:
            continue
        if words & name_words:
            rank = 0
        elif text.startswith(size):
            rank = 1
        elif words & _PIECES:
            rank = 2
        elif text.startswith(_SIZES):
            rank = 3
        else:
            continue
        ranked.append((rank, size not in text, len(text), order, portion.gram_weight))
    return min(ranked)[-1] if ranked else None
