"""The photo flow. Steps 3 to 9 of the README live here, free of any chat code."""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app import amounts, nutrition, rag
from app.config import Settings
from app.llm import LLM, FoundItem, LLMError
from app.models import Food, Meal, MealItem, PhotoJob, ProcessedUpdate, User

log = logging.getLogger("snapcal.pipeline")
FetchPhoto = Callable[[str], Awaitable[bytes]]
Reference = tuple[bytes, list[tuple[str, float]]]  # past photo, confirmed (name, grams)


@dataclass
class Draft:
    name: str
    cooking_method: str
    grams: float
    confidence: float
    fdc_id: int
    # Set when the user should pick the food: the best guess first, then other matches.
    food_options: list[int]


@dataclass(frozen=True)
class Match:
    fdc_id: int
    top: list[rag.Candidate]
    direct: bool


@dataclass(frozen=True)
class Question:
    """The user must choose. Stored in meal_items, so it survives a restart."""

    meal_id: int
    item_id: int
    name: str
    grams: float
    left: int = 1  # open questions for this meal, this one included
    foods: tuple[tuple[int, str], ...] = ()  # (fdc_id, label) when the food is the question
    intro: str | None = None  # everything that was found, only with the first question
    message_id: int | None = None


@dataclass(frozen=True)
class FatQuestion:
    """Oil, ghee or butter. Stored in meals.needs_fat, so it survives a restart too."""

    meal_id: int
    step: str  # "amount" or "kind"
    options: tuple[str, ...]  # the last answer first
    foods: list[str]  # what the amount is for
    included: list[str]  # foods whose USDA entry already has the fat
    intro: str | None = None
    message_id: int | None = None


class BadItem(Exception):
    """A typed item can not be added. The text says why, in plain words."""


@dataclass(frozen=True)
class Reply:
    meal_id: int
    text: str
    message_id: int | None = None


@dataclass(frozen=True)
class Job:
    id: int
    file_id: str
    message_id: int | None


Outcome = (
    Question | FatQuestion | Reply | None
)  # None: nothing to do, for example a repeated button press


def search_text(name: str, cooking_method: str) -> str:
    if cooking_method and cooking_method.lower() not in name.lower():
        return f"{name}, {cooking_method}"
    return name


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        sessions: async_sessionmaker[AsyncSession],
        llm: LLM,
        embedder: rag.Embedder,
    ) -> None:
        self.settings = settings
        self.sessions = sessions
        self.llm = llm
        self.embedder = embedder

    # Step 2: dedupe

    async def is_new_update(self, update_id: int) -> bool:
        async with self.sessions.begin() as session:
            row = await session.scalar(
                insert(ProcessedUpdate)
                .values(update_id=update_id)
                .on_conflict_do_nothing()
                .returning(ProcessedUpdate.update_id)
            )
        return row is not None

    async def forget_old_updates(self) -> None:
        async with self.sessions.begin() as session:
            await session.execute(
                delete(ProcessedUpdate).where(
                    ProcessedUpdate.created_at < func.now() - func.make_interval(0, 0, 0, 7)
                )
            )

    # Steps 3 to 5: foods, similar meals, grams

    async def estimate(
        self,
        photo: bytes,
        plate_cm: float | None,
        find_references: Callable[[list[float]], Awaitable[list[Reference]]],
    ) -> tuple[list[float], list[Draft]]:
        found = await self.llm.find_foods(photo, plate_cm)  # step 3
        log.info("step 3: vision call 1 found %d foods", len(found))
        if not found:
            raise LLMError("I could not find any food in this photo.")
        vector = (await self.embedder.embed([", ".join(i.name for i in found)]))[0]
        references = await find_references(vector)  # step 4
        log.info("step 4: %d similar confirmed meals", len(references))
        new: list[FoundItem] = []
        second_look = bool(references) or self.llm.can_look_twice()
        if second_look:  # step 5
            review = await self.llm.review(photo, found, references)
            for wrong in review.wrong:  # replaced, not added: the food must not count twice
                found[wrong.index] = wrong.item
            for better in review.grams:
                found[better.index].est_grams = better.est_grams
                found[better.index].confidence = better.confidence
            names = [i.name for i in found]
            new = [m for m in review.missed if not nutrition.is_listed(m.name, names)]
            found += new
            log.info("step 5: %d names corrected", len(review.wrong))
        log.info(
            "step 5: second look %s, %d references, %d more foods",
            "done" if second_look else "skipped to stay in the token limit",
            len(references),
            len(new),
        )
        if second_look:
            vector = (await self.embedder.embed([", ".join(i.name for i in found)]))[0]
        matches = await self.match_foods([(self._search_name(i), self._method(i)) for i in found])
        drafts = []
        for item, match in zip(found, matches, strict=True):
            grams = item.est_grams
            if item.countable:
                async with self.sessions() as session:
                    portions = await rag.portions_for(session, match.fdc_id)
                unit = nutrition.unit_weight(item.name, portions)
                grams = nutrition.countable_grams(grams, unit, item.count)
            options = await self._food_options(item, match, grams)
            fdc_id = options[0] if options else match.fdc_id  # the first button is the best guess
            drafts.append(
                Draft(item.name, item.cooking_method, grams, item.confidence, fdc_id, options)
            )
        return vector, drafts

    async def _food_options(self, item: FoundItem, match: Match, grams: float) -> list[int]:
        """Up to 3 USDA foods to ask about, or nothing when the match is clear."""
        top, hot = match.top, nutrition.is_hot_dish(item.name)
        if nutrition.is_vague(item.name):
            # The search used the model's guess. Add what the vague name itself finds.
            core = nutrition.vague_core(item.name)
            words = nutrition.words_of(nutrition.usda_name(core))
            own = await self.candidates(core, self._method(item))
            own = [c for c in own if words & nutrition.words_of(c.description)]
            if bases := nutrition.dish_bases(core):
                own = [(await self.candidates(base, "cooked"))[0] for base in bases]
                if nutrition.is_vague(self._search_name(item)):
                    return [c.fdc_id for c in own]  # the model had no better guess
            top = own + top
        else:
            # Processed or raw entries for a plain cooked food are no real alternative.
            real = [c for c in top[:3] if c.clean] or top[:3]
            close = [c for c in real if c.score >= top[0].score - 0.1] or real[:1]
            kcal = [c.kcal for c in close]
            if match.direct or not nutrition.matches_disagree(
                kcal, grams, self.settings.min_question_kcal
            ):
                return []
        ranked = [c for c in match.top if c.fdc_id == match.fdc_id] + top
        ranked = [c for c in ranked if nutrition.is_ready(c.description, hot)] or ranked
        unique: dict[str, int] = {}  # USDA has several entries with the same description
        for candidate in ranked:
            unique.setdefault(candidate.description, candidate.fdc_id)
        return list(unique.values())[:3]

    @staticmethod
    def _method(item: FoundItem) -> str:
        """A curry or gravy without a method is still cooked: raw lentils have 3x the kcal."""
        return item.cooking_method or ("cooked" if nutrition.is_hot_dish(item.name) else "")

    @staticmethod
    def _search_name(item: FoundItem) -> str:
        known = nutrition.usda_name(item.name)
        name = known if known != item.name else item.usda_name or item.name
        return nutrition.vague_core(name) if nutrition.is_vague(name) else name

    async def _past_photos(
        self, user_id: int, vector: list[float], fetch: FetchPhoto
    ) -> list[Reference]:
        async with self.sessions() as session:
            meals = await rag.similar_meals(
                session, user_id, vector, self.settings.reference_threshold
            )
        references: list[Reference] = []
        for meal in meals:
            try:
                photo = await fetch(meal.file_id)
            except Exception as error:  # an old photo may be gone: go on without it
                log.warning("past photo not available: %s", type(error).__name__)
                continue
            # Cooking fat can not be seen in a photo, so it is no scale reference.
            foods = [i for i in meal.items if not amounts.fat_name(i.name)]
            references.append((photo, [(i.name, i.grams) for i in foods]))
        return references

    # Step 6: USDA match

    async def candidates(self, name: str, cooking_method: str = "") -> list[rag.Candidate]:
        name = nutrition.usda_name(name)
        vector = (await self.embedder.embed([search_text(name, cooking_method)]))[0]
        async with self.sessions() as session:
            return await rag.search_foods(session, vector, name, cooking_method)

    async def match_foods(self, foods: list[tuple[str, str]]) -> list[Match]:
        """Direct matches need no LLM. All others go into one call to save requests."""
        matches: dict[int, Match] = {}
        unsure: list[tuple[int, str, list[rag.Candidate]]] = []
        for index, (name, cooking_method) in enumerate(foods):
            top = await self.candidates(name, cooking_method)
            if not top:
                raise LLMError("The food database is empty. Run the seed script first.")
            if top[0].clean and nutrition.is_strong_match(
                top[0].similarity, self.settings.match_threshold
            ):
                matches[index] = Match(top[0].fdc_id, top, True)
            else:
                unsure.append((index, search_text(name, cooking_method), top))
        log.info("step 6: %d direct matches, %d for the text model", len(matches), len(unsure))
        if unsure:
            picks = await self.llm.pick_foods(
                [(text, [(c.fdc_id, c.description) for c in top]) for _, text, top in unsure]
            )
            for (index, _, top), pick in zip(unsure, picks, strict=True):
                matches[index] = Match(pick, top, False)
        return [matches[i] for i in range(len(foods))]

    # Step 7: math

    async def nutrients(
        self, session: AsyncSession, fdc_id: int, grams: float
    ) -> nutrition.Nutrients:
        food = await session.get_one(Food, fdc_id)
        per_100g = nutrition.Nutrients(food.kcal, food.protein, food.fat, food.carbs)
        return nutrition.for_grams(grams, per_100g)

    async def _calculate(self, session: AsyncSession, item: MealItem) -> None:
        result = await self.nutrients(session, item.fdc_id, item.grams)
        item.kcal, item.protein = result.kcal, result.protein
        item.fat, item.carbs = result.fat, result.carbs

    # The whole flow

    async def handle_photo(
        self, user_id: int, file_id: str, fetch: FetchPhoto, message_id: int | None = None
    ) -> Outcome:
        user = await self.update_user(user_id, awaiting_kind=None, awaiting_item_id=None)
        photo = await fetch(file_id)
        log.info("step 2: photo downloaded, %d KB", len(photo) // 1024)
        vector, drafts = await self.estimate(
            photo, user.plate_cm, lambda v: self._past_photos(user_id, v, fetch)
        )
        async with self.sessions() as session:
            kcal = [(await self.nutrients(session, d.fdc_id, d.grams)).kcal for d in drafts]
        # Saved before any question, so an answer still works after the server slept.
        meal = Meal(
            user_id=user_id,
            file_id=file_id,
            embedding=vector,
            status="asking",
            message_id=message_id,
            needs_fat="amount",  # dropped later when nothing was cooked in fat
        )
        meal.items = [
            MealItem(
                name=d.name,
                cooking_method=d.cooking_method,
                grams=d.grams,
                confidence=d.confidence,
                fdc_id=d.fdc_id,
                needs_food=bool(d.food_options),
                food_options=d.food_options,
                needs_grams=nutrition.needs_question(
                    d.confidence,
                    self.settings.confidence_threshold,
                    energy,
                    self.settings.min_question_kcal,
                ),
            )
            for d, energy in zip(drafts, kcal, strict=True)
        ]
        async with self.sessions.begin() as session:
            session.add(meal)
        return await self._advance(meal.id, first=True)

    async def _advance(self, meal_id: int, first: bool = False, note: str = "") -> Outcome:
        """Ask the next open question, or finish the meal (steps 7 to 9)."""
        async with self.sessions.begin() as session:
            meal = await session.get(Meal, meal_id, with_for_update=True)
            if meal is None or meal.status != "asking":
                return None
            # Food before grams, item by item. One item can have both questions.
            waiting = [(i, kind) for i in meal.items for kind in self._open(i)]
            item, kind = waiting[0] if waiting else (None, None)
            fat = await self._fat_question(session, meal, first)
            if fat and not item:
                kind = f"fat_{fat.step}"
            # Typed text answers the open question, also without pressing a button first.
            await session.execute(
                update(User)
                .where(User.telegram_id == meal.user_id)
                .values(
                    awaiting_kind=kind,
                    awaiting_item_id=item.id if item else None,
                    awaiting_meal_id=meal.id if kind else None,
                )
            )
            if item:
                left = len(waiting) + (fat is not None)
                log.info("step 5: question about %s, %d open", kind, left)
                return await self._question(session, meal, item, kind, left, first)
            if fat:
                log.info("step 5: question about %s", kind)
                return fat
            meal.needs_fat = None
            # Only meals saved by an older version can still miss a match here.
            todo = [i for i in meal.items if i.fdc_id is None]
            if todo:
                picks = await self.match_foods([(i.name, i.cooking_method) for i in todo])
                for item, match in zip(todo, picks, strict=True):
                    item.fdc_id = match.fdc_id
            for item in meal.items:
                await self._calculate(session, item)
            log.info("step 7: nutrients calculated for %d items", len(meal.items))
            meal.status = "done"  # step 8
            await session.flush()
            reply = await self._reply(session, meal, await self._is_repeated(session, meal), note)
        log.info("step 8: meal saved")
        return reply

    @staticmethod
    def _open(item: MealItem) -> list[str]:
        return ["food"] * item.needs_food + ["grams"] * item.needs_grams

    async def _question(
        self, session: AsyncSession, meal: Meal, item: MealItem, kind: str, left: int, first: bool
    ) -> Question:
        foods: tuple[tuple[int, str], ...] = ()
        if kind == "food":
            rows = await session.scalars(select(Food).where(Food.fdc_id.in_(item.food_options)))
            found = {f.fdc_id: f"{f.description[:45]} ({f.kcal:.0f} kcal/100 g)" for f in rows}
            foods = tuple((i, found[i]) for i in item.food_options if i in found)
        intro = self._intro(meal, left) if first else None
        return Question(
            meal.id, item.id, item.name, item.grams, left, foods, intro, meal.message_id
        )

    @staticmethod
    def _intro(meal: Meal, left: int) -> str:
        lines = [f"- {i.name}: about {i.grams:.0f} g" for i in meal.items]
        ask = "one thing" if left == 1 else f"{left} things"
        return "I found:\n" + "\n".join(lines) + f"\nI need to check {ask} with you."

    async def _fat_question(
        self, session: AsyncSession, meal: Meal, first: bool
    ) -> FatQuestion | None:
        if meal.needs_fat is None:
            return None
        ids = [i.fdc_id for i in meal.items]
        foods = {
            f.fdc_id: f for f in await session.scalars(select(Food).where(Food.fdc_id.in_(ids)))
        }
        asked, included = amounts.fat_scope(
            amounts.Cooked(
                i.name, i.cooking_method, foods[i.fdc_id].description, foods[i.fdc_id].fat
            )
            for i in meal.items
            if i.fdc_id in foods
        )
        if not asked:
            return None
        user = await session.get_one(User, meal.user_id, populate_existing=True)
        if meal.needs_fat == "amount":
            last, options = user.last_fat_amount, amounts.FAT_AMOUNTS
        else:
            last, options = user.last_fat_kind, tuple(amounts.FATS)
        options = tuple(dict.fromkeys([last, *options] if last else options))
        intro = self._intro(meal, 1) if first else None
        return FatQuestion(
            meal.id, meal.needs_fat, options, asked, included, intro, meal.message_id
        )

    async def fat_options(self, user_id: int, meal_id: int) -> tuple[str, ...]:
        """The buttons of the open amount question, in the order they were shown."""
        async with self.sessions() as session:
            meal = await session.get(Meal, meal_id)
            if meal is None or meal.user_id != user_id or meal.status != "asking":
                return ()
            question = await self._fat_question(session, meal, False)
            return question.options if question and question.step == "amount" else ()

    async def answer_fat(self, user_id: int, meal_id: int, step: str, value: str) -> Outcome:
        """One answer to the oil question. The fat becomes its own line of the meal."""
        async with self.sessions.begin() as session:
            meal = await session.get(Meal, meal_id, with_for_update=True)
            if (
                meal is None
                or meal.user_id != user_id
                or meal.status != "asking"
                or meal.needs_fat != step
            ):
                return None
            user = await session.get_one(User, user_id)
            if step == "amount":
                user.last_fat_amount = meal.fat_amount = value
                meal.needs_fat = None if value == amounts.NO_FAT else "kind"
            else:
                user.last_fat_kind, meal.needs_fat = value, None
                meal.items.append(
                    await self._fat_item(session, value, amounts.parse_amount(meal.fat_amount))
                )
        return await self._advance(meal_id)

    async def _fat_item(self, session: AsyncSession, name: str, amount: amounts.Amount) -> MealItem:
        fat = amounts.FATS[name]
        portions = await rag.portions_for(session, fat.portion_id)
        grams = amounts.amount_grams(name, amount, portions)
        if grams is None:
            raise BadItem(f"USDA has no weight for {amount} of {name}. Send it in grams.")
        return self._typed_item(name, amount, grams, fat.fdc_id)

    @staticmethod
    def _typed_item(name: str, amount: amounts.Amount, grams: float, fdc_id: int) -> MealItem:
        return MealItem(
            name=name,
            cooking_method="",
            grams=grams,
            amount=None if amount.unit == "g" else str(amount),
            confidence=1.0,
            fdc_id=fdc_id,
            user_confirmed=True,
        )

    async def add_item(self, user_id: int, meal_id: int, text: str) -> Outcome:
        """A typed food and amount, matched to USDA like the foods of a photo."""
        if not await self.meal_items(user_id, meal_id):
            return None
        typed = amounts.parse_food(text)
        if typed is None:
            raise BadItem("I need a food and an amount, like: rice 150 g, or 2 tbsp peanut butter.")
        name, amount = typed
        options: list[int] = []
        if fat := amounts.fat_name(name):
            async with self.sessions() as session:
                item = await self._fat_item(session, fat, amount)
        else:
            found = FoundItem(
                name=name,
                cooking_method=amounts.typed_method(name),
                countable=False,
                count=1,
                est_grams=100,
                confidence=1,
            )
            [match] = await self.match_foods([(self._search_name(found), self._method(found))])
            best = next(c.description for c in match.top if c.fdc_id == match.fdc_id)
            if nutrition.is_plain_entry(name, best):
                match = replace(match, direct=True)
            size = amount.count if amount.unit == "g" else found.est_grams
            options = await self._food_options(found, match, size)
            fdc_id, grams = await self._weigh(name, amount, match, options)
            item = self._typed_item(name, amount, grams, fdc_id)
            item.needs_food, item.food_options = bool(options), options
        async with self.sessions.begin() as session:
            meal = await session.get(Meal, meal_id, with_for_update=True)
            if meal is None or meal.status != "done":
                return None
            meal.items.append(item)
            # A vague name opens a question. Until it is answered the new item is not counted.
            meal.status, meal.confirmed = "asking", False
            await self._embed(meal)
        return await self._advance(meal_id)

    async def _weigh(
        self, name: str, amount: amounts.Amount, match: Match, options: list[int]
    ) -> tuple[int, float]:
        """The food and its grams. Some USDA entries have no spoon or cup weight, so an entry of
        the same food with about the same kcal may stand in."""
        kcal = {c.fdc_id: c.kcal for c in match.top}
        usual = kcal.get(match.fdc_id, 0)
        twins = [c.fdc_id for c in match.top if c.clean and abs(c.kcal - usual) <= 0.15 * usual]
        async with self.sessions() as session:
            for fdc_id in options or dict.fromkeys([match.fdc_id, *twins]):
                portions = await rag.portions_for(session, fdc_id)
                if grams := amounts.amount_grams(name, amount, portions):
                    return fdc_id, grams
        raise BadItem(
            f"USDA has no weight for {amount} of {name}. Send it in grams, like: {name} 100 g."
        )

    async def _embed(self, meal: Meal) -> None:
        names = ", ".join(i.name for i in meal.items if not amounts.fat_name(i.name))
        if names:
            meal.embedding = (await self.embedder.embed([names]))[0]

    async def show_again(self, user_id: int, meal_id: int) -> Outcome:
        """The open question or the result, for when Telegram may have lost it."""
        async with self.sessions() as session:
            meal = await session.get(Meal, meal_id)
            if meal is None or meal.user_id != user_id:
                return None
            if meal.status == "done":
                return await self._reply(session, meal)
        return await self._advance(meal_id, first=True)

    async def use_guesses(self, meal_id: int, user_id: int | None = None) -> Outcome:
        """Close all open questions with the best guess, so every photo gets a result."""
        async with self.sessions.begin() as session:
            meal = await session.get(Meal, meal_id, with_for_update=True)
            if meal is None or meal.status != "asking" or user_id not in (None, meal.user_id):
                return None
            for item in meal.items:
                item.needs_food = item.needs_grams = False
            # How much fat was used can not be guessed, so say that it is missing.
            skipped = await self._fat_question(session, meal, False)
            meal.needs_fat = None
        note = "Cooking fat is not counted. Use Edit, Add item to add it." if skipped else ""
        return await self._advance(meal_id, note=note)

    async def open_meals(self) -> list[tuple[int, int, datetime]]:
        """(meal id, user id, created at) of meals with open questions."""
        async with self.sessions() as session:
            rows = await session.execute(
                select(Meal.id, Meal.user_id, Meal.created_at).where(
                    Meal.status == "asking", Meal.message_id.is_not(None)
                )
            )
            return [tuple(row) for row in rows]

    # Step 9: reply

    async def _is_repeated(self, session: AsyncSession, meal: Meal) -> bool:
        """Two photos of one plate within half an hour."""
        twin = select(Meal.id).where(
            Meal.user_id == meal.user_id,
            Meal.id != meal.id,
            Meal.status == "done",
            Meal.created_at.between(meal.created_at - timedelta(minutes=30), meal.created_at),
            Meal.embedding.cosine_distance(meal.embedding) < 0.05,
        )
        return await session.scalar(twin.limit(1)) is not None

    async def _reply(
        self, session: AsyncSession, meal: Meal, repeated: bool = False, note: str = ""
    ) -> Reply:
        show = nutrition.show
        lines = []
        for i in meal.items:
            grams = f"{i.amount} ({show(i.grams)} g)" if i.amount else f"{show(i.grams)} g"
            protein = "" if amounts.fat_name(i.name) else f", {show(i.protein)} g protein"
            lines.append(f"{i.name}: {grams}, {show(i.kcal)} kcal{protein}")
        eaten = nutrition.total(
            nutrition.Nutrients(i.kcal, i.protein, i.fat, i.carbs) for i in meal.items
        )
        lines += ["", f"Meal: {show(eaten.kcal)} kcal, {show(eaten.protein)} g protein"]
        text = "\n".join(lines) + "\n" + await self._today(session, meal.user_id)
        if note:
            text += f"\n\n{note}"
        if repeated:
            text += (
                "\n\nThis looks like the same meal as your photo before. "
                "If it is, send /undo so it does not count twice."
            )
        return Reply(meal.id, text, meal.message_id)

    async def _today(self, session: AsyncSession, user_id: int) -> str:
        start, end = nutrition.day_bounds(datetime.now(UTC), self.settings.timezone)
        rows = await session.execute(
            select(MealItem.kcal, MealItem.protein, MealItem.fat, MealItem.carbs)
            .join(Meal, Meal.id == MealItem.meal_id)
            .where(
                Meal.user_id == user_id,
                Meal.status == "done",
                Meal.created_at >= start,
                Meal.created_at < end,
            )
        )
        eaten = nutrition.total(nutrition.Nutrients(*row) for row in rows)
        show = nutrition.show
        target = await session.scalar(
            select(User.daily_target_kcal).where(User.telegram_id == user_id)
        )
        if target is None:
            left = "Remaining: send /target with your daily calories first"
        else:
            left = f"Remaining: {show(nutrition.remaining(target, eaten.kcal))} kcal"
        return f"Today: {show(eaten.kcal)} kcal, {show(eaten.protein)} g protein\n{left}"

    async def today(self, user_id: int) -> str:
        async with self.sessions() as session:
            return await self._today(session, user_id)

    # Photo queue: one photo per user at a time, stored in the database.

    async def add_job(self, user_id: int, file_id: str, message_id: int) -> None:
        async with self.sessions.begin() as session:
            session.add(PhotoJob(user_id=user_id, file_id=file_id, message_id=message_id))

    async def busy_with(self, user_id: int) -> str | None:
        """ "photo" or "question" while an earlier photo is not finished."""
        async with self.sessions() as session:
            return await self._busy_with(session, user_id)

    async def _busy_with(self, session: AsyncSession, user_id: int) -> str | None:
        asking = select(Meal.id).where(
            Meal.user_id == user_id, Meal.status == "asking", Meal.message_id.is_not(None)
        )
        if await session.scalar(asking.limit(1)):
            return "question"
        jobs = select(PhotoJob.id).where(
            PhotoJob.user_id == user_id, PhotoJob.status.in_(["queued", "running"])
        )
        return "photo" if await session.scalar(jobs.limit(1)) else None

    async def claim_job(self, user_id: int) -> Job | None:
        """The oldest waiting photo, but only when nothing else of this user is open."""
        async with self.sessions.begin() as session:
            # Serializes two claims for the same user.
            await session.execute(select(func.pg_advisory_xact_lock(user_id)))
            running = select(PhotoJob.id).where(
                PhotoJob.user_id == user_id, PhotoJob.status == "running"
            )
            if await session.scalar(running.limit(1)):
                return None
            if await self._busy_with(session, user_id) == "question":
                return None
            job = await session.scalar(
                select(PhotoJob)
                .where(PhotoJob.user_id == user_id, PhotoJob.status == "queued")
                .order_by(PhotoJob.id)
                .limit(1)
            )
            if job is None:
                return None
            job.status, job.attempts = "running", job.attempts + 1
            return Job(job.id, job.file_id, job.message_id)

    async def end_job(self, job_id: int, failed: bool = False) -> None:
        where = PhotoJob.id == job_id
        async with self.sessions.begin() as session:
            if failed:
                await session.execute(update(PhotoJob).where(where).values(status="failed"))
            else:
                await session.execute(delete(PhotoJob).where(where))

    async def retry_job(self, user_id: int, job_id: int) -> bool:
        """Queue a failed photo again. A second press finds nothing."""
        async with self.sessions.begin() as session:
            found = await session.scalar(
                update(PhotoJob)
                .where(
                    PhotoJob.id == job_id,
                    PhotoJob.user_id == user_id,
                    PhotoJob.status == "failed",
                )
                .values(status="queued", attempts=0)
                .returning(PhotoJob.id)
            )
            return found is not None

    async def recover_jobs(self) -> tuple[list[tuple[int, int]], set[int]]:
        """After a restart: photos stopped twice, as (job, user), and the users to resume."""
        async with self.sessions.begin() as session:
            running = PhotoJob.status == "running"
            gave_up = await session.execute(
                update(PhotoJob)
                .where(running, PhotoJob.attempts >= 2)
                .values(status="failed")
                .returning(PhotoJob.id, PhotoJob.user_id)
            )
            failed = [(job_id, user_id) for job_id, user_id in gave_up]
            await session.execute(update(PhotoJob).where(running).values(status="queued"))
            waiting = select(PhotoJob.user_id).where(PhotoJob.status == "queued")
            return failed, set(await session.scalars(waiting))

    # User actions. Every lookup checks that the row belongs to the user.

    async def update_user(self, user_id: int, **values) -> User:
        async with self.sessions.begin() as session:
            statement = insert(User).values(telegram_id=user_id, **values)
            await session.execute(
                statement.on_conflict_do_update(index_elements=["telegram_id"], set_=values)
            )
            return await session.get_one(User, user_id)

    async def get_user(self, user_id: int) -> User | None:
        async with self.sessions() as session:
            return await session.get(User, user_id)

    async def _own_item(self, session: AsyncSession, user_id: int, item_id: int) -> MealItem | None:
        return await session.scalar(
            select(MealItem)
            .join(Meal, Meal.id == MealItem.meal_id)
            .where(MealItem.id == item_id, Meal.user_id == user_id)
            .with_for_update()
        )

    async def set_grams(
        self, user_id: int, item_id: int, grams: float, from_button: bool = False
    ) -> Outcome:
        async with self.sessions.begin() as session:
            item = await self._own_item(session, user_id, item_id)
            if item is None or (from_button and not item.needs_grams):
                return None
            meal = await session.get_one(Meal, item.meal_id)
            item.grams, item.needs_grams, item.user_confirmed = grams, False, True
            item.amount = None
            if meal.status == "done":
                meal.confirmed = False
                await self._calculate(session, item)
                await session.flush()
                return await self._reply(session, meal)
        return await self._advance(meal.id)

    async def set_food(
        self, user_id: int, item_id: int, fdc_id: int, only_open: bool = False
    ) -> Outcome:
        """Answers an open food question, or changes the food of a finished meal."""
        async with self.sessions.begin() as session:
            item = await self._own_item(session, user_id, item_id)
            food = await session.get(Food, fdc_id)
            if item is None or food is None:
                return None
            meal = await session.get_one(Meal, item.meal_id)
            asking = meal.status == "asking"
            if (asking or only_open) and not item.needs_food:
                return None
            item.name, item.cooking_method = food.description, ""
            if item.amount:  # a spoon or cup of the new food has another weight
                amount = amounts.parse_amount(item.amount)
                portions = await rag.portions_for(session, fdc_id)
                grams = amounts.amount_grams(food.description, amount, portions)
                item.grams, item.amount = (grams, item.amount) if grams else (item.grams, None)
            item.fdc_id, item.needs_food, item.user_confirmed = fdc_id, False, True
            if not asking:
                await self._embed(meal)
                meal.confirmed = False
                await self._calculate(session, item)
                await session.execute(
                    update(User)
                    .where(User.telegram_id == user_id)
                    .values(awaiting_kind=None, awaiting_item_id=None)
                )
                await session.flush()
                return await self._reply(session, meal)
        return await self._advance(meal.id)

    async def item_name(self, user_id: int, item_id: int) -> str | None:
        async with self.sessions() as session:
            item = await self._own_item(session, user_id, item_id)
            return search_text(item.name, item.cooking_method) if item else None

    async def meal_items(self, user_id: int, meal_id: int) -> list[MealItem]:
        async with self.sessions() as session:
            meal = await session.get(Meal, meal_id)
            owned = meal is not None and meal.user_id == user_id and meal.status == "done"
            return list(meal.items) if owned else []

    async def confirm(self, user_id: int, meal_id: int) -> bool:
        async with self.sessions.begin() as session:
            done = await session.scalar(
                update(Meal)
                .where(Meal.id == meal_id, Meal.user_id == user_id, Meal.status == "done")
                .values(confirmed=True)
                .returning(Meal.id)
            )
            if done:
                await session.execute(
                    update(MealItem).where(MealItem.meal_id == meal_id).values(user_confirmed=True)
                )
            return done is not None

    async def undo(self, user_id: int) -> bool:
        async with self.sessions.begin() as session:
            last = select(Meal.id).where(Meal.user_id == user_id).order_by(Meal.id.desc()).limit(1)
            gone = await session.scalar(
                delete(Meal).where(Meal.id == last.scalar_subquery()).returning(Meal.id)
            )
            return gone is not None
