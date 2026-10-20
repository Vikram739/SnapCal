"""Telegram interface only: turns messages and buttons into pipeline calls."""

import asyncio
import logging
import re
import time
import traceback
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import suppress
from datetime import UTC, datetime

import httpx
from sqlalchemy.exc import SQLAlchemyError
from telegram import (
    Bot,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    ReplyParameters,
    Update,
)
from telegram.error import BadRequest, NetworkError, RetryAfter, TelegramError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    ApplicationHandlerStop,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    TypeHandler,
    filters,
)
from telegram.request import BaseRequest

from app.amounts import FATS, NO_FAT, parse_fat_amount
from app.config import Settings
from app.llm import LLMError, on_wait, wait_text
from app.models import User
from app.nutrition import MAX_GRAMS, MIN_GRAMS, gram_options, parse_number
from app.pipeline import BadItem, FatQuestion, Job, Outcome, Pipeline, Question, Reply

log = logging.getLogger("snapcal.bot")
Context = ContextTypes.DEFAULT_TYPE
# Seconds between tries when the network fails: quick at first, then every 2 minutes for an hour.
RETRY_WAITS = [1, 3, 10, 30, 60] + [120] * 30
DB_WAITS = [1, 5, 15, 30, 60]
ALLOWED_UPDATES = ["message", "callback_query"]


def help_text(user: User | None) -> str:
    target = user.daily_target_kcal if user else None
    plate = user.plate_cm if user else None
    return (
        "Send me a photo of your meal and I will estimate foods, grams, calories and protein.\n\n"
        f"/target sets your daily calories (now {f'{target} kcal' if target else 'not set'})\n"
        f"/plate sets your plate diameter (now {f'{plate:g} cm' if plate else 'not set'})\n"
        "/today shows today's total\n"
        "/undo deletes the last meal"
    )


def describe(error: BaseException) -> str:
    """Error type and place, without the message, which could hold personal data."""
    frames = traceback.extract_tb(error.__traceback__)
    place = f"{frames[-1].filename}:{frames[-1].lineno}" if frames else "unknown"
    return f"{type(error).__name__} at {place}"


def explain(error: BaseException) -> str:
    """What failed, in plain words."""
    if isinstance(error, LLMError):
        return str(error)
    if isinstance(error, TelegramError):
        return "Telegram did not answer me."
    if isinstance(error, SQLAlchemyError | OSError):
        return "My database did not answer."
    return f"I hit a bug ({type(error).__name__}). The details are in my log."


# Sending


class MaybeSent(Exception):
    """The connection dropped after the message went out, so it may have arrived."""


async def with_retry[T](call: Callable[[], Awaitable[T]], once: bool = False) -> T:
    for wait in [*RETRY_WAITS, None]:
        try:
            return await call()
        except BadRequest:  # a NetworkError subclass, but trying again can not help
            raise
        except RetryAfter as error:
            if wait is None:
                raise
            seconds = error.retry_after
            wait = seconds if isinstance(seconds, int | float) else seconds.total_seconds()
        except NetworkError as error:
            never_left = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
            if once and not isinstance(error.__cause__, never_left):
                raise MaybeSent from error
            if wait is None:
                raise
            log.warning("telegram call failed: %s, retry in %ss", type(error).__name__, wait)
        await asyncio.sleep(wait)
    raise AssertionError("unreachable")


async def tell(
    bot: Bot,
    user_id: int,
    text: str,
    markup: InlineKeyboardMarkup | None = None,
    reply_to: int | None = None,
    once: bool = False,
) -> None:
    """The only way the bot sends text. once: never send a second copy, raise MaybeSent instead."""
    to = ReplyParameters(reply_to, allow_sending_without_reply=True) if reply_to else None
    await with_retry(
        lambda: bot.send_message(user_id, text, reply_markup=markup, reply_parameters=to), once
    )
    if bot_log["content"]:
        log.info("sent: %s", text.replace("\n", " / "))


bot_log = {"content": False}  # set from settings.log_content


async def say(update: Update, text: str, markup: InlineKeyboardMarkup | None = None) -> None:
    await tell(update.get_bot(), update.effective_user.id, text, markup)


def button(text: str, data: str) -> list[InlineKeyboardButton]:
    return [InlineKeyboardButton(text[:64], callback_data=data)]


def render_fat(question: FatQuestion) -> tuple[str, InlineKeyboardMarkup]:
    meal = question.meal_id
    if question.step == "kind":
        row = [
            InlineKeyboardButton(k.capitalize(), callback_data=f"{k}:{meal}")
            for k in question.options
        ]
        return "Which one is it?", InlineKeyboardMarkup([row])
    text = (
        "Oil, ghee or butter on your plate?\n"
        f"Count only what went into: {', '.join(question.foods)}."
    )
    if question.included:
        text += (
            f"\nDo not count it for: {', '.join(question.included)}. The fat is already included."
        )
    buttons = [
        InlineKeyboardButton(
            "None" if option == NO_FAT else option,
            callback_data=f"fat:{meal}:{place}",
        )
        for place, option in enumerate(question.options)
    ]
    rows = [buttons[i : i + 3] for i in range(0, len(buttons), 3)]
    return text, InlineKeyboardMarkup([*rows, button("Type amount", f"fatamount:{meal}")])


def render(outcome: Question | FatQuestion | Reply) -> tuple[str, InlineKeyboardMarkup]:
    if isinstance(outcome, FatQuestion):
        return render_fat(outcome)
    if isinstance(outcome, Reply):
        row = button("Confirm", f"ok:{outcome.meal_id}") + button("Edit", f"edit:{outcome.meal_id}")
        return outcome.text, InlineKeyboardMarkup([row])
    item = outcome.item_id
    if outcome.foods:
        text = f"Which {outcome.name} is it? The first one is my best guess."
        rows = [button(label, f"pick:{item}:{fdc_id}") for fdc_id, label in outcome.foods]
        rows.append(button("Type another name", f"find:{item}"))
    else:
        text = f"How many grams of {outcome.name}? My best guess is {outcome.grams:.0f} g."
        rows = [
            [
                InlineKeyboardButton(f"{g} g", callback_data=f"g:{item}:{g}")
                for g in gram_options(outcome.grams)
            ],
            button("Type grams", f"type:{item}"),
        ]
    if outcome.left > 1:
        text += f"\n{outcome.left} questions left for this meal."
    rows.append(button("Skip, use your best guesses", f"skip:{outcome.meal_id}"))
    return text, InlineKeyboardMarkup(rows)


async def deliver(bot: Bot, data: dict, user_id: int, outcome: Outcome) -> None:
    """Send a question or a result exactly once, then start the next photo if this one is done."""
    if outcome is None:
        await tell(bot, user_id, "This is already answered, or the meal was deleted.")
        return
    if not isinstance(outcome, Reply):
        watch(bot, data, user_id, outcome.meal_id, time.time() + data["question_seconds"])
        if outcome.intro:
            await tell(bot, user_id, outcome.intro, reply_to=outcome.message_id)
    text, markup = render(outcome)
    try:
        await tell(bot, user_id, text, markup, outcome.message_id, once=True)
        log.info("step 9: reply sent" if isinstance(outcome, Reply) else "step 5: question sent")
    except MaybeSent:
        log.warning("telegram may have lost a message, offering to show it again")
        await tell(
            bot,
            user_id,
            "My connection to Telegram dropped while I sent you a message about this photo. "
            "If you do not see that message above, tap Show it.",
            InlineKeyboardMarkup([button("Show it", f"show:{outcome.meal_id}")]),
            outcome.message_id,
        )
    if isinstance(outcome, Reply):
        spawn(data, pump(bot, data, user_id))


# Background work


def spawn(data: dict, work: Coroutine, group: str = "work") -> asyncio.Task:
    task = asyncio.create_task(work)
    data[group].add(task)
    task.add_done_callback(data[group].discard)
    return task


async def with_limit[T](work: Awaitable[T], seconds: float) -> T:
    """Like asyncio.timeout, but on wall clock time, which keeps running while a Mac sleeps."""
    deadline = time.time() + seconds
    task = asyncio.ensure_future(work)
    try:
        while not task.done():
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError
            await asyncio.wait({task}, timeout=min(left, 2))
        return task.result()
    finally:
        task.cancel()


async def db_retry[T](call: Callable[[], Awaitable[T]]) -> T:
    for wait in DB_WAITS:
        try:
            return await call()
        except (SQLAlchemyError, OSError) as error:
            log.warning("database call failed: %s, retry in %ss", type(error).__name__, wait)
            await asyncio.sleep(wait)
    return await call()


async def pump(bot: Bot, data: dict, user_id: int) -> None:
    """Work through the user's photo queue until it is empty or a question is open."""
    pipeline: Pipeline = data["pipeline"]
    try:
        while job := await db_retry(lambda: pipeline.claim_job(user_id)):
            await run_photo(bot, data, user_id, job)
    except Exception as error:
        log.error("queue stopped: %s", describe(error))
        await tell(
            bot,
            user_id,
            f"I could not go on with your photos. {explain(error)} "
            "They stay in the queue. Send /start to try again.",
        )


def wait_teller(bot: Bot, user_id: int) -> Callable[[float, bool], Awaitable[None]]:
    warned = False

    async def tell_wait(seconds: float, limited: bool) -> None:
        nonlocal warned
        if limited:
            left = wait_text(seconds)
            text = f"The free AI limit for this minute is used up. I go on by myself in {left}."
            await tell(bot, user_id, text)
        elif not warned:
            warned = True
            await tell(bot, user_id, "The AI service did not answer. I am trying again.")

    return tell_wait


async def run_photo(bot: Bot, data: dict, user_id: int, job: Job) -> None:
    """One photo from start to a question, a result or a clear error."""
    pipeline: Pipeline = data["pipeline"]

    async def fetch(file_id: str) -> bytes:
        file = await with_retry(lambda: bot.get_file(file_id))
        return bytes(await with_retry(file.download_as_bytearray))

    async with data["photo_lock"]:  # photos of all users share one AI limit
        if job.message_id not in data["announced"]:
            text = "Now looking at your meal from the queue."
            await tell(bot, user_id, text, reply_to=job.message_id)
        data["announced"].discard(job.message_id)
        on_wait.set(wait_teller(bot, user_id))
        limit = data["photo_seconds"]
        try:
            work = pipeline.handle_photo(user_id, job.file_id, fetch, job.message_id)
            outcome = await with_limit(work, limit)
        except Exception as error:
            log.error("photo failed: %s", describe(error))
            if isinstance(error, TimeoutError):
                reason = f"It took longer than {wait_text(limit)}, so I stopped."
            else:
                reason = explain(error)
            await db_retry(lambda: pipeline.end_job(job.id, failed=True))
            text = f"I could not finish this photo. {reason} Nothing was saved."
            await tell(bot, user_id, text, again(job.id), job.message_id)
            return
    await db_retry(lambda: pipeline.end_job(job.id))
    await deliver(bot, data, user_id, outcome)


def again(job_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([button("Try again", f"again:{job_id}")])


def watch(bot: Bot, data: dict, user_id: int, meal_id: int, deadline: float) -> None:
    """Close unanswered questions at the deadline. Every answer moves the deadline."""
    known = meal_id in data["deadlines"]
    data["deadlines"][meal_id] = deadline
    if not known:
        spawn(data, close_unanswered(bot, data, user_id, meal_id), "watchers")


async def close_unanswered(bot: Bot, data: dict, user_id: int, meal_id: int) -> None:
    while (left := data["deadlines"][meal_id] - time.time()) > 0:  # noqa: ASYNC110
        await asyncio.sleep(min(left, 30))  # short naps: timers stop while a Mac sleeps
    del data["deadlines"][meal_id]
    try:
        outcome = await db_retry(lambda: data["pipeline"].use_guesses(meal_id))
        if outcome is None:  # answered or deleted in the meantime
            return
        waited = wait_text(data["question_seconds"])
        text = f"No answer for {waited}, so I used my best guesses. Tap Edit to change them."
        await tell(bot, user_id, text)
        await deliver(bot, data, user_id, outcome)
    except Exception as error:
        log.error("closing a meal failed: %s", describe(error))
        await tell(bot, user_id, f"I could not finish your last meal. {explain(error)}")


async def resume(bot: Bot, data: dict) -> None:
    """After a restart: go on with the queue and keep the stored questions open."""
    pipeline: Pipeline = data["pipeline"]
    for meal_id, user_id, created_at in await pipeline.open_meals():
        age = (datetime.now(UTC) - created_at).total_seconds()
        left = max(data["question_seconds"] - age, 60)
        watch(bot, data, user_id, meal_id, time.time() + left)
    failed, users = await pipeline.recover_jobs()
    for job_id, user_id in failed:
        text = "I was stopped twice while working on this photo. Nothing was saved."
        spawn(data, tell(bot, user_id, text, again(job_id)))
    for user_id in users:
        spawn(data, pump(bot, data, user_id))


# Handlers


def pipeline_of(context: Context) -> Pipeline:
    return context.application.bot_data["pipeline"]


async def gate(update: Update, context: Context) -> None:
    """Runs first: drop strangers and repeated updates."""
    user = update.effective_user
    if user is None or user.id not in context.application.bot_data["allowed"]:
        raise ApplicationHandlerStop
    try:
        fresh = await pipeline_of(context).is_new_update(update.update_id)
    except Exception as error:
        log.error("dedupe failed: %s", describe(error))
        await say(update, f"I could not read your message. {explain(error)} Please send it again.")
        fresh = False
    if not fresh:
        raise ApplicationHandlerStop


async def on_photo(update: Update, context: Context) -> None:
    log.info("step 1: photo received")
    pipeline, data = pipeline_of(context), context.application.bot_data
    user_id, message_id = update.effective_user.id, update.message.message_id
    largest = max(update.message.photo, key=lambda size: size.width * size.height)
    async with data["intake_lock"]:  # two photos of one album arrive together
        busy = await pipeline.busy_with(user_id)
        await pipeline.add_job(user_id, largest.file_id, message_id)
        if busy is None:
            data["announced"].add(message_id)
    texts = {
        None: "Looking at your meal. This can take a minute.",
        "photo": "Got it. This photo is queued, I start it when the one before is done.",
        "question": "Got it. This photo is queued. Please answer the open question about your "
        "last meal first, then I start it.",
    }
    await tell(update.get_bot(), user_id, texts[busy], reply_to=message_id)
    spawn(data, pump(update.get_bot(), data, user_id))


async def on_help(update: Update, context: Context) -> None:
    user_id = update.effective_user.id
    await say(update, help_text(await pipeline_of(context).get_user(user_id)))
    data = context.application.bot_data
    spawn(data, pump(update.get_bot(), data, user_id))  # picks up a queue that had stopped


async def on_target(update: Update, context: Context) -> None:
    kcal = parse_number(" ".join(context.args), 500, 10000)
    if kcal is None:
        user = await pipeline_of(context).get_user(update.effective_user.id)
        now = user.daily_target_kcal if user else None
        text = "Send /target and a number from 500 to 10000. " + (
            f"Your target is {now} kcal." if now else "You have no target yet."
        )
    else:
        await pipeline_of(context).update_user(
            update.effective_user.id, daily_target_kcal=round(kcal)
        )
        text = f"Daily target set to {round(kcal)} kcal."
    await say(update, text)


async def on_plate(update: Update, context: Context) -> None:
    size = parse_number(" ".join(context.args), 5, 60)
    if size is None:
        text = "Send /plate and the diameter of your plate in cm, from 5 to 60."
    else:
        await pipeline_of(context).update_user(update.effective_user.id, plate_cm=size)
        text = f"Plate diameter set to {size:g} cm."
    await say(update, text)


async def on_today(update: Update, context: Context) -> None:
    await say(update, await pipeline_of(context).today(update.effective_user.id))


async def on_undo(update: Update, context: Context) -> None:
    user_id, data = update.effective_user.id, context.application.bot_data
    gone = await pipeline_of(context).undo(user_id)
    await say(update, "Last meal deleted." if gone else "There is no meal to delete.")
    spawn(data, pump(update.get_bot(), data, user_id))


async def show_foods(update: Update, pipeline: Pipeline, item_id: int, text: str) -> None:
    rows = [
        button(f"{c.description[:45]} ({c.kcal:.0f} kcal/100 g)", f"food:{item_id}:{c.fdc_id}")
        for c in await pipeline.candidates(text)
    ]
    rows.append(button("Type another name", f"find:{item_id}"))
    await say(update, f"These are the closest foods to {text}:", InlineKeyboardMarkup(rows))


FAT_AMOUNT_HELP = "Send the amount with its unit, like 1.5 tbsp, 2 tsp or 20 g. Or send none."


async def on_text(update: Update, context: Context) -> None:
    """Plain text is help, unless a question is open."""
    pipeline, user_id = pipeline_of(context), update.effective_user.id
    text = (update.message.text or "").strip()
    bot, data = update.get_bot(), context.application.bot_data
    user = await pipeline.get_user(user_id)
    item_id = user.awaiting_item_id if user else None
    meal_id = user.awaiting_meal_id if user else None
    if meal_id and user.awaiting_kind == "fat_amount":
        if amount := parse_fat_amount(text):
            outcome = await pipeline.answer_fat(user_id, meal_id, "amount", amount)
            await deliver(bot, data, user_id, outcome)
        else:
            await say(update, FAT_AMOUNT_HELP)
    elif meal_id and user.awaiting_kind == "fat_kind":
        if text.lower() in FATS:
            outcome = await pipeline.answer_fat(user_id, meal_id, "kind", text.lower())
            await deliver(bot, data, user_id, outcome)
        else:
            await say(update, "Please send oil, ghee or butter.")
    elif meal_id and user.awaiting_kind == "add":
        on_wait.set(wait_teller(bot, user_id))
        try:
            outcome = await pipeline.add_item(user_id, meal_id, text)
        except BadItem as error:
            await say(update, str(error))
            return
        # A question about the new item has set its own answer by now.
        if outcome is None or isinstance(outcome, Reply):
            await pipeline.update_user(user_id, awaiting_kind=None, awaiting_meal_id=None)
        await deliver(bot, data, user_id, outcome)
    elif item_id is None:
        await on_help(update, context)
    elif user.awaiting_kind == "grams":
        grams = parse_number(text, MIN_GRAMS, MAX_GRAMS)
        if grams is None:
            await say(update, f"Please send the grams as a number from {MIN_GRAMS} to {MAX_GRAMS}.")
            return
        await pipeline.update_user(user_id, awaiting_kind=None, awaiting_item_id=None)
        outcome = await pipeline.set_grams(user_id, item_id, grams)
        await deliver(update.get_bot(), context.application.bot_data, user_id, outcome)
    elif not 2 <= len(text) <= 80:
        await say(update, "Please send a food name of 2 to 80 letters.")
    else:
        await show_foods(update, pipeline, item_id, text)


async def drop_buttons(query: CallbackQuery) -> None:
    with suppress(TelegramError):  # cosmetic only
        await query.edit_message_reply_markup(None)


async def on_button(update: Update, context: Context) -> None:
    pipeline, user_id, query = pipeline_of(context), update.effective_user.id, update.callback_query
    bot, data = update.get_bot(), context.application.bot_data
    with suppress(TelegramError):  # refused when the press is old, for example after a sleep
        await query.answer()
    match = re.fullmatch(r"([a-z]+):(\d{1,18})(?::(\d{1,18}))?", query.data or "")
    if not match:
        return
    action, target, value = match[1], int(match[2]), int(match[3] or 0)
    log.info("button: %s", action)
    if action == "g" and MIN_GRAMS <= value <= MAX_GRAMS:
        outcome = await pipeline.set_grams(user_id, target, value, from_button=True)
        await drop_buttons(query)
        await deliver(bot, data, user_id, outcome)
    elif action in ("pick", "food"):
        outcome = await pipeline.set_food(user_id, target, value, only_open=action == "pick")
        await drop_buttons(query)
        await deliver(bot, data, user_id, outcome)
    elif action == "skip":
        outcome = await pipeline.use_guesses(target, user_id)
        await drop_buttons(query)
        await deliver(bot, data, user_id, outcome)
    elif action == "show":
        outcome = await pipeline.show_again(user_id, target)
        await drop_buttons(query)
        await deliver(bot, data, user_id, outcome)
    elif action == "fat":
        options = await pipeline.fat_options(user_id, target)
        chosen = options[value] if value < len(options) else None
        outcome = chosen and await pipeline.answer_fat(user_id, target, "amount", chosen)
        await drop_buttons(query)
        await deliver(bot, data, user_id, outcome)
    elif action in FATS:
        outcome = await pipeline.answer_fat(user_id, target, "kind", action)
        await drop_buttons(query)
        await deliver(bot, data, user_id, outcome)
    elif action == "fatamount":
        open_now = await pipeline.fat_options(user_id, target)
        await say(update, FAT_AMOUNT_HELP) if open_now else await deliver(bot, data, user_id, None)
    elif action == "add":
        if await pipeline.meal_items(user_id, target):
            await pipeline.update_user(
                user_id, awaiting_kind="add", awaiting_item_id=None, awaiting_meal_id=target
            )
            await say(
                update,
                "Send the food and the amount, like: rice 150 g, 2 eggs or oil 2 tbsp.",
            )
        else:
            await deliver(bot, data, user_id, None)
    elif action in ("type", "find"):
        if await pipeline.item_name(user_id, target) is None:
            await deliver(bot, data, user_id, None)
            return
        kind = "grams" if action == "type" else "food"
        await pipeline.update_user(user_id, awaiting_kind=kind, awaiting_item_id=target)
        await say(update, f"Send the {'grams as a number' if kind == 'grams' else 'food name'}.")
    elif action == "ok":
        if await pipeline.confirm(user_id, target):
            await drop_buttons(query)
            await say(update, "Confirmed. I will use this meal as a reference for similar meals.")
        else:
            await deliver(bot, data, user_id, None)
    elif action == "edit":
        if items := await pipeline.meal_items(user_id, target):
            rows = [button(f"{i.name}, {i.grams:.0f} g", f"item:{i.id}") for i in items]
            rows.append(button("Add item", f"add:{target}"))
            await say(update, "Which item do you want to change?", InlineKeyboardMarkup(rows))
        else:
            await deliver(bot, data, user_id, None)
    elif action == "item":
        row = button("Change grams", f"type:{target}") + button("Change food", f"match:{target}")
        await say(update, "What should change?", InlineKeyboardMarkup([row]))
    elif action == "match":
        if name := await pipeline.item_name(user_id, target):
            await show_foods(update, pipeline, target, name)
        else:
            await deliver(bot, data, user_id, None)
    elif action == "again":
        queued = await pipeline.retry_job(user_id, target)
        await drop_buttons(query)
        if queued:
            spawn(data, pump(bot, data, user_id))
        else:
            await say(update, "This photo is already in work or finished.")


async def on_error(update: object, context: Context) -> None:
    error = context.error
    log.error("update failed: %s", describe(error))
    if isinstance(update, Update) and update.effective_user:
        what = "handle that button" if update.callback_query else "handle that message"
        await say(update, f"I could not {what}. {explain(error)} Please try it again.")


def build_bot(
    settings: Settings, pipeline: Pipeline, request: BaseRequest | None = None
) -> Application:
    builder = ApplicationBuilder().token(settings.telegram_bot_token).concurrent_updates(True)
    if request is not None:
        builder = builder.request(request)
    else:
        builder = builder.connect_timeout(15).read_timeout(20).write_timeout(20).pool_timeout(10)
    if not settings.polling:
        builder = builder.updater(None)
    bot = builder.build()
    bot.bot_data.update(
        pipeline=pipeline,
        allowed=settings.allowed_telegram_user_ids,
        photo_lock=asyncio.Lock(),
        intake_lock=asyncio.Lock(),
        photo_seconds=settings.photo_timeout_seconds,
        question_seconds=settings.question_timeout_minutes * 60,
        announced=set(),  # photo messages that already got "Looking at your meal"
        deadlines={},
        work=set(),
        watchers=set(),
    )
    bot_log["content"] = settings.log_content
    private = filters.ChatType.PRIVATE
    bot.add_handler(TypeHandler(Update, gate), group=-1)
    bot.add_handler(CommandHandler("target", on_target, private))
    bot.add_handler(CommandHandler("plate", on_plate, private))
    bot.add_handler(CommandHandler("today", on_today, private))
    bot.add_handler(CommandHandler("undo", on_undo, private))
    bot.add_handler(MessageHandler(private & filters.PHOTO, on_photo))
    bot.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, on_text))
    bot.add_handler(MessageHandler(private, on_help))  # /start and everything else
    bot.add_handler(CallbackQueryHandler(on_button))
    bot.add_error_handler(on_error)
    return bot
