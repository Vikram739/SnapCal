<div align="center">

# SnapCal

**AI calorie tracker built on a vision LLM and retrieval-augmented generation (RAG) over USDA data.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](pyproject.toml)
[![Deploy](https://github.com/Vikram739/SnapCal/actions/workflows/deploy.yml/badge.svg?branch=main)](https://github.com/Vikram739/SnapCal/actions/workflows/deploy.yml)

</div>

## What it does

Send a photo of your meal. SnapCal replies with the foods, grams, calories, protein and the calories
you have left today.

**The LLM never produces a nutrition number.** It names foods, estimates grams and picks a database
entry. Every calorie and protein value comes from
[USDA FoodData Central](https://fdc.nal.usda.gov/) and plain Python math.

The chat runs in Telegram, which is only the interface.

## How it works

![SnapCal flow](docs/snapcal-flow.svg)

1. **Send photo.** You send a meal photo in the chat.
2. **Receive photo.** The backend drops repeated updates, queues the photo and downloads it.
3. **Find foods.** The vision model scans the plate and lists each food with grams and a confidence.
4. **Similar meals.** RAG 1 finds up to 2 of your confirmed meals that look alike.
5. **Decide grams.** A second look fixes missed or wrong foods. If it is still unsure, it asks you.
6. **Nutrition.** RAG 2 matches each food to a USDA entry.
7. **Do the math.** Pure functions calculate calories, protein, fat and carbs.
8. **Save meal.** The meal is stored, and once confirmed it helps with later photos.
9. **Reply.** You get the totals, with Confirm and Edit buttons.

The reasons behind the design are in [docs/DECISIONS.md](docs/DECISIONS.md).

## Where RAG is used

| | Retrieves | Why |
| --- | --- | --- |
| **RAG 1** | Your own confirmed meals, by vector similarity | One photo has no scale. Past photos with known grams give the vision model a reference. |
| **RAG 2** | USDA foods, by vector plus keyword search, then reranked | The model can only choose a real entry, so it can not invent nutrition values. |

Strong USDA matches are used directly. For the rest, one text LLM call picks from the 5 best entries,
limited by a strict JSON schema.

## Features

| Feature | What you get |
| --- | --- |
| Crowded plates | Area by area scan, plus a second look for missed or misnamed foods |
| Countable foods | Eggs, slices or rotis use USDA portion weights |
| Clarifying questions | Buttons for uncertain grams, and 3 USDA options for vague names like "curry" |
| Cooking fat | Asks for oil, ghee or butter, and skips foods whose USDA entry already includes it |
| Confirm | Saves the meal as a reference for later photos |
| Edit | Change grams, change food, or add an item such as `rice 150 g` or `oil 2 tbsp` |
| Daily target | Shows today's total and the calories remaining |
| Photo queue | One photo at a time. Photos and open questions survive a restart |
| Rate limits | Waits for the free AI limit, tells you how long, then goes on by itself |
| Clear errors | Each failure is explained, with a "Try again" button for photos |
| Private by default | Only allowed user ids get a reply. Photos are never stored, only their Telegram file id |

| Command | Use |
| --- | --- |
| `/start` | Help and your current settings |
| `/target 2000` | Set the daily calories |
| `/plate 27` | Set the plate diameter in cm, which helps to judge the size |
| `/today` | Today's total |
| `/undo` | Delete the last meal |

## Tech stack

| Part | Technology |
| --- | --- |
| Language | Python 3.12 |
| Vision LLM | `qwen/qwen3.8-27b` on Groq |
| Text LLM | `openai/gpt-oss-120b` on Groq |
| Embeddings | `BAAI/bge-small-en-v1.5`, 384 dimensions, run locally with fastembed |
| Vector search | pgvector with HNSW indexes and cosine distance |
| Database | PostgreSQL on Neon, SQLAlchemy 2 (async) and asyncpg |
| Backend | FastAPI, Uvicorn, Pydantic |
| Chat interface | python-telegram-bot |
| Testing | pytest, Ruff |
| CI/CD | GitHub Actions |
| Hosting | Oracle Cloud Always Free, systemd service in polling mode |

## Deployment

```text
push to main -> GitHub Actions: Ruff and tests -> SSH to the server -> scripts/deploy.sh
```

- The tests use a temporary Postgres with pgvector and fake AI and chat servers.
- [scripts/deploy.sh](scripts/deploy.sh) pulls, installs, migrates, restarts the service and checks its health.
- The bot polls for messages, so the server needs no open web port.
- Every part runs on a free tier.

## Run it yourself

You need Python 3.12 and three free accounts:

| Account | What to get |
| --- | --- |
| [Telegram](https://t.me/BotFather) | A bot token from BotFather |
| [Groq](https://console.groq.com/keys) | An API key |
| [Neon](https://neon.com) | A Postgres project and its direct connection string, without `-pooler` |

**1. Install**

```sh
git clone https://github.com/Vikram739/SnapCal.git
cd SnapCal
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

**2. Configure**

```sh
cp .env.example .env
```

Fill in the four required values and keep `POLLING=true`. To find your user id, send your bot a
message and open `https://api.telegram.org/bot<TOKEN>/getUpdates`: it is `message.from.id`.

**3. Load the USDA data.** This also creates the tables. It loads about 8,200 foods and is safe to repeat.

```sh
python -m scripts.seed_usda
```

**4. Run**

```sh
scripts/run.sh
```

The script applies new migrations and starts the bot. To only migrate, use `python -m scripts.migrate`.
Run one copy per bot token, because Telegram allows one poller.

## Configuration

All settings are listed in [.env.example](.env.example).

| Variable | Meaning |
| --- | --- |
| `DATABASE_URL` | **Required.** Postgres connection string |
| `TELEGRAM_BOT_TOKEN` | **Required.** Token of your bot |
| `ALLOWED_TELEGRAM_USER_IDS` | **Required.** Comma separated user ids. Everyone else is ignored |
| `GROQ_API_KEY` | **Required.** Key for the AI models |
| `POLLING` | True for polling, false for webhook mode |
| `WEBHOOK_SECRET` | Webhook mode only: secret that protects the endpoint |
| `PUBLIC_URL` | Webhook mode only: public address of the app |
| `RENDER_EXTERNAL_URL` | Webhook mode only: used when `PUBLIC_URL` is empty |
| `TIMEZONE` | Decides when a new day starts |
| `CONFIDENCE_THRESHOLD` | Below this confidence the bot asks for the grams |
| `QUESTION_TIMEOUT_MINUTES` | After this time open questions are closed with the best guess |
| `MIN_QUESTION_KCAL` | Uncertain foods below this are not asked about |
| `MATCH_THRESHOLD` | Similarity at which a USDA match needs no LLM |
| `REFERENCE_THRESHOLD` | Similarity at which a past meal is used as a reference |
| `PHOTO_TIMEOUT_SECONDS` | Time limit for one photo |
| `LOG_CONTENT` | Logs AI answers and bot messages, for local debugging only |
| `LLM_TIMEOUT_SECONDS` | Time limit for one AI request |
| `LLM_MAX_WAIT_SECONDS` | Longest wait for a rate limit |
| `LLM_MAX_OUTPUT_TOKENS` | Longest AI answer |
| `PROVIDERS` | Ordered list of AI providers as JSON. The next one is used when one fails |
| `FASTEMBED_CACHE_PATH` | Folder for the embedding model |
| `TEST_DATABASE_URL` | Tests only: server for the temporary test database |

## Tests

```sh
docker compose up -d --wait   # local Postgres with pgvector
ruff check . && ruff format --check .
pytest
```

The tests run the whole photo flow with fake AI and Telegram servers, so they need no keys.

`python -m evals.run_eval` measures the grams and calorie error on `evals/images`. It needs a seeded
database and a Groq key. The two included images are drawings that only check that the eval runs: add
your own photos for a real measurement.

## Project structure

```text
app/
  bot.py          chat interface: messages, buttons, photo queue
  pipeline.py     the photo flow from detection to reply
  llm.py          AI calls, provider fallback, rate limits
  prompts.py      prompts
  rag.py          embeddings, USDA search, similar meals
  nutrition.py    nutrition math and matching rules
  amounts.py      typed amounts and cooking fat
  main.py         FastAPI app and startup
evals/            accuracy measurement
migrations/       SQL schema
scripts/          seed, migrate, run, deploy
tests/            unit and integration tests
docs/             flow diagram and design decisions
```

## Limitations

- Grams are estimated from a photo. Hidden ingredients and depth can not be seen, so check the result.
- USDA has few mixed or regional dishes. A curry is matched by its main ingredient.
- The free Groq tier allows about 50 photos a day, and several photos in a row have to wait.
- SnapCal is not medical or dietary advice.

## License

[MIT](LICENSE)
