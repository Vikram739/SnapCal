# SnapCal

An AI calorie tracker built on a vision LLM and retrieval-augmented generation (RAG). You send a meal
photo and get back foods, grams, calories, protein and the calories you have left today.

The LLM never produces nutrient numbers. It names foods, estimates grams and picks a database entry.
Every calorie and protein value comes from USDA FoodData Central and plain Python math. Telegram is
only the chat interface.

## What it does

- Finds the foods in a photo and estimates their weight
- Learns your portions: meals you confirm become references for later photos
- Shows you the list of foods first, then asks only about the ones it is not sure of: the grams, or
  which food it is when a name like "sauce" or "curry" fits several USDA entries
- Asks for oil, ghee or butter when something was cooked in fat, and lists it as its own line
- Keeps a daily total against your target

Commands: `/start`, `/target 2000`, `/plate 27` (plate diameter in cm), `/today`, `/undo`.

## How it works

![SnapCal flow](docs/snapcal-flow.svg)

1. You send a photo.
2. The webhook answers at once and works in the background. Repeated updates are dropped. Only the Telegram `file_id` is stored, never the image.
3. Vision call 1 scans the photo area by area and lists the foods, with grams and a confidence.
4. RAG 1 finds up to 2 similar confirmed meals.
5. Vision call 2 checks for missed foods and wrong names, and uses those meals to improve the grams. Countable foods use USDA portion weights. Low confidence means you get buttons. Questions are stored in the database, so they survive a restart.
6. RAG 2 finds the 5 best USDA foods with vector and word search, then ranks cooked, plain entries first for cooked foods. Strong matches are used directly, and one text LLM call picks from those 5 for all other foods.
7. Pure functions calculate calories, protein, fat and carbs.
8. The meal and its items are saved.
9. You get the result with Confirm and Edit buttons.

Photos are handled one at a time. A second photo is queued and you are told so. Every photo ends with
a result or a message that says what went wrong, with a "Try again" button. A photo may take 3 minutes
at most. A question that is not answered for 30 minutes is closed with the best guesses.

**Cooking fat.** The question leaves out foods whose USDA entry already has the fat, such as fried
plantain. Spoon weights are USDA portions. Your last answer is the first button.

**Add item.** Edit, then Add item, takes a food and an amount, like `rice 150 g`, `2 eggs` or
`oil 2 tbsp`. It uses the same USDA search as a photo.

Models: `qwen/qwen3.8-27b` (vision) and `openai/gpt-oss-120b` (text) on Groq. The provider chain is
configurable through `PROVIDERS`: on a rate limit, server error or timeout the next one is used.

## Where RAG is used

- **Step 4, similar past meals.** A single photo has no scale. Your own confirmed photos and grams give the vision model a reference for your plates and portions.
- **Step 6, nutrition match.** An LLM asked for calories can invent them. Retrieval limits the choice to real USDA foods, and the numbers are read from the database.

Both use `BAAI/bge-small-en-v1.5` embeddings (384 dimensions, run locally with fastembed) and cosine
search in Postgres with pgvector.

## Setup

1. **Telegram:** create a bot with @BotFather and copy the token. To find your numeric user id, send the bot a message and open `https://api.telegram.org/bot<TOKEN>/getUpdates`: it is `message.from.id`.
2. **Groq:** create an API key at https://console.groq.com/keys
3. **Neon:** create a free project at https://neon.com and copy the direct connection string (the one without `-pooler`).
4. **Seed the database** from your computer, with the Neon string in `DATABASE_URL`:
   `python -m scripts.seed_usda`. It applies the migrations, loads about 8,200 foods and is safe to repeat. Add `--sample 50` for a dry run.
5. **Render:** create a Blueprint from `render.yaml` and fill in `DATABASE_URL`, `TELEGRAM_BOT_TOKEN`, `ALLOWED_TELEGRAM_USER_IDS` and `GROQ_API_KEY`. The webhook is registered on startup.

The free Render service sleeps after 15 idle minutes, so the first message after a break is slower.

## Auto deploy to a server

The bot can also run on any small Linux server in polling mode, as a systemd service named `snapcal`.
Every push to `main` runs `.github/workflows/deploy.yml`: ruff and the tests first, then
`scripts/deploy.sh` on the server. Do not run `scripts/run.sh` with the same bot token at the same
time: Telegram allows one poller.

## Run locally

Needs Python 3.12 and Docker.

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # fill in your keys, keep POLLING=true
docker compose up -d --wait   # not needed with a Neon DATABASE_URL
python -m scripts.seed_usda
scripts/run.sh
```

The bot runs until you press Ctrl+C or close the terminal. On a Mac the script also prevents idle
sleep, but closing the lid still pauses the bot.

Use a separate bot for local work: polling removes the webhook of the bot it runs with.

## Tests

```sh
ruff check . && ruff format --check .
pytest
```

The integration tests run the whole photo flow against Postgres, with fake LLM and Telegram servers.
They recreate a database named `snapcal_test` and are skipped when Postgres is not running.

## Eval

`python -m evals.run_eval` runs steps 3 to 7 on `evals/images` and reports the mean absolute error and
percent error for grams and kcal. The two included images are drawings that only check that the eval
runs. For a real measurement add your own `name.jpg` and `name.json`:

```json
{"items": [{"name": "fried egg", "grams": 92, "kcal": 180}]}
```

## Cost

Zero: Groq, Render, Neon and Telegram all have free tiers, and embeddings run locally. The Groq free
tier allows 8,000 tokens per minute and 200,000 per day for each model. One image counts as 2,048 tokens, so a
photo costs about 5,700 tokens with the second look and 8,200 with past meals. A photo needs 2 vision requests, so
100 requests per day are about 50 photos. The bot tells you when
it has to wait.
