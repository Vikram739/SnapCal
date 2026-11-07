CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE users (
    telegram_id BIGINT PRIMARY KEY,
    daily_target_kcal INTEGER CHECK (daily_target_kcal > 0),
    plate_cm DOUBLE PRECISION CHECK (plate_cm > 0),
    awaiting_kind TEXT CHECK (awaiting_kind IN ('grams', 'food')),
    awaiting_item_id BIGINT
);

CREATE TABLE foods (
    fdc_id BIGINT PRIMARY KEY,
    description TEXT NOT NULL,
    kcal DOUBLE PRECISION NOT NULL,
    protein DOUBLE PRECISION NOT NULL,
    fat DOUBLE PRECISION NOT NULL,
    carbs DOUBLE PRECISION NOT NULL,
    embedding VECTOR(384) NOT NULL
);
CREATE INDEX foods_embedding_idx ON foods USING hnsw (embedding vector_cosine_ops);

CREATE TABLE food_portions (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    fdc_id BIGINT NOT NULL REFERENCES foods (fdc_id) ON DELETE CASCADE,
    description TEXT NOT NULL,
    gram_weight DOUBLE PRECISION NOT NULL CHECK (gram_weight > 0)
);
CREATE INDEX food_portions_fdc_id_idx ON food_portions (fdc_id);

CREATE TABLE meals (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id BIGINT NOT NULL REFERENCES users (telegram_id) ON DELETE CASCADE,
    file_id TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('asking', 'matching', 'done')),
    confirmed BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX meals_user_created_idx ON meals (user_id, created_at);
-- Partial: only confirmed meals are ever searched.
CREATE INDEX meals_embedding_idx ON meals USING hnsw (embedding vector_cosine_ops) WHERE confirmed;

CREATE TABLE meal_items (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    meal_id BIGINT NOT NULL REFERENCES meals (id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    cooking_method TEXT NOT NULL DEFAULT '',
    grams DOUBLE PRECISION NOT NULL CHECK (grams > 0),
    confidence DOUBLE PRECISION NOT NULL,
    needs_grams BOOLEAN NOT NULL DEFAULT FALSE,
    user_confirmed BOOLEAN NOT NULL DEFAULT FALSE,
    fdc_id BIGINT REFERENCES foods (fdc_id),
    kcal DOUBLE PRECISION,
    protein DOUBLE PRECISION,
    fat DOUBLE PRECISION,
    carbs DOUBLE PRECISION
);
CREATE INDEX meal_items_meal_id_idx ON meal_items (meal_id);

ALTER TABLE users ADD FOREIGN KEY (awaiting_item_id) REFERENCES meal_items (id) ON DELETE SET NULL;

CREATE TABLE processed_updates (
    update_id BIGINT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
