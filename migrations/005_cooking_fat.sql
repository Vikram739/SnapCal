-- The oil question of a meal: 'amount', then 'kind', then empty when it is answered.
ALTER TABLE meals ADD COLUMN needs_fat TEXT CHECK (needs_fat IN ('amount', 'kind'));
ALTER TABLE meals ADD COLUMN fat_amount TEXT;
-- The last answers, shown first next time.
ALTER TABLE users ADD COLUMN last_fat_amount TEXT;
ALTER TABLE users ADD COLUMN last_fat_kind TEXT;
-- The meal that typed text belongs to, for the oil question and "Add item".
ALTER TABLE users ADD COLUMN awaiting_meal_id BIGINT REFERENCES meals (id) ON DELETE SET NULL;
-- The household amount behind the grams, for example "2 tbsp".
ALTER TABLE meal_items ADD COLUMN amount TEXT;
ALTER TABLE users DROP CONSTRAINT users_awaiting_kind_check;
ALTER TABLE users ADD CHECK (awaiting_kind IN ('grams', 'food', 'fat_amount', 'fat_kind', 'add'));
