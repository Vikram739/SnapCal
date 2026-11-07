-- Photos wait here until the one before is finished. Open questions live in meal_items.
ALTER TABLE photo_jobs ADD COLUMN message_id BIGINT;
ALTER TABLE photo_jobs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0;
ALTER TABLE photo_jobs DROP CONSTRAINT photo_jobs_status_check;
ALTER TABLE photo_jobs ADD CHECK (status IN ('queued', 'running', 'failed'));
ALTER TABLE photo_jobs ALTER COLUMN status SET DEFAULT 'queued';

-- The photo message a meal belongs to. Empty for meals from before the queue.
ALTER TABLE meals ADD COLUMN message_id BIGINT;
ALTER TABLE meal_items ADD COLUMN needs_food BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE meal_items ADD COLUMN food_options BIGINT[] NOT NULL DEFAULT '{}';
