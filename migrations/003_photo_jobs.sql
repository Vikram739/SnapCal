-- One row per photo in work. Kept after a failure for the "Try again" button, and used at
-- startup to tell the user about a photo that was interrupted.
CREATE TABLE photo_jobs (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id BIGINT NOT NULL,
    file_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'failed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
