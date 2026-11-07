-- Word search next to the vector search: finds entries that contain every word of a food name.
CREATE INDEX foods_description_idx ON foods USING gin (to_tsvector('english', description));
