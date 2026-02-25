-- EVOCA — PostgreSQL initialization
-- Run automatically by Docker Compose on first boot

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create indexes not handled by SQLAlchemy
-- (SQLAlchemy creates the tables; this adds extras)

-- Full text search index on memories
-- (created after tables exist)
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'memories') THEN
    CREATE INDEX IF NOT EXISTS idx_memories_combined_text
      ON memories USING GIN(to_tsvector('english', COALESCE(combined_text, '')));
  END IF;
END $$;
