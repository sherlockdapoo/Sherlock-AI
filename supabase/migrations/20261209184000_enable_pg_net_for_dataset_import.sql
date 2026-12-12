-- Restore the migration recorded in the linked Supabase database.
-- pg_net is used by the dataset import flow for asynchronous HTTP requests.
create extension if not exists pg_net with schema extensions;
