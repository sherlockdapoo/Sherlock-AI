-- The cloud runner writes telemetry with the service_role key. These grants are
-- required for PostgREST upserts and append-only report inserts; RLS remains enabled.
grant select, insert, update on table public.sherlock_cloud_training_status to service_role;
grant select, insert on table public.sherlock_cloud_training_reports to service_role;
grant usage, select on sequence public.sherlock_cloud_training_reports_id_seq to service_role;
