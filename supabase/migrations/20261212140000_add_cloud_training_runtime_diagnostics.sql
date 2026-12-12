alter table public.sherlock_cloud_training_status
  add column if not exists runtime_profile jsonb,
  add column if not exists comparable_diagnostics jsonb,
  add column if not exists backend_reason text;

alter table public.sherlock_cloud_training_reports
  add column if not exists runtime_profile jsonb,
  add column if not exists comparable_diagnostics jsonb,
  add column if not exists backend_reason text;
