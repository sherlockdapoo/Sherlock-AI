alter table public.sherlock_cloud_training_status
  add column if not exists training_series_id bigint;

create table if not exists public.sherlock_cloud_training_reports (
  id bigint generated always as identity primary key,
  training_series_id bigint not null,
  run_id bigint,
  session_number integer not null default 1,
  steps bigint not null default 0,
  examples bigint not null default 0,
  examples_per_second double precision,
  loss double precision,
  validation_loss double precision,
  accuracy double precision,
  best_accuracy double precision,
  learning_rate double precision,
  dataset_revision text not null,
  recorded_at timestamptz not null default now()
);

create index if not exists sherlock_cloud_training_reports_series_id_id_idx
  on public.sherlock_cloud_training_reports (training_series_id, id);

alter table public.sherlock_cloud_training_reports enable row level security;

drop policy if exists "Public read Sherlock cloud training reports" on public.sherlock_cloud_training_reports;
create policy "Public read Sherlock cloud training reports"
  on public.sherlock_cloud_training_reports
  for select
  to anon, authenticated
  using (true);

grant select on public.sherlock_cloud_training_reports to anon, authenticated;
