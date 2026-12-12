create table if not exists public.sherlock_cloud_training_status (
  singleton boolean primary key default true check (singleton),
  run_id bigint,
  workflow_run_url text,
  status text not null default 'idle' check (status in ('idle','queued','running','paused','completed','failed','cancelled')),
  session_number integer not null default 0,
  sessions_total integer not null default 0,
  steps bigint not null default 0,
  examples bigint not null default 0,
  examples_per_second double precision,
  loss double precision,
  validation_loss double precision,
  accuracy double precision,
  best_accuracy double precision,
  learning_rate double precision,
  optimizer text,
  backend text,
  dataset_revision text,
  model_compatibility text,
  checkpoint_sha256 text,
  checkpoint_bytes bigint,
  checkpoint_saved_at timestamptz,
  report_history jsonb not null default '[]'::jsonb,
  message text,
  updated_at timestamptz not null default now()
);

alter table public.sherlock_cloud_training_status enable row level security;

drop policy if exists "Public read Sherlock cloud training status" on public.sherlock_cloud_training_status;
create policy "Public read Sherlock cloud training status"
  on public.sherlock_cloud_training_status
  for select
  to anon, authenticated
  using (true);

grant select on public.sherlock_cloud_training_status to anon, authenticated;

insert into public.sherlock_cloud_training_status (singleton, status, message)
values (true, 'idle', 'Waiting for the first cloud training heartbeat.')
on conflict (singleton) do nothing;

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('sherlock-model-checkpoints', 'sherlock-model-checkpoints', false, 52428800,
        array['application/json','application/octet-stream'])
on conflict (id) do update
set public = false,
    file_size_limit = excluded.file_size_limit,
    allowed_mime_types = excluded.allowed_mime_types;
