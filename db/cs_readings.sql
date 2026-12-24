-- Synced readings (api/readings.py). Run once in the Supabase SQL editor; running it again changes nothing.
-- A row is one reading, encrypted in the browser with a key derived from the account and never sent here, so neither
-- this server nor anyone reading this table can open it. The only readable columns are the owner, an id the browser
-- chose, the size, and when it was last written.
--
-- Two layers guard who can read what, deliberately:
--   1. Row level security with a policy keyed to auth.uid(), so a browser holding a user's own token can reach only
--      that user's rows even if it talks to Supabase directly.
--   2. The API never relies on that: it verifies the token itself (api/accounts.py) and scopes every query by the
--      user id out of the token, because it connects with the secret key, which bypasses RLS by design.
-- Either layer alone would be enough; the point of both is that a mistake in one does not expose a person's readings.
create table if not exists public.cs_readings (
  user_id     uuid not null references auth.users (id) on delete cascade,
  id          text not null check (id ~ '^[A-Za-z0-9_-]{8,64}$'),
  data        text not null check (length(data) <= 2800000),
  bytes       integer not null check (bytes >= 0),
  created_at  timestamptz not null default now(),
  updated_at  timestamptz not null default now(),
  primary key (user_id, id)
);
create index if not exists cs_readings_user on public.cs_readings (user_id, updated_at desc);

alter table public.cs_readings enable row level security;

-- the browser, with the person's own token, may reach only their own rows
drop policy if exists cs_readings_own on public.cs_readings;
create policy cs_readings_own on public.cs_readings
  for all to authenticated
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

-- the anonymous (publishable) key can do nothing here at all
revoke all on public.cs_readings from anon;

-- Deleting the account deletes the readings: that is the `on delete cascade` above, so "delete my account" in Supabase
-- needs no extra step here and cannot leave orphans behind.
