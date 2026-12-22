-- Share links (api/shares.py). Run once in the Supabase SQL editor; running it again changes nothing.
-- A row is an encrypted reading: the key is only in the link, so neither the server nor anyone reading this table can
-- open it. Row level security with no policy means the public (anon / publishable) key can do nothing here; only the
-- API's secret key can.
create table if not exists public.cs_shares (
  id           text primary key check (id ~ '^[A-Za-z0-9_-]{22}$'),
  data         text not null check (length(data) <= 2800000),
  revoke_hash  text not null check (revoke_hash ~ '^[0-9a-f]{64}$'),
  created_at   timestamptz not null default now(),
  expires_at   timestamptz not null check (expires_at <= created_at + interval '31 days')
);
create index if not exists cs_shares_expires_at on public.cs_shares (expires_at);
alter table public.cs_shares enable row level security;
revoke all on public.cs_shares from anon, authenticated;
