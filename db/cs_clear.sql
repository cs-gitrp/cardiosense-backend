-- "Was this clear?" counters (api/clear.py). Run once in the Supabase SQL editor; running it again changes nothing.
-- A row is one page and two counts. There is deliberately no row per answer and no timestamp on an answer: a table of
-- individual presses would record when each person read each page, which with any other log narrows down who they
-- were. Two integers cannot. Row level security with no policy means the public (anon / publishable) key can do
-- nothing here; only the API's secret key can.
create table if not exists public.cs_clear (
  page  text primary key check (page ~ '^/[A-Za-z0-9/_-]{0,80}$'),
  yes   integer not null default 0 check (yes >= 0),
  no    integer not null default 0 check (no >= 0)
);
alter table public.cs_clear enable row level security;
revoke all on public.cs_clear from anon, authenticated;

-- Adding one, without reading the row first and without a second round trip. The API calls this through PostgREST
-- (POST /rest/v1/rpc/cs_clear_add). It is the only way the API writes here.
create or replace function public.cs_clear_add(p_page text, p_clear boolean)
returns void
language sql
security definer
set search_path = public
as $$
  insert into public.cs_clear (page, yes, no)
  values (p_page, case when p_clear then 1 else 0 end, case when p_clear then 0 else 1 end)
  on conflict (page) do update
    set yes = public.cs_clear.yes + case when p_clear then 1 else 0 end,
        no  = public.cs_clear.no  + case when p_clear then 0 else 1 end;
$$;
revoke all on function public.cs_clear_add(text, boolean) from anon, authenticated;

-- When counting began, kept as one row for the whole table rather than per answer.
create table if not exists public.cs_clear_meta (
  id     boolean primary key default true check (id),
  since  date not null default current_date
);
insert into public.cs_clear_meta (id) values (true) on conflict (id) do nothing;
alter table public.cs_clear_meta enable row level security;
revoke all on public.cs_clear_meta from anon, authenticated;
