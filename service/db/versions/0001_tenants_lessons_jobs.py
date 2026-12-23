"""Tenants, local accounts, lessons, job queue and row-level security.

Revision ID: 0001
Revises:
Create Date: 2026-12-23
"""

import os
import re

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TENANT_TABLES = [
    "users",
    "sessions",
    "lessons",
    "jobs",
    "stage_results",
    "replies",
    "votes",
    "explanations",
    "rooms",
    "audit",
]

TABLES = [
    """create table tenants(
      id uuid primary key,
      name text not null,
      region text,
      retention_days int not null default 365 check (retention_days > 0),
      raw_retention_hours int not null default 24 check (raw_retention_hours >= 0),
      created timestamptz not null default now())""",
    """create table users(
      id uuid primary key,
      tenant_id uuid not null references tenants(id) on delete cascade,
      issuer text not null,
      subject text not null,
      name text not null,
      email text,
      secret text,
      role text not null check (role in ('teacher','admin')),
      created timestamptz not null default now(),
      unique(issuer, subject),
      unique(id, tenant_id),
      check ((issuer = 'local') = (secret is not null)))""",
    """create table sessions(
      digest bytea primary key,
      user_id uuid not null,
      tenant_id uuid not null,
      expires timestamptz not null,
      foreign key (user_id, tenant_id) references users(id, tenant_id) on delete cascade)""",
    "create index sessions_expires on sessions(expires)",
    """create table lessons(
      id uuid primary key,
      tenant_id uuid not null,
      owner_id uuid not null,
      request text,
      created timestamptz not null default now(),
      state text not null
        check (state in ('uploading','queued','running','ready','failed','deleting')),
      progress smallint not null default 0 check (progress between 0 and 100),
      stage text not null,
      profile jsonb,
      report jsonb,
      rev int not null default 1,
      attempt int not null default 0,
      media jsonb not null default '{}',
      models jsonb not null default '{}',
      unique(owner_id, request),
      unique(id, tenant_id),
      foreign key (owner_id, tenant_id) references users(id, tenant_id),
      check (state in ('uploading','deleting') or (request is not null and profile is not null)))""",
    "create index lessons_owner_created on lessons(owner_id, created desc, id desc)",
    """create index lessons_sweep on lessons(state)
      where state in ('uploading','deleting','ready')""",
    """create table jobs(
      id bigserial primary key,
      tenant_id uuid not null,
      lesson_id uuid not null,
      kind text not null check (kind in ('analyze','explain')),
      state text not null default 'queued'
        check (state in ('queued','running','done','failed','cancelled')),
      attempt int not null default 0,
      lease_until timestamptz,
      worker text,
      error text,
      created timestamptz not null default now(),
      updated timestamptz not null default now(),
      foreign key (lesson_id, tenant_id) references lessons(id, tenant_id) on delete cascade,
      check (state <> 'running' or (worker is not null and lease_until is not null)))""",
    "create index jobs_claim on jobs(created, id) where state in ('queued','running')",
    """create unique index jobs_one_active on jobs(lesson_id, kind)
      where state in ('queued','running')""",
    """create table stage_results(
      lesson_id uuid not null,
      tenant_id uuid not null,
      stage text not null,
      model text not null,
      output_key text not null,
      duration_ms int not null,
      created timestamptz not null default now(),
      primary key (lesson_id, stage),
      foreign key (lesson_id, tenant_id) references lessons(id, tenant_id) on delete cascade)""",
    """create table replies(
      lesson_id uuid not null,
      tenant_id uuid not null,
      id text not null,
      body jsonb not null,
      seq bigserial not null,
      primary key (lesson_id, id),
      foreign key (lesson_id, tenant_id) references lessons(id, tenant_id) on delete cascade)""",
    """create table votes(
      lesson_id uuid not null,
      tenant_id uuid not null,
      item text not null,
      kind text not null,
      value int not null check (value in (-1, 1)),
      primary key (lesson_id, item),
      foreign key (lesson_id, tenant_id) references lessons(id, tenant_id) on delete cascade)""",
    """create table explanations(
      lesson_id uuid not null,
      tenant_id uuid not null,
      position int not null,
      body jsonb not null,
      primary key (lesson_id, position),
      foreign key (lesson_id, tenant_id) references lessons(id, tenant_id) on delete cascade)""",
    """create table rooms(
      id uuid primary key,
      tenant_id uuid not null,
      lesson_id uuid not null,
      token_digest bytea not null,
      expires timestamptz not null,
      info jsonb not null,
      closed timestamptz,
      foreign key (lesson_id, tenant_id) references lessons(id, tenant_id) on delete cascade)""",
    """create table audit(
      id bigserial primary key,
      tenant_id uuid not null references tenants(id) on delete cascade,
      user_id uuid,
      action text not null,
      target uuid,
      at timestamptz not null default now())""",
]

# An unset or reset custom setting reads as '' rather than null, so both mean "no tenant".
TENANT = """create function cadence_tenant() returns uuid language sql stable as $$
  select nullif(current_setting('cadence.tenant', true), '')::uuid $$"""

# The only cross-tenant reads and writes. They run as the table owner, which row-level
# security does not apply to, so each returns no more than its caller needs.
FUNCTIONS = {
    "cadence_local_user(text)": """
    create function cadence_local_user(login text)
    returns table(id uuid, tenant uuid, name text, secret text)
    language sql stable security definer set search_path = public, pg_temp as $$
      select id, tenant_id, name, secret from users
      where issuer = 'local' and subject = lower(login) $$""",
    "cadence_session(bytea)": """
    create function cadence_session(token bytea)
    returns table(id uuid, tenant uuid, name text, expires bigint)
    language sql stable security definer set search_path = public, pg_temp as $$
      select u.id, u.tenant_id, u.name, extract(epoch from s.expires)::bigint
      from sessions s join users u on u.id = s.user_id
      where s.digest = token and s.expires > now() $$""",
    "cadence_claim(text,interval,int,text)": """
    create function cadence_claim(me text, lease interval, attempts int, failed text)
    returns setof jobs
    language plpgsql security definer set search_path = public, pg_temp as $$
    declare
      claimed jobs;
    begin
      with spent as (
        update jobs set state = 'failed', error = 'lease expired', lease_until = null,
          updated = now()
        where state = 'running' and lease_until < now() and attempt >= attempts
        returning lesson_id)
      update lessons set state = 'failed', stage = failed
      where id in (select lesson_id from spent) and state = 'running';
      update jobs set state = 'running', attempt = attempt + 1, worker = me,
        lease_until = now() + lease, updated = now()
      where id = (
        select j.id from jobs j
        where j.state = 'queued'
          or (j.state = 'running' and j.lease_until < now() and j.attempt < attempts)
        order by j.created, j.id
        for update skip locked
        limit 1)
      returning * into claimed;
      if claimed.id is null then
        return;
      end if;
      update lessons set state = 'running', stage = 'Starting', progress = 0,
        attempt = claimed.attempt
      where id = claimed.lesson_id;
      return next claimed;
    end $$""",
    "cadence_sweep(timestamptz)": """
    create function cadence_sweep(at timestamptz)
    returns table(id uuid, tenant uuid, media jsonb, raw boolean)
    language plpgsql security definer set search_path = public, pg_temp as $$
    begin
      delete from sessions where expires <= at;
      update lessons set state = 'deleting'
      where state = 'uploading' and created <= at - interval '24 hours';
      return query
        select l.id, l.tenant_id, l.media, false from lessons l where l.state = 'deleting'
        union all
        select l.id, l.tenant_id, l.media, true from lessons l
        join tenants t on t.id = l.tenant_id
        where l.state = 'ready' and l.media ? 'upload' and exists (
          select 1 from jobs j
          where j.lesson_id = l.id and j.kind = 'analyze' and j.state = 'done'
            and j.updated + make_interval(hours => t.raw_retention_hours) <= at);
    end $$""",
}


def app_role():
    role = os.environ.get("CADENCE_APP_ROLE", "cadence_app")
    if not re.fullmatch("[a-z_][a-z0-9_]{0,62}", role):
        raise ValueError("CADENCE_APP_ROLE must be a lowercase SQL identifier.")
    return role


def upgrade():
    role = app_role()
    op.execute(f"""do $$ begin
      if not exists (select from pg_roles where rolname = '{role}') then
        create role {role} nologin nobypassrls;
      end if;
    end $$""")
    for statement in TABLES:
        op.execute(statement)
    op.execute(TENANT)
    op.execute("alter table tenants enable row level security")
    op.execute(
        "create policy tenant_isolation on tenants"
        " using (id = cadence_tenant()) with check (id = cadence_tenant())"
    )
    for table in TENANT_TABLES:
        op.execute(f"alter table {table} enable row level security")
        op.execute(
            f"create policy tenant_isolation on {table} using"
            " (tenant_id = cadence_tenant()) with check (tenant_id = cadence_tenant())"
        )
    for signature, body in FUNCTIONS.items():
        op.execute(body)
        op.execute(f"revoke all on function {signature} from public")
        op.execute(f"grant execute on function {signature} to {role}")
    op.execute(f"grant usage on schema public to {role}")
    op.execute(f"grant select, insert on tenants to {role}")
    op.execute(f"grant select, insert, update on users to {role}")
    op.execute(
        "grant select, insert, update, delete on "
        + ", ".join(t for t in TENANT_TABLES if t != "users")
        + f" to {role}"
    )
    op.execute(f"grant usage on all sequences in schema public to {role}")


def downgrade():
    for signature in FUNCTIONS:
        op.execute(f"drop function {signature}")
    for table in reversed(["tenants", *TENANT_TABLES]):
        op.execute(f"drop table {table} cascade")
    op.execute("drop function cadence_tenant()")
