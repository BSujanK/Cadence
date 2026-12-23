"""The sweeper reads the database clock, so a caller cannot expire fresh data early.

Revision ID: 0003
Revises: 0002
"""

import importlib

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

first = importlib.import_module("versions.0001_tenants_lessons_jobs")
OLD = "cadence_sweep(timestamptz)"
SWEEP = """
create function cadence_sweep()
returns table(id uuid, tenant uuid, media jsonb, raw boolean)
language plpgsql security definer set search_path = public, pg_temp as $$
begin
  delete from sessions where expires <= now();
  update lessons set state = 'deleting'
  where state = 'uploading' and created <= now() - interval '24 hours';
  return query
    select l.id, l.tenant_id, l.media, false from lessons l where l.state = 'deleting'
    union all
    select l.id, l.tenant_id, l.media, true from lessons l
    join tenants t on t.id = l.tenant_id
    where l.state = 'ready' and l.media ? 'upload' and exists (
      select 1 from jobs j
      where j.lesson_id = l.id and j.kind = 'analyze' and j.state = 'done'
        and j.updated + make_interval(hours => t.raw_retention_hours) <= now());
end $$"""


def swap(drop, signature, body):
    role = first.app_role()
    op.execute(f"drop function {drop}")
    op.execute(body)
    op.execute(f"revoke all on function {signature} from public")
    op.execute(f"grant execute on function {signature} to {role}")


def upgrade():
    swap(OLD, "cadence_sweep()", SWEEP)


def downgrade():
    swap("cadence_sweep()", OLD, first.FUNCTIONS[OLD])
