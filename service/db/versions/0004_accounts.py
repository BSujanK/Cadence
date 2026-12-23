"""Account recovery codes.

Revision ID: 0004
Revises: 0003
"""

import importlib

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

first = importlib.import_module("versions.0001_tenants_lessons_jobs")
third = importlib.import_module("versions.0003_sweep_clock")

LOCAL_USER = "cadence_local_user(text)"
LOCAL_USER_BODY = """
create function cadence_local_user(login text)
returns table(id uuid, tenant uuid, name text, secret text, recovery text)
language sql stable security definer set search_path = public, pg_temp as $$
  select id, tenant_id, name, secret, recovery from users
  where issuer = 'local' and subject = lower(login) $$"""


def upgrade():
    op.execute("alter table users add column recovery text")
    third.swap(LOCAL_USER, LOCAL_USER, LOCAL_USER_BODY)


def downgrade():
    third.swap(LOCAL_USER, LOCAL_USER, first.FUNCTIONS[LOCAL_USER])
    op.execute("alter table users drop column recovery")
