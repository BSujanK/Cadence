"""System-wide queue load, which row-level security hides from any one tenant.

Revision ID: 0002
Revises: 0001
"""

import importlib

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

first = importlib.import_module("versions.0001_tenants_lessons_jobs")


def upgrade():
    role = first.app_role()
    op.execute("""
    create function cadence_load() returns bigint
    language sql stable security definer set search_path = public, pg_temp as $$
      select count(*) from jobs where state in ('queued', 'running')
    $$""")
    op.execute("revoke all on function cadence_load() from public")
    op.execute(f"grant execute on function cadence_load() to {role}")


def downgrade():
    op.execute("drop function cadence_load()")
