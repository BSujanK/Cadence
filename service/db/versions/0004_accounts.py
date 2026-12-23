"""Account recovery, members, deletion, retention, an audit log and recorded consent.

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
SESSION = "cadence_session(bytea)"
SWEEP = "cadence_sweep()"
FUNCTIONS = {
    LOCAL_USER: """
    create function cadence_local_user(login text)
    returns table(id uuid, tenant uuid, name text, secret text, recovery text,
                  role text, must_change boolean)
    language sql stable security definer set search_path = public, pg_temp as $$
      select id, tenant_id, name, secret, recovery, role, must_change from users
      where issuer = 'local' and subject = lower(login) and state = 'active' $$""",
    SESSION: """
    create function cadence_session(token bytea)
    returns table(id uuid, tenant uuid, name text, expires bigint, role text,
                  must_change boolean)
    language sql stable security definer set search_path = public, pg_temp as $$
      select u.id, u.tenant_id, u.name, extract(epoch from s.expires)::bigint, u.role,
        u.must_change
      from sessions s join users u on u.id = s.user_id
      where s.digest = token and s.expires > now() and u.state = 'active' $$""",
    # Every column is qualified: the output columns id and tenant shadow bare names.
    SWEEP: """
    create function cadence_sweep()
    returns table(id uuid, tenant uuid, media jsonb, raw boolean)
    language plpgsql security definer set search_path = public, pg_temp as $$
    begin
      delete from sessions s where s.expires <= now();
      delete from users u where u.state = 'deleting'
        and not exists (select 1 from lessons l where l.owner_id = u.id);
      delete from tenants t where t.state = 'deleting'
        and not exists (select 1 from lessons l where l.tenant_id = t.id);
      -- Jobs before lessons, the order the worker locks them in. This also catches a
      -- lesson that an upload already in flight wrote after its owner was removed.
      update jobs j set state = 'cancelled', lease_until = null, updated = now()
      from lessons l join users u on u.id = l.owner_id
      where j.lesson_id = l.id and j.state in ('queued', 'running')
        and u.state = 'deleting' and l.state <> 'deleting';
      update lessons l set state = 'deleting'
      from users u
      where u.id = l.owner_id and u.state = 'deleting' and l.state <> 'deleting';
      update lessons l set state = 'deleting'
      where l.state = 'uploading' and l.created <= now() - interval '24 hours';
      -- The fixed 30-day bound is the shortest retention allowed and lets lessons_created
      -- narrow the scan before each tenant's own limit applies.
      update jobs j set state = 'cancelled', lease_until = null, updated = now()
      from lessons l join tenants t on t.id = l.tenant_id
      where j.lesson_id = l.id and j.state in ('queued', 'running')
        and l.state not in ('deleting', 'uploading')
        and l.created <= now() - interval '30 days'
        and l.created <= now() - make_interval(days => t.retention_days);
      with expired as (
        update lessons l set state = 'deleting'
        from tenants t
        where t.id = l.tenant_id and l.state not in ('deleting', 'uploading')
          and l.created <= now() - interval '30 days'
          and l.created <= now() - make_interval(days => t.retention_days)
        returning l.id, l.tenant_id)
      insert into audit(tenant_id, action, target, detail)
      select e.tenant_id, 'lesson_deleted', e.id, '{"reason": "retention"}' from expired e;
      return query
        select l.id, l.tenant_id, l.media, false from lessons l where l.state = 'deleting'
        union all
        select l.id, l.tenant_id, l.media, true from lessons l
        join tenants t on t.id = l.tenant_id
        where l.state = 'ready' and l.media ? 'upload' and exists (
          select 1 from jobs j
          where j.lesson_id = l.id and j.kind = 'analyze' and j.state = 'done'
            and j.updated + make_interval(hours => t.raw_retention_hours) <= now());
    end $$""",
}
ACTIONS = [
    "sign_in",
    "sign_out",
    "password_changed",
    "recovery_used",
    "member_created",
    "member_removed",
    "account_deleted",
    "upload",
    "lesson_viewed",
    "export",
    "lesson_deleted",
    "retention_changed",
    "checkin_started",
    "checkin_stopped",
]
EARLIER = {
    LOCAL_USER: first.FUNCTIONS[LOCAL_USER],
    SESSION: first.FUNCTIONS[SESSION],
    SWEEP: third.SWEEP,
}


def upgrade():
    role = first.app_role()
    op.execute("""alter table tenants add column state text not null default 'active'
      check (state in ('active', 'deleting'))""")
    op.execute(
        "update tenants set retention_days = least(greatest(retention_days, 30), 730)"
    )
    op.execute("alter table tenants drop constraint tenants_retention_days_check")
    op.execute("""alter table tenants add constraint tenants_retention_days_check
      check (retention_days between 30 and 730)""")
    op.execute(f"grant update (state, retention_days) on tenants to {role}")
    op.execute("create index lessons_created on lessons(created)")
    op.execute(
        "alter table audit add column detail jsonb not null default '{}', add column actor text,"
        " add constraint audit_action check (action in ("
        + ", ".join(f"'{a}'" for a in ACTIONS)
        + "))"
    )
    op.execute("create index audit_newest on audit(tenant_id, id desc)")
    op.execute("""alter table lessons add column consent text,
      add column consented timestamptz,
      add constraint lessons_consent check ((consent is null) = (consented is null))""")
    # The app role can add rows but cannot update, delete or truncate them, or write
    # another tenant's. It still sets the actor itself, and deleting a workspace removes
    # its rows by design, since that deletes all of the workspace's data.
    op.execute(f"revoke update, delete on audit from {role}")
    op.execute("""alter table users
      add column recovery text,
      add column must_change boolean not null default false,
      add column state text not null default 'active'
        check (state in ('active', 'deleting'))""")
    op.execute("create index users_deleting on users(id) where state = 'deleting'")
    for signature, body in FUNCTIONS.items():
        third.swap(signature, signature, body)


def refuse_lossy_downgrade():
    """0003 has nowhere to keep these, so dropping them would revive or unlock accounts."""
    found = (
        op.get_bind()
        .exec_driver_sql("""select
          (select count(*) from tenants where state='deleting'),
          (select count(*) from users where state='deleting'),
          (select count(*) from users where must_change),
          (select count(*) from users where recovery is not null)""")
        .one()
    )
    tenants, deleting, temporary, codes = found
    problems = []
    if tenants or deleting:
        problems.append(
            f"{tenants} workspaces and {deleting} accounts are being deleted. Keep the"
            " service running until the sweeper has removed them"
        )
    if temporary:
        problems.append(
            f"{temporary} accounts still have an admin-issued temporary password. Have"
            " them sign in and choose their own, or remove them"
        )
    if codes:
        problems.append(
            f"{codes} accounts have recovery codes, which 0003 cannot store, so the codes"
            " will stop working. To accept that, run: update users set recovery=null"
        )
    if problems:
        raise RuntimeError(
            "Not downgrading 0004: " + "; ".join(problems) + ". Then run it again."
        )


def downgrade():
    refuse_lossy_downgrade()
    for signature, body in EARLIER.items():
        third.swap(signature, signature, body)
    op.execute("""alter table users
      drop column state, drop column must_change, drop column recovery""")
    op.execute("alter table lessons drop column consented, drop column consent")
    op.execute(f"grant update, delete on audit to {first.app_role()}")
    op.execute("drop index audit_newest")
    op.execute(
        "alter table audit drop constraint audit_action, drop column detail, drop column actor"
    )
    op.execute("drop index lessons_created")
    op.execute(
        f"revoke update (state, retention_days) on tenants from {first.app_role()}"
    )
    op.execute("alter table tenants drop constraint tenants_retention_days_check")
    op.execute("""alter table tenants add constraint tenants_retention_days_check
      check (retention_days > 0)""")
    op.execute("alter table tenants drop column state")
