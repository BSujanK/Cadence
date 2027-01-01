"""Postgres job queue. A claimed job is leased to one worker until lease_until.

Every function takes an open connection, so job changes commit in the same
transaction as the lesson changes that go with them.
"""

from datetime import timedelta

LEASE = timedelta(minutes=2)
RENEW = 30
ATTEMPTS = 3
FAILED = "We could not finish. Check that the video plays, then try again."
MINE = "id=%s and worker=%s and state='running' and lease_until>now()"


def enqueue(c, tenant, lesson, kind="analyze"):
    c.execute(
        "insert into jobs(tenant_id,lesson_id,kind) values(%s,%s,%s)",
        (tenant, lesson, kind),
    )


def claim(c, worker):
    """Lease the oldest queued job, or a running one whose lease lapsed."""
    return c.execute(
        "select * from cadence_claim(%s,%s,%s,%s)", (worker, LEASE, ATTEMPTS, FAILED)
    ).fetchone()


def hold(c, job):
    """Lock the job if this worker still holds its lease. Writes for the job follow."""
    return bool(
        c.execute(
            f"select 1 from jobs where {MINE} for update", (job["id"], job["worker"])
        ).fetchone()
    )


def renew(c, job):
    return bool(
        c.execute(
            f"update jobs set lease_until=now()+%s,updated=now() where {MINE}",
            (LEASE, job["id"], job["worker"]),
        ).rowcount
    )


def finish(c, job, state, error=None):
    c.execute(
        "update jobs set state=%s,error=%s,lease_until=null,updated=now() where id=%s",
        (state, error, job["id"]),
    )


def release(c, job):
    """Return the job to the queue without spending an attempt."""
    c.execute(
        "update jobs set state='queued',attempt=greatest(attempt-1,0),worker=null,"
        "lease_until=null,updated=now() where id=%s",
        (job["id"],),
    )


def defer(c, job):
    """Return the job to the queue with its attempt spent, so ATTEMPTS still ends a crashing job."""
    c.execute(
        "update jobs set state='queued',worker=null,lease_until=null,updated=now() where id=%s",
        (job["id"],),
    )


def cancel(c, lesson):
    c.execute(
        "update jobs set state='cancelled',lease_until=null,updated=now()"
        " where lesson_id=%s and state in ('queued','running')",
        (lesson,),
    )
