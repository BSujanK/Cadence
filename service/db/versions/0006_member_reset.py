"""Admin password resets, and audit actions for the lesson-flow events.

Revision ID: 0006
Revises: 0005
"""

import importlib

from alembic import op

accounts = importlib.import_module("versions.0004_accounts")

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

ADDED = [
    "member_reset",
    "checkin_planned",
    "transcript_edited",
    "flag_dismissed",
    "flag_restored",
    "notes_imported",
]


def allow(actions, valid=""):
    op.execute("alter table audit drop constraint audit_action")
    op.execute(
        "alter table audit add constraint audit_action check (action in ("
        + ", ".join(f"'{a}'" for a in actions)
        + f")) {valid}"
    )


def upgrade():
    allow(accounts.ACTIONS + ADDED)
    # Lets a lesson view be skipped cheaply when the same person opened it moments ago.
    op.execute(
        "create index audit_views on audit(user_id, target, at)"
        " where action = 'lesson_viewed'"
    )


def downgrade():
    op.execute("drop index audit_views")
    # Rows already written with the new actions stay; only new rows are checked.
    allow(accounts.ACTIONS, "not valid")
