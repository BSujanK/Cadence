"""Why a lesson failed, lessons that wait for a recording, and dismissed flags.

Revision ID: 0005
Revises: 0003
"""

from alembic import op

revision = "0005"
down_revision = "0003"
branch_labels = None
depends_on = None


STATES = "'uploading','queued','running','ready','failed','deleting'"


def allow(states):
    op.execute("alter table lessons drop constraint lessons_state_check")
    op.execute(
        f"alter table lessons add constraint lessons_state_check check (state in ({states}))"
    )


def upgrade():
    op.execute("alter table lessons add column failure text")
    allow(STATES + ",'planned'")
    op.execute("alter table lessons add column dismissed text[] not null default '{}'")


def downgrade():
    # The older service has no planned state; a failed lesson keeps the replies it collected.
    op.execute("update lessons set state='failed' where state='planned'")
    allow(STATES)
    op.execute("alter table lessons drop column dismissed")
    op.execute("alter table lessons drop column failure")
