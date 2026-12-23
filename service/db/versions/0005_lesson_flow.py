"""Why a lesson failed.

Revision ID: 0005
Revises: 0003
"""

from alembic import op

revision = "0005"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("alter table lessons add column failure text")


def downgrade():
    op.execute("alter table lessons drop column failure")
