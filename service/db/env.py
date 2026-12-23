import os

from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

url = context.config.get_main_option("sqlalchemy.url") or os.environ.get(
    "CADENCE_ADMIN_URL", ""
)
if not url.startswith("postgresql://"):
    raise SystemExit("Set CADENCE_ADMIN_URL to the owner's postgresql:// URL.")
engine = create_engine(
    url.replace("postgresql://", "postgresql+psycopg://", 1), poolclass=NullPool
)
with engine.connect() as connection:
    # One transaction for the whole run, so a downgrade that refuses part-way changes nothing.
    context.configure(connection=connection, transaction_per_migration=False)
    with context.begin_transaction():
        context.run_migrations()
