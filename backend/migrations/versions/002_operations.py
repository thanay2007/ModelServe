"""Persist lifecycle records and recoverable lab jobs."""

from alembic import op
from backend.app.database import events, pending, prediction_keys

revision = "002"
down_revision = "001"


def upgrade():
    for table in (events, pending, prediction_keys):
        table.create(op.get_bind(), checkfirst=True)


def downgrade():
    for table in (prediction_keys, pending, events):
        table.drop(op.get_bind(), checkfirst=True)
