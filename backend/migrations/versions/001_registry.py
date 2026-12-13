"""Create the initial registry and experiment tables."""

from alembic import op

from backend.app.database import schema

revision = "001"
down_revision = None


def upgrade():
    schema.create_all(op.get_bind())


def downgrade():
    schema.drop_all(op.get_bind())
