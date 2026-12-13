from alembic import context

from backend.app.database import db, schema

with db.connect() as connection:
    context.configure(connection=connection, target_metadata=schema)
    with context.begin_transaction():
        context.run_migrations()
