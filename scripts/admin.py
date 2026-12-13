"""Promote a registered user while the API is stopped."""

import sys

from backend.app.database import db, users

if __name__ == "__main__":
    with db.begin() as conn:
        if (
            conn.execute(
                users.update().where(users.c.email == sys.argv[1].lower()).values(role="admin")
            ).rowcount
            != 1
        ):
            raise SystemExit("Register the email first")
