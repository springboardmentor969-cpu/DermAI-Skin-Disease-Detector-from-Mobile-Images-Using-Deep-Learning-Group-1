import sqlite3
from pathlib import Path

con = sqlite3.connect(Path(__file__).parent / "dermai.db")


def add(table, name, ddl):
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    if name not in cols:
        con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
        print(f"Added {table}.{name}")


for name, ddl in [("requested_role", "VARCHAR"), ("phone", "VARCHAR"),
                  ("organization", "VARCHAR"), ("last_login_at", "DATETIME")]:
    add("users", name, ddl)
add("analyses", "risk_reasons", "JSON")
con.commit()
con.close()
print("Migration done")