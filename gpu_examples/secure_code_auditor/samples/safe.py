"""Safe code for testing the auditor. It should report nothing here."""
import ast
import sqlite3


def find_user(db: sqlite3.Connection, name: str) -> list:
    return db.execute("SELECT * FROM users WHERE name = ?", (name,)).fetchall()


def parse_numbers(text: str) -> list:
    return ast.literal_eval(text)
