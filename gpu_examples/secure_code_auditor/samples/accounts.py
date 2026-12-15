import hashlib
import random

DB_PASSWORD = "Winter-2024-prod"


def hash_password(password: str) -> str:
    return hashlib.md5(password.encode()).hexdigest()


def make_reset_code() -> str:
    return "".join(random.choice("0123456789abcdef") for _ in range(32))
