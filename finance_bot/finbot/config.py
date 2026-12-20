"""Explicit local configuration; imports never load the parent's .env."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_environment():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)


def database_path():
    value = Path(os.getenv("FINBOT_DB_PATH", "data/finance_bot_demo.db")).expanduser()
    path = value.resolve() if value.is_absolute() else (ROOT / value).resolve()
    if path.name in ("finance.db", "finance_v2.db"):
        raise ValueError("Pilih database demo baru; database lama tidak dimigrasikan.")
    return path


def allowed_users():
    raw = os.getenv("FINBOT_ALLOWED_USERS", "").strip()
    if not raw:
        return set()
    try:
        values = {int(v.strip()) for v in raw.split(",")}
        if any(v <= 0 for v in values):
            raise ValueError()
        return values
    except ValueError:
        raise ValueError("FINBOT_ALLOWED_USERS harus berisi ID positif dipisahkan koma.") from None
