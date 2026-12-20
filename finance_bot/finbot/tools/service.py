"""Prepare user-owned expense changes for explicit confirmation."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .store import require_user
from .validation import CATEGORIES, build_text_expenses, revise_receipt_total


@dataclass(frozen=True)
class ToolContext:
    service: "ExpenseService"
    user_id: int
    request_key: str


_tool_context = ContextVar("finance_tool_context", default=None)


@contextmanager
def tool_context(service, user_id, request_key):
    """Trusted application identity; never populated from LLM parameters."""
    token = _tool_context.set(ToolContext(service, require_user(user_id), request_key))
    try:
        yield
    finally:
        _tool_context.reset(token)


def current_context():
    context = _tool_context.get()
    if context is None:
        raise ValueError("Tool hanya dapat digunakan melalui sesi pengguna yang terverifikasi.")
    return context


class ExpenseService:
    def __init__(self, store):
        self.store = store

    def stage(self, user_id, expenses, request_key):
        require_user(user_id)
        if not isinstance(expenses, list) or not expenses or len(expenses) > 50:
            raise ValueError("Draf tidak memiliki transaksi yang valid.")
        for expense in expenses:
            self.store._check_expense(expense)
        return self.store.create_draft(user_id, request_key, {"expenses": expenses})

    def stage_text(self, user_id, text, request_key, *, parser=None):
        existing = self.store.by_request(user_id, request_key)
        if existing:
            return existing
        if parser is None:
            from .receipts import parse_expense_text
            parser = parse_expense_text
        return self.stage(user_id, parser(text), request_key)

    def stage_receipt(self, user_id, expense, request_key, *, photo_file_id=None):
        self.store._check_expense(expense, allow_partial=True)
        return self.store.create_draft(user_id, request_key, {"expenses": [expense], "photo_file_id": photo_file_id})

    def complete_receipt_total(self, user_id, draft, request_key, amount, *, footer=None):
        payload = dict(draft["payload"])
        expense, = payload["expenses"]
        revised = revise_receipt_total(expense, amount, source="baca_ulang" if footer else "pengguna")
        if footer:
            revised["baca_ulang_total"] = footer
        payload["expenses"] = [revised]
        return self.store.replace_receipt_draft(user_id, draft["id"], request_key, payload)

    def stage_category_change(self, user_id, request_key, expense_id, category):
        existing = self.store.by_request(user_id, request_key)
        if existing:
            return existing
        row = self.store.get_expense(user_id, expense_id)
        if not row or category not in CATEGORIES:
            raise ValueError("Transaksi atau kategori tidak ditemukan.")
        if row["kategori"] == category:
            raise ValueError(f"Transaksi #{expense_id} sudah tercatat di kategori {category}.")
        return self.store.create_draft(user_id, request_key, {"category_change": {
            "expense_id": expense_id, "nama": row["nama"], "from": row["kategori"], "to": category}})

    def stage_structured_text(self, user_id, items, request_key, *, tanggal=None, kategori="Lain-lain"):
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            raise ValueError("Daftar pengeluaran tidak valid.")
        rows = [dict(item, kategori_saran=item.get("kategori_saran", item.get("kategori", kategori))) for item in items]
        expenses = build_text_expenses({"transaksi": rows, "tanggal": tanggal})
        return self.stage(user_id, expenses, request_key)

    def stage_delete(self, user_id, request_key, *, expense_id=None, period="semua", latest=False):
        require_user(user_id)
        existing = self.store.by_request(user_id, request_key)
        if existing:
            return existing
        if expense_id is not None:
            row = self.store.get_expense(user_id, expense_id)
            rows = [row] if row else []
        else:
            rows = self.store.list_expenses(user_id, period, limit=1 if latest else None)
        if not rows:
            raise ValueError("Tidak ada transaksi milikmu yang cocok.")
        preview = [{key: row[key] for key in ("id", "tanggal", "nama", "total_minor")} for row in rows[:5]]
        scope = "transaksi terbaru" if latest else period.replace("_", " ") if expense_id is None else None
        return self.store.create_draft(user_id, request_key,
                                       {"expense_ids": [row["id"] for row in rows], "preview": preview,
                                        "scope": scope, "total_minor": sum(row["total_minor"] for row in rows)},
                                       kind="delete")
