"""Shared draft boundary for Telegram, direct routing, and ReAct tools."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from tools.expense_store import require_user
from tools.expense_validation import build_text_expenses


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
            from tools.receipt_pipeline import parse_expense_text
            parser = parse_expense_text
        return self.stage(user_id, parser(text), request_key)

    def stage_structured_text(self, user_id, items, request_key, *, tanggal=None, kategori="Lain-lain"):
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            raise ValueError("Daftar pengeluaran tidak valid.")
        rows = [dict(item, kategori_saran=item.get("kategori_saran", item.get("kategori", kategori))) for item in items]
        expenses = build_text_expenses({"transaksi": rows, "tanggal": tanggal})
        return self.stage(user_id, expenses, request_key)

    def stage_delete(self, user_id, request_key, *, expense_id=None):
        require_user(user_id)
        existing = self.store.by_request(user_id, request_key)
        if existing:
            return existing
        if expense_id is None:
            rows = self.store.list_expenses(user_id, "semua", limit=None)
        else:
            row = self.store.get_expense(user_id, expense_id)
            rows = [row] if row else []
        if not rows:
            raise ValueError("Tidak ada transaksi milikmu yang cocok.")
        return self.store.create_draft(user_id, request_key,
                                       {"expense_ids": [row["id"] for row in rows],
                                        "total_minor": sum(row["total_minor"] for row in rows)}, kind="delete")
