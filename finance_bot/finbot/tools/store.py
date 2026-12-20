"""User-scoped, atomic storage for standalone Finance-Bot. Import does no I/O.

Legacy finance.db is intentionally neither opened nor migrated automatically.
Money is stored as integer minor units (1 rupiah = 100 minor units).
"""

import json
import os
import sqlite3
import uuid
import time
import copy
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from calendar import monthrange


from ..config import database_path
from .validation import CATEGORIES


class PendingDraftError(ValueError):
    pass


def require_user(user_id):
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("Identitas pengguna Telegram wajib berasal dari aplikasi.")
    return user_id


def period_dates(period, *, today=None):
    today = today or date.today()
    if period == "hari_ini":
        return today.isoformat(), today.isoformat()
    if period == "kemarin":
        yesterday = today - timedelta(days=1)
        return yesterday.isoformat(), yesterday.isoformat()
    if period in ("minggu_ini", "minggu_lalu"):
        monday = today - timedelta(days=today.weekday())
        if period == "minggu_lalu":
            return (monday - timedelta(days=7)).isoformat(), (monday - timedelta(days=1)).isoformat()
        return monday.isoformat(), today.isoformat()
    if period == "bulan_lalu":
        today = today.replace(day=1) - timedelta(days=1)
        period = "bulan_ini"
    if period == "bulan_ini":
        return today.replace(day=1).isoformat(), today.replace(day=monthrange(today.year, today.month)[1]).isoformat()
    if period == "semua":
        return "0001-01-01", "9999-12-31"
    try:
        parsed = date.fromisoformat(period + "-01")
        return parsed.isoformat(), parsed.replace(day=monthrange(parsed.year, parsed.month)[1]).isoformat()
    except (ValueError, TypeError) as exc:
        raise ValueError("Periode tidak dikenali.") from exc


class ExpenseStore:
    def __init__(self, path=None):
        self.path = Path(path).resolve() if path else database_path()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            legacy = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='transaksi'").fetchone()
            if legacy:
                raise ValueError("Database legacy tidak boleh digunakan; pilih FINBOT_DB_PATH baru.")
            old = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='expenses'").fetchone()
            marker = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='finbot_meta'").fetchone()
            if old and not marker:
                raise ValueError("Database aplikasi lain tidak dimigrasikan otomatis. Pilih database demo baru.")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS app_users (
                    user_id INTEGER PRIMARY KEY CHECK(user_id > 0),
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE IF NOT EXISTS expense_drafts (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES app_users(user_id),
                    request_key TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK(kind IN ('expense', 'delete')),
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','confirmed','cancelled')),
                    result_json TEXT,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    UNIQUE(user_id, request_key)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_pending_per_user
                    ON expense_drafts(user_id) WHERE status='pending';
                CREATE TABLE IF NOT EXISTS expenses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES app_users(user_id),
                    draft_id TEXT NOT NULL REFERENCES expense_drafts(id),
                    ordinal INTEGER NOT NULL,
                    nama TEXT NOT NULL,
                    sumber TEXT NOT NULL CHECK(sumber IN ('teks','struk')),
                    merchant TEXT,
                    tanggal TEXT NOT NULL,
                    kategori TEXT NOT NULL,
                    total_minor INTEGER NOT NULL CHECK(total_minor > 0),
                    validation_status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    UNIQUE(draft_id, ordinal)
                );
                CREATE INDEX IF NOT EXISTS expenses_owner_date ON expenses(user_id, tanggal);
                CREATE TABLE IF NOT EXISTS expense_items (
                    id INTEGER PRIMARY KEY,
                    expense_id INTEGER NOT NULL REFERENCES expenses(id) ON DELETE CASCADE,
                    line_no INTEGER NOT NULL,
                    nama_asli TEXT,
                    nama TEXT NOT NULL,
                    qty TEXT,
                    harga_minor INTEGER,
                    subtotal_minor INTEGER,
                    UNIQUE(expense_id, line_no)
                );
                CREATE TABLE IF NOT EXISTS user_budgets (
                    user_id INTEGER NOT NULL REFERENCES app_users(user_id),
                    kategori TEXT NOT NULL,
                    nominal_minor INTEGER NOT NULL CHECK(nominal_minor > 0),
                    PRIMARY KEY(user_id, kategori)
                );
                CREATE TABLE IF NOT EXISTS finbot_meta (version INTEGER NOT NULL);
                INSERT INTO finbot_meta(version) SELECT 1 WHERE NOT EXISTS(SELECT 1 FROM finbot_meta);
                CREATE TABLE IF NOT EXISTS user_settings (
                    user_id INTEGER PRIMARY KEY REFERENCES app_users(user_id),
                    photo_mode TEXT NOT NULL CHECK(photo_mode IN ('single','two_stage'))
                );
                CREATE TABLE IF NOT EXISTS conversation_context (
                    user_id INTEGER PRIMARY KEY REFERENCES app_users(user_id),
                    state_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
            """)

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _draft(row):
        if row is None:
            return None
        result = dict(row)
        result["payload"] = json.loads(result.pop("payload_json"))
        result["result"] = json.loads(result.pop("result_json") or "null")
        return result

    def get_draft(self, user_id, draft_id):
        require_user(user_id)
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM expense_drafts WHERE user_id=? AND id=?", (user_id, draft_id)).fetchone()
        return self._draft(row)

    def pending(self, user_id):
        require_user(user_id)
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM expense_drafts WHERE user_id=? AND status='pending'", (user_id,)).fetchone()
        return self._draft(row)

    def by_request(self, user_id, request_key):
        require_user(user_id)
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM expense_drafts WHERE user_id=? AND request_key=?", (user_id, request_key)).fetchone()
        return self._draft(row)

    def create_draft(self, user_id, request_key, payload, *, kind="expense"):
        require_user(user_id)
        if not isinstance(request_key, str) or not request_key or len(request_key) > 200:
            raise ValueError("Identitas permintaan tidak valid.")
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT * FROM expense_drafts WHERE user_id=? AND request_key=?", (user_id, request_key)).fetchone()
            if existing:
                return self._draft(existing)
            pending = conn.execute("SELECT id FROM expense_drafts WHERE user_id=? AND status='pending'", (user_id,)).fetchone()
            if pending:
                raise PendingDraftError("Selesaikan atau batalkan draf sebelumnya terlebih dahulu.")
            conn.execute("INSERT OR IGNORE INTO app_users(user_id) VALUES (?)", (user_id,))
            draft_id = uuid.uuid4().hex
            conn.execute("INSERT INTO expense_drafts(id,user_id,request_key,kind,payload_json) VALUES (?,?,?,?,?)",
                         (draft_id, user_id, request_key, kind, encoded))
        return self.get_draft(user_id, draft_id)

    def cancel(self, user_id, draft_id):
        require_user(user_id)
        with self.connection() as conn:
            return conn.execute("UPDATE expense_drafts SET status='cancelled',payload_json='{}' WHERE user_id=? AND id=? AND status='pending'",
                                (user_id, draft_id)).rowcount > 0

    def replace_receipt_draft(self, user_id, draft_id, request_key, payload):
        """Rotate the confirmation ID whenever the amount shown to the user changes."""
        require_user(user_id)
        expense, = payload["expenses"]
        if expense.get("sumber") != "struk":
            raise ValueError("Hanya total foto struk yang bisa dilengkapi.")
        self._check_expense(expense)
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT * FROM expense_drafts WHERE user_id=? AND request_key=?",
                                    (user_id, request_key)).fetchone()
            if existing:
                return self._draft(existing)
            active = self._draft(conn.execute(
                "SELECT * FROM expense_drafts WHERE user_id=? AND id=? AND status='pending' AND kind='expense'",
                (user_id, draft_id)).fetchone())
            if not active or not any(entry.get("sumber") == "struk" for entry in active["payload"].get("expenses", [])):
                raise ValueError("Struk ini sudah selesai atau drafnya berubah. Buka /draf untuk memeriksa.")
            conn.execute("UPDATE expense_drafts SET status='cancelled',payload_json='{}' WHERE user_id=? AND id=?",
                         (user_id, draft_id))
            new_id = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO expense_drafts(id,user_id,request_key,kind,payload_json) VALUES (?,?,?,'expense',?)",
                (new_id, user_id, request_key, json.dumps(payload, ensure_ascii=False, allow_nan=False)))
        return self.get_draft(user_id, new_id)

    def confirm(self, user_id, draft_id):
        """Atomically persist all lines once. A stale button cannot approve a new draft."""
        require_user(user_id)
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM expense_drafts WHERE user_id=? AND id=?", (user_id, draft_id)).fetchone()
            draft = self._draft(row)
            if draft is None or draft["status"] == "cancelled":
                raise ValueError("Draf tidak ditemukan atau sudah dibatalkan.")
            if draft["status"] == "confirmed":
                return draft["result"]
            if draft["kind"] == "delete":
                if not draft["payload"].get("expense_ids"):
                    raise ValueError("Draf penghapusan kosong.")
                count = 0
                for expense_id in draft["payload"]["expense_ids"]:
                    count += conn.execute("DELETE FROM expenses WHERE user_id=? AND id=?", (user_id, expense_id)).rowcount
                result = {"kind": "delete", "deleted_count": count}
            elif change := draft["payload"].get("category_change"):
                row = self._expense(conn.execute("SELECT * FROM expenses WHERE user_id=? AND id=?",
                                                (user_id, change["expense_id"])).fetchone())
                if not row or row["kategori"] != change["from"] or change["to"] not in CATEGORIES:
                    raise ValueError("Transaksi sudah berubah atau tidak ditemukan. Buka riwayat untuk memeriksa.")
                row["data"].update(kategori=change["to"], kategori_sumber="pilihan_pengguna")
                conn.execute("UPDATE expenses SET kategori=?, payload_json=? WHERE user_id=? AND id=?",
                             (change["to"], json.dumps(row["data"], ensure_ascii=False), user_id, row["id"]))
                result = {"kind": "category_change", "expense_id": row["id"], "kategori": change["to"]}
            else:
                entries = draft["payload"].get("expenses")
                if not isinstance(entries, list) or not entries or len(entries) > 50:
                    raise ValueError("Draf transaksi kosong atau tidak valid.")
                expense_ids = []
                for ordinal, expense in enumerate(entries):
                    self._check_expense(expense)
                    cursor = conn.execute("""
                        INSERT INTO expenses(user_id,draft_id,ordinal,nama,sumber,merchant,tanggal,kategori,
                                             total_minor,validation_status,payload_json)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?)
                    """, (user_id, draft_id, ordinal, expense["nama"], expense["sumber"], expense.get("merchant"),
                          expense["tanggal"], expense["kategori"], expense["total_minor"],
                          expense["validasi"]["status"], json.dumps(expense, ensure_ascii=False, allow_nan=False)))
                    expense_id = cursor.lastrowid
                    expense_ids.append(expense_id)
                    for line_no, item in enumerate(expense["items"]):
                        conn.execute("""INSERT INTO expense_items(expense_id,line_no,nama_asli,nama,qty,harga_minor,subtotal_minor)
                                        VALUES (?,?,?,?,?,?,?)""",
                                     (expense_id, line_no, item.get("nama_asli"), item["nama"], item.get("qty"),
                                      item.get("harga_minor"), item.get("subtotal_minor")))
                result = {"kind": "expense", "expense_ids": expense_ids,
                          "total_minor": sum(e["total_minor"] for e in draft["payload"]["expenses"])}
            # Keep an idempotency tombstone, not a second copy of private receipt
            # data. Confirmed evidence lives only with its owned expense record.
            conn.execute("UPDATE expense_drafts SET status='confirmed',payload_json='{}',result_json=? WHERE user_id=? AND id=?",
                         (json.dumps(result), user_id, draft_id))
            return result

    @staticmethod
    def _check_expense(expense, *, allow_partial=False):
        amount = expense.get("total_minor")
        if not isinstance(expense.get("nama"), str) or not expense["nama"].strip():
            raise ValueError("Deskripsi transaksi wajib diisi.")
        date.fromisoformat(expense["tanggal"])
        if expense.get("sumber") == "struk":
            validation = expense["validasi"]
            printed_total = validation["total_tercetak_minor"]
            if validation["status"] == "perlu_total":
                if allow_partial and amount is None and printed_total is None:
                    return
                raise ValueError("Total struk belum siap disimpan. Pilih Baca ulang atau ketik total pembayarannya.")
            if validation["status"] == "nominal_pengguna":
                if validation.get("total_input_minor") != amount:
                    raise ValueError("Nominal transaksi harus sama dengan nominal yang kamu masukkan.")
            elif validation["status"] == "estimasi":
                if printed_total is not None or validation.get("total_kalkulasi_minor") != amount:
                    raise ValueError("Nominal perkiraan harus sama dengan hasil hitung yang ditampilkan.")
            elif printed_total != amount:
                raise ValueError("Nominal transaksi harus sama dengan total tercetak yang dikonfirmasi.")
        if isinstance(amount, bool) or not isinstance(amount, int) or not 0 < amount <= 10**14:
            raise ValueError("Nominal transaksi tidak valid.")

    def list_expenses(self, user_id, period="bulan_ini", *, category=None, limit=50, term=None):
        require_user(user_id)
        start, end = period_dates(period)
        sql = "SELECT * FROM expenses WHERE user_id=? AND tanggal BETWEEN ? AND ?"
        params = [user_id, start, end]
        if category:
            sql += " AND kategori=?"
            params.append(category)
        if term is not None:
            if not isinstance(term, str) or not 1 <= len(term.strip()) <= 100:
                raise ValueError("Ketik kata yang mau dicari, maksimal 100 karakter.")
            sql += """ AND (instr(fold(nama), ?) OR instr(fold(merchant), ?) OR EXISTS (
                SELECT 1 FROM expense_items AS item WHERE item.expense_id=expenses.id
                AND (instr(fold(item.nama), ?) OR instr(fold(item.nama_asli), ?))))"""
            params.extend([term.strip().casefold()] * 4)
        sql += " ORDER BY tanggal DESC,id DESC"
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
                raise ValueError("Batas riwayat tidak valid.")
            sql += " LIMIT ?"
            params.append(limit)
        with self.connection() as conn:
            if term is not None:
                conn.create_function("fold", 1, lambda value: (value or "").casefold())
            rows = conn.execute(sql, params).fetchall()
        return [self._expense(row) for row in rows]

    @staticmethod
    def _expense(row):
        if row is None:
            return None
        expense = dict(row)
        expense["data"] = json.loads(expense.pop("payload_json"))
        return expense

    def get_expense(self, user_id, expense_id):
        require_user(user_id)
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM expenses WHERE user_id=? AND id=?", (user_id, expense_id)).fetchone()
        return self._expense(row)

    def summary(self, user_id, period="bulan_ini", *, category=None):
        rows = self.list_expenses(user_id, period, category=category, limit=None)
        categories = {}
        for row in rows:
            categories[row["kategori"]] = categories.get(row["kategori"], 0) + row["total_minor"]
        return {"periode": period, "total_minor": sum(row["total_minor"] for row in rows),
                "jumlah_transaksi": len(rows), "per_kategori": categories, "kategori": category}

    def set_budget(self, user_id, category, amount):
        require_user(user_id)
        if isinstance(amount, bool) or not isinstance(amount, int) or not 0 < amount <= 10**14:
            raise ValueError("Budget harus positif.")
        with self.connection() as conn:
            conn.execute("INSERT OR IGNORE INTO app_users(user_id) VALUES (?)", (user_id,))
            conn.execute("INSERT INTO user_budgets VALUES (?,?,?) ON CONFLICT(user_id,kategori) DO UPDATE SET nominal_minor=excluded.nominal_minor",
                         (user_id, category, amount))

    def budgets(self, user_id):
        require_user(user_id)
        with self.connection() as conn:
            return [dict(row) for row in conn.execute("SELECT kategori,nominal_minor FROM user_budgets WHERE user_id=? ORDER BY kategori", (user_id,))]

    def photo_mode(self, user_id):
        require_user(user_id)
        with self.connection() as conn:
            row = conn.execute("SELECT photo_mode FROM user_settings WHERE user_id=?", (user_id,)).fetchone()
        return row["photo_mode"] if row else "single"

    def set_photo_mode(self, user_id, mode):
        require_user(user_id)
        if mode not in ("single", "two_stage"):
            raise ValueError("Mode foto tidak dikenali.")
        with self.connection() as conn:
            conn.execute("INSERT OR IGNORE INTO app_users(user_id) VALUES (?)", (user_id,))
            conn.execute("INSERT INTO user_settings VALUES (?,?) ON CONFLICT(user_id) DO UPDATE SET photo_mode=excluded.photo_mode",
                         (user_id, mode))

    def context(self, user_id, *, now=None, ttl=None):
        require_user(user_id)
        now = time.time() if now is None else now
        ttl = int(os.getenv("FINBOT_CONTEXT_TTL_SECONDS", "1800")) if ttl is None else ttl
        with self.connection() as conn:
            row = conn.execute("SELECT state_json,updated_at FROM conversation_context WHERE user_id=?", (user_id,)).fetchone()
        if row is None or not 0 <= now - row["updated_at"] <= ttl:
            return {}
        return json.loads(row["state_json"])

    def set_context(self, user_id, state, *, now=None):
        require_user(user_id)
        # Only filters and references to previously shown records, never financial values.
        if set(state) - {"period", "category", "action", "transaction_ids", "selected_id"}:
            raise ValueError("Konteks percakapan tidak valid.")
        ids = state.get("transaction_ids", [])
        selected = state.get("selected_id")
        if (not isinstance(ids, list) or len(ids) > 10
                or any(type(value) is not int or not 0 < value <= 2**63 - 1 for value in ids + (
                    [selected] if selected is not None else []))):
            raise ValueError("Rujukan transaksi tidak valid.")
        period_dates(state.get("period", "bulan_ini"))
        if state.get("category") is not None and state["category"] not in CATEGORIES:
            raise ValueError("Kategori konteks tidak valid.")
        with self.connection() as conn:
            conn.execute("INSERT OR IGNORE INTO app_users(user_id) VALUES (?)", (user_id,))
            conn.execute("INSERT INTO conversation_context VALUES (?,?,?) ON CONFLICT(user_id) DO UPDATE SET state_json=excluded.state_json,updated_at=excluded.updated_at",
                         (user_id, json.dumps(state), time.time() if now is None else now))

    def clear_context(self, user_id):
        require_user(user_id)
        with self.connection() as conn:
            conn.execute("DELETE FROM conversation_context WHERE user_id=?", (user_id,))

    def set_draft_category(self, user_id, draft_id, category):
        require_user(user_id)
        if category not in CATEGORIES:
            raise ValueError("Kategori tidak dikenali.")
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM expense_drafts WHERE user_id=? AND id=?", (user_id, draft_id)).fetchone()
            draft = self._draft(row)
            if not draft or draft["status"] != "pending" or draft["kind"] != "expense":
                raise ValueError("Draf tidak ditemukan atau sudah selesai.")
            payload = copy.deepcopy(draft["payload"])
            if "expenses" not in payload:
                raise ValueError("Pilihan ini hanya tersedia pada draf pencatatan.")
            for expense in payload["expenses"]:
                expense["kategori"] = category
                expense["kategori_sumber"] = "pilihan_pengguna"
                for item in expense["items"]:
                    item["kategori"] = category
            conn.execute("UPDATE expense_drafts SET payload_json=? WHERE user_id=? AND id=? AND status='pending'",
                         (json.dumps(payload, ensure_ascii=False, allow_nan=False), user_id, draft_id))
        return self.get_draft(user_id, draft_id)
