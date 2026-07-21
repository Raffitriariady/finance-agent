# -*- coding: utf-8 -*-
"""
tools/database.py
─────────────────────────────────────────────────────────
Mengelola semua operasi database SQLite untuk FinBot.
Berisi:
  - Inisialisasi & pembuatan tabel
  - CRUD transaksi (Create, Read, Update, Delete)
  - Query untuk laporan dan analisis
  - Manajemen budget
─────────────────────────────────────────────────────────
"""

import sqlite3
import os
import re
from datetime import datetime, date, timedelta
from typing import Optional

# ── PATH DATABASE ─────────────────────────────────────────────
# Letakkan database di folder "database/" relatif dari root proyek
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH  = os.path.join(BASE_DIR, "database", "finance.db")


def get_connection() -> sqlite3.Connection:
    """Buka koneksi ke database SQLite."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # agar hasil query bisa diakses seperti dict
    conn.execute("PRAGMA journal_mode=WAL")  # lebih aman untuk concurrent access
    return conn


# ═════════════════════════════════════════════════════════════
# INISIALISASI TABEL
# ═════════════════════════════════════════════════════════════

def init_db():
    """
    Buat semua tabel jika belum ada.
    Aman dipanggil berulang kali (idempotent).
    """
    conn = get_connection()
    cursor = conn.cursor()

    # ── Tabel transaksi (data utama) ──────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transaksi (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            nama        TEXT    NOT NULL,           -- nama item/pengeluaran
            harga       REAL    NOT NULL,           -- harga per satuan (Rupiah)
            qty         REAL    NOT NULL DEFAULT 1, -- jumlah
            total       REAL    NOT NULL,           -- harga × qty
            kategori    TEXT    NOT NULL DEFAULT 'Lain-lain',
            tanggal     TEXT    NOT NULL,           -- format: YYYY-MM-DD
            catatan     TEXT,                       -- keterangan opsional
            sumber      TEXT    DEFAULT 'teks',     -- 'teks' atau 'struk'
            merchant    TEXT,                       -- nama toko (dari struk)
            created_at  TEXT    DEFAULT (datetime('now', 'localtime'))
        )
    """)

    # ── Tabel budget per kategori ─────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS budget (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            kategori    TEXT    NOT NULL UNIQUE,
            nominal     REAL    NOT NULL,           -- budget bulanan (Rupiah)
            updated_at  TEXT    DEFAULT (datetime('now', 'localtime'))
        )
    """)

    # ── Index untuk mempercepat query by tanggal & kategori ───
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_tanggal
        ON transaksi(tanggal)
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_kategori
        ON transaksi(kategori)
    """)

    conn.commit()
    conn.close()
    print(f"[DB] Database siap: {DB_PATH}")


# ═════════════════════════════════════════════════════════════
# CREATE — Tambah Transaksi
# ═════════════════════════════════════════════════════════════

def normalisasi_tanggal(tanggal_raw: Optional[str]) -> str:
    """
    Normalisasi berbagai format string tanggal ke YYYY-MM-DD.
    Mendukung format Indonesia/non-ISO seperti DD.MM.YYYY, DD-MM-YY, dll.
    Jika gagal, kembalikan date.today().isoformat().
    """
    if tanggal_raw is None:
        return date.today().isoformat()

    tgl_clean = str(tanggal_raw).lower().strip()
    
    # Tangani kata kunci relatif
    if tgl_clean in ["hari ini", "today", "now", "sekarang", "null", "none", ""]:
        return date.today().isoformat()
    elif tgl_clean in ["kemarin", "yesterday"]:
        return (date.today() - timedelta(days=1)).isoformat()
        
    # Tangani offset hari relatif angka bulat (seperti "-2", "-1", "1")
    if re.match(r"^[+-]?\d+$", tgl_clean):
        try:
            offset_days = int(tgl_clean)
            return (date.today() + timedelta(days=offset_days)).isoformat()
        except ValueError:
            pass

    # Bersihkan karakter non-digit dan non-separator
    tgl_clean = re.sub(r"[^\d./-]", "", tgl_clean)
    
    # Pisahkan komponen tanggal
    parts = re.split(r"[./-]", tgl_clean)
    
    if len(parts) == 3:
        p1, p2, p3 = parts
        # 1. Format YYYY-MM-DD (tahun 4 digit di depan)
        if len(p1) == 4 and len(p2) <= 2 and len(p3) <= 2:
            try:
                return date(int(p1), int(p2), int(p3)).isoformat()
            except ValueError:
                pass
        # 2. Format DD-MM-YYYY (tahun 4 digit di belakang)
        elif len(p3) == 4 and len(p1) <= 2 and len(p2) <= 2:
            try:
                return date(int(p3), int(p2), int(p1)).isoformat()
            except ValueError:
                pass
        # 3. Format 2-digit tahun (DD-MM-YY atau YY-MM-DD)
        elif len(p1) <= 2 and len(p2) <= 2 and len(p3) <= 2:
            y1 = int(p1)
            y3 = int(p3)
            
            # Coba dmy (DD-MM-YY)
            try:
                date_dmy = date(2000 + y3, int(p2), int(p1))
            except ValueError:
                date_dmy = None
                
            # Coba ymd (YY-MM-DD)
            try:
                date_ymd = date(2000 + y1, int(p2), int(p3))
            except ValueError:
                date_ymd = None
                
            if date_dmy and date_ymd:
                # Jika keduanya valid, utamakan yang tahunnya berada di dekade wajar (2020-2035)
                if 20 <= y1 <= 35 and not (20 <= y3 <= 35):
                    return date_ymd.isoformat()
                else:
                    return date_dmy.isoformat()
            elif date_dmy:
                return date_dmy.isoformat()
            elif date_ymd:
                return date_ymd.isoformat()

    # Fallback regex standard YYYY-MM-DD jika di dalam string masih tersisa format ISO
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", tgl_clean)
    if match:
        return match.group(0)

    return date.today().isoformat()


def tambah_transaksi(
    nama:     str,
    harga:    float,
    qty:      float    = 1.0,
    kategori: str      = "Lain-lain",
    tanggal:  Optional[str] = None,   # format YYYY-MM-DD, default hari ini
    catatan:  Optional[str] = None,
    sumber:   str      = "teks",
    merchant: Optional[str] = None,
) -> int:
    """
    Simpan satu transaksi ke database.
    Mengembalikan ID transaksi yang baru dibuat.
    """
    # Normalisasi tanggal ke format YYYY-MM-DD
    tanggal = normalisasi_tanggal(tanggal)

    total = round(harga * qty, 2)

    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO transaksi (nama, harga, qty, total, kategori, tanggal, catatan, sumber, merchant)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (nama, harga, qty, total, kategori, tanggal, catatan, sumber, merchant))

    new_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return new_id


def tambah_banyak_transaksi(items: list, **kwargs) -> list[int]:
    """
    Simpan banyak transaksi sekaligus (dari hasil parse teks atau struk).
    items: list of dict dengan key: nama, harga, qty (opsional), kategori (opsional)
    Mengembalikan list ID transaksi yang dibuat.
    """
    ids = []
    for item in items:
        new_id = tambah_transaksi(
            nama     = item.get("nama", "Tidak diketahui"),
            harga    = float(item.get("harga", 0)),
            qty      = float(item.get("qty", 1)),
            kategori = item.get("kategori_saran", item.get("kategori", "Lain-lain")),
            catatan  = item.get("catatan"),
            **kwargs  # tanggal, sumber, merchant, dll
        )
        ids.append(new_id)
    return ids


# ═════════════════════════════════════════════════════════════
# READ — Ambil Data Transaksi
# ═════════════════════════════════════════════════════════════

def _periode_ke_tanggal(periode: str) -> tuple[str, str]:
    """
    Konversi string periode ke (tanggal_awal, tanggal_akhir) format YYYY-MM-DD.
    Periode yang didukung: 'hari_ini', 'kemarin', 'minggu_ini', 'bulan_ini',
                           'bulan_lalu', 'semua', atau 'YYYY-MM'
    """
    today = date.today()

    if periode == "hari_ini":
        return today.isoformat(), today.isoformat()

    elif periode == "kemarin":
        kemarin = today - timedelta(days=1)
        return kemarin.isoformat(), kemarin.isoformat()

    elif periode == "minggu_ini":
        # Senin s.d. hari ini
        senin = today - timedelta(days=today.weekday())
        return senin.isoformat(), today.isoformat()

    elif periode == "minggu_lalu":
        senin_ini   = today - timedelta(days=today.weekday())
        senin_lalu  = senin_ini - timedelta(weeks=1)
        minggu_lalu = senin_lalu + timedelta(days=6)
        return senin_lalu.isoformat(), minggu_lalu.isoformat()

    elif periode == "bulan_ini":
        awal = today.replace(day=1)
        # Cari hari terakhir bulan ini
        from calendar import monthrange
        _, hari_terakhir = monthrange(today.year, today.month)
        akhir = today.replace(day=hari_terakhir)
        return awal.isoformat(), akhir.isoformat()

    elif periode == "bulan_lalu":
        awal_bulan_ini = today.replace(day=1)
        akhir_bln_lalu = awal_bulan_ini - timedelta(days=1)
        awal_bln_lalu  = akhir_bln_lalu.replace(day=1)
        return awal_bln_lalu.isoformat(), akhir_bln_lalu.isoformat()

    elif periode == "semua":
        return "2000-01-01", "2099-12-31"

    else:
        # Format 'YYYY-MM' → bulan tertentu
        try:
            tahun, bulan = map(int, periode.split("-"))
            from calendar import monthrange
            _, hari_terakhir = monthrange(tahun, bulan)
            awal  = f"{tahun:04d}-{bulan:02d}-01"
            akhir = f"{tahun:04d}-{bulan:02d}-{hari_terakhir:02d}"
            return awal, akhir
        except ValueError:
            return "2000-01-01", today.isoformat()


def lihat_transaksi(
    periode:  str           = "hari_ini",
    kategori: Optional[str] = None,
    limit:    int           = 50,
) -> list[dict]:
    """
    Ambil daftar transaksi berdasarkan periode dan kategori.
    Mengembalikan list of dict.
    """
    tgl_awal, tgl_akhir = _periode_ke_tanggal(periode)

    query  = "SELECT * FROM transaksi WHERE tanggal BETWEEN ? AND ?"
    params = [tgl_awal, tgl_akhir]

    if kategori:
        query  += " AND kategori = ?"
        params.append(kategori)

    query  += " ORDER BY tanggal DESC, id DESC LIMIT ?"
    params.append(limit)

    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute(query, params)
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


def lihat_satu_transaksi(id_transaksi: int) -> Optional[dict]:
    """Ambil satu transaksi berdasarkan ID."""
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM transaksi WHERE id = ?", (id_transaksi,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def ringkasan_periode(periode: str = "bulan_ini") -> dict:
    """
    Hitung ringkasan statistik untuk suatu periode:
    - Total pengeluaran
    - Jumlah transaksi
    - Breakdown per kategori
    - Hari dengan pengeluaran terbesar
    """
    tgl_awal, tgl_akhir = _periode_ke_tanggal(periode)

    conn   = get_connection()
    cursor = conn.cursor()

    # Total & jumlah transaksi
    cursor.execute("""
        SELECT
            COALESCE(SUM(total), 0)  AS total,
            COUNT(*)                 AS jumlah_transaksi
        FROM transaksi
        WHERE tanggal BETWEEN ? AND ?
    """, (tgl_awal, tgl_akhir))
    row_total = dict(cursor.fetchone())

    # Breakdown per kategori (diurutkan dari terbesar)
    cursor.execute("""
        SELECT
            kategori,
            SUM(total)  AS subtotal,
            COUNT(*)    AS jumlah
        FROM transaksi
        WHERE tanggal BETWEEN ? AND ?
        GROUP BY kategori
        ORDER BY subtotal DESC
    """, (tgl_awal, tgl_akhir))
    per_kategori = [dict(r) for r in cursor.fetchall()]

    # Hari dengan pengeluaran terbesar
    cursor.execute("""
        SELECT
            tanggal,
            SUM(total) AS total_hari
        FROM transaksi
        WHERE tanggal BETWEEN ? AND ?
        GROUP BY tanggal
        ORDER BY total_hari DESC
        LIMIT 1
    """, (tgl_awal, tgl_akhir))
    row_hari = cursor.fetchone()

    # Top 5 pengeluaran terbesar
    cursor.execute("""
        SELECT nama, total, kategori, tanggal
        FROM transaksi
        WHERE tanggal BETWEEN ? AND ?
        ORDER BY total DESC
        LIMIT 5
    """, (tgl_awal, tgl_akhir))
    top_pengeluaran = [dict(r) for r in cursor.fetchall()]

    conn.close()

    return {
        "periode"         : periode,
        "tanggal_awal"    : tgl_awal,
        "tanggal_akhir"   : tgl_akhir,
        "total"           : row_total["total"],
        "jumlah_transaksi": row_total["jumlah_transaksi"],
        "per_kategori"    : per_kategori,
        "hari_terboros"   : dict(row_hari) if row_hari else None,
        "top_pengeluaran" : top_pengeluaran,
    }


# ═════════════════════════════════════════════════════════════
# UPDATE & DELETE
# ═════════════════════════════════════════════════════════════

def hapus_transaksi(id_transaksi: int) -> bool:
    """
    Hapus transaksi berdasarkan ID.
    Mengembalikan True jika berhasil, False jika ID tidak ditemukan.
    """
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM transaksi WHERE id = ?", (id_transaksi,))
    terhapus = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return terhapus


def hapus_semua_transaksi() -> bool:
    """
    Hapus semua data transaksi dari database SQLite.
    Mengembalikan True jika berhasil.
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM transaksi")
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"[DB ERROR] Gagal menghapus semua transaksi: {e}")
        return False


# ═════════════════════════════════════════════════════════════
# BUDGET
# ═════════════════════════════════════════════════════════════

def set_budget(kategori: str, nominal: float) -> None:
    """Tetapkan atau update budget bulanan untuk kategori tertentu."""
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO budget (kategori, nominal)
        VALUES (?, ?)
        ON CONFLICT(kategori) DO UPDATE SET nominal = excluded.nominal,
                                            updated_at = datetime('now', 'localtime')
    """, (kategori, nominal))
    conn.commit()
    conn.close()


def get_semua_budget() -> list[dict]:
    """Ambil semua budget yang sudah diset."""
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM budget ORDER BY kategori")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def cek_budget_vs_aktual(bulan: Optional[str] = None) -> list[dict]:
    """
    Bandingkan budget vs pengeluaran aktual per kategori.
    bulan: format 'YYYY-MM', default bulan ini.
    """
    if bulan is None:
        bulan = date.today().strftime("%Y-%m")

    periode_str = bulan
    tgl_awal, tgl_akhir = _periode_ke_tanggal(periode_str)

    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            b.kategori,
            b.nominal           AS budget,
            COALESCE(SUM(t.total), 0) AS aktual,
            COALESCE(SUM(t.total), 0) - b.nominal AS selisih
        FROM budget b
        LEFT JOIN transaksi t
            ON t.kategori = b.kategori
            AND t.tanggal BETWEEN ? AND ?
        GROUP BY b.kategori
        ORDER BY selisih DESC
    """, (tgl_awal, tgl_akhir))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


# ═════════════════════════════════════════════════════════════
# INISIALISASI OTOMATIS
# ═════════════════════════════════════════════════════════════

# Jalankan init saat module pertama kali diimport
init_db()


# ─────────────────────────────────────────────────────────────
# TEST MANUAL (jalankan: python tools/database.py)
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Test Database ===\n")

    # 1. Tambah beberapa transaksi contoh
    id1 = tambah_transaksi("Nasi Padang",  18000, kategori="Makanan & Minuman")
    id2 = tambah_transaksi("Ojek",         12000, kategori="Transportasi")
    id3 = tambah_transaksi("Kopi Kantin",   8000, kategori="Makanan & Minuman")
    print(f"Transaksi ditambahkan: ID {id1}, {id2}, {id3}")

    # 2. Lihat transaksi hari ini
    data = lihat_transaksi("hari_ini")
    print(f"\nTransaksi hari ini ({len(data)} item):")
    for t in data:
        print(f"  [{t['id']}] {t['nama']:20s} Rp {t['total']:>10,.0f}  | {t['kategori']}")

    # 3. Ringkasan hari ini
    r = ringkasan_periode("hari_ini")
    print(f"\nTotal hari ini: Rp {r['total']:,.0f}")
    print(f"Per kategori  :")
    for k in r["per_kategori"]:
        print(f"  {k['kategori']:30s} Rp {k['subtotal']:>10,.0f}")

    # 4. Hapus satu transaksi
    hapus_transaksi(id3)
    print(f"\nTransaksi ID {id3} dihapus.")
    print(f"Sisa transaksi hari ini: {len(lihat_transaksi('hari_ini'))} item")

    print("\nSemua test berhasil!")
