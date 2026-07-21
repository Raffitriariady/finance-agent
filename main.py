# -*- coding: utf-8 -*-
"""
main.py
─────────────────────────────────────────────────────────
Entry point utama Telegram Bot untuk FinBot.
Mengintegrasikan ReAct Agent dan Modul Tools dengan Telegram.
─────────────────────────────────────────────────────────
"""

import os
import sys
import logging
from dotenv import load_dotenv

# Load environment variables first
load_dotenv(override=True)

from telegram import Update, Bot
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tools import database
from tools import parse_receipt
from tools import report
from tools import export
from agent import agent
from agent.prompts import WELCOME_MESSAGE, HELP_MESSAGE

# ── SETUP LOGGING ─────────────────────────────────────────────
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# State user untuk konfirmasi struk
# Key: chat_id, Value: {"state": "KONFIRMASI_STRUK", "data": hasil_baca_struk, "temp_path": path_file}
user_states = {}

# Riwayat percakapan untuk agent (memori jangka pendek)
# Key: chat_id, Value: list of dict [{"role": "user/assistant", "content": "..."}]
user_histories = {}


# ═════════════════════════════════════════════════════════════
# COMMAND HANDLERS
# ═════════════════════════════════════════════════════════════

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /start."""
    chat_id = update.effective_chat.id
    # Reset state
    user_states[chat_id] = None
    user_histories[chat_id] = []
    
    await update.message.reply_text(
        WELCOME_MESSAGE,
        parse_mode="Markdown"
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /help."""
    await update.message.reply_text(
        HELP_MESSAGE,
        parse_mode="Markdown"
    )


async def cmd_laporan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /laporan (Hari ini)."""
    laporan = report.buat_laporan("hari_ini", "singkat")
    await update.message.reply_text(laporan, parse_mode="Markdown")


async def cmd_laporan_minggu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /laporan_minggu."""
    laporan = report.buat_laporan("minggu_ini", "singkat")
    await update.message.reply_text(laporan, parse_mode="Markdown")


async def cmd_laporan_bulan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /laporan_bulan."""
    laporan = report.buat_laporan("bulan_ini", "singkat")
    await update.message.reply_text(laporan, parse_mode="Markdown")


async def cmd_riwayat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /riwayat."""
    # Ambil argumen jika ada filter kategori
    args = context.args
    kategori = " ".join(args) if args else None
    
    transaksi = database.lihat_transaksi("bulan_ini", kategori=kategori, limit=10)
    
    if not transaksi:
        pesan = "Belum ada transaksi bulan ini."
        if kategori:
            pesan = f"Belum ada transaksi bulan ini untuk kategori *{kategori}*."
        await update.message.reply_text(pesan, parse_mode="Markdown")
        return
        
    baris = []
    for t in transaksi:
        baris.append(
            f"• *[{t['id']}]* {t['tanggal']} - *{t['nama']}*:\n"
            f"  Rp {t['total']:,.0f} ({t['kategori']}) "
            f"{'[' + t['merchant'] + ']' if t['merchant'] else ''}"
        )
        
    keterangan = f"Riwayat 10 transaksi terakhir (Bulan Ini):\n\n"
    if kategori:
        keterangan = f"Riwayat 10 transaksi terakhir kategori *{kategori}* (Bulan Ini):\n\n"
        
    await update.message.reply_text(
        keterangan + "\n".join(baris),
        parse_mode="Markdown"
    )


async def cmd_export(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /export (Bulan Ini)."""
    await update.message.reply_text("Sedang membuat file Excel untuk pengeluaran bulan ini... ⏳")
    
    try:
        path_excel = export.export_ke_excel("bulan_ini")
        if os.path.exists(path_excel):
            await update.message.reply_document(
                document=open(path_excel, "rb"),
                filename=os.path.basename(path_excel),
                caption="Ini dia laporan Excel pengeluaranmu bulan ini! 📊"
            )
        else:
            await update.message.reply_text("Gagal mengekspor data: File tidak ditemukan.")
    except Exception as e:
        await update.message.reply_text(f"Terjadi kesalahan saat mengekspor data: {e}")


async def cmd_export_semua(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /export_semua."""
    await update.message.reply_text("Sedang membuat file Excel untuk semua pengeluaran... ⏳")
    
    try:
        path_excel = export.export_ke_excel("semua")
        if os.path.exists(path_excel):
            await update.message.reply_document(
                document=open(path_excel, "rb"),
                filename=os.path.basename(path_excel),
                caption="Ini dia seluruh data pengeluaranmu dalam Excel! 📊"
            )
        else:
            await update.message.reply_text("Gagal mengekspor data: File tidak ditemukan.")
    except Exception as e:
        await update.message.reply_text(f"Terjadi kesalahan saat mengekspor data: {e}")


async def cmd_budget(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /budget [kategori] [nominal]."""
    args = context.args
    if len(args) < 2:
        await update.message.reply_text(
            "Format salah! Gunakan:\n"
            "`/budget [Nama Kategori] [Nominal]`\n\n"
            "Contoh:\n"
            "`/budget Makanan & Minuman 1000000`",
            parse_mode="Markdown"
        )
        return
        
    try:
        nominal = float(args[-1])
        kategori = " ".join(args[:-1])
        
        database.set_budget(kategori, nominal)
        await update.message.reply_text(
            f"✅ Budget untuk kategori *{kategori}* berhasil diatur ke *Rp {nominal:,.0f}* per bulan.",
            parse_mode="Markdown"
        )
    except ValueError:
        await update.message.reply_text("Nominal harus berupa angka tanpa titik/koma! Contoh: 1000000")


async def cmd_kategori(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /kategori."""
    kategori_list = [
        "🍽️ Makanan & Minuman",
        "🚗 Transportasi",
        "🛒 Belanja & Kebutuhan Rumah",
        "💊 Kesehatan",
        "📚 Pendidikan",
        "🎮 Hiburan & Rekreasi",
        "👗 Pakaian & Fashion",
        "💡 Tagihan & Utilitas",
        "📱 Pulsa & Internet",
        "🏠 Tempat Tinggal",
        "💸 Lain-lain"
    ]
    
    # Dapatkan info budget yang sudah diatur
    budget_data = database.get_semua_budget()
    budget_map = {b["kategori"]: b["nominal"] for b in budget_data}
    
    baris = []
    for k in kategori_list:
        # bersihkan nama kategori dari emoji untuk mencocokkan ke database
        k_clean = k.split(" ", 1)[1] if " " in k else k
        limit_budget = budget_map.get(k_clean)
        
        if limit_budget:
            baris.append(f"{k} (Limit: *Rp {limit_budget:,.0f}*/bln)")
        else:
            baris.append(f"{k}")
            
    await update.message.reply_text(
        "📁 *Kategori Pengeluaran FinBot:*\n\n" + "\n".join(baris),
        parse_mode="Markdown"
    )


async def cmd_hapus(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /hapus [ID]."""
    args = context.args
    if not args:
        await update.message.reply_text("Format salah! Gunakan: `/hapus [ID_Transaksi]`")
        return
        
    try:
        tx_id = int(args[0])
        tx = database.lihat_satu_transaksi(tx_id)
        
        if not tx:
            await update.message.reply_text(f"Transaksi ID {tx_id} tidak ditemukan.")
            return
            
        sukses = database.hapus_transaksi(tx_id)
        if sukses:
            await update.message.reply_text(
                f"🗑️ Transaksi ID *{tx_id}* (*{tx['nama']}* - Rp {tx['total']:,.0f}) berhasil dihapus.",
                parse_mode="Markdown"
            )
        else:
            await update.message.reply_text("Gagal menghapus transaksi.")
    except ValueError:
        await update.message.reply_text("ID Transaksi harus berupa angka!")


async def cmd_hapus_semua(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani perintah /hapus_semua."""
    chat_id = update.effective_chat.id
    user_states[chat_id] = {"state": "KONFIRMASI_HAPUS_SEMUA"}
    await update.message.reply_text(
        "⚠️ *Peringatan!* Menghapus semua transaksi akan menghapus data Anda secara permanen dari database lokal dan Google Sheets.\n\n"
        "Apakah Anda yakin ingin melanjutkan? Balas *ya* untuk menghapus atau *tidak* untuk membatalkan.",
        parse_mode="Markdown"
    )


# ═════════════════════════════════════════════════════════════
# MESSAGE HANDLERS (TEXT & PHOTO)
# ═════════════════════════════════════════════════════════════

async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani kiriman foto struk belanja."""
    chat_id = update.effective_chat.id
    
    await update.message.reply_text(f"Menerima foto struk belanja... Sedang membaca dengan {parse_receipt.VISION_MODEL} (bisa 30-60 detik) 📸⏳")
    
    try:
        # 1. Download file foto
        foto = await update.message.photo[-1].get_file()
        
        # Buat folder temporer
        temp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_photos")
        os.makedirs(temp_dir, exist_ok=True)
        
        filepath = os.path.join(temp_dir, f"struk_{chat_id}.png")
        await foto.download_to_drive(filepath)
        
        # 2. Baca dengan qwen3-vl
        hasil = parse_receipt.baca_struk_foto(filepath)
        
        if hasil.get("error"):
            await update.message.reply_text(
                f"Maaf, gagal membaca struk: {hasil['error']}\n\n"
                "Pastikan foto struk terlihat jelas, tidak buram, dan memiliki cahaya cukup ya!"
            )
            # Hapus file temporer
            if os.path.exists(filepath):
                os.remove(filepath)
            return
            
        # 3. Simpan data di state sementara
        user_states[chat_id] = {
            "state": "KONFIRMASI_STRUK",
            "data": hasil,
            "temp_path": filepath
        }
        
        # 4. Kirim konfirmasi ke pengguna
        konfirmasi_msg = parse_receipt.format_konfirmasi_struk(hasil)
        await update.message.reply_text(konfirmasi_msg, parse_mode="Markdown")
        
    except Exception as e:
        logger.error(f"Error handling photo: {e}")
        await update.message.reply_text(f"Terjadi kesalahan saat memproses foto: {e}")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Menangani pesan teks biasa (pencatatan natural atau pertanyaan analisis)."""
    chat_id = update.effective_chat.id
    text = update.message.text.strip()
    
    # ── ALUR KONFIRMASI STRUK ─────────────────────────────────
    state_user = user_states.get(chat_id)
    if state_user and state_user.get("state") == "KONFIRMASI_STRUK":
        text_lower = text.lower()
        
        if text_lower in ["ya", "yes", "oke", "ok", "simpan", "save", "y"]:
            await update.message.reply_text("Menyimpan transaksi ke database... ⏳")
            
            try:
                hasil_struk = state_user["data"]
                filepath = state_user["temp_path"]
                
                # Konversi & Simpan
                items_transaksi = parse_receipt.konversi_ke_transaksi(hasil_struk)
                
                from tools.database import normalisasi_tanggal
                tgl_struk = normalisasi_tanggal(hasil_struk.get("tanggal"))
                
                ids = database.tambah_banyak_transaksi(
                    items_transaksi,
                    tanggal=tgl_struk,
                    sumber="struk",
                    merchant=hasil_struk.get("merchant")
                )
                
                # Sinkronisasi ke Google Sheets secara real-time
                sheet_status = ""
                try:
                    from tools import google_sheets
                    from datetime import date, timedelta

                    sukses_sheet = google_sheets.ekspor_transaksi_ke_sheet(
                        items_transaksi,
                        tanggal=tgl_struk,
                        merchant=hasil_struk.get("merchant"),
                        sumber="struk"
                    )
                    if sukses_sheet:
                        sheet_status = "\n🟢 Berhasil disinkronkan ke Google Sheet."
                    else:
                        sheet_id_env = os.getenv("GOOGLE_SHEET_ID")
                        if sheet_id_env and sheet_id_env != "your_google_sheet_id_here":
                            sheet_status = "\n⚠️ Gagal sinkron ke Google Sheet. Periksa log konsol."
                except Exception as ex:
                    print(f"[GOOGLE SHEETS ERROR] {ex}")
                
                await update.message.reply_text(
                    f"✅ Sukses! {len(ids)} item dari *{hasil_struk.get('merchant', 'toko')}* berhasil disimpan ke database.{sheet_status}",
                    parse_mode="Markdown"
                )
                
                # Tambahkan ringkasan transaksi ke riwayat obrolan Agent LLM agar sinkron
                if chat_id not in user_histories:
                    user_histories[chat_id] = []
                
                merchant_name = hasil_struk.get("merchant", "Toko")
                summary_items = "\n".join([f"- {it['nama']} x{it['qty']}: Rp {it['total']:.0f}" for it in items_transaksi])
                
                user_histories[chat_id].append({
                    "role": "user",
                    "content": f"[Mengunggah Struk Belanja]\nMerchant: {merchant_name}\nTanggal: {tgl_struk}\nItem:\n{summary_items}\nTotal: Rp {hasil_struk.get('total', 0):.0f}"
                })
                user_histories[chat_id].append({
                    "role": "assistant",
                    "content": f"✅ Sukses! {len(ids)} item dari *{merchant_name}* berhasil disimpan ke database."
                })
                user_histories[chat_id] = user_histories[chat_id][-10:]
                
                # Bersihkan temp file & reset state
                if os.path.exists(filepath):
                    os.remove(filepath)
                user_states[chat_id] = None
                
            except Exception as e:
                await update.message.reply_text(f"Gagal menyimpan transaksi: {e}")
            return
            
        elif text_lower in ["tidak", "no", "batal", "cancel", "t", "n"]:
            filepath = state_user["temp_path"]
            if os.path.exists(filepath):
                os.remove(filepath)
                
            user_states[chat_id] = None
            await update.message.reply_text("Penyimpanan struk dibatalkan. Data tidak disimpan. ❌")
            return
            
        else:
            await update.message.reply_text(
                "Mohon konfirmasi dulu ya. Balas *ya* untuk menyimpan atau *tidak* untuk membatalkan.",
                parse_mode="Markdown"
            )
            return

    # ── ALUR KONFIRMASI HAPUS SEMUA ───────────────────────────
    if state_user and state_user.get("state") == "KONFIRMASI_HAPUS_SEMUA":
        text_lower = text.lower()
        if any(w in text_lower for w in ["tidak", "no", "batal", "cancel", "t", "n"]):
            user_states[chat_id] = None
            await update.message.reply_text("Penghapusan riwayat transaksi dibatalkan. ❌")
            return
        elif any(w in text_lower for w in ["ya", "yes", "ok", "lanjut", "setuju", "y"]):
            await update.message.reply_text("Sedang menghapus semua riwayat transaksi... ⏳")
            
            db_sukses = database.hapus_semua_transaksi()
            
            sheet_status = ""
            try:
                from tools import google_sheets
                if google_sheets.SHEET_ID and google_sheets.SHEET_ID != "your_google_sheet_id_here":
                    sheet_sukses = google_sheets.hapus_semua_di_sheet()
                    if sheet_sukses:
                        sheet_status = "\n🟢 Berhasil dihapus dari Google Sheets."
                    else:
                        sheet_status = "\n⚠️ Gagal menghapus dari Google Sheets."
            except Exception as ex:
                print(f"[GOOGLE SHEETS ERROR] {ex}")
                sheet_status = f"\n⚠️ Error Google Sheets: {ex}"
                
            if db_sukses:
                await update.message.reply_text(
                    f"✅ Semua riwayat transaksi berhasil dihapus dari database lokal.{sheet_status}",
                    parse_mode="Markdown"
                )
            else:
                await update.message.reply_text("❌ Gagal menghapus riwayat transaksi dari database lokal.")
                
            user_states[chat_id] = None
            return
        else:
            await update.message.reply_text(
                "Mohon konfirmasi dulu. Balas *ya* untuk menghapus semua transaksi atau *tidak* untuk membatalkan.",
                parse_mode="Markdown"
            )
            return

    # ── DETEKSI PERINTAH HAPUS SEMUA (TEKS) ────────────────────
    text_lower = text.lower()
    if text_lower in ["hapus semua riwayat", "hapus semua transaksi", "hapus semua data", "bersihkan semua riwayat", "kosongkan riwayat"]:
        user_states[chat_id] = {"state": "KONFIRMASI_HAPUS_SEMUA"}
        await update.message.reply_text(
            "⚠️ *Peringatan!* Menghapus semua transaksi akan menghapus data Anda secara permanen dari database lokal dan Google Sheets.\n\n"
            "Apakah Anda yakin ingin melanjutkan? Balas *ya* untuk menghapus atau *tidak* untuk membatalkan.",
            parse_mode="Markdown"
        )
        return

    # ── ALUR UTAMA AGENT (ReAct) ──────────────────────────────
    # Jika tidak dalam state menunggu konfirmasi struk
    await update.message.reply_text("Sedang memproses pesanmu... 🧠⏳")
    
    # Ambil riwayat user
    if chat_id not in user_histories:
        user_histories[chat_id] = []
        
    riwayat = user_histories[chat_id]
    
    # Jalankan agent loop
    respons_agent = agent.jalankan_agent(text, riwayat)
    
    # Simpan ke riwayat
    riwayat.append({"role": "user", "content": text})
    riwayat.append({"role": "assistant", "content": respons_agent})
    
    # Batasi memori riwayat maksimal 10 baris agar tidak melebihi konteks LLM
    user_histories[chat_id] = riwayat[-10:]
    
    # Kirim respons ke user Telegram
    if not respons_agent or not respons_agent.strip():
        respons_agent = "Maaf, saya tidak menerima respons yang jelas dari model. Silakan coba kirim ulang pesan Anda. 😊"
    await update.message.reply_text(respons_agent, parse_mode="Markdown")


# ═════════════════════════════════════════════════════════════
# INisialisasi & MENJALANKAN BOT
# ═════════════════════════════════════════════════════════════

def main():
    """Inisialisasi dan jalankan Telegram Bot."""
    if not TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN == "your_telegram_bot_token_here":
        print("\n[ERROR] TELEGRAM_BOT_TOKEN belum diset di file .env!")
        print("Silakan salin .env.example menjadi .env dan isi token bot Telegram kamu.\n")
        sys.exit(1)
        
    import asyncio
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
    print("[BOT] Menyiapkan bot Telegram...")
    
    # Buat aplikasi telegram
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    
    # Registrasi Command Handlers
    application.add_handler(CommandHandler("start", cmd_start))
    application.add_handler(CommandHandler("help", cmd_help))
    application.add_handler(CommandHandler("laporan", cmd_laporan))
    application.add_handler(CommandHandler("laporan_minggu", cmd_laporan_minggu))
    application.add_handler(CommandHandler("laporan_bulan", cmd_laporan_bulan))
    application.add_handler(CommandHandler("riwayat", cmd_riwayat))
    application.add_handler(CommandHandler("export", cmd_export))
    application.add_handler(CommandHandler("export_semua", cmd_export_semua))
    application.add_handler(CommandHandler("budget", cmd_budget))
    application.add_handler(CommandHandler("kategori", cmd_kategori))
    application.add_handler(CommandHandler("hapus", cmd_hapus))
    application.add_handler(CommandHandler("hapus_semua", cmd_hapus_semua))
    
    # Registrasi Message Handlers (Foto & Teks)
    application.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    
    print("[BOT] Bot siap digunakan! Menjalankan polling...")
    # Jalankan bot dengan polling
    application.run_polling()


if __name__ == "__main__":
    main()
