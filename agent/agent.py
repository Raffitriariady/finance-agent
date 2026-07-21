# -*- coding: utf-8 -*-
"""
agent/agent.py
─────────────────────────────────────────────────────────
Implementasi utama ReAct Agent (Reasoning & Acting)
menggunakan LLM teks lokal via Ollama.
─────────────────────────────────────────────────────────
"""

import os
import sys
import json
import re
import ollama
from typing import Dict, Any, List, Tuple, Optional

from dotenv import load_dotenv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(override=True)

if __package__ or "." in __name__:
    from . import tools as agent_tools
    from .prompts import SYSTEM_PROMPT, TOOL_PROMPT
else:
    import tools as agent_tools
    from prompts import SYSTEM_PROMPT, TOOL_PROMPT
from tools.metrics import catat_performa_llm


# ── KONFIGURASI ───────────────────────────────────────────────
TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL", "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M")
MAX_ITERASI = 5  # batas maksimal loop THOUGHT-ACTION-OBSERVATION


def _parse_react_response(teks: str) -> Tuple[Optional[str], Optional[dict], Optional[str]]:
    """
    Mengurai respons ReAct LLM untuk mendeteksi THOUGHT, ACTION, PARAMS, dan RESPONSE.
    
    Returns:
        Tuple: (action_name, params_dict, final_response)
    """
    # 1. Bersihkan tag think/reasoning jika ada
    teks_clean = re.sub(r"<think>.*?</think>", "", teks, flags=re.DOTALL).strip()
    # Bersihkan sisa tag </think> yatim piatu yang mungkin tertinggal
    teks_clean = teks_clean.replace("</think>", "").strip()
    
    # 2. Cari RESPONSE secara eksplisit
    response_match = re.search(r"RESPONSE:\s*(.*)", teks_clean, re.DOTALL)
    final_response = response_match.group(1).strip() if response_match else None
    
    # 3. Cari ACTION dan PARAMS
    action_match = re.search(r"ACTION:\s*([a-zA-Z0-9_]+)", teks_clean)
    params_match = re.search(r"PARAMS:\s*(\{.*\})", teks_clean, re.DOTALL)
    
    action = action_match.group(1).strip() if action_match else None
    
    params = None
    if params_match:
        try:
            # Bersihkan dan load JSON
            param_str = params_match.group(1).strip()
            params = json.loads(param_str)
        except Exception:
            # Coba cari JSON menggunakan regex jika formatting-nya agak melenceng
            json_match = re.search(r"\{.*\}", params_match.group(1), re.DOTALL)
            if json_match:
                try:
                    params = json.loads(json_match.group(0))
                except Exception:
                    pass

    # 4. Tangani fallback jika model langsung membalas tanpa tag RESPONSE,
    # atau menulis teks jawaban setelah baris PARAMS/ACTION
    if not final_response:
        # Jika ada baris PARAMS:, ambil seluruh teks di bawah baris PARAMS tersebut
        params_line_match = re.search(r"PARAMS:[^\n]*\n(.*)", teks_clean, re.DOTALL)
        if params_line_match:
            candidate = params_line_match.group(1).strip()
            if candidate:
                final_response = candidate
        
        # Jika tidak ada PARAMS tapi ada ACTION:, ambil teks di bawah ACTION
        elif action_match:
            action_line_match = re.search(r"ACTION:[^\n]*\n(.*)", teks_clean, re.DOTALL)
            if action_line_match:
                candidate = action_line_match.group(1).strip()
                if candidate:
                    final_response = candidate
                    
        # Jika sama sekali tidak menggunakan format ReAct, bersihkan THOUGHT dan jadikan respons final
        else:
            cleaned_text = teks_clean.replace("THOUGHT:", "").strip()
            final_response = cleaned_text
            
    return action, params, final_response


def jalankan_agent(pesan_user: str, riwayat_percakapan: List[Dict[str, str]] = None) -> str:
    """
    Fungsi utama untuk menjalankan loop ReAct Agent.
    
    Args:
        pesan_user: Input teks dari pengguna Telegram
        riwayat_percakapan: List dari chat history [{"role": "user/assistant", "content": "..."}]
        
    Returns:
        Respon final berupa string teks untuk dikirim kembali to user.
    """
    # ── DETEKSI OTOMATIS TRANSAKSI PENCATATAN ──────────────────
    # Agar tidak melewati loop ReAct (yang rawan dilewati/halusinasi oleh model kecil 3B),
    # kita cek apakah pesan mengandung indikasi pertanyaan atau perintah non-pencatatan.
    pesan_lower = pesan_user.lower()
    tanya_patterns = [
        r"\bapa\b", r"\bsiapa\b", r"\bmengapa\b", r"\bkenapa\b", r"\bbagaimana\b", 
        r"\bmana\b", r"\bberapa\b", r"\bkapan\b", r"\bapakah\b", r"\badakah\b",
        r"\btunjukkan\b", r"\btampilkan\b", r"\blihat\b", r"\briwayat\b", r"\blaporan\b",
        r"\bhelp\b", r"\bstart\b", r"\bhapus\b", r"\bdelete\b", r"\bbudget\b",
        r"\bekspor\b", r"\bexport\b", r"\bada\b", r"\bcek\b", r"\bdaftar\b", r"\bshow\b"
    ]
    is_tanya = any(re.search(pat, pesan_lower) for pat in tanya_patterns) or "?" in pesan_lower
    
    # ── DETEKSI PERINTAH RIWAYAT ──────────────────────────────
    if any(w in pesan_lower for w in ["riwayat", "transaksi terakhir", "daftar pengeluaran", "daftar transaksi"]) and not any(w in pesan_lower for w in ["hapus", "delete", "clear", "bersihkan"]):
        # Tentukan periode berdasarkan kata kunci
        periode = "bulan_ini"
        if "hari ini" in pesan_lower:
            periode = "hari_ini"
        elif "kemarin" in pesan_lower:
            periode = "kemarin"
        elif "minggu ini" in pesan_lower:
            periode = "minggu_ini"
        elif "semua" in pesan_lower:
            periode = "semua"
            
        # Cari filter kategori jika ada
        kategori_valid = [
            "makanan", "transportasi", "belanja", "kesehatan", "pendidikan", 
            "hiburan", "pakaian", "tagihan", "pulsa", "tempat tinggal", "lain-lain"
        ]
        kategori_db_map = {
            "makanan": "Makanan & Minuman",
            "transportasi": "Transportasi",
            "belanja": "Belanja & Kebutuhan Rumah",
            "kesehatan": "Kesehatan",
            "pendidikan": "Pendidikan",
            "hiburan": "Hiburan & Rekreasi",
            "pakaian": "Pakaian & Fashion",
            "tagihan": "Tagihan & Utilitas",
            "pulsa": "Pulsa & Internet",
            "tempat tinggal": "Tempat Tinggal",
            "lain-lain": "Lain-lain"
        }
        
        filter_kategori = None
        for kat in kategori_valid:
            if kat in pesan_lower:
                filter_kategori = kategori_db_map[kat]
                break
                
        print(f"[AGENT] Memicu lihat riwayat langsung (bypass ReAct loop). Periode: {periode}, Kategori: {filter_kategori}")
        hasil_raw = agent_tools.tool_lihat_transaksi(periode=periode, kategori=filter_kategori, limit=10)
        
        try:
            items = json.loads(hasil_raw)
            if not items:
                msg_kategori = f" untuk kategori *{filter_kategori}*" if filter_kategori else ""
                return f"Belum ada transaksi pada periode *{periode.replace('_', ' ').title()}*{msg_kategori}."
                
            baris = []
            for t in items:
                merchant_str = f" [{t['merchant']}]" if t.get('merchant') else ""
                baris.append(f"• *{t['tanggal']}* - {t['nama']} - Rp {t['total']:,.0f} ({t['kategori']}){merchant_str}")
                
            header = f"📁 *Riwayat Transaksi ({periode.replace('_', ' ').title()}):*\n\n"
            if filter_kategori:
                header = f"📁 *Riwayat Transaksi Kategori {filter_kategori} ({periode.replace('_', ' ').title()}):*\n\n"
            return header + "\n".join(baris)
        except Exception as e:
            print(f"[AGENT] Error formatting riwayat bypass: {e}")
            pass

    # ── DETEKSI PERINTAH LAPORAN ──────────────────────────────
    if any(w in pesan_lower for w in ["laporan", "summary", "ringkasan keuangan"]):
        # Tentukan periode berdasarkan kata kunci
        periode = "bulan_ini"
        if "hari ini" in pesan_lower or "harian" in pesan_lower:
            periode = "hari_ini"
        elif "minggu ini" in pesan_lower or "mingguan" in pesan_lower:
            periode = "minggu_ini"
            
        print(f"[AGENT] Memicu buat laporan langsung (bypass ReAct loop). Periode: {periode}")
        return agent_tools.tool_buat_laporan(periode=periode, format="singkat")

    if not is_tanya:
        from tools import parse_text
        hasil_parse = parse_text.proses_teks_pengeluaran(pesan_user)
        if not hasil_parse.get("error") and hasil_parse.get("transaksi"):
            print("[AGENT] Memicu pencatatan langsung (bypass ReAct loop)")
            return agent_tools.tool_catat_pengeluaran(
                items=hasil_parse.get("transaksi"),
                tanggal=hasil_parse.get("tanggal"),
                sumber="teks"
            )

    # 1. Bangun prompt sistem dasar (Aturan kepribadian + Aturan tools)
    prompt_sistem = f"{SYSTEM_PROMPT}\n\n{TOOL_PROMPT}"
    
    # Inisialisasi scratchpad percakapan
    messages = [{"role": "system", "content": prompt_sistem}]
    
    # Tambahkan riwayat percakapan jika ada (batasi 5 pesan terakhir agar hemat konteks)
    if riwayat_percakapan:
        messages.extend(riwayat_percakapan[-5:])
        
    # Tambahkan pesan user saat ini
    messages.append({"role": "user", "content": pesan_user})
    
    print(f"\n[AGENT] Menerima pesan: '{pesan_user}'")
    
    for i in range(MAX_ITERASI):
        try:
            print(f"[AGENT] Iterasi {i+1} - Memanggil LLM...")
            # Panggil LLM Teks dengan stop token untuk mencegah halusinasi Observation/Response di satu turn
            response = ollama.chat(
                model=TEXT_MODEL, 
                messages=messages,
                options={
                    "num_ctx": 4096,
                    "num_predict": 1024,
                    "stop": ["OBSERVATION:", "Observation:", "Observe:", "Observasi:"],
                    "temperature": 0.1  # Gunakan temperature rendah agar patuh format
                }
            )
            try:
                catat_performa_llm(TEXT_MODEL, response)
            except Exception as me:
                print(f"[METRICS] Gagal mencatat: {me}")
            output_llm = response.message.content.strip()
            
            # Truncate jika model mengabaikan stop token dan berhalusinasi Observation sendiri
            for marker in ["OBSERVATION:", "Observation:", "Observe:", "Observasi:"]:
                if marker in output_llm:
                    output_llm = output_llm.split(marker)[0].strip()
                    break
            
            print(f"[AGENT] Output LLM (Bersih):\n{output_llm}\n")
            
            # Tambahkan respons asisten ke history agar model mengingat apa yang sudah dipikirkan
            messages.append({"role": "assistant", "content": output_llm})
            
            # Urutkan respons LLM
            action, params, response_final = _parse_react_response(output_llm)
            
            # Jika LLM memutuskan untuk menjalankan action (Tool)
            if action and action in agent_tools.MAP_TOOLS:
                print(f"[AGENT] Menjalankan Tool: {action} dengan params: {params}")
                
                # Eksekusi tool
                hasil_tool = agent_tools.jalankan_tool(action, params or {})
                print(f"[AGENT] Hasil Tool (Observation): {hasil_tool[:200]}...")
                
                # JIKA tool pencatatan berhasil dijalankan di dalam ReAct loop,
                # kembalikan langsung hasilnya (tidak perlu memanggil LLM lagi untuk konfirmasi)
                if action in ["catat_pengeluaran", "catat_pengeluaran_dari_teks"]:
                    print(f"[AGENT] Tool pencatatan selesai. Mengembalikan hasil langsung (shortcut).")
                    return hasil_tool
                
                # Tambahkan observasi sebagai pesan user di history
                messages.append({"role": "user", "content": f"OBSERVATION: {hasil_tool}"})
                
                # Lanjut ke iterasi berikutnya (loop pemikiran berikutnya)
                continue
                
            # Jika LLM memberikan respon final ke user atau memanggil aksi tidak dikenal (seperti "ACTION: Tidak perlu tool")
            else:
                if response_final and response_final.strip():
                    print(f"[AGENT] Menyelesaikan tugas. Respons final ditemukan.")
                    return response_final
                
                print(f"[AGENT] Menyelesaikan tugas. Aksi tidak dikenal atau tidak memanggil tool.")
                # Bersihkan teks dari format THOUGHT, ACTION, PARAMS jika ada, untuk dijadikan respons final
                cleaned = output_llm
                cleaned = re.sub(r"THOUGHT:\s*", "", cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r"ACTION:\s*[^\n]*", "", cleaned, flags=re.IGNORECASE)
                cleaned = re.sub(r"PARAMS:\s*\{.*?\}", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
                
                # Pembersihan tag think ekstra untuk keamanan ganda jika tersisa
                cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
                cleaned = cleaned.replace("</think>", "").strip()
                
                if not cleaned or not cleaned.strip():
                    cleaned = "Maaf, saya kesulitan merangkum jawaban saat ini. Bisa tolong ulangi pertanyaannya? 😊"
                return cleaned
                
        except Exception as e:
            print(f"[AGENT] ERROR: {e}")
            return f"Maaf ya, otakku agak lemot hari ini karena error: {e}"
            
    print(f"[AGENT] WARNING: Mencapai batas iterasi ({MAX_ITERASI}).")
    return "Maaf, aku butuh waktu lebih lama untuk memproses permintaanmu. Coba tanyakan lagi secara lebih sederhana ya!"


# ─────────────────────────────────────────────────────────────
# TEST MANUAL
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    # Set encoding untuk Windows console
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
        
    print("=== Test ReAct Agent Loop ===\n")
    print(f"Model: {TEXT_MODEL}\n")
    
    # Test case 1: Pencatatan (Teks Natural)
    # Ini akan memicu:
    # 1. baca_teks_pengeluaran
    # 2. catat_pengeluaran
    # 3. kembalikan pesan sukses
    test_query = "tadi sore beli nasi goreng 15rb sama es jeruk 5rb"
    
    # Test case 2: Lihat Riwayat
    # test_query = "tampilkan riwayat transaksi hari ini"
    
    # Test case 3: Laporan
    # test_query = "buatkan laporan singkat pengeluaran bulan ini"
    
    hasil = jalankan_agent(test_query)
    print("=== HASIL AKHIR ===")
    print(hasil)
