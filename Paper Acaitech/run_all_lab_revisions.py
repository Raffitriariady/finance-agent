# -*- coding: utf-8 -*-
"""
run_all_lab_revisions.py
════════════════════════════════════════════════════════════════════════════════
MASTER SCRIPT: Eksperimen Revisi ICAITech di PC Lab RIS
Menjalankan:
1. Evaluasi Single-Stage Qwen2.5-VL 7B dengan Prompt JSON Ketat (Menjawab Reviewer 2)
2. Re-run Speed & VRAM Benchmark 9 Pipeline + Pembersihan VRAM & nvidia-smi peak (Reviewer 1, 2, 3)
3. Evaluasi Two-Stage dengan Nama Item (item_names) 9 Pipeline (Reviewer 1, 2, 3)
════════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import time
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_VLM = os.path.join(SCRIPT_DIR, "lab_eval_generic_vlm_json.py")
SCRIPT_SPEED = os.path.join(SCRIPT_DIR, "lab_rerun_speed_vram_benchmark.py")
SCRIPT_STAGE2 = os.path.join(SCRIPT_DIR, "lab_run_stage2_item_names.py")

def print_banner():
    print("\n" + "═" * 80)
    print("      🏛️  ICAITECH MAJOR REVISION — LAB RIS MASTER RUNNER")
    print("═" * 80)
    print(" Workstation Target: NVIDIA RTX 4070 Ti (12GB VRAM), Ollama Runtime")
    print("═" * 80 + "\n")

def check_environment():
    print("🔍 [SYSTEM CHECK] Memeriksa kesiapan lingkungan Lab RIS...")
    
    # 1. Cek GPU NVIDIA
    try:
        gpu_res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5
        )
        if gpu_res.returncode == 0:
            gpu_info = gpu_res.stdout.strip()
            print(f"  ✅ GPU Terdeteksi : {gpu_info}")
        else:
            print("  ⚠️ nvidia-smi mengembalikan error. Pastikan driver NVIDIA aktif.")
    except Exception as e:
        print(f"  ❌ Gagal memanggil nvidia-smi: {e}")

    # 2. Cek Ollama
    try:
        ollama_res = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=5)
        if ollama_res.returncode == 0:
            print("  ✅ Ollama Server  : Aktif dan berjalan.")
            installed_models = ollama_res.stdout.lower()
            print("\n  📦 Memeriksa Ketersediaan Model di Ollama:")
            
            models_to_check = [
                ("qwen2.5vl", "Qwen2.5-VL 7B (Generic VLM)"),
                ("hf.co/ratlinghitman/qwen3vl-4b-receipt-extraction-gguf", "Qwen3-VL 4B FT (Fine-Tuned VLM)"),
                ("hf.co/qwen/qwen3-vl-4b-instruct-gguf", "Qwen3-VL 4B Base (Base Ablation VLM)"),
                ("qwen2.5:14b", "Qwen2.5 14B (Stage 2 LLM)"),
                ("gemma4:e4b", "Gemma4 E4B (Stage 2 LLM)"),
                ("llama3.1:8b", "Llama3.1 8B (Stage 2 LLM)")
            ]
            
            for m_key, m_desc in models_to_check:
                status = "✅ Tersedia" if m_key in installed_models else "⚠️ Belum Terdaftar"
                print(f"     • {m_desc:<45} : {status}")
        else:
            print("  ⚠️ Ollama tidak merespons. Pastikan service Ollama sudah dinyalakan (`ollama serve`).")
    except Exception as e:
        print(f"  ❌ Gagal memanggil Ollama: {e}")
    print("\n" + "─" * 80)

def run_vlm_eval():
    print("\n" + "=" * 80)
    print("▶ MENJALANKAN EKSPERIMEN 1: Qwen2.5-VL Strict JSON Single-Stage Eval")
    print("=" * 80)
    t0 = time.time()
    res = subprocess.run([sys.executable, SCRIPT_VLM])
    dur = round(time.time() - t0, 1)
    if res.returncode == 0:
        print(f"\n✅ [SUKSES] Eksperimen 1 selesai dalam {dur} detik.")
    else:
        print(f"\n❌ [ERROR] Eksperimen 1 berhenti dengan error code {res.returncode}.")
    return res.returncode == 0

def run_speed_benchmark():
    print("\n" + "=" * 80)
    print("▶ MENJALANKAN EKSPERIMEN 2: Speed & VRAM Benchmark Re-run (9 Pipeline)")
    print("=" * 80)
    t0 = time.time()
    res = subprocess.run([sys.executable, SCRIPT_SPEED])
    dur = round(time.time() - t0, 1)
    if res.returncode == 0:
        print(f"\n✅ [SUKSES] Eksperimen 2 selesai dalam {dur} detik.")
    else:
        print(f"\n❌ [ERROR] Eksperimen 2 berhenti dengan error code {res.returncode}.")
    return res.returncode == 0

def run_stage2_eval():
    print("\n" + "=" * 80)
    print("▶ MENJALANKAN EKSPERIMEN 3: Two-Stage Evaluation dengan Nama Item (9 Pipeline)")
    print("=" * 80)
    t0 = time.time()
    res = subprocess.run([sys.executable, SCRIPT_STAGE2])
    dur = round(time.time() - t0, 1)
    if res.returncode == 0:
        print(f"\n✅ [SUKSES] Eksperimen 3 selesai dalam {dur} detik.")
    else:
        print(f"\n❌ [ERROR] Eksperimen 3 berhenti dengan error code {res.returncode}.")
    return res.returncode == 0

def main():
    print_banner()
    parser = argparse.ArgumentParser(description="Runner Eksperimen Lab RIS ICAITech")
    parser.add_argument("--all", action="store_true", help="Jalankan seluruh eksperimen otomatis (1, 2, dan 3)")
    parser.add_argument("--vlm-only", action="store_true", help="Hanya jalankan evaluasi Qwen2.5-VL JSON")
    parser.add_argument("--speed-only", action="store_true", help="Hanya jalankan speed & VRAM benchmark")
    parser.add_argument("--stage2-only", action="store_true", help="Hanya jalankan evaluasi Two-Stage dengan nama item")
    parser.add_argument("--check", action="store_true", help="Hanya periksa kesiapan sistem GPU & Ollama")
    args = parser.parse_args()

    if args.check:
        check_environment()
        return

    if args.all:
        check_environment()
        s1 = run_vlm_eval()
        s2 = run_speed_benchmark()
        s3 = run_stage2_eval()
        print("\n" + "═" * 80)
        print(f"🏁 SEMUA EKSPERIMEN SELESAI: VLM={s1}, Speed={s2}, Stage2={s3}")
        print("═" * 80)
        return

    if args.vlm_only:
        run_vlm_eval()
        return

    if args.speed_only:
        run_speed_benchmark()
        return

    if args.stage2_only:
        run_stage2_eval()
        return

    # Mode Interaktif jika dijalankan tanpa argumen
    check_environment()
    while True:
        print("\n📋 PILIHAN EKSPERIMEN:")
        print("  1. Jalankan Evaluasi Qwen2.5-VL 7B (Strict JSON Prompt)     [~5-8 menit]")
        print("  2. Jalankan Re-run Speed & VRAM Benchmark (9 Pipeline)       [~15-20 menit]")
        print("  3. Jalankan Evaluasi Two-Stage dengan NAMA ITEM (9 Pipeline) [~40-50 menit]")
        print("  4. Jalankan SEMUA Eksperimen Sekaligus (1, 2, dan 3)        [~1 jam 10 menit]")
        print("  5. Cek Ulang Status Sistem (GPU & Ollama)")
        print("  6. Keluar")
        
        pilihan = input("\nMasukkan nomor pilihan [1-6]: ").strip()
        if pilihan == "1":
            run_vlm_eval()
        elif pilihan == "2":
            run_speed_benchmark()
        elif pilihan == "3":
            run_stage2_eval()
        elif pilihan == "4":
            run_vlm_eval()
            run_speed_benchmark()
            run_stage2_eval()
            print("\n🎉 Seluruh rangkaian pengujian lab telah selesai!")
            break
        elif pilihan == "5":
            check_environment()
        elif pilihan == "6" or pilihan.lower() in ("q", "exit"):
            print("Keluar.")
            break
        else:
            print("⚠️ Pilihan tidak valid, silakan coba lagi.")

if __name__ == "__main__":
    main()
