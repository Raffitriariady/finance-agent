# -*- coding: utf-8 -*-
"""
tools/metrics.py
─────────────────────────────────────────────────────────
Helper untuk mengukur dan mencatat metrik performa LLM:
  - TPS (Tokens Per Second)
  - TTFT (Time-To-First-Token / Prompt Evaluation Time)
  - Jumlah Token Input & Output
  - RAM & VRAM (NVIDIA GPU via nvidia-smi)
─────────────────────────────────────────────────────────
"""

import os
import subprocess
import psutil
from typing import Optional

def get_ram_usage() -> tuple[float, float]:
    """
    Mengembalikan (used_gb, total_gb) untuk RAM sistem.
    """
    try:
        mem = psutil.virtual_memory()
        return mem.used / (1024**3), mem.total / (1024**3)
    except Exception:
        return 0.0, 0.0

def get_vram_usage() -> Optional[tuple[int, int]]:
    """
    Mengembalikan (used_mb, total_mb) untuk VRAM NVIDIA GPU via nvidia-smi.
    Kompatibel dengan Windows (termasuk path default program files).
    """
    cmd = "nvidia-smi"
    default_win_path = r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    
    try:
        query_cmd = f'"{cmd}" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits'
        try:
            output = subprocess.check_output(query_cmd, shell=True, stderr=subprocess.DEVNULL).decode('utf-8').strip().split('\n')
        except Exception:
            if os.path.exists(default_win_path):
                query_cmd = f'"{default_win_path}" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits'
                output = subprocess.check_output(query_cmd, shell=True, stderr=subprocess.DEVNULL).decode('utf-8').strip().split('\n')
            else:
                return None
        
        if output and len(output) > 0:
            parts = output[0].split(',')
            if len(parts) >= 2:
                used = int(parts[0].strip())
                total = int(parts[1].strip())
                return used, total
    except Exception:
        pass
    return None

def catat_performa_llm(model_name: str, response_ollama) -> None:
    """
    Mengekstrak metrik dari respons Ollama dan mencetaknya ke terminal.
    """
    try:
        # Ekstrak data dari response_ollama (mendukung dict dan attribute-based object)
        if hasattr(response_ollama, 'eval_count'):
            eval_count = getattr(response_ollama, 'eval_count', 0) or 0
            eval_duration = getattr(response_ollama, 'eval_duration', 0) or 0
            prompt_eval_count = getattr(response_ollama, 'prompt_eval_count', 0) or 0
            prompt_eval_duration = getattr(response_ollama, 'prompt_eval_duration', 0) or 0
            total_duration = getattr(response_ollama, 'total_duration', 0) or 0
        elif isinstance(response_ollama, dict):
            eval_count = response_ollama.get('eval_count', 0) or 0
            eval_duration = response_ollama.get('eval_duration', 0) or 0
            prompt_eval_count = response_ollama.get('prompt_eval_count', 0) or 0
            prompt_eval_duration = response_ollama.get('prompt_eval_duration', 0) or 0
            total_duration = response_ollama.get('total_duration', 0) or 0
        else:
            # Jika objek respon tidak dikenal, tidak mencetak apa-apa
            return

        # Durasi dalam detik (Ollama mengembalikan nanodetik)
        ttft = prompt_eval_duration / 1e9 if prompt_eval_duration > 0 else 0.0
        eval_sec = eval_duration / 1e9 if eval_duration > 0 else 0.0
        total_sec = total_duration / 1e9 if total_duration > 0 else 0.0
        
        # Hitung TPS
        tps = eval_count / eval_sec if eval_sec > 0 else 0.0
        
        # Dapatkan status memori
        ram_used, ram_total = get_ram_usage()
        vram = get_vram_usage()
        
        # Format ke Terminal (menggunakan Unicode, fallback ke ASCII jika error encoding)
        try:
            print("\n┌──────────────────────── LLM METRICS ────────────────────────┐")
            print(f"│ 🤖 Model         : {model_name:<40} │")
            print(f"│ 📥 Prompt Tokens : {prompt_eval_count:<5} tokens                                  │")
            print(f"│ 📤 Output Tokens : {eval_count:<5} tokens                                  │")
            print(f"│ ⏱️  TTFT (Prompt) : {ttft:<6.3f} detik                                  │")
            print(f"│ ⚡ TPS (Speed)   : {tps:<6.2f} tokens/detik                            │")
            print(f"│ ⏳ Total Time    : {total_sec:<6.3f} detik                                  │")
            
            if ram_total > 0:
                ram_pct = (ram_used / ram_total) * 100
                print(f"│ 🧠 System RAM    : {ram_used:5.2f} GB / {ram_total:5.2f} GB ({ram_pct:4.1f}%)                  │")
                
            if vram:
                v_used, v_total = vram
                v_pct = (v_used / v_total) * 100
                print(f"│ 🎮 GPU VRAM      : {v_used:5d} MB / {v_total:5d} MB ({v_pct:4.1f}%)                  │")
                
            print("└─────────────────────────────────────────────────────────────┘\n")
        except UnicodeEncodeError:
            # Fallback ke ASCII murni jika terminal Windows tidak mendukung UTF-8
            print("\n+------------------------ LLM METRICS ------------------------+")
            print(f"| [Model]         : {model_name:<40} |")
            print(f"| [Prompt Tokens] : {prompt_eval_count:<5} tokens                                  |")
            print(f"| [Output Tokens] : {eval_count:<5} tokens                                  |")
            print(f"| [TTFT (Prompt)] : {ttft:<6.3f} s                                       |")
            print(f"| [TPS (Speed)]   : {tps:<6.2f} tokens/s                                 |")
            print(f"| [Total Time]    : {total_sec:<6.3f} s                                       |")
            
            if ram_total > 0:
                ram_pct = (ram_used / ram_total) * 100
                print(f"| [System RAM]    : {ram_used:5.2f} GB / {ram_total:5.2f} GB ({ram_pct:4.1f}%)                  |")
                
            if vram:
                v_used, v_total = vram
                v_pct = (v_used / v_total) * 100
                print(f"| [GPU VRAM]      : {v_used:5d} MB / {v_total:5d} MB ({v_pct:4.1f}%)                  |")
                
            print("+-------------------------------------------------------------+\n")
        
    except Exception as e:
        print(f"[METRICS ERROR] Gagal memproses data performa: {e}")
