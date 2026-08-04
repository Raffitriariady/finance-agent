# -*- coding: utf-8 -*-
"""
eval_pipeline.py
══════════════════════════════════════════════════════
Fungsi bersih dan independen untuk pipeline VLM -> LLM, 
khusus untuk kebutuhan evaluasi (tanpa logika bot Telegram).
══════════════════════════════════════════════════════
"""

import io
import json
import ollama
from typing import Dict, Any

def _image_to_bytes(pil_image) -> bytes:
    """Mengubah gambar dari object PIL menjadi bytes (JPEG) untuk dikirim ke Ollama."""
    buffer = io.BytesIO()
    if pil_image.mode in ("RGBA", "P"):
        pil_image = pil_image.convert("RGB")
    # Resize sedikt jika gambar terlalu besar agar VRAM aman
    max_size = 1200
    w, h = pil_image.size
    if w > max_size or h > max_size:
        if w > h:
            new_w = max_size
            new_h = int(h * (max_size / w))
        else:
            new_h = max_size
            new_w = int(w * (max_size / h))
        pil_image = pil_image.resize((new_w, new_h))
        
    pil_image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


# ── TAHAP 1: EKSTRAKSI GAMBAR DENGAN VLM ────────────────────
def _get_vlm_type(vlm_model_name: str) -> str:
    """Dapatkan 'type' dari VLM berdasarkan nama model (lookup ke VLM_MODELS di config)."""
    from eval_config import VLM_MODELS
    for v in VLM_MODELS:
        if v["name"] == vlm_model_name:
            return v["type"]
    return "generic"

def extract_with_vlm(image, vlm_model_name: str, temperature: float = 0.0) -> dict:
    """
    Kirim gambar resi ke model VLM untuk diekstrak teks mentahnya.
    
    Prompt disesuaikan per tipe VLM:
    - finetuned & base_ablation: menggunakan prompt resmi dari model card ratlinghitman/qwen3vl-4b
      ("Extract the receipt from the image into a structured JSON. Your output should contain ONLY correct JSON!")
      Ini memastikan fair comparison dan konsistensi dengan baseline field_f1=0.8737 yang dilaporkan.
    - generic: menggunakan prompt deskriptif untuk raw text extraction (output belum JSON terstruktur,
      masih perlu diproses Tahap 2).
    
    Return berupa response dict asli dari Ollama (agar bisa diukur TPS/TTFT).
    """
    img_bytes = _image_to_bytes(image)
    vlm_type = _get_vlm_type(vlm_model_name)

    if vlm_type in ("finetuned", "base_ablation"):
        # Prompt RESMI sesuai model card (§4.1 EVALUASI_KOREKSI_PAPER.md)
        # Dipakai SAMA untuk finetuned dan base_ablation agar perbandingan murni efek training
        prompt = (
            "Extract the receipt from the image into a structured JSON. "
            "Your output should contain ONLY correct JSON!"
        )
    else:
        # Prompt deskriptif untuk VLM generik (output masih raw text, distrukturisasi di Tahap 2)
        prompt = (
            "Extract all the text and information from this receipt image accurately. "
            "Pay special attention to the names of the items purchased, the quantities, "
            "the individual prices, the merchant name, the date, and the total/grand total amount."
        )

    response = ollama.generate(
        model=vlm_model_name,
        prompt=prompt,
        images=[img_bytes],
        options={
            "temperature": temperature,
            "num_predict": 1024,
            "num_ctx": 4096
        }
    )
    return response


# ── TAHAP 2: KATEGORISASI/STRUKTURISASI DENGAN TEKS LLM ──────
def structure_with_llm(raw_text: str, text_model_name: str, temperature: float = 0.0) -> dict:
    """
    Gunakan model LLM (Text) untuk mengambil raw teks hasil dari VLM 
    dan menstrukturnya menjadi JSON sesuai field evaluasi.
    Return berupa response dict asli dari Ollama.
    """
    prompt = (
        "You are an assistant that parses receipt data into strict JSON.\n"
        "Given the raw text extracted from a receipt below, parse it into JSON with these exact keys:\n"
        '- "total_price": number or string, the grand total amount paid.\n'
        '- "menu_items_count": integer, the number of distinct items/menus bought.\n\n'
        "If a field is not found, set it to null.\n"
        "Return ONLY valid raw JSON without markdown code blocks, explanations, or extra text.\n\n"
        f"Raw Receipt Text:\n{raw_text}"
    )
    
    response = ollama.generate(
        model=text_model_name,
        prompt=prompt,
        options={
            "temperature": temperature,
            "num_predict": 512,
            "num_ctx": 4096
        }
    )
    return response


# ── UTILITIES: PARSING JSON & MAPPING KE FORMAT EVALUASI ────
def parse_json_from_text(text: str) -> dict:
    """Mengekstrak blok JSON dari teks secara aman."""
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end != -1:
            return json.loads(text[start:end])
    except Exception:
        pass
    return {}

def map_model_output(parsed_json: dict) -> dict:
    """Mapping hasil JSON LLM ke format dictionary string (standar evaluasi)."""
    return {
        "total_price": str(parsed_json.get("total_price") or ""),
        "menu_items_count": str(parsed_json.get("menu_items_count") or "0"),
    }

def map_cord_ground_truth(gt_json_str: str) -> dict:
    """
    Mapping string ground truth asli dari CORD-v2 ke field standar evaluasi.
    """
    try:
        gt = json.loads(gt_json_str)
        gt_parse = gt.get('gt_parse', {})
            
        total_price = ""
        menu_items_count = 0
        
        if isinstance(gt_parse, dict):
            total_section = gt_parse.get('total', {})
            if isinstance(total_section, dict):
                total_price = total_section.get('total_price', "")
            elif isinstance(total_section, str):
                total_price = total_section
                
            menu_section = gt_parse.get('menu', [])
            if isinstance(menu_section, list):
                menu_items_count = len(menu_section)
            elif isinstance(menu_section, dict):
                menu_items_count = 1
                
        return {
            "total_price": str(total_price).strip(),
            "menu_items_count": str(menu_items_count),
        }
    except Exception as e:
        print(f"Error mapping GT: {e}")
        return {"total_price": "", "menu_items_count": "0"}
