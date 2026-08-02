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
def extract_with_vlm(image, vlm_model_name: str, temperature: float = 0.0) -> dict:
    """
    Kirim gambar resi ke model VLM untuk diekstrak teks mentahnya.
    Return berupa response dict asli dari Ollama (agar bisa diukur TPS/TTFT).
    """
    img_bytes = _image_to_bytes(image)
    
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
        '- "merchant_name": string, the name of the store.\n'
        '- "total_price": number, the grand total paid.\n'
        '- "menu_items_count": integer, the number of distinct items/menus bought (ignore sub-items or modifiers).\n\n'
        "If a field is not found, set it to null.\n"
        "Return ONLY the raw JSON without markdown code blocks, explanations, or extra text.\n\n"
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
        "merchant_name": str(parsed_json.get("merchant_name") or ""),
        "total_price": str(parsed_json.get("total_price") or ""),
        "menu_items_count": str(parsed_json.get("menu_items_count") or "0"),
    }

def map_cord_ground_truth(gt_json_str: str) -> dict:
    """
    Mapping string ground truth asli dari CORD-v2 ke field standar evaluasi.
    """
    try:
        gt = json.loads(gt_json_str)
        # Struktur hirarki utama CORD-v2 ada di dalam "gt_parse"
        gt_parse = gt.get('gt_parse', {})
            
        merchant_name = ""
        total_price = ""
        menu_items_count = 0
        
        # Ekstraksi dari struktur 'gt_parse' (dict)
        if isinstance(gt_parse, dict):
            store_section = gt_parse.get('store_name', {})
            if isinstance(store_section, dict):
                merchant_name = store_section.get('name', "")
            elif isinstance(store_section, str):
                merchant_name = store_section
                
            total_section = gt_parse.get('total', {})
            if isinstance(total_section, dict):
                total_price = total_section.get('total_price', "")
            elif isinstance(total_section, str):
                total_price = total_section
                
            menu_section = gt_parse.get('menu', [])
            if isinstance(menu_section, list):
                menu_items_count = len(menu_section)
            elif isinstance(menu_section, dict):
                # Jika hanya ada 1 item, bentuknya dict bukan list
                menu_items_count = 1
                
        return {
            "merchant_name": str(merchant_name).strip(),
            "total_price": str(total_price).strip(),
            "menu_items_count": str(menu_items_count),
        }
    except Exception as e:
        print(f"Error mapping GT: {e}")
        return {"merchant_name": "", "total_price": "", "menu_items_count": "0"}
