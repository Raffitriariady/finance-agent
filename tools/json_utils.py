# -*- coding: utf-8 -*-
"""
tools/json_utils.py
─────────────────────────────────────────────────────────
Utilitas bersama untuk mengekstrak JSON dari respons LLM.
Digunakan oleh parse_receipt.py dan parse_text.py.
─────────────────────────────────────────────────────────
"""

import ast
import json
import re
from typing import Optional


def ekstrak_json(teks: str) -> Optional[dict]:
    """
    Ekstrak JSON dari respons LLM yang mungkin berisi teks tambahan.

    Strategi parsing (berurutan):
      1. Parse langsung (jika seluruh teks adalah JSON murni)
      2. Brace-matching untuk mengekstrak objek JSON terluar
      3. Pembersihan trailing commas
      4. Fallback ast.literal_eval untuk format dict Python

    Returns:
        dict jika berhasil, None jika gagal
    """
    if not teks or not teks.strip():
        return None

    teks_clean = teks.strip()

    # Buang blok <think>...</think> dari model reasoning (DeepSeek, Qwen3, dll.)
    teks_clean = re.sub(r"<think>.*?</think>", "", teks_clean, flags=re.DOTALL).strip()

    # Coba parse langsung dulu
    try:
        return json.loads(teks_clean)
    except json.JSONDecodeError:
        pass

    # 1. Cari kurung kurawal pertama '{'
    start_idx = teks_clean.find('{')
    if start_idx == -1:
        return None

    # 2. Lakukan brace matching untuk mencari pasangan '}' terluar
    brace_count = 0
    in_string = False
    escape = False
    json_str = None

    for i in range(start_idx, len(teks_clean)):
        char = teks_clean[i]

        if char == '"' and not escape:
            in_string = not in_string
        elif char == '\\' and in_string:
            escape = not escape
            continue

        if not in_string:
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    json_str = teks_clean[start_idx:i+1]
                    break
        escape = False

    if not json_str:
        # Fallback regex greedy
        match = re.search(r"\{.*\}", teks_clean, re.DOTALL)
        if match:
            json_str = match.group(0)
        else:
            return None

    # 3. Parsing JSON string
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    # 4. Bersihkan trailing commas
    try:
        clean_str = re.sub(r',\s*([\]}])', r'\1', json_str)
        return json.loads(clean_str)
    except json.JSONDecodeError:
        pass

    # 5. Fallback ast.literal_eval (untuk single-quotes, None, True, False)
    try:
        parsed_dict = ast.literal_eval(json_str)
        if isinstance(parsed_dict, dict):
            return parsed_dict
    except Exception:
        pass

    return None
