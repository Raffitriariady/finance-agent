"""Application-only SS-FT photo / Qwen text profile, plus explicit legacy mode."""

import hashlib
import io
import json
import os
from pathlib import Path
from time import perf_counter

from agent.bot_prompts import RECEIPT_READ_PROMPT, RECEIPT_INTERPRET_PROMPT, TEXT_EXPENSE_PROMPT
from tools.expense_validation import build_receipt_expense, build_text_expenses
from tools.json_utils import ekstrak_json
from tools import model_client
from tools.ssft_receipt import SSFT_PROMPT, build_ssft_expense, parse_object


VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b")
TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL", "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M")
OPTIONS = {"temperature": 0.1, "num_ctx": 8192, "num_predict": 4096}


def image_bytes(source, *, max_side=1600):
    from PIL import Image, ImageOps

    content = source if isinstance(source, bytes) else Path(source).read_bytes()
    if len(content) > 20 * 1024 * 1024:
        raise ValueError("Ukuran foto melebihi 20 MB.")
    with Image.open(io.BytesIO(content)) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("Resolusi foto melebihi 25 megapiksel; perkecil foto sebelum mengirim.")
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, "JPEG", quality=85)
        return output.getvalue()


def _chat_json(model, prompt, content, *, images=None, chat=None):
    if chat is None:
        def chat(**kwargs):
            return model_client.chat(role="vision" if images else "text", **kwargs)
    user_message = {"role": "user", "content": content}
    if images:
        user_message["images"] = images
    options = ({"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024}
               if model_client.backend() == "llamacpp" else dict(OPTIONS))
    started = perf_counter()
    response = chat(model=model, messages=[{"role": "system", "content": prompt}, user_message],
                    format="json", options=options)
    elapsed = perf_counter() - started
    if isinstance(response, dict):
        message = response.get("message", {})
        text = message.get("content", "")
        stop_reason = response.get("done_reason")
    else:
        text = response.message.content
        stop_reason = getattr(response, "done_reason", None)
    if stop_reason == "length":
        raise ValueError("Keluaran model terpotong; draf tidak dibuat.")
    parsed = ekstrak_json(text)
    if not isinstance(parsed, dict) or parsed.get("error"):
        raise ValueError("Model tidak menghasilkan objek JSON yang dapat digunakan.")
    metadata = {
        "model": model, "wall_seconds": round(elapsed, 6), "raw_response": text,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(), "options": options,
        "backend": model_client.backend(),
    }
    for field in ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration"):
        value = response.get(field) if isinstance(response, dict) else getattr(response, field, None)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            metadata[field] = value
    return parsed, metadata


def read_receipt(source, *, chat=None):
    """Stage 1 can be pinned/reused by an application evaluation, without Telegram."""
    content = image_bytes(source)
    original, metadata = _chat_json(VISION_MODEL, RECEIPT_READ_PROMPT,
                                   "Baca struk pada gambar sesuai schema.", images=[content], chat=chat)
    metadata["image_sha256"] = hashlib.sha256(content).hexdigest()
    return original, metadata


def interpret_receipt(original, *, chat=None):
    return _chat_json(TEXT_MODEL, RECEIPT_INTERPRET_PROMPT,
                      json.dumps(original, ensure_ascii=False, allow_nan=False), chat=chat)


def process_receipt(source, *, chat=None, mode=None):
    mode = mode or os.getenv("FINANCE_RECEIPT_MODE", "ssft")
    if mode == "ssft":
        return _process_ssft(source, chat=chat)
    if mode != "legacy_two_stage":
        raise ValueError("FINANCE_RECEIPT_MODE tidak dikenali.")
    original, stage1 = read_receipt(source, chat=chat)
    # Fail early on unreadable total/schema; Stage 2 must not invent missing money.
    build_receipt_expense(original)
    interpreted, stage2 = interpret_receipt(original, chat=chat)
    expense = build_receipt_expense(original, interpreted)
    expense["pipeline"] = {"version": "bot-v2", "stage1": stage1, "stage2": stage2}
    return expense


def _process_ssft(source, *, chat=None):
    currency = os.getenv("FINANCE_RECEIPT_CURRENCY", "")
    if currency != "IDR":
        raise ValueError("Tetapkan FINANCE_RECEIPT_CURRENCY=IDR hanya untuk struk uji yang diketahui rupiah.")
    if model_client.backend() != "llamacpp":
        raise ValueError("Profil SS-FT memerlukan FINANCE_MODEL_BACKEND=llamacpp.")
    content = image_bytes(source, max_side=1200)
    request = dict(model=model_client.model_name("vision"),
                   messages=[{"role": "user", "content": SSFT_PROMPT, "images": [content]}],
                   options={"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024})
    started = perf_counter()
    response = chat(**request) if chat else model_client.chat(role="vision", **request)
    if not isinstance(response, dict) or response.get("done_reason") != "stop":
        raise ValueError("Respons SS-FT tidak selesai; draf tidak dibuat.")
    text = response.get("message", {}).get("content")
    if isinstance(text, str) and "<think>" in text:
        raise ValueError("Respons SS-FT memuat reasoning; draf tidak dibuat.")
    original = parse_object(text)
    expense = build_ssft_expense(original, currency=currency)
    expense["pipeline"] = {
        "version": "bot-v2-ssft-v1", "receipt_mode": "ssft", "backend": "llamacpp",
        "stage1": {"model": request["model"], "raw_response": text,
                   "wall_seconds": round(perf_counter() - started, 6),
                   "prompt_sha256": hashlib.sha256(SSFT_PROMPT.encode()).hexdigest(),
                   "image_sha256": hashlib.sha256(content).hexdigest(),
                   "max_image_side": 1200, "jpeg_quality": 85, "options": request["options"]},
        "stage2": None,
    }
    return expense


def parse_expense_text(text, *, chat=None):
    if not isinstance(text, str) or not text.strip() or len(text) > 8000:
        raise ValueError("Teks kosong atau terlalu panjang.")
    from datetime import date
    parsed, metadata = _chat_json(model_client.model_name("text"), TEXT_EXPENSE_PROMPT,
                                  f"Tanggal hari ini: {date.today().isoformat()}\nDATA:\n{text}", chat=chat)
    expenses = build_text_expenses(parsed)
    for expense in expenses:
        expense["pipeline"] = {"version": "bot-v2", "text": metadata}
    return expenses
