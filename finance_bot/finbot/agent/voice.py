"""Generate wording with the local text model; never grant it access to tools."""

import json
import logging
import re
from collections import OrderedDict
from time import monotonic

from .. import models
from .prompts import VOICE_PROMPT
from ..tools.receipts import parse_object

logger = logging.getLogger(__name__)
SLOT = re.compile(r"\[\[([A-Z_]+)\]\]")
UNSAFE_TEXT = re.compile(
    r"\b(?:ACTION|PARAMS|OBSERVATION)\s*:|```|https?://|</?think\b", re.IGNORECASE
)
# All numerical wording (including words such as "sepuluh ribu") belongs to slots.
NUMERICAL = re.compile(
    r"\d|\b(?:rp|idr|ribu|juta|miliar|triliun|persen)\b|[%$€£]", re.IGNORECASE
)
PERIOD_WORDING = re.compile(
    r"\b(?:hari ini|kemarin|(?:minggu|bulan) (?:ini|lalu|kemarin|depan)|seluruh periode)\b", re.IGNORECASE
)
NUMBER_WORDS = re.compile(
    r"\b(?:nol|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh|"
    r"sebelas|belas|puluh|ratus|seratus|seribu|sejuta)\b", re.IGNORECASE
)
REPEATED_INTRO = "Singkatnya, aku FinBot—temanmu buat mencatat dan mengecek pengeluaran lewat Telegram."


class SocialHistory:
    """Bounded, per-account, in-memory context for small talk only."""

    def __init__(self, *, ttl=1800, max_users=128):
        self.ttl = ttl
        self.max_users = max_users
        self._turns = OrderedDict()

    def recent(self, owner):
        row = self._turns.get(owner)
        if row is None:
            return ()
        last_seen, turns = row
        if monotonic() - last_seen > self.ttl:
            self.clear(owner)
            return ()
        return turns

    def remember(self, owner, message, answer):
        turns = self.recent(owner) + ((message[:360], answer[:420]),)
        self._turns[owner] = (monotonic(), turns[-3:])
        self._turns.move_to_end(owner)
        while len(self._turns) > self.max_users:
            self._turns.popitem(last=False)

    def clear(self, owner):
        self._turns.pop(owner, None)


def compose(message, purpose, fallback, *, facts=None, history=(), style=None, chat=None):
    """Write a short answer, replacing fact slots in code or falling back safely."""
    facts = facts or {}
    payload = {"jenis_balasan": purpose, "penanda_wajib": [f"[[{key}]]" for key in facts]}
    if facts and style:
        payload["cara_menjawab"] = style
    if not facts:
        payload["pesan"] = message[:750]
        if history:
            payload["obrolan_terakhir"] = [{"pengguna": user, "finbot": answer} for user, answer in history]
    already_introduced = purpose == "intro" and any("finbot" in answer.casefold() for _, answer in history)

    try:
        response = (chat or models.chat)(
            role="text", model="Q", format="json", timeout=12,
            messages=[{"role": "system", "content": VOICE_PROMPT},
                      {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            options={"temperature": 0.55, "num_predict": 220},
        )
        if not isinstance(response, dict) or response.get("done_reason") != "stop":
            raise ValueError("Respons belum selesai.")
        obj = parse_object(response.get("message", {}).get("content"))
        if set(obj) != {"text"} or not isinstance(obj["text"], str):
            raise ValueError("Format balasan tidak valid.")
        text = obj["text"].strip()
        slots = SLOT.findall(text)
        prose = SLOT.sub("", text)
        if (not text or len(text) > 550 or UNSAFE_TEXT.search(text) or NUMERICAL.search(prose)
                or "[" in prose or "]" in prose or sorted(slots) != sorted(facts)
                or ("PERIODE" in facts and PERIOD_WORDING.search(prose))
                or (facts and NUMBER_WORDS.search(prose))
                or len(re.findall(r"(?<!\w)/[a-z_]+", prose, re.I)) > 1):
            raise ValueError("Balasan tidak sesuai batas aplikasi.")
        if already_introduced and any(text.casefold() == answer.strip().casefold() for _, answer in history):
            return REPEATED_INTRO
        if purpose == "intro" and "finbot" not in text.casefold() and not history:
            raise ValueError("Identitas FinBot tidak disebutkan.")
        return SLOT.sub(lambda match: facts[match[1]], text)
    except (ValueError, OSError, TypeError, AttributeError):
        logger.info("conversation_voice_fallback purpose=%s", purpose)
        return REPEATED_INTRO if already_introduced else fallback
