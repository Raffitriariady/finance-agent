import json
import unittest
from unittest.mock import Mock, patch

from finbot.agent.voice import SocialHistory, compose


def completion(text):
    return Mock(return_value={"done_reason": "stop", "message": {"content": json.dumps({"text": text})}})


class VoiceTests(unittest.TestCase):
    def test_model_writes_different_answers_using_recent_chat(self):
        chat = completion("Aku FinBot. Mau cek catatan yang sudah ada?")
        answer = compose("siapa kamu?", "intro", "cadangan", chat=chat)
        next_chat = completion("Intinya, aku bantu kamu mencatat pengeluaran lewat chat.")
        followup = compose("sekali lagi, kamu bot apa?", "intro", "cadangan",
                           history=(("siapa kamu?", answer),), chat=next_chat)
        self.assertEqual(followup, "Intinya, aku bantu kamu mencatat pengeluaran lewat chat.")
        self.assertNotEqual(answer, followup)
        self.assertEqual(chat.call_args.kwargs["model"], "Q")
        data = json.loads(next_chat.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(data["obrolan_terakhir"][0]["finbot"], answer)

    def test_numbers_are_inserted_in_python_not_sent_to_writer(self):
        facts = {"PERIODE": "bulan ini", "TOTAL": "Rp 451.523", "JUMLAH": "6"}
        chat = completion("Dari catatan [[PERIODE]], totalmu [[TOTAL]] dari [[JUMLAH]] transaksi.")
        result = compose("pengeluaran bulan ini?", "summary", "cadangan", facts=facts,
                         history=(("catatan", "isi privat sebelumnya"),), chat=chat)
        self.assertIn("Rp 451.523 dari 6 transaksi", result)
        packet = chat.call_args.kwargs["messages"][1]["content"]
        self.assertNotIn("451.523", packet)
        self.assertNotIn("isi privat sebelumnya", packet)
        self.assertEqual(chat.call_args.kwargs["timeout"], 12)

    def test_invented_numbers_missing_or_extra_slots_use_authoritative_fallback(self):
        facts = {"TOTAL": "Rp 20.000", "PERIODE": "bulan ini"}
        for bad in (
            "Bulan ini totalmu Rp 42.500.", "Totalmu [[TOTAL]]", "Total [[TOTAL]] [[PERIODE]] [[OTHER]]",
            "[[TOTAL]] [[TOTAL]] [[PERIODE]]", "[[TOTAL]] [[PERIODE]] dan sepuluh ribu lagi",
            "Bulan lalu [[PERIODE]] totalmu [[TOTAL]].", "ACTION: record [[TOTAL]] [[PERIODE]]",
        ):
            with self.subTest(bad=bad):
                self.assertEqual(compose("berapa?", "summary", "Total Rp 20.000.", facts=facts,
                                         chat=completion(bad)), "Total Rp 20.000.")

    def test_repeated_intro_or_failed_writer_shortens_after_introduction(self):
        first = "Aku FinBot, asisten pencatat pengeluaranmu."
        history = (("siapa kamu", first),)
        repeated = compose("ulang dong", "intro", "cadangan", history=history, chat=completion(first))
        failed = compose("ulang dong", "intro", "cadangan", history=history,
                         chat=Mock(side_effect=ValueError("down")))
        self.assertNotEqual(repeated, first)
        self.assertEqual(repeated, failed)
        self.assertIn("FinBot", failed)

    def test_history_is_isolated_bounded_and_expires(self):
        cache = SocialHistory(ttl=20, max_users=2)
        with patch("finbot.agent.voice.monotonic", return_value=10):
            for i in range(5):
                cache.remember(11, f"pesan {i}", "balas")
            cache.remember(22, "pesan akun lain", "balas dua")
        with patch("finbot.agent.voice.monotonic", return_value=20):
            self.assertEqual(len(cache.recent(11)), 3)
            self.assertEqual(cache.recent(22)[0][0], "pesan akun lain")
            self.assertEqual(cache.recent(33), ())
            cache.remember(33, "halo", "hai")
            self.assertEqual(cache.recent(11), ())
        with patch("finbot.agent.voice.monotonic", return_value=41):
            self.assertEqual(cache.recent(33), ())
