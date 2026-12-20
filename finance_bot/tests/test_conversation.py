import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from finbot.agent.conversation import respond, validate_plan, plan_message, period_mentions
from finbot.tools.service import ExpenseService, tool_context
from finbot.tools.store import ExpenseStore
from tests.helpers import text_expense


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = ExpenseStore(Path(self.temp.name) / "demo.db")
        self.store.initialize()
        self.service = ExpenseService(self.store)
        self.request = 0
        self.save(11, 25000, "Makanan & Minuman", "Makan")
        self.save(11, 9000, "Transportasi", "Parkir")
        self.save(22, 888000, "Makanan & Minuman", "Akun lain")

    def save(self, owner, amount, category, name, when=None):
        expense = text_expense(name, amount)
        expense["kategori"] = category
        if when:
            expense["tanggal"] = when
        self.request += 1
        draft = self.service.stage(owner, [expense], f"save-{self.request}")
        self.store.confirm(owner, draft["id"])
        return self.store.list_expenses(owner, "semua")[0]["id"]

    def ask(self, text, plan=None, *, owner=11, parser=None):
        self.request += 1
        with tool_context(self.service, owner, f"ask-{self.request}"):
            return respond(text, planner=Mock(return_value=plan or {
                "action": "summary", "period": "bulan_ini", "category": "all"}), parser=parser)

    def test_month_total_friendly_and_owner_scoped(self):
        result = self.ask("berapa nih pengeluaran aku bulan ini")
        self.assertIn("Rp 34.000", result.text)
        self.assertIn("2 transaksi", result.text)
        self.assertTrue(result.text.startswith("Bulan ini kamu sudah mencatat"))
        self.assertNotIn("Per kategori:", result.text)
        self.assertNotIn("888.000", result.text)
        self.assertEqual(self.store.context(11)["period"], "bulan_ini")

    def test_followup_inherits_period_and_filters_category(self):
        self.ask("berapa pengeluaran bulan ini")
        result = self.ask("kalau makan aja?", {"action": "summary", "period": "inherit", "category": "inherit"})
        self.assertIn("Rp 25.000", result.text)
        self.assertIn("1 transaksi", result.text)
        self.assertIn("bulan ini", result.text)
        self.assertNotIn("Rp 34.000", result.text)
        self.assertEqual(self.store.context(11)["category"], "Makanan & Minuman")

    def test_context_persists_restart_and_does_not_cache_totals(self):
        self.ask("kalau makan bulan ini", {"action": "summary", "period": "bulan_ini", "category": "all"})
        self.store = ExpenseStore(self.store.path)
        self.service = ExpenseService(self.store)
        self.save(11, 5000, "Makanan & Minuman", "Roti")
        result = self.ask("rinci totalnya", {"action": "summary", "period": "inherit", "category": "inherit"})
        self.assertIn("Rp 30.000", result.text)
        self.assertEqual(set(self.store.context(11)), {"action", "period", "category"})

    def test_pending_draft_not_counted_but_queries_still_work(self):
        draft = self.service.stage(11, [text_expense("Belum simpan", 1000000)], "pending")
        result = self.ask("berapa pengeluaran bulan ini")
        self.assertIn("Rp 34.000", result.text)
        self.assertIn("belum ikut dihitung", result.notice)
        self.assertEqual(self.store.pending(11)["id"], draft["id"])
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 2)

    def test_new_record_uses_original_text_and_only_stages(self):
        parser = Mock(return_value=[text_expense("Sintetis", 12000)])
        text = "tadi makan 12 ribu"
        result = self.ask(text, {"action": "record"}, parser=parser)
        parser.assert_called_once_with(text)
        self.assertEqual(result.kind, "draft")
        self.assertEqual(len(self.store.list_expenses(11, "semua")), 2)
        self.assertIsNotNone(self.store.pending(11))

    def test_existing_pending_not_replaced_by_record(self):
        old = self.service.stage(11, [text_expense()], "pending")
        parser = Mock()
        result = self.ask("tadi beli roti 5000", {"action": "record"}, parser=parser)
        parser.assert_not_called()
        self.assertIn("Masih ada draf", result.text)
        self.assertEqual(self.store.pending(11)["id"], old["id"])

    def test_model_misclassifying_question_cannot_record(self):
        parser = Mock()
        result = self.ask("berapa pengeluaran aku bulan ini", {"action": "record"}, parser=parser)
        parser.assert_not_called()
        self.assertIn("Rp 34.000", result.text)
        self.assertIsNone(self.store.pending(11))

    def test_unknown_followup_asks_period_after_context_expiry(self):
        result = self.ask("kalau makan aja?", {"action": "summary", "period": "inherit", "category": "inherit"})
        self.assertIn("Untuk periode apa", result.text)

    def test_empty_data_does_not_mean_no_real_spending(self):
        result = self.ask("pengeluaran bulan ini", owner=33)
        self.assertIn("Belum ada pengeluaran", result.text)
        self.assertIn("tercatat", result.text)
        self.assertNotIn("tidak mengeluarkan", result.text)

    def test_model_down_read_fallback_no_write(self):
        with tool_context(self.service, 11, "offline"), patch("finbot.agent.conversation.plan_message", side_effect=ValueError("down")):
            result = respond("berapa pengeluaran bulan ini")
        self.assertIn("Rp 34.000", result.text)
        with tool_context(self.service, 11, "offline-write"), patch("finbot.agent.conversation.plan_message", side_effect=ValueError("down")):
            result = respond("aku beli roti atau kue, mungkin 5000", parser=Mock(side_effect=AssertionError("must not record")))
        self.assertEqual(result.kind, "text")
        self.assertIsNone(self.store.pending(11))

    def test_export_reuses_context_not_model_paths(self):
        self.ask("pengeluaran makan bulan ini")
        result = self.ask("bikin excel yang tadi", {"action": "export", "period": "inherit", "category": "inherit"})
        self.assertEqual(result.kind, "export")
        self.assertEqual(result.period, "bulan_ini")
        self.assertEqual(result.category, "Makanan & Minuman")

    def test_compare_python_aggregation_and_zero_baseline(self):
        result = self.ask("bandingkan bulan ini dengan bulan lalu",
                          {"action": "compare", "period": "bulan_ini", "category": "all", "compare_period": "bulan_lalu"})
        self.assertIn("Rp 34.000", result.text)
        self.assertIn("pembanding nol", result.text)
        self.assertIn("bukan perbandingan harian setara", result.text)

    def test_other_account_detail_or_delete_never_accessible(self):
        foreign = self.store.list_expenses(22, "semua")[0]["id"]
        result = self.ask(f"detail transaksi {foreign}", {"action": "detail", "expense_id": foreign})
        self.assertIn("tidak ditemukan", result.text)
        with self.assertRaises(ValueError):
            self.ask(f"hapus transaksi {foreign}", {"action": "delete", "expense_id": foreign})
        self.assertIsNone(self.store.pending(11))

    def test_model_may_not_invent_delete_id(self):
        result = self.ask("tolong hapus transaksi", {"action": "delete", "expense_id": 1})
        self.assertIn("hapus transaksi #3", result.text)
        self.assertIsNone(self.store.pending(11))

    def test_history_followup_keeps_the_view_and_uses_last_week(self):
        start_this_week = date.today() - timedelta(days=date.today().weekday())
        previous_week = start_this_week - timedelta(days=1)
        self.save(11, 18000, "Makanan & Minuman", "Kopi minggu lalu", previous_week.isoformat())
        with tool_context(self.service, 11, "history-followup"):
            planner = Mock()
            first = respond("cek riwayat minggu ini", planner=planner)
            followup = respond("kalau minggu kemarin", planner=planner)
        planner.assert_not_called()
        self.assertIn("minggu ini", first.text)
        self.assertNotIn("Kopi minggu lalu", first.text)
        self.assertIn("minggu lalu", followup.text)
        self.assertIn("Kopi minggu lalu", followup.text)
        self.assertNotIn("Parkir", followup.text)
        self.assertIsNone(followup.voice)
        self.assertEqual(self.store.context(11)["action"], "history")
        requested_total = self.ask("kalau totalnya minggu kemarin?")
        self.assertIn("1 transaksi", requested_total.text)

    def test_period_delete_previews_only_its_period_and_never_inherits_broader_scope(self):
        previous_week = date.today() - timedelta(days=date.today().weekday() + 1)
        self.save(11, 18000, "Makanan & Minuman", "Kopi minggu lalu", previous_week.isoformat())
        unclear = self.ask("hapus pengeluaran")
        self.assertIn("Yang mana", unclear.text)
        self.assertIsNone(self.store.pending(11))
        reply = self.ask("hapus semua riwayat minggu kemarin")
        self.assertEqual(reply.kind, "draft")
        self.assertEqual(reply.draft["payload"]["scope"], "minggu lalu")
        result = self.store.confirm(11, reply.draft["id"])
        self.assertEqual(result["deleted_count"], 1)
        self.assertEqual(self.store.summary(11, "semua")["total_minor"], 3400000)

    def test_latest_and_detail_use_the_explicit_target(self):
        reply = self.ask("hapus transaksi terbaru")
        recent, = reply.draft["payload"]["preview"]
        self.assertEqual(recent["nama"], "Parkir")
        details = self.ask(f"detail transaksi #{recent['id']}")
        self.assertIn("Parkir", details.text)
        self.assertEqual(self.store.summary(11, "semua")["total_minor"], 3400000)

    def test_search_matches_receipt_item_only_for_the_right_account(self):
        from tests.helpers import receipt_expense
        unusual = receipt_expense(merchant="Kedai Uji")
        unusual["items"][0]["nama"] = "Kopi Café 100%"
        for owner in (11, 22):
            draft = self.service.stage(owner, [unusual], f"receipt-{owner}")
            self.store.confirm(owner, draft["id"])
        own = self.store.list_expenses(11, "semua", term="CAFÉ 100%")
        foreign = self.store.list_expenses(22, "semua", term="CAFÉ 100%")
        result = self.ask("cari transaksi CAFÉ 100%")
        self.assertIn(f"[{own[0]['id']}]", result.text)
        self.assertNotIn(f"[{foreign[0]['id']}]", result.text)
        self.assertIn("belum menemukan", self.ask("cari transaksi %lain").text)
        self.assertIn("mau cari apa", self.ask("cari transaksi").text.lower())

    def test_malicious_plan_schema_rejected(self):
        for plan in ({"action": "confirm"}, {"action": "summary", "user_id": 22},
                     {"action": "summary", "sql": "SELECT * FROM expenses"},
                     {"action": "export", "path": "private"},
                     {"action": "summary", "period": "2026-99"},
                     {"action": "detail", "expense_id": True}):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                validate_plan(plan)

    def test_planner_sends_only_filter_context_and_user_message(self):
        call = Mock(return_value={"message": {"content": '{"action":"summary","period":"bulan_ini","category":"all"}'},
                                  "done_reason": "stop"})
        plan = plan_message("berapa pengeluaran bulan ini", {"period": "bulan_ini", "category": None, "action": "summary"}, chat=call)
        self.assertEqual(plan["action"], "summary")
        data = json.loads(call.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(set(data), {"tanggal_hari_ini", "konteks_filter", "pesan"})
        self.assertNotIn("user_id", data)

    def test_last_month_keeps_category_in_followup(self):
        self.ask("pengeluaran makan bulan ini")
        result = self.ask("kalau bulan lalu?", {"action": "summary", "period": "inherit", "category": "inherit"})
        self.assertIn("Makanan & Minuman", result.text)
        self.assertEqual(self.store.context(11)["period"], "bulan_lalu")

    def test_help_greeting_never_records(self):
        for text in ("halo", "makasih"):
            result = self.ask(text, {"action": "record"})
            self.assertEqual(result.kind, "text")
            self.assertIsNone(self.store.pending(11))

    def test_invalid_explicit_month_not_silently_replaced_by_current(self):
        result = self.ask("berapa pengeluaran 2026-99")
        self.assertIn("Bulan belum valid", result.text)
        self.assertNotIn("Rp 34.000", result.text)

    def test_followup_period_preserves_category_even_if_model_says_all(self):
        self.ask("pengeluaran makan bulan ini")
        self.ask("kalau bulan lalu?", {"action": "summary", "period": "bulan_lalu", "category": "all"})
        self.assertEqual(self.store.context(11)["category"], "Makanan & Minuman")

    def test_ambiguous_all_followup_asks_clarification(self):
        result = self.ask("kalau semua?")
        self.assertIn("semua kategori", result.text)

    def test_identity_matches_both_screenshots_without_model_or_context_change(self):
        state = {"period": "bulan_lalu", "category": None, "action": "summary"}
        self.store.set_context(11, state)
        draft = self.service.stage(11, [text_expense()], "pending")
        planner = Mock(side_effect=AssertionError("introduction should not need Qwen"))
        parser = Mock()
        with tool_context(self.service, 11, "intro"):
            for text in ("siapa kamu", "tes siapa kamu", "Halo, kamu ini siapa sih?", "kenalan dulu dong"):
                with self.subTest(text=text):
                    reply = respond(text, planner=planner, parser=parser)
                    self.assertIn("Aku FinBot", reply.text)
                    self.assertIn("draf", reply.text)
                    self.assertNotIn("/riwayat", reply.text)
                    self.assertLess(len(reply.text), 400)
        planner.assert_not_called()
        parser.assert_not_called()
        self.assertEqual(self.store.context(11), state)
        self.assertEqual(self.store.pending(11)["id"], draft["id"])

    def test_greeting_thanks_capabilities_and_help_are_different(self):
        with tool_context(self.service, 11, "social"):
            planner = Mock(side_effect=AssertionError("no model for common small talk"))
            for text, expected in (
                ("selamat sore!", "Hai!"),
                ("makasih banyak ya", "Sama-sama!"),
                ("kamu bisa bantu aku apa?", "bandingkan pengeluaran"),
                ("kamu bisa baca foto struk?", "Kirim satu struk"),
                ("kamu bisa kirim Excel?", "nanti aku kirim workbook"),
                ("daftar perintah", "ketik /help"),
            ):
                with self.subTest(text=text):
                    reply = respond(text, planner=planner)
                    self.assertEqual(reply.kind, "text")
                    self.assertIn(expected, reply.text)
                    self.assertNotIn("/export_semua", reply.text)
        planner.assert_not_called()

    def test_qwen_can_route_unseen_intro_and_help_without_full_menu(self):
        intro = self.ask("kiranya dengan siapa saya sedang berbincang", {"action": "intro"})
        help_ = self.ask("aku belum ngerti bagaimana memulai", {"action": "help"})
        self.assertIn("Aku FinBot", intro.text)
        self.assertIn("/help", help_.text)
        self.assertNotIn("/export_semua", help_.text)

    def test_category_breakdown_inherits_period_but_resets_category_filter(self):
        self.ask("pengeluaran makan minggu ini")
        result = self.ask("rincian per kategori dong",
                          {"action": "summary", "period": "semua", "category": "inherit"})
        self.assertIn("Per kategori:", result.text)
        self.assertIn("Makanan & Minuman: Rp 25.000", result.text)
        self.assertIn("Transportasi: Rp 9.000", result.text)
        self.assertEqual(self.store.context(11)["period"], "minggu_ini")
        self.assertIsNone(self.store.context(11)["category"])

    def test_category_and_period_followup_survive_planner_misrouting(self):
        self.ask("berapa pengeluaran bulan ini")
        result = self.ask("kalau makan aja?", {"action": "help"})
        self.assertIn("Rp 25.000", result.text)
        self.save(11, 12000, "Makanan & Minuman", "Periode lalu",
                  (date.today().replace(day=1) - timedelta(days=1)).isoformat())
        result = self.ask("kalau bulan kemarin?", {"action": "clarify"})
        self.assertIn("Makanan & Minuman bulan lalu", result.text)
        self.assertIn("Rp 12.000", result.text)
        self.assertEqual(self.store.context(11)["period"], "bulan_lalu")

    def test_explicit_period_phrases_do_not_overlap(self):
        self.assertEqual(period_mentions("bulan kemarin"), ["bulan_lalu"])
        self.assertEqual(period_mentions("semua kategori bulan ini"), ["bulan_ini"])
        self.assertEqual(period_mentions("semua transaksi bulan ini"), ["bulan_ini"])
        self.assertEqual(period_mentions("semua transaksi"), ["semua"])
        self.assertEqual(period_mentions("seluruh periode"), ["semua"])

    def test_generic_belanja_does_not_filter_only_household_spending(self):
        result = self.ask("berapa belanja aku bulan ini?")
        self.assertIn("Rp 34.000", result.text)
        self.assertIsNone(self.store.context(11)["category"])

    def test_question_about_capability_never_creates_draft_if_misrouted(self):
        parser = Mock()
        self.ask("apakah aku bisa pakai foto di sini?", {"action": "record"}, parser=parser)
        parser.assert_not_called()
        self.assertIsNone(self.store.pending(11))

    def test_rinciannya_reads_previous_filtered_history_without_replanning(self):
        self.ask("berapa pengeluaran makan bulan ini?")
        with tool_context(self.service, 11, "details"):
            planner = Mock()
            result = respond("boleh lihat rinciannya?", planner=planner)
        planner.assert_not_called()
        self.assertIn("bulan ini — Makanan & Minuman", result.text)
        self.assertIn("Rp 25.000", result.text)
        self.assertNotIn("Parkir", result.text)

    def test_out_of_scope_is_not_rescued_into_a_financial_action(self):
        parser = Mock()
        reply = self.ask("bisa bantu bikin tugas kuliah?", {"action": "record"}, parser=parser)
        self.assertIn("fokus bantu", reply.text)
        self.assertIsNone(reply.voice)
        reply = self.ask("Hitung total luas bangunan", {"action": "out_of_scope"})
        self.assertIn("fokus bantu", reply.text)
        parser.assert_not_called()
        self.assertIsNone(self.store.pending(11))

    def test_mixed_request_reads_expenses_only(self):
        parser = Mock()
        reply = self.ask("tolong buatkan esai, lalu cek pengeluaran bulan ini", {"action": "record"}, parser=parser)
        self.assertEqual(reply.voice, "summary")
        self.assertEqual(reply.facts["TOTAL"], "Rp 34.000")
        parser.assert_not_called()
        self.assertIsNone(self.store.pending(11))
