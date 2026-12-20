import os
import unittest
from unittest.mock import MagicMock, patch

from finbot import models
import run_models


class ModelTests(unittest.TestCase):
    def test_models_fixed_not_affected_by_legacy_environment(self):
        with patch.dict(os.environ, {"OLLAMA_TEXT_MODEL": "wrong", "FINANCE_VISION_MODEL": "B"}):
            self.assertEqual(models.model_name("vision"), "FT")
            self.assertEqual(models.model_name("text"), "Q")

    def test_nonlocal_or_credential_url_rejected(self):
        for url in ("https://outside.invalid", "http://192.168.1.10:8081", "http://user:secret@localhost:8081",
                    "http://localhost:8081/v1", "http://localhost:8081?secret=x"):
            with patch.dict(os.environ, {"FINBOT_VISION_URL": url}), self.assertRaises(ValueError):
                models.server_url("vision")

    def test_proxy_and_redirect_disabled(self):
        reply = MagicMock()
        reply.__enter__.return_value.read.return_value = b'{"status":"ok"}'
        with patch("finbot.models.build_opener") as opener:
            opener.return_value.open.return_value = reply
            self.assertEqual(models.local_json("vision", "/health"), {"status": "ok"})
        handlers = opener.call_args.args
        self.assertEqual(handlers[0].proxies, {})
        self.assertIsNone(handlers[1].redirect_request(None, None, None, None, None, None))

    def test_transport_does_not_expose_private_exception(self):
        with patch("finbot.models.build_opener") as opener:
            opener.return_value.open.side_effect = OSError("secret-private-value")
            with self.assertRaises(ValueError) as exc:
                models.local_json("text", "/health")
        self.assertNotIn("secret", str(exc.exception))

    def test_json_payload_and_images_only_for_ft(self):
        body = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}
        with patch("finbot.models.local_json", return_value=body) as http:
            models.chat(role="vision", model="FT", messages=[{"role": "user", "content": "read", "images": [b"synthetic"]}])
        payload = http.call_args.args[2]
        self.assertNotIn("response_format", payload)
        self.assertEqual(payload["messages"][0]["content"][0]["type"], "image_url")
        with self.assertRaises(ValueError):
            models.chat(role="text", model="Q", messages=[{"role": "user", "content": "x", "images": [b"x"]}])
        with self.assertRaises(ValueError):
            models.chat(role="vision", model="B", messages=[])

    def test_truncation_and_reasoning_refused(self):
        for body in ({}, {"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]},
                     {"choices": [{"message": {"content": "<think>x</think>{}"}, "finish_reason": "stop"}]}):
            with patch("finbot.models.local_json", return_value=body), self.assertRaises(ValueError):
                models.chat(role="text", model="Q", messages=[])

    def test_launcher_keeps_projector_ft_and_q_text_only(self):
        config = run_models.load_config(run_models.ROOT / "models.example.json")
        with patch.dict(os.environ, {"FINBOT_VISION_URL": "http://127.0.0.1:8081", "FINBOT_TEXT_URL": "http://127.0.0.1:8082"}):
            ft = run_models.server_command(config, "vision")
            q = run_models.server_command(config, "text")
        self.assertIn("--mmproj", ft)
        self.assertIn("--no-mmproj", q)
        self.assertEqual(ft[ft.index("--alias")+1], "FT")
        self.assertEqual(q[q.index("--alias")+1], "Q")
        self.assertEqual(q[q.index("--host")+1], "127.0.0.1")
        self.assertIn("enable_thinking", q[q.index("--chat-template-kwargs")+1])

    def test_preflight_without_smoke_has_no_inference_or_database(self):
        def http(role, route, payload=None):
            self.assertIsNone(payload)
            self.assertIn(route, ("/health", "/v1/models"))
            return {"status": "ok"} if route == "/health" else {"data": [{"id": "FT" if role == "vision" else "Q"}]}
        with patch.dict(os.environ, {"FINBOT_DEFAULT_CURRENCY": "IDR"}), \
                patch("finbot.models.local_json", side_effect=http) as call, \
                patch("sqlite3.connect", side_effect=AssertionError("unexpected SQLite")):
            run_models.preflight()
        self.assertEqual(call.call_count, 4)
        with patch.dict(os.environ, {"FINBOT_DEFAULT_CURRENCY": "IDR"}), \
                patch("finbot.models.local_json", side_effect=http), \
                patch("finbot.tools.receipts.parse_expense_text", return_value=[
                    {"total_minor": 1600000, "items": [{"subtotal_minor": 1200000}, {"subtotal_minor": 400000}]}
                ]) as parser, \
                patch("finbot.agent.conversation.plan_message", return_value={"action": "summary", "period": "bulan_ini"}) as planner, \
                patch("finbot.agent.voice.compose", return_value="Aku FinBot.") as voice, \
                patch("sqlite3.connect", side_effect=AssertionError("unexpected SQLite")):
            run_models.preflight(smoke=True)
        parser.assert_called_once()
        planner.assert_called_once()
        voice.assert_called_once_with("siapa kamu?", "intro", "")
