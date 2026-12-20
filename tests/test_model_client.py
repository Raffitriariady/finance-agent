import json
import os
import unittest
from unittest.mock import MagicMock, patch

import lab_bot
from tools import model_client


ENV = {"FINANCE_MODEL_BACKEND": "llamacpp", "FINANCE_VISION_MODEL": "FT", "FINANCE_TEXT_MODEL": "Q",
       "FINANCE_VISION_URL": "http://127.0.0.1:8081", "FINANCE_TEXT_URL": "http://127.0.0.1:8082"}


def response(content='{"ok":true}', reason="stop"):
    return {"choices": [{"message": {"content": content}, "finish_reason": reason}]}


@patch.dict(os.environ, ENV)
class ModelClientTests(unittest.TestCase):
    def test_conversion_vision_payload_and_no_json_grammar(self):
        with patch("tools.model_client.local_json", return_value=response()) as http:
            result = model_client.chat(role="vision", model="FT", messages=[
                {"role": "user", "content": "read", "images": [b"synthetic"]}])
        role, route, payload = http.call_args.args
        self.assertEqual((role, route), ("vision", "/v1/chat/completions"))
        self.assertNotIn("response_format", payload)
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertEqual(payload["messages"][0]["content"][0]["type"], "image_url")
        self.assertEqual(result["done_reason"], "stop")

    def test_text_options_stop_and_json(self):
        with patch("tools.model_client.local_json", return_value=response()) as http:
            model_client.chat(role="text", model="Q", messages=[{"role": "user", "content": "synthetic"}],
                              options={"stop": ["OBSERVATION:"]}, format="json")
        payload = http.call_args.args[2]
        self.assertEqual(payload["stop"], ["OBSERVATION:"])
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        with self.assertRaises(ValueError):
            model_client.chat(role="text", model="Q", messages=[{"role": "user", "content": "x", "images": [b"x"]}])

    def test_no_response_or_truncated_or_reasoning_fails(self):
        invalid = [{}, response(reason="length"), response(content=None),
                   response(content="<think>x</think>{}"),
                   {"choices": [{"message": {"content": "{}", "reasoning_content": "x"}, "finish_reason": "stop"}]}]
        for value in invalid:
            with self.subTest(value=value), patch("tools.model_client.local_json", return_value=value), self.assertRaises(ValueError):
                model_client.chat(role="text", model="Q", messages=[])

    def test_only_loopback_without_auth_path_query(self):
        for url in ("https://outside.invalid", "http://192.168.1.10:8081", "http://user:secret@localhost:8081",
                    "http://localhost:8081/v1", "http://localhost:8081?x=y", "file:///somewhere"):
            with patch.dict(os.environ, {"FINANCE_VISION_URL": url}), self.assertRaises(ValueError):
                model_client.server_url("vision")

    def test_opener_disables_proxy_and_redirects(self):
        reply = MagicMock()
        reply.__enter__.return_value.read.return_value = b'{"status":"ok"}'
        with patch("tools.model_client.build_opener") as build:
            build.return_value.open.return_value = reply
            result = model_client.local_json("vision", "/health")
        self.assertEqual(result, {"status": "ok"})
        handlers = build.call_args.args
        self.assertEqual(handlers[0].proxies, {})
        self.assertIsNone(handlers[1].redirect_request(None, None, None, None, None, None))

    def test_network_exception_does_not_expose_response_body(self):
        with patch("tools.model_client.build_opener") as build:
            build.return_value.open.side_effect = OSError("private synthetic data")
            with self.assertRaises(ValueError) as error:
                model_client.local_json("text", "/v1/models")
        self.assertNotIn("private", str(error.exception))

    def test_launcher_uses_correct_models_projector_and_no_external_bind(self):
        config = lab_bot.load_config(lab_bot.ROOT / "lab_models.example.json")
        vision = lab_bot.server_command(config, "vision")
        text = lab_bot.server_command(config, "text")
        self.assertEqual(vision[vision.index("--host") + 1], "127.0.0.1")
        self.assertIn("--mmproj", vision)
        self.assertIn("--no-mmproj", text)
        self.assertNotIn("--mmproj", text)
        self.assertIn("FT", vision)
        self.assertIn("Q", text)
        self.assertEqual(text[text.index("--reasoning-budget") + 1], "0")

    def test_preflight_health_only_no_inference(self):
        def reply(role, route, payload=None):
            self.assertIsNone(payload)
            return {"status": "ok"} if route == "/health" else {"data": [{"id": "FT" if role == "vision" else "Q"}]}
        with patch.dict(os.environ, {"FINANCE_RECEIPT_CURRENCY": "IDR", "FINANCE_RECEIPT_MODE": "ssft"}), \
                patch("tools.model_client.local_json", side_effect=reply) as http, \
                patch("tools.receipt_pipeline.parse_expense_text") as inference:
            lab_bot.preflight()
        self.assertEqual(http.call_count, 4)
        inference.assert_not_called()
