"""Application model transport. Loopback only; no I/O or dotenv loading on import."""

import base64
import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def backend():
    value = os.getenv("FINANCE_MODEL_BACKEND", "llamacpp").strip().lower()
    if value not in ("llamacpp", "ollama"):
        raise ValueError("FINANCE_MODEL_BACKEND harus llamacpp atau ollama.")
    return value


def model_name(role):
    if role not in ("vision", "text"):
        raise ValueError("Peran model tidak dikenali.")
    if backend() == "llamacpp":
        return os.getenv(f"FINANCE_{role.upper()}_MODEL", "FT" if role == "vision" else "Q")
    return os.getenv(f"OLLAMA_{role.upper()}_MODEL", "qwen2.5vl:3b" if role == "vision"
                     else "hf.co/Qwen/Qwen2.5-3B-Instruct-GGUF:Q4_K_M")


def server_url(role):
    if role not in ("vision", "text"):
        raise ValueError("Peran model tidak dikenali.")
    url = os.getenv(f"FINANCE_{role.upper()}_URL",
                    "http://127.0.0.1:8081" if role == "vision" else "http://127.0.0.1:8082").rstrip("/")
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
            or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment):
        raise ValueError("Layanan model harus berupa URL HTTP loopback tanpa path/kredensial.")
    return url


def local_json(role, route, payload=None):
    if route not in ("/health", "/v1/models", "/v1/chat/completions"):
        raise ValueError("Route layanan model tidak diizinkan.")
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    request = Request(server_url(role) + route, data=data, headers={"Content-Type": "application/json"})
    # Never proxy receipt/financial data or follow a redirect to a different host.
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(request, timeout=180) as response:
            body = response.read(8 * 1024 * 1024 + 1)
        if len(body) > 8 * 1024 * 1024:
            raise ValueError("Respons layanan model terlalu besar.")
        return json.loads(body, parse_constant=_invalid_constant)
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise ValueError(f"Layanan model {role} tidak dapat diakses; periksa llama-server.") from None
    except (UnicodeError, ValueError):
        raise ValueError("Layanan model mengembalikan respons yang tidak valid.") from None


def _invalid_constant(value):
    raise ValueError("Angka JSON tidak finite.")


def chat(*, role, model, messages, options=None, format=None):
    """Small Ollama-shaped interface shared by the direct parser and ReAct."""
    options = dict(options or {})
    if backend() == "ollama":
        import ollama
        kwargs = {"model": model, "messages": messages, "options": options}
        if format:
            kwargs["format"] = format
        return ollama.Client(timeout=180).chat(**kwargs)
    converted = []
    for message in messages:
        converted_message = {"role": message["role"], "content": message["content"]}
        if message.get("images"):
            if role != "vision":
                raise ValueError("Model teks tidak boleh menerima gambar.")
            converted_message["content"] = [
                {"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")}}
                for image in message["images"]
            ] + [{"type": "text", "text": message["content"]}]
        converted.append(converted_message)
    payload = {
        "model": model, "messages": converted, "stream": False,
        "temperature": options.get("temperature", 0), "seed": options.get("seed", 42),
        "max_tokens": options.get("num_predict", 1024), "cache_prompt": False,
        "top_k": 0, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0,
        "presence_penalty": 0.0, "frequency_penalty": 0.0, "reasoning_effort": "none",
    }
    if options.get("stop"):
        payload["stop"] = options["stop"]
    if format == "json":
        payload["response_format"] = {"type": "json_object"}
    result = local_json(role, "/v1/chat/completions", payload)
    try:
        choice = result["choices"][0]
        message = choice["message"]
        if not isinstance(message.get("content"), str):
            raise ValueError()
        if choice.get("finish_reason") != "stop":
            raise ValueError()
        if message.get("reasoning_content") or message.get("reasoning") or "<think>" in message["content"]:
            raise ValueError()
    except (KeyError, IndexError, TypeError, ValueError):
        raise ValueError("Respons model kosong, terpotong, atau memuat reasoning; draf tidak dibuat.") from None
    return {"message": {"content": message["content"]}, "done_reason": "stop",
            "backend": "llamacpp", "usage": result.get("usage", {})}
