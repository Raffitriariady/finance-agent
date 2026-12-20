"""Explicit lab operations; import does not start models/Telegram or touch SQLite."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from urllib.parse import urlsplit

from finbot import models as model_client
from finbot.config import load_environment


ROOT = Path(__file__).resolve().parent


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    for row in [config] + list(config["models"].values()):
        for key in ("server_exe", "path", "mmproj"):
            if row.get(key):
                value = Path(row[key]).expanduser()
                row[key] = str(value.resolve() if value.is_absolute() else (path.parent / value).resolve())
    return config


def check_files(config, role=None):
    files = [(config["server_exe"], config["server_sha256"])]
    for name, row in config["models"].items():
        if role and name != role:
            continue
        files.append((row["path"], row["sha256"]))
        if name == "vision":
            files.append((row["mmproj"], row["mmproj_sha256"]))
    for path, expected in files:
        if not Path(path).is_file():
            raise ValueError(f"File tidak ditemukan: {path}. Sesuaikan path di models.json.")
        actual = file_hash(path)
        if actual != expected:
            raise ValueError(f"Hash berbeda: {Path(path).name}. Jangan ganti hash untuk melewati pemeriksaan.")
        print(f"Hash OK: {Path(path).name}")
    result = subprocess.run([config["server_exe"], "--version"], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=30, check=True)
    version = result.stdout + result.stderr
    if f"build {config['expected_build']}" not in version or config["expected_commit"] not in version:
        raise ValueError("Build/commit llama-server berbeda dari konfigurasi.")
    print("Build llama-server OK.")


def server_command(config, role):
    row = config["models"][role]
    port = urlsplit(model_client.server_url(role)).port
    if not port or model_client.model_name(role) != row["alias"]:
        raise ValueError("Port/alias pada .env tidak cocok dengan models.json.")
    args = [config["server_exe"], "--model", row["path"], "--alias", row["alias"],
            "--host", "127.0.0.1", "--port", str(port), "--ctx-size", "4096", "--parallel", "1",
            "--device", config["device"], "--split-mode", "none", "--gpu-layers", "all", "--fit", "off",
            "--jinja", "--no-cache-prompt", "--spec-type", "none", "--reasoning-format", "deepseek",
            "--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":false}']
    if role == "vision":
        args += ["--mmproj", row["mmproj"], "--mmproj-device", config["device"]]
    else:
        args += ["--no-mmproj"]
    return args


def start_server(config, role):
    check_files(config, role)
    command = server_command(config, role)
    port = urlsplit(model_client.server_url(role)).port
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise ValueError("Port sedang dipakai. Periksa terminal server; tidak ada proses yang dihentikan otomatis.")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    print(f"Menjalankan {role} di loopback port {port}. Ctrl+C menghentikan server ini saja.")
    process = subprocess.Popen(command, env=env)
    try:
        result = process.wait()
        if result:
            raise ValueError("Server berhenti dengan error. Periksa terminal ini dan kapasitas GPU.")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=15)


def preflight(*, smoke=False):
    """Health/model checks only unless --smoke explicitly requests synthetic inference."""
    if os.getenv("FINBOT_DEFAULT_CURRENCY") != "IDR":
        raise ValueError("Default mata uang IDR belum diisi pada .env untuk foto tanpa penanda rupiah.")
    for role in ("vision", "text"):
        health = model_client.local_json(role, "/health")
        models = model_client.local_json(role, "/v1/models")
        if health.get("status") != "ok" or model_client.model_name(role) not in {
                row.get("id") for row in models.get("data", [])}:
            raise ValueError(f"Server {role} belum siap atau alias model berbeda.")
        print(f"Server {role}: siap; alias {model_client.model_name(role)}.")
    if smoke:
        from finbot.agent.conversation import plan_message
        from finbot.agent.voice import compose
        from finbot.tools.receipts import parse_expense_text
        expenses = parse_expense_text("Satu kali bayar makan siang: nasi goreng Rp12.000, es teh Rp4.000. Totalnya Rp16.000.")
        if (len(expenses) != 1 or expenses[0]["total_minor"] != 1600000
                or [item["subtotal_minor"] for item in expenses[0]["items"]] != [1200000, 400000]):
            raise ValueError("Smoke Qwen gagal: makan siang harus terbaca sebagai satu pembayaran dengan dua item.")
        plan = plan_message("berapa nih pengeluaran aku bulan ini?", {})
        if plan["action"] != "summary" or plan.get("period") != "bulan_ini":
            raise ValueError("Smoke planner Qwen belum sesuai; periksa respons/config model sebelum demo.")
        if not compose("siapa kamu?", "intro", ""):
            raise ValueError("Smoke persona Qwen gagal: balasan perkenalan tidak lolos validasi.")
        print("Smoke parser teks, planner, dan persona Qwen OK; tiga inferensi sintetis tanpa database.")
    print("Tidak memanggil Telegram, membuka SQLite, atau melakukan inferensi foto.")


def main():
    load_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check-files", "start-vision", "start-text", "preflight", "inventory"))
    parser.add_argument("--config", type=Path, default=ROOT / "models.json")
    parser.add_argument("--smoke", action="store_true", help="preflight only: three synthetic Qwen calls")
    args = parser.parse_args()
    if args.smoke and args.command != "preflight":
        parser.error("--smoke hanya berlaku untuk preflight")
    try:
        if args.command == "preflight":
            preflight(smoke=args.smoke)
        elif args.command == "inventory":
            print("Platform:", platform.platform(), "Python:", platform.python_version())
            print("CUDA_VISIBLE_DEVICES:", os.getenv("CUDA_VISIBLE_DEVICES", "unset"))
            subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"], check=True)
        else:
            config = load_config(args.config)
            if args.command == "check-files":
                check_files(config)
            else:
                start_server(config, args.command.split("-")[1])
    except KeyboardInterrupt:
        print("Dihentikan operator.")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        # No raw HTTP responses, Telegram tokens, prompts, or private records.
        print(str(exc) if isinstance(exc, ValueError) else f"Operasi gagal: {type(exc).__name__}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
