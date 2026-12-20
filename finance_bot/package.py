"""Portable, code-only release: explicit allowlist, no credentials or user data."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from finbot import VERSION

ROOT = Path(__file__).resolve().parent
FILES = (
    "main.py", "run_models.py", "package.py", "requirements.txt", ".env.example",
    ".gitignore", "AGENTS.md", "models.example.json", "README.md",
    "DEMO_CHECKLIST.md", "VERIFICATION.md",
    "finbot/__init__.py", "finbot/config.py", "finbot/models.py", "finbot/telegram_app.py",
    "finbot/agent/__init__.py", "finbot/agent/prompts.py", "finbot/agent/conversation.py", "finbot/agent/voice.py",
    "finbot/tools/__init__.py", "finbot/tools/receipts.py", "finbot/tools/service.py",
    "finbot/tools/store.py", "finbot/tools/validation.py", "finbot/tools/views.py",
    "tests/__init__.py", "tests/helpers.py", "tests/test_store.py", "tests/test_validation.py",
    "tests/test_views.py", "tests/test_receipts.py", "tests/test_conversation.py",
    "tests/test_settings.py", "tests/test_models.py", "tests/test_telegram.py",
    "tests/test_package.py", "tests/test_voice.py",
)


def build(output):
    contents = {name: (ROOT / name).read_bytes() for name in FILES}
    manifest = {"version": VERSION, "release": "20261220",
                "files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
        archive.writestr("PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(build(parser.parse_args().output))
