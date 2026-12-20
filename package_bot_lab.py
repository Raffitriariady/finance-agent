"""Build a clean application-only ZIP from an explicit allowlist; no private data."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
FILES = (
    "main.py", "lab_bot.py", "package_bot_lab.py", "README.md",
    "PANDUAN_UJI_FINANCE_BOT_LAB.md", "docs/template_uji_finance_bot_v2.csv",
    "requirements-bot-lab.txt", "requirements-bot-lab-lock.txt",
    ".env.lab.example", "lab_models.example.json",
    "agent/__init__.py", "agent/agent.py", "agent/bot_prompts.py", "agent/tools.py",
    "tools/__init__.py", "tools/json_utils.py", "tools/model_client.py",
    "tools/ssft_receipt.py", "tools/receipt_pipeline.py", "tools/expense_service.py",
    "tools/expense_store.py", "tools/expense_validation.py", "tools/expense_views.py",
    "tests/__init__.py", "tests/helpers.py", "tests/test_bot_routes.py",
    "tests/test_expense_store.py", "tests/test_expense_validation.py", "tests/test_expense_views.py",
    "tests/test_receipt_pipeline.py", "tests/test_ssft_adapter.py", "tests/test_model_client.py",
    "tests/test_lab_scenarios.py",
)


def build(output):
    # No globbing whole source trees: .env, SQLite, photos, credentials and legacy
    # modules with import-time I/O cannot enter the package accidentally.
    contents = {name: (ROOT / name).read_bytes() for name in FILES}
    manifest = {"profile": "bot-v2-ssft-v1", "files_sha256": {
        name: hashlib.sha256(value).hexdigest() for name, value in contents.items()}}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, value in contents.items():
            archive.writestr(name, value)
        archive.writestr("PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.output))
