# Repository guidance

## Boundaries and side effects
- `finance_bot/` is the standalone demo and the main entry point documented in `README.md`. Follow its nested `AGENTS.md`. The root v2 application remains a separate fallback.
- This repo contains two separate systems: the Telegram expense bot (`main.py`) and ICAITech receipt experiments (`Paper Acaitech/`). Keep evaluation independent of Telegram; do not refactor the bot just to run experiments.
- The active bot v2 uses `tools/receipt_pipeline.py`: the default `ssft` profile calls SS-FT once through loopback llama-server and maps total/names/menu-line count via `tools/ssft_receipt.py`. Qwen3.5-4B is text/ReAct only. Currency IDR is an explicit operator test-data declaration (`FINANCE_RECEIPT_CURRENCY`), not visual detection; missing detail stays unknown and validation stays unverified. The older indexed VLM→LLM flow remains available only as `legacy_two_stage`. One receipt is one parent expense with child items; monetary evidence is never overwritten by arithmetic. Research implementation remains independent.
- `agent/agent.py` combines a ReAct loop with direct routing for expense recording, history, and reports. Changes to tool behavior must account for both paths; active prompts live in `agent/bot_prompts.py`, dispatch in `agent/tools.py`. `agent/prompts.py` is retained for legacy callers.
- Legacy `tools/database.py` still initializes `database/finance.db` on import and has globally shared transactions/budgets. Do not import or execute legacy manual examples as read-only tests. The active bot uses `expense_store.py`, whose import/constructor does no I/O; explicit startup initializes a separate `database/finance_v2.db` (`FINANCE_V2_DB_PATH` override). Never migrate or assign owners to legacy records automatically.
- All active reads, budgets, exports, and deletes require the authenticated Telegram user ID in private chats. ReAct/direct recording tools only stage persistent drafts through `ExpenseService`; only the Telegram confirmation boundary commits. Tool identity comes from `tool_context`, never model parameters. Preserve atomic/idempotent confirmation and stale-button handling.
- Bot v2 does not call Google Sheets, even if legacy credentials remain configured. Model inference defaults to loopback llama-server (`tools/model_client.py`); Ollama is retained for the explicit legacy profile. Telegram remains an external service. Tests must mock both model and Telegram calls and use temporary databases, never the real user database.

## Environment and commands
- Run commands from the repository root and quote `Paper Acaitech/...` paths. Older runners resolve `eval_results/` and `hf_cache/` relative to the working directory; corrected v2 runners anchor these to the repository root.
- Virtual environments are local artifacts. Use a working interpreter or create a fresh environment; do not publish environment files.
- Bot dependencies: `python -m pip install -r requirements.txt`. Research dependencies are incomplete in that manifest: local metric/parser tests need `numpy`; dataset experiments additionally need `datasets` and `tqdm`; figures need `matplotlib`.
- Bot lab startup: follow `PANDUAN_UJI_FINANCE_BOT_LAB.md`, install `requirements-bot-lab-lock.txt`, configure `.env` from `.env.lab.example` and `lab_models.json` from `lab_models.example.json` in a new deployment. Run `lab_bot.py start-vision` / `start-text` in separate terminals, `preflight`, then `python main.py` (starts Telegram polling). Modules call `load_dotenv(override=True)`, so `.env` can override shell model settings. Never copy private `.env` or database into the transfer ZIP; `package_bot_lab.py` uses an explicit code-only allowlist.
- `DB_PATH`, `EXPORT_DIR`, and `DEFAULT_MONTHLY_BUDGET` in the legacy `.env.example` are not active v2 settings. Use `FINANCE_V2_DB_PATH` (a dedicated `finance_lab_*.db` for testing). The lab profile uses `FINANCE_VISION_MODEL=FT` / `FINANCE_TEXT_MODEL=Q` and `FINANCE_VISION_URL` / `FINANCE_TEXT_URL`; Ollama variables apply only to the legacy backend. Do not expose `.env`, credentials, or raw private records in tool output/logs.

## Focused verification (no model calls)
Application v2 offline suite (temporary data, mocked inference/Telegram):

```powershell
python -B -m unittest discover -s tests -v
```

There is no configured typecheck/pytest pipeline. The following research checks are separate; do not read/run the paper folder unless the user requests that scope:

```powershell
python "Paper Acaitech/lab_rerun_corrected_accuracy.py" --self-test
python "Paper Acaitech/test_comparison_baselines.py"
python "Paper Acaitech/lab_rerun_speed_vram_benchmark.py" --print-plan
```

- Single test: `python "Paper Acaitech/test_comparison_baselines.py" OCRParserTests.test_repeated_items_preserve_both_lines`.
- `test_parse.py` is a manual Ollama smoke script when executed directly. Use the scoped offline suites for the root app and `finance_bot/`.

## Research source of truth
- Prefer `lab_rerun_corrected_accuracy.py` and `lab_rerun_speed_vram_benchmark.py` over older runners and prose. `PROJECT_CONTEXT.md`, lab execution guides, `HASIL_RESMI_EVALUASI_PINNED_OUTPUT.md`, and `generate_figures.py` contain historical protocol/results information; the figure script hard-codes old values rather than reading current summaries.
- `eval_config.py` still lists two accuracy fields. The corrected accuracy runner owns its three-field schema and pipeline mapping; the corrected latency runner also defines its own model configurations. Changing only `eval_config.py` does not update the whole protocol.
- Corrected fields are `total_price`, `item_names`, and `menu_items_count`. A wrong non-empty scalar is both FP and FN; item names use normalized exact multiset matching (preserve duplicates; no fuzzy/substring credit); overall F1 is the equal-weight mean of field F1s. Do not substitute legacy `eval_metrics.compute_prf1` accounting.
- Ground truth comes from CORD-v2 annotations: `menu_items_count` counts menu lines, not summed quantities; merchant identity is not an annotated target. Treat extraction failures as measured errors, not grounds to silently drop receipts.
- Single-/two-stage comparisons reuse the same pinned Stage-1 outputs. Corrected accuracy preflight requires complete receipt IDs, no Stage-1 errors, matching ground truth, and the strict JSON prompt for all three VLMs, including generic. Do not relabel old descriptive-prompt outputs as strict JSON.
- Corrected outputs live in `eval_results/accuracy_v2_corrected/` and `eval_results/latency_v2_corrected/`; inputs live in `eval_results/pinned_stage1/`. Preserve older artifacts for provenance, and do not mix protocol generations when updating paper tables or figures.

## Live experiments (only when requested)
- Accuracy order: `python "Paper Acaitech/lab_rerun_corrected_accuracy.py" --preflight`, then the same script with `--run-stage2`. Resume with the same command; `--pipelines P1` limits inference, but summaries still require all nine pipelines. `--score-only` skips Ollama checks but still loads dataset/pinned inputs and rewrites summaries.
- Latency: `python "Paper Acaitech/lab_rerun_speed_vram_benchmark.py"`. Requires Ollama, installed model tags, the dataset, and NVIDIA `nvidia-smi`; it unloads resident models. Do not run alongside the bot or other inference jobs. Completed configurations are skipped; partial configurations are discarded and rerun. `--restart` deletes corrected latency outputs, so do not use it casually.
- `run_all_lab_revisions.py` still invokes the older item-name accuracy runner, not the corrected accuracy runner. It is not the entrypoint for reproducing the corrected three-field results.
- OCR/Donut baseline prerequisites and commands are in `lab_comparison_baselines.py`'s module docstring. Baseline `preflight` performs inference and may download weights; it is not an offline check. Freeze OCR rules on validation data before test evaluation.
- Preserve the bibliography policy in `Paper Acaitech/EVALUASI_KOREKSI_PAPER.md` §1.2: do not independently add/replace references; mark missing support as `[CITATION NEEDED: explanation]` unless explicitly authorized to edit citations.
