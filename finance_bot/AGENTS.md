# Standalone Finance-Bot

- Self-contained: never import parent tools/agent, paper or thesis runners.
- Run here: `python -B -m unittest discover -s tests -v`.
- Only explicit startup loads THIS folder's .env; imports perform no database,
  model, Telegram, or network I/O. Never search parent folders for credentials.
- Tests use temporary SQLite/workbooks and mocked inference/Telegram.
- Identity comes from Telegram, never model arguments. Preserve user isolation,
  private chats, persistent drafts, atomic/idempotent confirmation and stale buttons.
- SS-FT + its own f16 projector and Qwen3.5-4B Q4_K_M stay local. No downloads,
  silent stage fallback, remote inference or stopping other people's processes.
- Modes share Stage 1. Stage 2 may suggest indexed labels/categories only.
  Original money/quantities/line identities are immutable; missing is not zero/one.
- Deployment ZIPs exclude secrets, databases, logs, weights, caches and environments.
