# AGENTS.md — Jobsy (Automated Startup Outreach Pipeline)

## Overview
LangGraph-based startup outreach pipeline built milestone-by-milestone per [PRD Automated Startup Outreach Pipeline (LangGraph).md](PRD%20Automated%20Startup%20Outreach%20Pipeline%20(LangGraph).md).

## Commands
- Install/sync dependencies: `uv sync --extra dev`
- Run all tests: `uv run pytest`
- Run linter: `uv run ruff check .`
- Run formatter check: `uv run ruff format --check .`
- Run M1 offline fixture check: `uv run jobsy discover --offline-fixture`
- Run full M4 outreach pipeline (offline): `uv run jobsy run --offline-fixture --skip-founder-gate`
- Run M3 enrichment only: `uv run jobsy enrich`
- Run M4 drafting only: `uv run jobsy draft`
- Sign in to SalesQL Free MCP (OAuth 2.1): `uv run jobsy salesql-login`
- Run M5 follow-up scan: `uv run jobsy followup`
- Run M6 analytics & calibration: `uv run jobsy analytics`
- List stored leads: `uv run jobsy leads`
- Export leads to CSV: `uv run jobsy export-csv`

## Architecture & Conventions
- **Package layout:** `src/jobsy/` (`models.py`, `config.py`, `db/`, `llm/`, `discovery/`, `scoring/`, `graph/`, `cli.py`).
- **Milestones:**
  - `M1`: Discovery, extraction, dual-key dedupe, FR3 scoring (0–100), SQLite persistence + LangGraph `SqliteSaver`.
  - `M2`: Dynamic budget, persistent backlog, day-20 credit reserve, adaptive widening loop.
  - `M3`: SalesQL enrichment + `credit_ledger` hard cap (50/month) + 30-day `no_email` cooldown.
  - `M4`: Source-grounded drafting, validation, Gmail drafts (`Outreach/Pending`), Google Sheets sync.
  - `M5`: Separate `followup` LangGraph for sent-thread scanning and 5–7 day follow-up drafts.
  - `M6`: Analytics & weight/threshold calibration.
- **Git hygiene:** Work on feature branches (`feat/mX-...`), never commit `.env`, SQLite DBs, OAuth tokens, or resumes, and never push directly to `main`.
- **Credit & Safety Rules:** Never auto-send emails; never scrape LinkedIn; always record SalesQL credit usage in `credit_ledger` before calling the API.
