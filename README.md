# Jobsy — Automated Startup Outreach Pipeline (LangGraph)

An automated, credit-safe cold outreach pipeline built with **LangGraph** and **SQLite** for discovering recently funded startups in India (Mumbai -> Maharashtra -> India), scoring leads on free public data, enriching founder emails via **SalesQL Free MCP (OAuth 2.1)**, and creating source-grounded **Gmail drafts** for human review.

> **Safety guarantees:** Never auto-sends emails (drafts only under `Outreach/Pending`), never scrapes LinkedIn, enforces at most **1 outreach per company domain**, and atomically caps SalesQL usage at **50 credits/month** with a day-20 reserve.

---

## Architecture

![Jobsy Architecture](jobsy_architecture.drawio.png)

Jobsy runs two LangGraph workflows backed by SQLite (`data/jobsy.db`) and `SqliteSaver` checkpoints (`data/checkpoints.db`):

1. **Main Outreach Graph (`src/jobsy/graph/m4_pipeline.py`):**
   - `load_context`: Loads dedupe keys, processed article URLs, queued backlog, and live credit balance (`min(local credit_ledger, SalesQL get_account_status)`).
   - `discover`: Fetches public RSS feeds (Entrackr, Inc42, YourStory) + Google News / Tavily search (Tracxn), skips previously processed URLs, and extracts structured startup/founder data in 10-article LLM batches.
   - `dedupe`: Dual-key deduplication on `(domain, normalized founder_name)` and `(domain, founder_linkedin_url)`.
   - `score`: Deterministic 0–100 rubric (`config/scoring.yaml`): Location (30), Funding Recency (20), Stage Fit (15), Skill Fit (25), Founder Identifiable (10).
   - `compute_budget` & `select`: Dynamic daily volume `min(DAILY_CAP, credits_left, ceil(2 * credits_left / days_left_in_month))` with a 10-credit reserve after day 20 for `score >= 90`, persistent `queued` backlog, and 1-founder-per-domain enforcement.
   - `route`: Widens scope (`mumbai -> maharashtra -> india`, max 2 widens) if `selected < budget`; ends with 0 credits spent if no leads meet `good_lead_threshold`.
   - `enrich`: Enforces optional 2-source founder confirmation, reserves a ledger row before calling SalesQL MCP (`search_people -> enrich_person`), sets 30-day `no_email` cooldown on misses (0 credits deducted).
   - `draft` & `gmail_draft`: Selects the highest-overlap project from `config/profile.yaml`, generates a source-grounded observation focused on the startup's product/tech (never congratulating or mentioning funding), validates placeholders/names/`<= 150` words/citations, and creates a Gmail draft with resume PDF attached under `Outreach/Pending`.
   - `log_run`: Syncs `leads`, `credit_ledger`, and `emails` to Google Sheets (or local CSV fallback in `data/sheets_sync/`).

2. **Follow-up Graph (`src/jobsy/graph/followup_pipeline.py`):**
   - `load_threads -> scan_threads -> draft_followups -> log_followups`: Inspects tracked Gmail threads to detect sent emails, replies, and bounces; stops immediately on reply/bounce; drafts at most **1** follow-up 5–7 days after sending.

3. **Analytics & Calibration (`src/jobsy/analytics.py`):**
   - Computes credit waste, reply rate, bounce rate, score-bucket performance, and threshold recommendations.

---

## Project Layout

```text
├── config/
│   ├── profile.yaml           # Candidate skills & project blurbs
│   ├── scoring.yaml           # FR3 rubric weights & good_lead_threshold
│   ├── email_template.txt     # Initial outreach template
│   └── followup_template.txt  # Single follow-up template
├── src/jobsy/
│   ├── cli.py                 # Typer CLI entrypoint (`jobsy`)
│   ├── config.py              # Pydantic settings (.env)
│   ├── models.py              # Domain models & LangGraph state schemas
│   ├── analytics.py           # M6 outcome metrics & calibration
│   ├── db/                    # SQLite schema & LeadRepository
│   ├── discovery/             # RSS, search/Tracxn, batched LLM extractor
│   ├── scoring/               # Deterministic FR3 scorer
│   ├── enrichment/            # SalesQL Free MCP (OAuth 2.1 PKCE), REST, Mock
│   ├── drafting/              # Source-grounded drafter & strict validator
│   ├── integrations/          # Gmail draft-only API & Google Sheets / CSV sync
│   ├── llm/                   # Configurable Gemini / OpenAI / Anthropic factory
│   └── graph/                 # M1–M4 outreach graphs & M5 follow-up graph
├── tests/                     # Pytest suite & offline RSS fixtures
└── .github/workflows/         # Daily GitHub Actions cron scheduler
```

---

## Setup

### 1. Install dependencies
Requires **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/).

```powershell
uv sync --extra dev
```

### 2. Configure environment
Copy `.env.example` to `.env` and fill in your values (never commit `.env`):

```powershell
Copy-Item .env.example .env
```

- **LLM (`LLM_PROVIDER` / `LLM_MODEL`):** Set `GOOGLE_API_KEY` (for `gemini`), `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`.
- **SalesQL Free MCP (`SALESQL_PROVIDER=mcp`):** Leave `SALESQL_API_KEY=` blank and sign in once via OAuth 2.1 PKCE:
  ```powershell
  uv run jobsy salesql-login
  ```
  Tokens are saved locally to `credentials/salesql_token.json`.
- **Google Gmail & Sheets (`credentials/client_secret.json`):**
  1. Enable **Gmail API** (and **Google Sheets API** if syncing to Sheets) in Google Cloud Console.
  2. Configure an **External** OAuth consent screen, add your Gmail under **Test users**, and add scopes `gmail.compose`, `gmail.readonly`, `gmail.modify` (plus `spreadsheets` for Sheets).
  3. Create a **Desktop app** OAuth Client ID and save the downloaded JSON to `credentials/client_secret.json`.
- **Resume PDF:** Create `assets/` and place your resume at `assets/Aagam_Resume.pdf` (or update `RESUME_PATH` in `.env`).
- **Live mode:** Set `DRY_RUN=false` in `.env` when ready to run against real APIs.

### 3. Customize templates & scoring
Edit [config/profile.yaml](config/profile.yaml), [config/scoring.yaml](config/scoring.yaml), [config/email_template.txt](config/email_template.txt), and [config/followup_template.txt](config/followup_template.txt).

---

## Usage

```powershell
# Offline fixture smoke test (no network or API keys required)
uv run jobsy run --offline-fixture --skip-founder-gate

# Full live M4 pipeline (discover -> score -> select -> enrich -> Gmail drafts -> sync)
uv run jobsy run

# Individual stages
uv run jobsy discover --offline-fixture
uv run jobsy enrich
uv run jobsy draft
uv run jobsy followup
uv run jobsy analytics

# Inspect or export SQLite leads
uv run jobsy leads
uv run jobsy export-csv
```

---

## Testing & Linting

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
