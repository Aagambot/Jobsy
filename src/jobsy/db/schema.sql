PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS leads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company TEXT NOT NULL,
    domain TEXT NOT NULL,
    founder_name TEXT NOT NULL,
    normalized_founder_name TEXT NOT NULL,
    founder_linkedin_url TEXT,
    email TEXT,
    no_email_until TEXT,
    location TEXT NOT NULL DEFAULT '',
    stage TEXT NOT NULL DEFAULT 'unknown',
    funding_date TEXT,
    summary TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    sources_json TEXT NOT NULL DEFAULT '[]',
    founder_source_count INTEGER NOT NULL DEFAULT 1,
    score INTEGER NOT NULL DEFAULT 0,
    score_breakdown_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'new',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_leads_domain_founder
    ON leads (domain, normalized_founder_name);

CREATE UNIQUE INDEX IF NOT EXISTS idx_leads_domain_linkedin
    ON leads (domain, founder_linkedin_url)
    WHERE founder_linkedin_url IS NOT NULL AND founder_linkedin_url != '';

CREATE INDEX IF NOT EXISTS idx_leads_status_score
    ON leads (status, score DESC);

CREATE TABLE IF NOT EXISTS credit_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    lead_id INTEGER NOT NULL,
    credits_used INTEGER NOT NULL DEFAULT 1,
    result TEXT NOT NULL CHECK (result IN ('reserved', 'found', 'not_found')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (lead_id) REFERENCES leads(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_credit_ledger_date
    ON credit_ledger (date);

CREATE TABLE IF NOT EXISTS emails (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lead_id INTEGER NOT NULL,
    draft_id TEXT,
    thread_id TEXT,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    drafted_at TEXT,
    sent_at TEXT,
    followup_due TEXT,
    replied_at TEXT,
    followup_draft_id TEXT,
    followup_drafted_at TEXT,
    FOREIGN KEY (lead_id) REFERENCES leads(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS run_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL UNIQUE,
    run_date TEXT NOT NULL,
    scope TEXT NOT NULL,
    discovered_count INTEGER NOT NULL DEFAULT 0,
    deduped_count INTEGER NOT NULL DEFAULT 0,
    good_leads_count INTEGER NOT NULL DEFAULT 0,
    errors_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS processed_articles (
    url TEXT PRIMARY KEY,
    processed_at TEXT NOT NULL DEFAULT (datetime('now'))
);
