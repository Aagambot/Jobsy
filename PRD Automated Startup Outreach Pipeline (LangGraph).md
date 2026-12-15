# PRD: Automated Startup Outreach Pipeline (LangGraph)

Author: Aagam | Version 1.0 | 16 Dec 2026 | Status: Draft

## 1. Overview

**Problem.** Finding funded startups, locating founders, getting their emails and writing personalised cold emails is done by hand. It is slow, and the 50 free SalesQL credits per month are easy to waste on weak leads.

**Solution.** A LangGraph pipeline that discovers recently funded startups (Mumbai first, then India), scores them, spends SalesQL credits only on the best leads, drafts personalised emails into Gmail for human review, and tracks follow-ups. Daily volume adjusts automatically to the number of good leads.

*Reason: credits and sender reputation are the scarce resources, so the system is built around spending both only where a reply is likely.*

## 2. Goals and Non-Goals

**Goals**

- G1. Produce up to about 50 new-outreach drafts per month, typically 1-4 on a good day and 0 on a day with no good leads, limited by SalesQL credits (1 credit per email reveal, to be confirmed). *Reason: volume must follow lead quality, not a quota.*
- G2. Never exceed 50 SalesQL credits per month and never spend a credit twice on the same person. *Reason: the free plan is a hard limit.*
- G3. Cut manual effort per outreach to a skim-and-send step of under 30 seconds. *Reason: drafting and research are the time sinks; the final judgement should stay human.*
- G4. Keep a full log of every decision. *Reason: it lets you tune scoring from real reply data.*

**Non-goals**

- NG1. Auto-sending emails without review. *Reason: hallucinated details or wrong names would damage credibility and deliverability.*
- NG2. Scraping LinkedIn. *Reason: it violates LinkedIn terms and risks account restriction.*
- NG3. Targeting non-startups, or HR and recruiters. *Reason: your stated focus is founders at startups only.*
- NG4. Multi-user or commercial use. *Reason: free-tier limits and personal-Gmail sending are designed for one person.*

## 3. User and Scope

**Single user:** Aagam, final-year B.Tech (AI and Data Science, DJSCE), Mumbai, seeking AI/backend/cloud internships or roles at startups.

**In scope:** discovery, scoring, enrichment, drafting, Gmail drafts, tracking, follow-up drafts.

**Out of scope:** applying through job portals, resume tailoring, interview scheduling.

*Reason: a narrow scope keeps the first version buildable and testable.*

## 4. Success Metrics

| Metric | Target | Reason |
| --- | --- | --- |
| Credit waste (credits spent on leads with no usable email or duplicates) | < 10% | Credits are the binding constraint |
| Draft acceptance rate (drafts sent without major edit) | > 80% | Shows drafting quality |
| Reply rate | Tracked from week 1; set target after 4 weeks | No baseline exists yet, so a target now would be a guess |
| Bounce rate | < 3% | Protects Gmail sender reputation |
| Days with zero sends when good leads were queued | 0 | Confirms the backlog logic works |

## 5. Functional Requirements

### FR1. Discovery

- Pull funding news from Entrackr, Inc42, YourStory and Tracxn via RSS or web search, weekly with a daily light refresh. *Reason: these sources are public and free, and funding announcements are the signal that a company is hiring.*
- Filter to seed through Series A, Mumbai first, then Maharashtra, then India. *Reason: matches your location priority and the startup-only focus.*
- Extract with an LLM: company, domain, founder names, funding date, stage, what the company does, source URL. *Reason: article formats differ, so structured extraction is more robust than per-site parsers.*

### FR2. Deduplication

- Skip any lead whose company domain or founder LinkedIn URL already exists in the log. *Reason: prevents double credit spend and double emailing.*

### FR3. Scoring (0-100, free data only)

| Factor | Max | Reason |
| --- | --- | --- |
| Location (Mumbai 30, Maharashtra 20, India 10) | 30 | Your stated priority |
| Funding recency (<=30 days 20, <=90 days 12, <=180 days 5) | 20 | Fresh funding means active hiring |
| Stage fit (pre-seed/seed/Series A) | 15 | Early teams respond to founders directly |
| Skill fit (AI, data, backend, cloud) | 25 | Makes your email credible and relevant |
| Founder identifiable | 10 | No named founder means no credit-worthy lookup |

- Good lead = score >= 70 (tunable). *Reason: a threshold keeps weak leads from consuming credits.*

### FR4. Budget and selection (dynamic volume)

- `budget_today = min(DAILY_CAP, credits_left, ceil(2 x credits_left / days_left_in_month))`
- `selected = top budget_today good leads from (backlog + new), sorted by score then funding recency`
- Good leads beyond today's budget go to a persistent backlog and are processed first on later days.
- Keep 10 credits reserved for exceptional leads (score >= 90) after day 20 of the month. *Reason: the 2x factor lets a strong day use extra credits while the reserve stops early-month overspending from starving late-month leads.*
- DAILY\_CAP defaults to 15-20 emails but rarely binds, because 50 credits allow only about 1-4 new emails per day; it matters only if a free email source (company website, verified address pattern) is added. *Reason: higher volume from a personal Gmail can trigger spam filters.*

### FR5. Adaptive discovery

- If selected < budget and widen\_count < 2, loop back to discovery with a wider scope (Mumbai, then Maharashtra, then India, or a longer funding window). *Reason: narrow search first for priority, widen only when it falls short; the loop limit prevents endless searching.*
- If nothing scores >= 70 after widening, end the run with zero sends. *Reason: a forced weak email wastes a credit and risks reputation.*

### FR6. Enrichment (SalesQL)

- Call the SalesQL MCP only for selected leads, record the credit in a ledger before the next call, and store the result (including not-found) permanently. *Reason: caching failures too means a not-found lead is never paid for again.*
- Respect the MCP's daily limits and back off on rate-limit errors. *Reason: the free tier has lower daily limits.*
- If no email is found, mark the lead no\_email and do not retry for 30 days. *Reason: avoids repeated credit loss on the same dead end.*

### FR7. Email drafting

- Use your template, filling \[PERSONALIZED OBSERVATION\] from the funding article and company site, and selecting the most relevant internship or project for the company's domain. *Reason: the observation is the only part needing per-company reasoning, and it is what separates the email from a mass mail.*
- Constrain the LLM to facts present in the source text and flag any claim it cannot cite. *Reason: prevents invented product details.*
- Reject drafts with missing placeholders, a wrong company or founder name, or a length over 150 words. *Reason: cheap automatic checks catch the most embarrassing errors.*

### FR8. Gmail draft creation

- Create drafts (never send) with the resume attached, tagged with a Gmail label such as Outreach/Pending. *Reason: a label gives you one view to review and send from.*

### FR9. Tracking and follow-up

- Log company, founder, email, score, credit spent, draft date, sent date, status and follow-up due date.
- Detect sent status and replies by checking the Gmail thread. Stop follow-ups when a reply or bounce is detected. *Reason: prevents following up on someone who already answered.*
- Draft one follow-up 5-7 days after sending if there is no reply, then stop. *Reason: one polite follow-up captures most of the gain; more reads as spam.*

## 6. LangGraph Architecture

**State:** leads, backlog, credits\_left, budget, selected, widen\_count, run\_date, errors.

**Nodes and flow:**

1. `load_context`: read the ledger, backlog and credit count. *Reason: every run must start from persisted truth, not memory of the last run.*
2. `discover`: fetch and extract funding news.
3. `dedupe`: drop known leads.
4. `score`: compute the 0-100 score.
5. `compute_budget`: apply the formula from FR4.
6. `select`: choose today's leads and update the backlog.
7. Conditional edge `route`: widen (back to `discover`), continue to `enrich`, or end.
8. `enrich`: SalesQL lookup plus ledger write.
9. `draft`: generate and validate the email.
10. `gmail_draft`: create the labelled draft.
11. `log`: write the final record.
12. Separate scheduled graph `followup`: scan sent threads, detect replies, draft follow-ups.

*Reason for this structure: budget and selection are separate nodes so each rule can change independently, and one conditional edge decides widen, proceed or stop. Follow-up is a separate graph because it runs on its own schedule and reads different data.*

**Persistence:** LangGraph checkpointer (SQLite) for run state plus a Google Sheet as the human-readable log. *Reason: the checkpointer gives crash recovery; the Sheet lets you inspect and edit data without code.*

## 7. Integrations

| Integration | Use | Note |
| --- | --- | --- |
| SalesQL MCP | Email lookup | Tool names and limits must be checked in its docs; not verified yet |
| Gmail (MCP or API) | Create drafts, read threads | Needs compose and read scopes only. *Reason: least privilege.* |
| Google Sheets | Log and ledger | Single source for review |
| Funding sources | RSS or search | No scraping of login-walled pages |
| LLM | Extraction, scoring assist, drafting | Pin one model per node for repeatability |
| Scheduler | Cron, GitHub Actions or a small VM | Daily run time before your review window |

## 8. Data Model

**leads:** id, company, domain, founder\_name, founder\_linkedin\_url, location, stage, funding\_date, source\_url, score, status (new, queued, selected, no\_email, drafted, sent, replied, bounced, closed), created\_at.

**credit\_ledger:** date, lead\_id, credits\_used, result (found, not\_found). *Reason: SalesQL may not expose a reliable counter, so a local ledger is the check against the 50-credit cap.*

**emails:** lead\_id, draft\_id, subject, body, drafted\_at, sent\_at, followup\_due, replied\_at.

**Dedupe key:** company domain plus founder LinkedIn URL. *Reason: either alone can change; together they rarely do.*

## 9. Non-Functional Requirements

- **Compliance:** use only business contact data returned by SalesQL, store the minimum needed, and keep it private. Check SalesQL terms for automated use through the MCP. *Reason: contact data is personal data, and plugin terms may restrict automation.*
- **Deliverability:** SPF/DKIM are already handled by Gmail; add a short unsubscribe-style line only if you scale up. Cap at 20 per day and spread sending through the day manually. *Reason: sender reputation is hard to rebuild.*
- **Reliability:** every node idempotent and resumable; a failed run must not spend credits twice. *Reason: retries are common with APIs, and credits cannot be refunded.*
- **Cost:** LLM spend per run should be bounded by only drafting for selected leads. *Reason: scoring on cheap data first avoids paying for drafts nobody will send.*
- **Observability:** trace runs in LangSmith. *Reason: you can see why a lead was scored, skipped or selected.*
- **Security:** keep API keys in environment variables and OAuth tokens outside the repository. *Reason: this is a public-GitHub-style workflow and leaks are common.*

## 10. Risks and Mitigations

| Risk | Mitigation | Reason |
| --- | --- | --- |
| SalesQL MCP limits lower than expected | Ledger plus rate-limit backoff, fall back to the plugin manually | Keeps the pipeline usable at low limits |
| Wrong founder identified | Require the founder name in two sources before enrichment | A wrong name wastes a credit |
| LLM invents details | Source-grounded prompt plus validation and human review | Credibility is the main asset |
| Gmail spam flagging | Daily cap, drafts only, relevant recipients | Protects sender reputation |
| Funding sources change format | LLM extraction instead of site-specific parsers | Fewer breakages |
| Few startups in Mumbai | Adaptive widening plus backlog | Prevents empty days |
| Low reply rate | Log score versus outcome and retune the threshold weekly | Decisions based on data |

## 11. Milestones (estimates)

| Phase | Deliverable | Reason |
| --- | --- | --- |
| M1, week 1 | Discovery, extraction, dedupe, scoring with logs | Everything else depends on good leads |
| M2, week 2 | Budget, selection, backlog, adaptive loop | Core dynamic-volume behaviour |
| M3, week 3 | SalesQL enrichment and credit ledger | Credit safety must exist before real use |
| M4, week 4 | Drafting, validation, Gmail drafts | First end-to-end run |
| M5, week 5 | Tracking, reply detection, follow-ups | Needs real sent emails to test |
| M6, week 6+ | Tune threshold and weights from reply data | Needs a few weeks of data |

## 12. Open Questions and Assumptions

- Exact SalesQL MCP tool names, daily limits and whether it exposes remaining credits. *Needed to finalise FR6 and the ledger.*
- Assumption: SalesQL terms allow MCP-based automation on the free plan.
- Assumption: one general resume.
- Assumption: 1 SalesQL credit = 1 email reveal, so new outreach is capped near 50 per month; the Gmail cap of 15-20 per day is a safeguard only, and follow-ups cost no credits. *Revisit if volume grows.*
- Assumption: the 70 threshold and weights are starting values, not final.
