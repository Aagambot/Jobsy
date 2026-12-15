"""Tests for Milestone 2: FR4 dynamic budget, day-20 reserve, backlog, and FR5 widening."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

from jobsy.config import Settings
from jobsy.db.repository import LeadRepository
from jobsy.graph.budget import compute_daily_budget, select_leads_with_backlog
from jobsy.graph.m2_pipeline import run_m2_pipeline
from jobsy.models import Lead, LeadStatus, RawArticle


def test_budget_formula_and_day20_reserve() -> None:
    # Start of Dec (31 days left), 50 credits -> ceil(2*50/31) = 4
    early = compute_daily_budget(50, date(2026, 12, 1))
    assert early.days_left_in_month == 31
    assert early.total_budget == 4
    assert early.normal_budget == 4
    assert early.reserve_active is False

    # Before day 20 with 11 credits left -> only 1 credit spendable so 10 stay reserved
    pre_reserve = compute_daily_budget(11, date(2026, 12, 18))
    assert pre_reserve.total_budget == 1
    assert pre_reserve.normal_budget == 1

    # Before day 20 with 10 credits left -> 0 spendable to protect reserve for day >= 20
    protected = compute_daily_budget(10, date(2026, 12, 18))
    assert protected.total_budget == 0
    assert protected.reserve_active is True

    # Day >= 20 with 10 credits left (10 days left) -> 2 slots ONLY for exceptional (>=90)
    late_reserve = compute_daily_budget(10, date(2026, 12, 22))
    assert late_reserve.total_budget == 2
    assert late_reserve.normal_budget == 0
    assert late_reserve.exceptional_budget == 2
    assert late_reserve.reserve_active is True

    # Day >= 20 with 12 credits left -> total=3, normal=2, exceptional=3
    late_mixed = compute_daily_budget(12, date(2026, 12, 22))
    assert late_mixed.total_budget == 3
    assert late_mixed.normal_budget == 2
    assert late_mixed.exceptional_budget == 3

    # Last day of month with 50 credits -> DAILY_CAP binds at 15
    capped = compute_daily_budget(50, date(2026, 12, 31), daily_cap=15)
    assert capped.total_budget == 15


def test_select_leads_respects_day20_reserve_and_recency_tiebreak() -> None:
    budget = compute_daily_budget(10, date(2026, 12, 22))  # total=2, normal=0
    candidates = [
        Lead(
            company="ExceptionalCo",
            domain="exceptional.in",
            founder_name="Asha",
            score=95,
            funding_date=date(2026, 12, 10),
        ),
        Lead(
            company="GoodOld",
            domain="goodold.in",
            founder_name="Raj",
            score=85,
            funding_date=date(2026, 12, 15),
        ),
        Lead(
            company="GoodNew",
            domain="goodnew.in",
            founder_name="Mira",
            score=85,
            funding_date=date(2026, 12, 16),
        ),
    ]
    selected, backlog = select_leads_with_backlog(candidates, budget)
    assert [lead.company for lead in selected] == ["ExceptionalCo"]
    assert selected[0].status == LeadStatus.SELECTED
    assert [lead.company for lead in backlog] == ["GoodNew", "GoodOld"]
    assert all(lead.status == LeadStatus.QUEUED for lead in backlog)


def test_m2_adaptive_widening_reaches_india_and_stops(tmp_path: Path) -> None:
    cfg = Settings(
        db_path=tmp_path / "jobsy.db",
        checkpoint_db_path=tmp_path / "checkpoints.db",
        config_dir=Path(__file__).resolve().parents[1] / "config",
    )
    seen_scopes: list[str] = []

    def fake_fetcher(scope: str, _days: int) -> tuple[list[RawArticle], list[str]]:
        seen_scopes.append(scope)
        if scope == "mumbai":
            return [], []
        if scope == "maharashtra":
            return [
                RawArticle(
                    title="PuneCloud raises $1M pre-seed",
                    url="https://entrackr.com/punecloud",
                    source_name="Entrackr",
                    published_at=datetime(2026, 12, 10, tzinfo=UTC),
                    content=(
                        "Pune, Maharashtra AI cloud startup PuneCloud (punecloud.io), "
                        "founded by Vikram Joshi, builds backend LLM APIs."
                    ),
                )
            ], []
        return [
            RawArticle(
                title="BlrData raises $2M seed round",
                url="https://inc42.com/blrdata",
                source_name="Inc42",
                published_at=datetime(2026, 12, 12, tzinfo=UTC),
                content=(
                    "Bengaluru AI cloud data backend startup BlrData (blrdata.ai), "
                    "founded by Neha Kapoor, builds LLM ML infrastructure."
                ),
            )
        ], []

    result = run_m2_pipeline(
        scope="mumbai",
        offline_fixture=True,
        run_date=date(2026, 12, 16),  # 50 credits, 16 days left -> budget = 7
        settings=cfg,
        article_fetcher=fake_fetcher,
    )
    assert seen_scopes == ["mumbai", "maharashtra", "india"]
    assert result.widen_count == 2
    assert result.scope == "india"
    assert {lead.company for lead in result.selected} == {"PuneCloud", "BlrData"}


def test_m2_zero_send_when_no_good_leads_and_persistent_backlog(tmp_path: Path) -> None:
    cfg = Settings(
        db_path=tmp_path / "jobsy.db",
        checkpoint_db_path=tmp_path / "checkpoints.db",
        config_dir=Path(__file__).resolve().parents[1] / "config",
        daily_cap=1,
    )

    # First run with weak leads only -> widens twice and ends with 0 selected
    def weak_fetcher(_scope: str, _days: int) -> tuple[list[RawArticle], list[str]]:
        return [
            RawArticle(
                title="SnackCo raises $5M Series B",
                url="https://yourstory.com/snackco",
                source_name="YourStory",
                published_at=datetime(2026, 12, 10, tzinfo=UTC),
                content="Bengaluru retail snack brand SnackCo (snackco.in) expands stores.",
            )
        ], []

    zero_run = run_m2_pipeline(
        scope="mumbai",
        offline_fixture=True,
        run_date=date(2026, 12, 16),
        settings=cfg,
        article_fetcher=weak_fetcher,
    )
    assert zero_run.widen_count == 2
    assert zero_run.selected == []

    # Now seed 2 good leads on day 1 with daily_cap=1 -> 1 selected, 1 queued in backlog
    day1 = run_m2_pipeline(
        scope="mumbai",
        offline_fixture=True,
        run_date=date(2026, 12, 16),
        settings=cfg,
    )
    assert len(day1.selected) == 1
    assert len(day1.remaining_backlog) == 2

    repo = LeadRepository(cfg.db_path)
    assert len(repo.get_backlog_leads()) == 2

    # Day 2 discovers 0 new articles -> pulls top lead from backlog without needing new articles
    day2 = run_m2_pipeline(
        scope="mumbai",
        offline_fixture=True,
        run_date=date(2026, 12, 17),
        settings=cfg,
        article_fetcher=lambda _s, _d: ([], []),
    )
    assert len(day2.selected) == 1
    assert len(repo.get_backlog_leads()) == 1


def test_widen_and_live_runs_skip_already_extracted_article_urls(tmp_path: Path) -> None:
    cfg = Settings(
        db_path=tmp_path / "jobsy.db",
        checkpoint_db_path=tmp_path / "checkpoints.db",
        config_dir=Path(__file__).resolve().parents[1] / "config",
    )
    extracted_urls: list[str] = []

    class _CountingExtractor:
        def extract(self, article: RawArticle) -> None:
            extracted_urls.append(article.url)
            return None

    shared_article = RawArticle(
        title="Same Startup News",
        url="https://inc42.com/same-article",
        source_name="Inc42",
        published_at=datetime(2026, 12, 10, tzinfo=UTC),
        content="No funding details.",
    )
    india_article = RawArticle(
        title="India News",
        url="https://yourstory.com/india-article",
        source_name="YourStory",
        published_at=datetime(2026, 12, 11, tzinfo=UTC),
        content="No funding details.",
    )

    def fetcher(scope: str, _days: int) -> tuple[list[RawArticle], list[str]]:
        if scope == "india":
            return [shared_article, india_article], []
        return [shared_article], []

    progress_msgs: list[str] = []
    run1 = run_m2_pipeline(
        scope="mumbai",
        offline_fixture=False,
        run_date=date(2026, 12, 16),
        settings=cfg,
        extractor=_CountingExtractor(),  # type: ignore[arg-type]
        article_fetcher=fetcher,
        progress_fn=progress_msgs.append,
    )
    assert run1.widen_count == 2
    # shared_article extracted only ONCE despite 3 widen passes; india_article extracted ONCE
    assert sorted(extracted_urls) == [
        "https://inc42.com/same-article",
        "https://yourstory.com/india-article",
    ]
    assert any("[discover]" in msg for msg in progress_msgs)

    # Next live run must skip both cached URLs without calling extractor at all
    extracted_urls.clear()
    run_m2_pipeline(
        scope="mumbai",
        offline_fixture=False,
        run_date=date(2026, 12, 17),
        settings=cfg,
        extractor=_CountingExtractor(),  # type: ignore[arg-type]
        article_fetcher=fetcher,
    )
    assert extracted_urls == []


def test_429_quota_error_stops_early_and_does_not_cache_failed_urls(tmp_path: Path) -> None:
    from jobsy.graph.common import extract_articles_parallel
    from jobsy.models import ExtractedStartup

    cfg = Settings(
        db_path=tmp_path / "jobsy.db",
        checkpoint_db_path=tmp_path / "checkpoints.db",
        config_dir=Path(__file__).resolve().parents[1] / "config",
    )
    batch_calls: list[list[str]] = []

    class _QuotaBatchExtractor:
        def extract(self, _article: RawArticle) -> ExtractedStartup | None:
            return None

        def extract_batch(self, articles: list[RawArticle]) -> list[ExtractedStartup]:
            batch_calls.append([a.url for a in articles])
            if len(batch_calls) == 1:
                return [
                    ExtractedStartup(
                        company="GoodCo",
                        domain="good.in",
                        founder_names=["Rohan Mehta"],
                        stage="seed",
                        is_funding_round=True,
                        source_url=articles[0].url,
                    )
                ]
            raise RuntimeError("429 RESOURCE_EXHAUSTED: FreeTier limit 20 exceeded")

    articles = [
        RawArticle(
            title=f"Startup {i}",
            url=f"https://inc42.com/s-{i}",
            source_name="Inc42",
            content="Seed funding.",
        )
        for i in range(15)
    ]
    leads, succeeded, errors = extract_articles_parallel(
        articles,
        _QuotaBatchExtractor(),  # type: ignore[arg-type]
        batch_size=5,
    )
    assert len(leads) == 1
    assert len(batch_calls) == 2  # halted before 3rd batch on 429
    assert len(succeeded) == 5  # only batch 1 succeeded
    assert len(errors) == 1 and "quota" in errors[0].lower()

    repo = LeadRepository(cfg.db_path)
    repo.mark_articles_processed(succeeded)
    cached = repo.get_processed_article_urls()
    assert "https://inc42.com/s-0" in cached
    assert "https://inc42.com/s-5" not in cached
