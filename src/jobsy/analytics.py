"""Milestone 6 analytics and threshold calibration from logged outreach outcomes."""

from __future__ import annotations

from collections import Counter

from jobsy.db.repository import LeadRepository
from jobsy.models import AnalyticsReport, LeadStatus, ScoreBucketStats

_SENT_OR_LATER = {
    LeadStatus.SENT,
    LeadStatus.REPLIED,
    LeadStatus.BOUNCED,
    LeadStatus.CLOSED,
}

_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("90-100", 90, 100),
    ("80-89", 80, 89),
    ("70-79", 70, 79),
    ("<70", 0, 69),
)


def compute_analytics_report(
    repo: LeadRepository,
    *,
    current_threshold: int = 70,
) -> AnalyticsReport:
    """Compute PRD Section 4 success metrics and recommend threshold calibration."""
    leads = repo.list_leads(limit=10_000)
    ledger = repo.list_credit_ledger()

    status_counts = Counter(lead.status.value for lead in leads)
    credits_spent = sum(int(row["credits_used"]) for row in ledger)
    credits_found = sum(int(row["credits_used"]) for row in ledger if row["result"] == "found")
    credits_not_found = sum(int(row["credits_used"]) for row in ledger if row["result"] != "found")
    waste_rate = (credits_not_found / credits_spent) if credits_spent > 0 else 0.0

    sent_total = sum(1 for lead in leads if lead.status in _SENT_OR_LATER)
    replied_total = sum(1 for lead in leads if lead.status == LeadStatus.REPLIED)
    bounced_total = sum(1 for lead in leads if lead.status == LeadStatus.BOUNCED)
    reply_rate = (replied_total / sent_total) if sent_total > 0 else 0.0
    bounce_rate = (bounced_total / sent_total) if sent_total > 0 else 0.0

    buckets: list[ScoreBucketStats] = []
    for label, low, high in _BUCKETS:
        in_bucket = [lead for lead in leads if low <= lead.score <= high]
        b_sent = sum(1 for lead in in_bucket if lead.status in _SENT_OR_LATER)
        b_replied = sum(1 for lead in in_bucket if lead.status == LeadStatus.REPLIED)
        b_bounced = sum(1 for lead in in_bucket if lead.status == LeadStatus.BOUNCED)
        buckets.append(
            ScoreBucketStats(
                bucket=label,
                total_leads=len(in_bucket),
                sent_count=b_sent,
                replied_count=b_replied,
                bounced_count=b_bounced,
                reply_rate=(b_replied / b_sent) if b_sent > 0 else 0.0,
            )
        )

    recommended = current_threshold
    reason = "Insufficient sent-email sample (< 10) to adjust threshold; keep 70."
    if sent_total >= 10:
        bucket_70 = next(b for b in buckets if b.bucket == "70-79")
        bucket_80 = next(b for b in buckets if b.bucket == "80-89")
        if (
            bucket_70.sent_count >= 5
            and bucket_70.reply_rate < 0.05
            and bucket_80.reply_rate > 0.15
        ):
            recommended = 80
            reason = (
                f"70-79 reply rate ({bucket_70.reply_rate:.1%}) trails 80-89 "
                f"({bucket_80.reply_rate:.1%}); recommend raising threshold to 80."
            )
        elif reply_rate >= 0.25 and waste_rate < 0.10:
            recommended = max(65, current_threshold - 5)
            reason = (
                f"Strong reply rate ({reply_rate:.1%}) and low waste ({waste_rate:.1%}); "
                f"safe to widen threshold to {recommended}."
            )
        else:
            reason = (
                f"Reply rate {reply_rate:.1%}, waste {waste_rate:.1%}; "
                f"keep threshold at {current_threshold}."
            )

    return AnalyticsReport(
        total_leads=len(leads),
        status_counts=dict(status_counts),
        credits_spent=credits_spent,
        credits_found=credits_found,
        credits_not_found=credits_not_found,
        credit_waste_rate=round(waste_rate, 4),
        sent_total=sent_total,
        replied_total=replied_total,
        bounced_total=bounced_total,
        reply_rate=round(reply_rate, 4),
        bounce_rate=round(bounce_rate, 4),
        score_buckets=buckets,
        recommended_threshold=recommended,
        recommendation_reason=reason,
    )
