"""FR3 deterministic lead scoring rubric (0-100, free data only)."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from jobsy.config import load_scoring_config
from jobsy.models import Lead, LeadStatus, ScoreBreakdown

_MUMBAI_MARKERS = ("mumbai", "navi mumbai", "thane")
_MAHARASHTRA_MARKERS = ("maharashtra", "pune", "nagpur", "nashik", "aurangabad")
_INDIA_MARKERS = (
    "india",
    "bengaluru",
    "bangalore",
    "delhi",
    "ncr",
    "gurugram",
    "gurgaon",
    "noida",
    "hyderabad",
    "chennai",
    "kolkata",
    "ahmedabad",
)

_UNKNOWN_FOUNDER_MARKERS = {"", "unknown", "unknown founder", "founder", "team", "n/a", "na"}


def _score_location(location: str, cfg: dict[str, Any]) -> tuple[int, str]:
    loc = location.lower()
    if any(marker in loc for marker in _MUMBAI_MARKERS):
        pts = int(cfg["mumbai"])
        return pts, f"location:mumbai(+{pts})"
    if any(marker in loc for marker in _MAHARASHTRA_MARKERS):
        pts = int(cfg["maharashtra"])
        return pts, f"location:maharashtra(+{pts})"
    if any(marker in loc for marker in _INDIA_MARKERS):
        pts = int(cfg["india"])
        return pts, f"location:india(+{pts})"
    pts = int(cfg.get("other", 0))
    return pts, f"location:other(+{pts})"


def _score_recency(
    funding_date: date | None,
    ref_date: date,
    cfg: dict[str, Any],
) -> tuple[int, str]:
    if funding_date is None:
        return 0, "recency:unknown(+0)"
    age_days = max(0, (ref_date - funding_date).days)
    if age_days <= 30:
        pts = int(cfg["days_30"])
        return pts, f"recency:{age_days}d<=30(+{pts})"
    if age_days <= 90:
        pts = int(cfg["days_90"])
        return pts, f"recency:{age_days}d<=90(+{pts})"
    if age_days <= 180:
        pts = int(cfg["days_180"])
        return pts, f"recency:{age_days}d<=180(+{pts})"
    pts = int(cfg.get("older", 0))
    return pts, f"recency:{age_days}d>180(+{pts})"


def _score_stage(stage: str, cfg: dict[str, Any]) -> tuple[int, str]:
    normalized = stage.strip().lower()
    matching = {s.strip().lower() for s in cfg["matching_stages"]}
    if normalized in matching:
        pts = int(cfg["points"])
        return pts, f"stage:{normalized}(+{pts})"
    return 0, f"stage:{normalized or 'unknown'}(+0)"


def _score_skill_fit(summary: str, cfg: dict[str, Any]) -> tuple[int, list[str]]:
    text = summary.lower()
    max_points = int(cfg["max_points"])
    keywords: dict[str, int] = cfg["keywords"]
    total = 0
    matched: list[str] = []
    for kw, weight in keywords.items():
        pattern = r"\b" + re.escape(kw.lower()) + r"\b"
        if re.search(pattern, text):
            total += int(weight)
            matched.append(kw)
    capped = min(max_points, total)
    return capped, matched


def _score_founder(founder_name: str, cfg: dict[str, Any]) -> tuple[int, str]:
    cleaned = founder_name.strip().lower()
    if cleaned not in _UNKNOWN_FOUNDER_MARKERS and len(cleaned) >= 2:
        pts = int(cfg["points"])
        return pts, f"founder:named(+{pts})"
    return 0, "founder:missing(+0)"


def score_lead(
    lead: Lead,
    *,
    reference_date: date | None = None,
    scoring_config: dict[str, Any] | None = None,
) -> Lead:
    """Compute FR3 0-100 score and update lead status (queued if >= threshold else skipped)."""
    cfg = scoring_config or load_scoring_config()
    weights = cfg["weights"]
    threshold = int(cfg.get("good_lead_threshold", 70))
    ref_date = reference_date or date.today()

    loc_pts, loc_reason = _score_location(lead.location, weights["location"])
    rec_pts, rec_reason = _score_recency(lead.funding_date, ref_date, weights["recency"])
    stg_pts, stg_reason = _score_stage(lead.stage, weights["stage_fit"])
    skl_pts, matched_kws = _score_skill_fit(lead.summary, weights["skill_fit"])
    fnd_pts, fnd_reason = _score_founder(lead.founder_name, weights["founder_identifiable"])

    total = min(100, loc_pts + rec_pts + stg_pts + skl_pts + fnd_pts)
    reasons = [
        loc_reason,
        rec_reason,
        stg_reason,
        f"skill_fit:{','.join(matched_kws) or 'none'}(+{skl_pts})",
        fnd_reason,
    ]
    breakdown = ScoreBreakdown(
        location=loc_pts,
        recency=rec_pts,
        stage_fit=stg_pts,
        skill_fit=skl_pts,
        founder_identifiable=fnd_pts,
        total=total,
        matched_keywords=matched_kws,
        reasons=reasons,
    )
    new_status = LeadStatus.QUEUED if total >= threshold else LeadStatus.SKIPPED
    return lead.model_copy(
        update={
            "score": total,
            "score_breakdown": breakdown,
            "status": new_status,
        }
    )
