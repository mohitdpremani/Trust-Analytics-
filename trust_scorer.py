import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class TrustBreakdown:
    sentiment_score: float      # 0–100
    consistency_score: float    # 0–100  (low variance in reviews over time)
    response_rate_score: float  # 0–100  (provider responsiveness)
    authenticity_score: float   # 0–100  (fake-review detector)
    recency_score: float        # 0–100  (weighted toward recent reviews)
    trust_score: float          # weighted aggregate
    tier: str                   # High / Medium / Low
    flag: str                   # '' | 'Review Needed' | 'Manual Audit'


WEIGHTS = {
    "sentiment": 0.35,
    "consistency": 0.20,
    "response_rate": 0.15,
    "authenticity": 0.20,
    "recency": 0.10,
}


def _tier(score: float) -> str:
    if score >= 75:
        return "High"
    elif score >= 50:
        return "Medium"
    return "Low"


def _flag(score: float, authenticity: float) -> str:
    if authenticity < 40 or score < 35:
        return "Manual Audit"
    if score < 55:
        return "Review Needed"
    return ""


def _sentiment_to_score(compound: float) -> float:
    """Map VADER compound [-1, 1] → [0, 100]."""
    return round((compound + 1) / 2 * 100, 2)


def _consistency_score(compounds: list[float]) -> float:
    if len(compounds) < 2:
        return 70.0
    std = np.std(compounds)
    # Lower std → higher consistency
    score = max(0, 100 - std * 80)
    return round(score, 2)


def _recency_score(compounds: list[float], days_ago: list[int]) -> float:
    if not compounds:
        return 50.0
    weights = np.exp(-np.array(days_ago) / 90)  # half-life ~90 days
    weighted_avg = np.average(compounds, weights=weights)
    return round(_sentiment_to_score(weighted_avg), 2)


def _authenticity_score(texts: list[str]) -> float:
    """
    Heuristic authenticity check:
    - Penalise very short reviews (< 10 chars)
    - Penalise identical reviews
    - Penalise reviews with all-caps or excessive punctuation
    """
    if not texts:
        return 80.0
    penalties = 0
    seen = set()
    for t in texts:
        if len(t) < 10:
            penalties += 10
        if t.lower() in seen:
            penalties += 15
        seen.add(t.lower())
        if sum(1 for c in t if c.isupper()) / max(len(t), 1) > 0.5:
            penalties += 8
    score = max(0, 100 - penalties)
    return round(score, 2)


def score_provider(
    compounds: list[float],
    texts: list[str],
    days_ago: list[int],
    response_rate: float,  # 0.0–1.0
) -> TrustBreakdown:
    avg_compound = float(np.mean(compounds)) if compounds else 0.0

    s = _sentiment_to_score(avg_compound)
    c = _consistency_score(compounds)
    r = round(response_rate * 100, 2)
    a = _authenticity_score(texts)
    rec = _recency_score(compounds, days_ago)

    trust = (
        s   * WEIGHTS["sentiment"] +
        c   * WEIGHTS["consistency"] +
        r   * WEIGHTS["response_rate"] +
        a   * WEIGHTS["authenticity"] +
        rec * WEIGHTS["recency"]
    )
    trust = round(trust, 2)

    return TrustBreakdown(
        sentiment_score=s,
        consistency_score=c,
        response_rate_score=r,
        authenticity_score=a,
        recency_score=rec,
        trust_score=trust,
        tier=_tier(trust),
        flag=_flag(trust, a),
    )


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects columns: provider_id, compound, text, days_ago, response_rate
    Returns one row per provider with all TrustBreakdown fields.
    """
    results = []
    for pid, grp in df.groupby("provider_id"):
        bd = score_provider(
            grp["compound"].tolist(),
            grp["text"].tolist(),
            grp["days_ago"].tolist(),
            grp["response_rate"].iloc[0],
        )
        results.append({"provider_id": pid, **bd.__dict__})
    return pd.DataFrame(results)
