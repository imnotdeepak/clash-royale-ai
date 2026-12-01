"""Pilot-strength ratings from a round-robin (MASTER_PLAN §5.6, §10.2).

Bradley-Terry strengths fitted by the standard MM iteration, with a draw counted as half a win
for each side. Reported on an Elo-like scale (400 * log10), anchored so the named anchor pilot
is 0. This is a convenience summary of the disclosed pilot pool, not evidence of live-game rank.

Also checks tier consistency: every pilot of a higher registered tier must score above 50%
against every pilot of a lower tier. Violations are returned, never silently relabelled.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from royale_ai.opponents.registry import PILOT_TIERS

# score[(a, b)] = (points for a, games) with win = 1, draw = 1/2, from a's perspective.
Scores = Mapping[tuple[str, str], tuple[float, int]]


def bradley_terry(pilots: Sequence[str], scores: Scores, iters: int = 2000, prior: float = 0.5) -> dict[str, float]:
    """MM fit. ``prior`` adds that many virtual draws against every opponent, which keeps
    strengths finite when a pilot wins (or loses) every game."""
    p = {a: 1.0 for a in pilots}
    w: dict[str, float] = {a: 0.0 for a in pilots}
    n: dict[tuple[str, str], float] = {}
    for a in pilots:
        for b in pilots:
            if a == b:
                continue
            pts, g = scores.get((a, b), (0.0, 0))
            w[a] += pts + prior / 2
            n[(a, b)] = g + prior
    for _ in range(iters):
        new = {}
        for a in pilots:
            denom = sum(n[(a, b)] / (p[a] + p[b]) for b in pilots if b != a)
            new[a] = w[a] / denom if denom else p[a]
        g = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        p = {a: v / g for a, v in new.items()}
    return p


def elo_scale(strengths: Mapping[str, float], anchor: str) -> dict[str, float]:
    base = strengths[anchor]
    return {a: round(400 * math.log10(s / base), 1) for a, s in strengths.items()}


def tier_violations(tiers: Mapping[str, str], scores: Scores) -> list[dict]:
    rank = {t: i for i, t in enumerate(PILOT_TIERS)}
    out = []
    for (a, b), (pts, g) in scores.items():
        if g and rank[tiers[a]] > rank[tiers[b]] and pts / g <= 0.5:
            out.append({"higher": a, "higher_tier": tiers[a], "lower": b, "lower_tier": tiers[b],
                        "higher_score_rate": round(pts / g, 4), "games": g})
    return out
