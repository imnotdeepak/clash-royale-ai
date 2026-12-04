"""P1 baseline tooling: ratings, tier check, runner replay + crowns (MASTER_PLAN §5.6, §10.2)."""

from __future__ import annotations

import math

from royalegym import RustEngine, load_trace, verify_trace

from royale_ai.benchmarks.ratings import bradley_terry, elo_scale, tier_violations
from royale_ai.benchmarks.runner import evaluate, play_game
from royale_ai.decks import DECKS


def _scores(table: dict[tuple[str, str], float], games: int = 100) -> dict:
    out = {}
    for (a, b), rate in table.items():
        out[(a, b)] = (rate * games, games)
        out[(b, a)] = ((1 - rate) * games, games)
    return out


def test_bradley_terry_recovers_known_strengths() -> None:
    true = {"a": 4.0, "b": 2.0, "c": 1.0}
    table = {(x, y): true[x] / (true[x] + true[y]) for x, y in (("a", "b"), ("a", "c"), ("b", "c"))}
    s = bradley_terry(list(true), _scores(table, games=10_000), prior=0.0)
    assert math.isclose(s["a"] / s["c"], 4.0, rel_tol=1e-3) and math.isclose(s["b"] / s["c"], 2.0, rel_tol=1e-3)
    elo = elo_scale(s, anchor="c")
    assert elo["c"] == 0.0 and math.isclose(elo["a"], 400 * math.log10(4), abs_tol=0.5)


def test_bradley_terry_finite_for_perfect_records() -> None:
    s = bradley_terry(["x", "y"], _scores({("x", "y"): 1.0}))
    assert all(math.isfinite(v) and v > 0 for v in s.values()) and s["x"] > s["y"]


def test_tier_violation_flags_higher_tier_losing() -> None:
    tiers = {"bot": "simple_scripted", "rnd": "random", "idle": "passive"}
    sc = _scores({("bot", "rnd"): 0.4, ("bot", "idle"): 0.9, ("rnd", "idle"): 0.95})
    v = tier_violations(tiers, sc)
    assert [(x["higher"], x["lower"]) for x in v] == [("bot", "rnd")]


def test_runner_records_crowns_and_verified_replay(tmp_path) -> None:
    path = tmp_path / "g.msgpack"
    r = play_game(1008743, "red", "hog_cycle", "push", replay_path=path)
    assert path.exists() and not verify_trace(load_trace(path), RustEngine())
    assert 0 <= r.agent_crowns <= 3 and 0 <= r.opponent_crowns <= 3
    if r.outcome == "win":
        assert r.agent_crowns >= r.opponent_crowns


def test_noop_mirror_is_all_draws_without_crowns() -> None:
    t = evaluate("noop", "noop", seeds=[1008743]).tallies()["overall"]
    assert t.draws == 2 and t.wins == t.losses == 0


def test_measured_strength_labels_cover_pilots_and_are_ordered() -> None:
    import json
    from pathlib import Path

    import yaml

    from royale_ai.opponents.registry import PILOTS

    root = Path(__file__).resolve().parents[1]
    doc = yaml.safe_load((root / "configs" / "pilot_strength.yaml").read_text(encoding="utf-8"))
    labels, order = doc["labels"], doc["label_order"]
    assert set(labels) == set(PILOTS)
    ranked = sorted(labels, key=lambda p: -labels[p]["rating"])
    ranks = [order.index(labels[p]["label"]) for p in ranked]
    assert ranks == sorted(ranks, reverse=True), "labels must not contradict the rating order"
    report = json.loads((root / "reports" / "p1_baselines_v1.json").read_text(encoding="utf-8"))
    assert report["illegal_overrides_total"] == 0 and report["games_total"] == 11_200
    for p, v in labels.items():
        assert v["rating"] == report["rating"]["elo_like"][p]


def test_crossdeck_giant_report_is_complete_and_clean() -> None:
    import json
    from pathlib import Path

    from royale_ai.benchmarks.registry import load_deck_configs

    root = Path(__file__).resolve().parents[1]
    rep = json.loads((root / "reports" / "p1_crossdeck_starter_giant_v1.json").read_text(encoding="utf-8"))
    eligible = load_deck_configs()["starter_giant"]["eligible_pilots"]
    assert rep["opponent_deck"] == "starter_giant" and rep["opponent_deck_label"] == "weak-pilot exploratory"
    assert rep["illegal_overrides_total"] == 0 and rep["undecided_games"] == 0
    assert {k.split("__vs__")[1] for k in rep["pairings"]} == set(eligible)
    assert all(v["overall"]["games"] == 400 for v in rep["pairings"].values())
    assert "hog_cycle" not in {k.split("__vs__")[1] for k in rep["pairings"]}  # §5.7


def test_crossdeck_control_report_uses_only_the_pinned_pilot() -> None:
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    rep = json.loads((root / "reports" / "p1_crossdeck_hog_control_v1.json").read_text(encoding="utf-8"))
    assert rep["opponent_deck"] == "hog_control" and rep["opponent_deck_label"] == "weak-pilot exploratory"
    assert rep["illegal_overrides_total"] == 0 and rep["undecided_games"] == 0
    assert {k.split("__vs__")[1] for k in rep["pairings"]} == {"first_affordable"}  # §5.4 pinned
    assert all(v["overall"]["games"] == 400 for v in rep["pairings"].values())


def test_runner_counts_agent_card_deploys() -> None:
    from royale_ai.benchmarks.runner import play_game

    row = play_game(0, "red", "first_affordable", "noop", agent_deck="hog_control")
    assert sum(row.agent_cards.values()) == row.agent_plays > 0
    assert set(row.agent_cards) <= set(DECKS["hog_control"])
