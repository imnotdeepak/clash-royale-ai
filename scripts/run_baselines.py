"""P1 baselines: paired, seat-swapped round-robin of the registered Hog 2.6 pilots.

    .\\.venv\\Scripts\\python.exe scripts\\run_baselines.py [--split validation] [--limit N]
        [--workers 10] [--replay-seeds 1] [--out runs/p1_baselines]

Every unordered pilot pair (mirrors included) plays every seed of the chosen split of the frozen
``hog_mirror_v1`` manifest twice: pilot A on ``blue`` and on ``red``. Because seats are swapped
on the same seed, A-vs-B also gives B-vs-A. Outputs (in --out):

  rows.jsonl       one line per game
  summary.json     per-pairing tallies, G2 baseline tables, Bradley-Terry ratings,
                   tier-consistency check, provenance
  replays/         verified replays + manifests for the first --replay-seeds seeds per pairing

Validation seeds are used for baselines; the test split is never touched by this script unless
asked for explicitly with --split test.

Cross-deck mode (``--opponent-deck starter_giant``): Hog 2.6 reference pilots (``--agent-pilots``)
play every pilot eligible for the opponent deck (from configs/decks), both seats. Writes to
``--out`` (default runs/p1_crossdeck_<deck>) with a per-pairing table instead of ratings.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import combinations_with_replacement
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PILOTS = ("noop", "random_legal", "first_affordable", "defend", "push", "patient", "hog_cycle")
G2_BENCHMARKS = ("hog_mirror_random_legal", "hog_mirror_noop", "hog_mirror_scripted")


def _task(a: str, b: str, seed: int, replay_dir: str | None, opp_deck: str = "hog_26") -> list[dict]:
    from royale_ai.benchmarks.runner import play_game

    rows = []
    for seat in ("blue", "red"):
        rp = None
        if replay_dir:
            rp = Path(replay_dir) / f"hog26_{a}_vs_{opp_deck}_{b}_seed{seed}_{seat}.msgpack"
        r = play_game(seed, seat, a, b, opponent_deck=opp_deck, replay_path=rp)
        rows.append({"agent_pilot": a, "opponent_pilot": b, "opponent_deck": opp_deck, **asdict(r)})
    return rows


def _run(jobs: list[tuple], workers: int) -> list[dict]:
    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_task, *j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            rows.extend(f.result())
            if k % 500 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} seed-pairs done, {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["agent_pilot"], r["opponent_pilot"], r["seed"], r["agent_seat"]))
    return rows


def _write_manifests(rows: list[dict], rdir: Path, manifest: dict, run: str) -> int:
    """Provenance manifest next to every saved (already verified) replay."""
    from royalegym import RustEngine

    from royale_ai.benchmarks import registry
    from royale_ai.opponents.registry import get_pilot
    from royale_ai.telemetry.manifest import build_manifest, write_manifest

    eng, n = RustEngine(), 0
    seed_hash = {manifest["manifest_id"]: manifest["sha256"]}
    version = registry.split_version()
    for r in rows:
        opp_deck = r.get("opponent_deck", "hog_26")
        stem = f"hog26_{r['agent_pilot']}_vs_{opp_deck}_{r['opponent_pilot']}_seed{r['seed']}_{r['agent_seat']}"
        if not (rdir / f"{stem}.msgpack").exists():
            continue
        m = build_manifest(
            experiment_id=f"{run}_{stem}", engine=eng,
            config={"script": "scripts/run_baselines.py", "agent_pilot": r["agent_pilot"]},
            agent_deck="hog_26", opponent_deck=opp_deck, opponent_pilot=r["opponent_pilot"],
            pilot_strength_tier=get_pilot(r["opponent_pilot"]).tier, seat=r["agent_seat"], seed=r["seed"],
            deck_split_version=version, seed_manifest_hashes=seed_hash,
            evaluation_suite_version="benchmarks_v1", terminated=r["outcome"] != "not_applicable",
            truncated=r["outcome"] == "not_applicable", outcome=r["outcome"],
            extra={"replay": f"{stem}.msgpack", "replay_verified": True, "ticks": r["ticks"]},
        )
        write_manifest(m, rdir / f"{stem}.manifest.yaml")
        n += 1
    return n


def crossdeck(a, manifest, seeds) -> int:
    """Hog 2.6 reference pilots vs every eligible pilot of an admitted opponent deck."""
    from royale_ai.benchmarks import registry
    from royale_ai.benchmarks.runner import EvalResult, GameRow
    from royale_ai.opponents.registry import get_pilot
    from royale_ai.telemetry.manifest import source_commit

    decks = registry.load_deck_configs(registry.CONFIGS)
    cfg = decks[a.opponent_deck]
    if cfg["admission"]["status"] not in registry.ADMITTED:
        raise SystemExit(f"{a.opponent_deck} is not admitted ({cfg['admission']['status']})")
    opps = list(cfg.get("eligible_pilots") or [cfg["pinned_pilot"]])
    for p in opps:
        if get_pilot(p).hog_only:
            raise SystemExit(f"{p} is a Hog pilot and may not pilot {a.opponent_deck} (§5.7)")
    out = Path(a.out or ROOT / "runs" / f"p1_crossdeck_{a.opponent_deck}")
    rdir = out / "replays"
    rdir.mkdir(parents=True, exist_ok=True)
    jobs = [(x, y, s, str(rdir) if i < a.replay_seeds else None, a.opponent_deck)
            for x in a.agent_pilots for y in opps for i, s in enumerate(seeds)]
    print(f"{len(a.agent_pilots)} x {len(opps)} pairings x {len(seeds)} seeds x 2 seats = {2 * len(jobs)} games")
    t0 = time.time()
    rows = _run(jobs, a.workers)
    with (out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    table = {}
    for x in a.agent_pilots:
        for y in opps:
            res = EvalResult(x, y, "hog_26", a.opponent_deck)
            res.rows = [GameRow(**{k: r[k] for k in GameRow.__dataclass_fields__}) for r in rows
                        if r["agent_pilot"] == x and r["opponent_pilot"] == y]
            table[f"{x}__vs__{y}"] = res.summary()
    illegal = sum(r["illegal_overrides"] for r in rows)
    undecided = sum(r["outcome"] == "not_applicable" for r in rows)
    summary = {
        "run": f"p1_crossdeck_{a.opponent_deck}", "source_commit": source_commit(),
        "seed_manifest": manifest["manifest_id"], "seed_manifest_sha256": manifest["sha256"],
        "split": a.split, "seeds": len(seeds), "games_per_pairing": 2 * len(seeds), "games_total": len(rows),
        "agent_deck": "hog_26", "opponent_deck": a.opponent_deck, "opponent_deck_label": cfg["admission"].get("label"),
        "wall_seconds": round(time.time() - t0, 1), "illegal_overrides_total": illegal, "undecided_games": undecided,
        "pairings": table,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    n = _write_manifests(rows, rdir, manifest, f"p1_crossdeck_{a.opponent_deck}")
    print(f"\ndone; illegal_overrides={illegal} undecided={undecided}; {n} replays with manifests")
    print(f"Hog 2.6 pilot (rows) score rate vs {a.opponent_deck} pilot (cols):")
    print(" " * 14 + "".join(f"{y[:12]:>13}" for y in opps))
    for x in a.agent_pilots:
        print(f"{x:14s}" + "".join(f"{table[f'{x}__vs__{y}']['overall']['score_rate']:13.3f}" for y in opps))
    print("wrote", out / "summary.json")
    return 0 if illegal == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--limit", type=int, default=None, help="use only the first N seeds (smoke runs)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--replay-seeds", type=int, default=1)
    ap.add_argument("--pilots", nargs="+", default=list(DEFAULT_PILOTS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--opponent-deck", default="hog_26")
    ap.add_argument("--agent-pilots", nargs="+", default=["noop", "random_legal", "hog_cycle"],
                    help="cross-deck mode only: Hog 2.6 reference pilots")
    a = ap.parse_args()


    from royale_ai.benchmarks import registry
    from royale_ai.benchmarks import seeds as seed_manifests
    from royale_ai.benchmarks.ratings import bradley_terry, elo_scale, tier_violations
    from royale_ai.benchmarks.runner import EvalResult, GameRow
    from royale_ai.opponents.registry import get_pilot
    from royale_ai.telemetry.manifest import source_commit

    manifest = seed_manifests.load(ROOT / "configs" / "seeds" / "hog_mirror_v1.yaml")
    seeds = list(manifest[a.split])[: a.limit]
    if a.opponent_deck != "hog_26":
        return crossdeck(a, manifest, seeds)
    tiers = {p: get_pilot(p).tier for p in a.pilots}
    benchmarks = registry.load_benchmarks(registry.CONFIGS)
    out = Path(a.out or ROOT / "runs" / "p1_baselines")
    rdir = out / "replays"
    rdir.mkdir(parents=True, exist_ok=True)

    pairs = list(combinations_with_replacement(a.pilots, 2))
    jobs = [(x, y, s, str(rdir) if i < a.replay_seeds else None)
            for x, y in pairs for i, s in enumerate(seeds)]
    print(f"{len(pairs)} pairings x {len(seeds)} seeds x 2 seats = {2 * len(jobs)} games, {a.workers} workers")

    t0 = time.time()
    rows = _run(jobs, a.workers)
    with (out / "rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    # ---- per-pairing results, both directions
    flip = {"win": "loss", "loss": "win", "draw": "draw", "not_applicable": "not_applicable"}
    pair_results: dict[tuple[str, str], EvalResult] = {}
    for x, y in pairs:
        fwd = EvalResult(x, y, "hog_26", "hog_26")
        rev = EvalResult(y, x, "hog_26", "hog_26")
        for r in rows:
            if (r["agent_pilot"], r["opponent_pilot"]) != (x, y):
                continue
            g = GameRow(**{k: r[k] for k in GameRow.__dataclass_fields__})
            fwd.rows.append(g)
            if x != y:
                rev.rows.append(GameRow(g.seed, "red" if g.agent_seat == "blue" else "blue", flip[g.outcome],
                                        g.ticks, -1, 0, g.opponent_crowns, g.agent_crowns))
        pair_results[(x, y)] = fwd
        if x != y:
            pair_results[(y, x)] = rev

    scores = {}
    for (x, y), res in pair_results.items():
        if x == y:
            continue
        t = res.tallies()["overall"]
        scores[(x, y)] = (t.wins + 0.5 * t.draws, t.wins + t.losses + t.draws)

    strengths = bradley_terry(a.pilots, scores)
    elo = elo_scale(strengths, anchor="random_legal" if "random_legal" in a.pilots else a.pilots[0])
    violations = tier_violations(tiers, scores)
    undecided = sum(r["outcome"] == "not_applicable" for r in rows)
    illegal = sum(r["illegal_overrides"] for r in rows)

    g2 = {}
    for bid in G2_BENCHMARKS:
        opp = benchmarks[bid].pilot
        if opp in a.pilots:
            g2[bid] = {"opponent_pilot": opp, "rows": {p: pair_results[(p, opp)].summary() for p in a.pilots}}

    matrix = {x: {y: round(scores[(x, y)][0] / scores[(x, y)][1], 4) if (x, y) in scores else None
                  for y in a.pilots} for x in a.pilots}

    summary = {
        "run": "p1_baselines",
        "source_commit": source_commit(),
        "seed_manifest": manifest["manifest_id"],
        "seed_manifest_sha256": manifest["sha256"],
        "split": a.split,
        "seeds": len(seeds),
        "games_per_pairing": 2 * len(seeds),
        "games_total": len(rows),
        "deck": "hog_26",
        "benchmark_registry": "benchmarks_v1",
        "wall_seconds": round(time.time() - t0, 1),
        "illegal_overrides_total": illegal,
        "undecided_games": undecided,
        "pilot_tiers": tiers,
        "rating": {"method": "bradley_terry_mm, draw=1/2, prior=0.5 virtual draws per pair",
                   "scale": "400*log10, random_legal = 0", "elo_like": dict(sorted(elo.items(), key=lambda kv: -kv[1]))},
        "tier_violations": violations,
        "score_matrix_row_vs_col": matrix,
        "g2_baselines": g2,
        "pairings": {f"{x}__vs__{y}": pair_results[(x, y)].summary() for x, y in pairs},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    _write_manifests(rows, rdir, manifest, "p1_baselines")

    print(f"\ndone in {time.time() - t0:.0f}s; illegal_overrides={illegal} undecided={undecided}")
    print("ratings (random_legal = 0):", summary["rating"]["elo_like"])
    print("tier violations:", violations or "none")
    for bid, b in g2.items():
        print(f"\n{bid} (opponent {b['opponent_pilot']}), score rate / W-D-L per reference pilot:")
        for p, s in b["rows"].items():
            o = s["overall"]
            print(f"  {p:17s} score={o['score_rate']:.3f}  W{o['wins']}-D{o['draws']}-L{o['losses']}"
                  f"  blue {s['by_seat']['blue']['score_rate']:.3f} red {s['by_seat']['red']['score_rate']:.3f}")
    print("\nwrote", out / "summary.json")
    return 0 if illegal == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
