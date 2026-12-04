"""Deck C (Hog control candidate) card-fidelity fixtures t01-t07 (MASTER_PLAN §5.4, §5.5).

Tesla is the only card in Deck C not already audited (Hog 2.6 at G0, Knight at G1 via Deck B).
Same conventions as test_starter_giant_fidelity.py: BEHAVIOUR assertions vs PINNED engine values;
``ref`` marks a value confirmed against a live-game source (recorded in the local fidelity
matrix), ``PIN`` one still awaiting a reference. A failing pin means re-audit, not edit.
"""

from __future__ import annotations

from royalegym import RustEngine

from royale_ai.decks import HOG_26
from royale_ai.scenarios.harness import BLUE, RED, Board, make_board, tiles

H = list(HOG_26)
C = ["HogRider", "Knight", "Tesla", "Musketeer", "Skeletons", "Fireball", "Log", "IceSpirits"]
G = ["Knight", "Archer", "Giant", "Minions", "Zap", "Fireball", "Cannon", "Musketeer"]
PRINCESS_HP = 3052
TESLA_HP = 1182  # ref: official June 2026 balance notes, 1152 -> 1182
HIDDEN = 4  # status_flags bit set while the Tesla is underground


def board(*a, **k) -> Board:
    b = make_board(*a, **k)
    b.engine.set_entity_extras(True)
    return b


def lead(deck: list[str], card: str) -> list[str]:
    return [card] + [c for c in deck if c != card]


def tesla(spawns: list, red: list[str] = H) -> tuple[Board, int]:
    b = board(C, red, spawns=[(BLUE, "Tesla", tiles(9), tiles(10)), *spawns])
    return b, b.units("Tesla")[0].uid


def hidden(b: Board, uid: int) -> bool:
    return bool(b.entity(uid).status_flags & HIDDEN)


def test_t01_tesla_card_stats() -> None:
    cards = {c.name: c for c in RustEngine().cards()}
    t = cards["Tesla"]
    assert (t.elixir, t.card_kind, t.count, t.flying) == (4, "BUILDING", 1, False)
    assert t.hitpoints == TESLA_HP


def test_t02_tesla_lifetime_is_25_seconds() -> None:
    b, uid = tesla([])
    t0 = b.tick
    s = b.run_until(lambda s: b.entity(uid) is None, 800)
    assert s is not None and abs((s.tick - t0) - 500) <= 2  # ref: official June 2026, 30 s -> 25 s


def test_t03_tesla_hides_when_idle_and_surfaces_for_targets() -> None:
    b, uid = tesla([(RED, "Skeletons", tiles(9), tiles(13.5))])
    b.step(1)
    assert not hidden(b, uid)  # enemies in range: surfaced
    s = b.run_until(lambda s: not b.units("Skeletons"), 100)
    assert s is not None
    s = b.run_until(lambda s: hidden(b, uid), 30)
    assert s is not None  # back underground soon after its last target dies
    b2, uid2 = tesla([])
    b2.step(30)
    assert hidden(b2, uid2)


def test_t04_hidden_tesla_is_immune_to_spells() -> None:
    """ref: official June 2026 notes, "untouchable by spells while underground". Only
    lifetime decay (~2.36 HP/tick) may be lost."""
    for spell in ("Fireball", "Zap"):
        b, uid = tesla([], red=lead(G, spell))
        b.step(30)
        assert hidden(b, uid)
        hp0 = b.entity(uid).hp
        b.play(RED, spell, tiles(9), tiles(10))
        b.step(60)
        lost = hp0 - b.entity(uid).hp
        assert lost <= 150, (spell, lost)


def test_t05_troops_target_tesla_only_after_it_surfaces() -> None:
    for unit in ("Knight", "Giant"):
        b, uid = tesla([(RED, unit, tiles(9), tiles(19))], red=G)
        k = b.units(unit)[0].uid
        for _ in range(200):
            b.step(1)
            u, t = b.entity(k), b.entity(uid)
            if u is None or t is None:
                break
            if u.target_uid == uid:
                assert not hidden(b, uid), unit
                break
        else:
            raise AssertionError(f"{unit} never targeted the Tesla")


def test_t06_tesla_pulls_hog_damage_and_hit_speed() -> None:
    b = board(C, H, spawns=[(RED, "HogRider", tiles(3.25), tiles(18.5)), (BLUE, "Tesla", tiles(7), tiles(11))])
    t_uid, h_uid = b.units("Tesla")[0].uid, b.units("HogRider")[0].uid
    last, targets, tesla_hits = b.entity(h_uid).hp, set(), []
    for _ in range(400):
        b.step(1)
        h = b.entity(h_uid)
        if h is None:
            break
        targets.add(h.target_uid)
        if h.hp < last:
            if last - h.hp == 220:  # PIN: Tesla hit (the princess tower hits for 109)
                tesla_hits.append(b.tick)
            last = h.hp
    assert t_uid in targets
    assert b.tower_hp(BLUE)[1] == PRINCESS_HP  # the pull kept the Hog off the tower
    assert b.entity(h_uid) is None
    assert len(tesla_hits) >= 3
    assert {b2 - a for a, b2 in zip(tesla_hits, tesla_hits[1:])} == {22}  # ref: 1.1 s hit speed


def test_t07_tesla_shoots_air() -> None:
    b, uid = tesla([(RED, "Minions", tiles(9), tiles(14))], red=G)
    minions = {u.uid for u in b.units("Minions")}
    s = b.run_until(lambda s: b.entity(uid).target_uid in minions, 80)
    assert s is not None
