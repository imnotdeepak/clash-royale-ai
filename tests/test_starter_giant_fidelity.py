"""Deck B (Starter Giant) card-fidelity fixtures g01-g12 (MASTER_PLAN §5.3, §5.5, G1).

The five cards not in Hog 2.6 (Knight, Archers, Giant, Minions, Zap) and their
matchup-critical interactions with Hog 2.6. Fireball, Cannon and Musketeer were audited at G0.
Same conventions as test_hog_card_fidelity.py: BEHAVIOUR assertions vs PINNED engine values;
``ref`` marks a value confirmed against a live-game source (recorded in the local fidelity
matrix), ``PIN`` one still awaiting a reference. A failing pin means re-audit, not edit.
"""

from __future__ import annotations

import pytest
from royalegym.protocol import DeployStatus

from royale_ai.decks import HOG_26, STARTER_GIANT
from royale_ai.scenarios.harness import BLUE, RED, TILE, Board, dist, make_board, tiles

H = list(HOG_26)
G = list(STARTER_GIANT)
PRINCESS_HP = 3052


def board(*a, **k) -> Board:
    b = make_board(*a, **k)
    b.engine.set_entity_extras(True)
    return b


def lead(deck: list[str], card: str) -> list[str]:
    return [card] + [c for c in deck if c != card]


def tower_hits(card: str, x: float, y: float, ticks: int = 400) -> list[tuple[int, int]]:
    """A red ``card`` walking at blue's left princess tower: (tick, damage) of each tower hit."""
    b = board(H, G, spawns=[(RED, card, tiles(x), tiles(y))])
    last, hits = PRINCESS_HP, []
    for _ in range(ticks):
        b.step(1)
        hp = b.tower_hp(BLUE)[1]
        if hp < last:
            hits.append((b.tick, last - hp))
            last = hp
        if not b.units(card):
            break
    return hits


def gaps(hits: list[tuple[int, int]]) -> set[int]:
    return {b - a for (a, _), (b, _) in zip(hits, hits[1:])}


def targets_seen(b: Board, uid: int, ticks: int) -> set[int]:
    seen = set()
    for _ in range(ticks):
        b.step(1)
        e = b.entity(uid)
        if e is None:
            break
        seen.add(e.target_uid)
    return seen


# ---------------------------------------------------------------------------- deck


def test_g01_deck_loads_costs_counts_hitpoints() -> None:
    b = board(G)
    cards = {c.name: c for c in b.engine.cards()}
    # ref: live-game costs
    assert {n: cards[n].elixir for n in G} == {"Knight": 3, "Archer": 3, "Giant": 5, "Minions": 3, "Fireball": 4,
                                               "Zap": 2, "Cannon": 3, "Musketeer": 4}
    assert cards["Archer"].count == 2 and cards["Minions"].count == 3  # ref
    assert cards["Minions"].flying and not cards["Giant"].flying
    assert cards["Zap"].card_kind == "SPELL"
    assert cards["Knight"].hitpoints == 1766  # ref: RoyaleAPI, Feb 2023 balance (1715 -> 1766)
    assert cards["Archer"].hitpoints == 304  # ref: deckshop.pro L11 table
    assert cards["Giant"].hitpoints == 3968  # PIN (reference pending)
    assert cards["Minions"].hitpoints == 230  # PIN (reference pending)
    for card, n in (("Archer", 2), ("Minions", 3)):
        b = board(lead(G, card), H)
        assert b.play(BLUE, card, tiles(9.5), tiles(10.5)).status == DeployStatus.OK
        assert len(b.units(card, BLUE)) == n


# ---------------------------------------------------------------------------- Knight


def test_g02_knight_damage_hit_speed_and_ground_only() -> None:
    hits = tower_hits("Knight", 3.5, 14)
    assert {d for _, d in hits} == {202}  # ref: clasher.us L11 table (202)
    assert gaps(hits) == {24}  # ref: hit speed 1.2 s
    b = board(H, G, spawns=[(RED, "Knight", tiles(9), tiles(14)), (BLUE, "Minions", tiles(9), tiles(12))])
    minions = {u.uid for u in b.units("Minions")}
    assert not targets_seen(b, b.units("Knight")[0].uid, 60) & minions, "Knight cannot hit air"


# ---------------------------------------------------------------------------- Archers


def test_g03_archers_damage_hit_speed_range_and_air() -> None:
    hits = tower_hits("Archer", 3.5, 14)
    assert {d for _, d in hits} == {112}  # ref: Clash Royale wiki L11 (112, 0.9 s)
    assert 18 in gaps(hits)
    b = board(H, G, spawns=[(RED, "Archer", tiles(9), tiles(18)), (BLUE, "Cannon", tiles(9), tiles(10))])
    a_uid, c_uid = b.units("Archer")[0].uid, b.units("Cannon")[0].uid
    start = None
    for _ in range(200):
        b.step(1)
        a, c = b.entity(a_uid), b.entity(c_uid)
        if a.target_uid == c_uid and a.attack_phase in (1, 2):
            start = dist(a, c) / TILE
            break
    assert start is not None and 5.0 <= start <= 6.6, start  # ref: range 5 tiles + collision radii
    b = board(H, G, spawns=[(RED, "Archer", tiles(9), tiles(18)), (BLUE, "Minions", tiles(9), tiles(13))])
    minions = {u.uid for u in b.units("Minions")}
    assert targets_seen(b, b.units("Archer")[0].uid, 60) & minions, "Archers hit air"


# ---------------------------------------------------------------------------- Giant


def test_g04_giant_targets_buildings_only_damage_and_hit_speed() -> None:
    hits = tower_hits("Giant", 3.25, 18.5)
    assert {d for _, d in hits} == {253}  # PIN (reference pending)
    assert gaps(hits) == {30}  # ref: hit speed 1.5 s
    b = board(H, G, spawns=[(RED, "Giant", tiles(3.25), tiles(18.5)), (BLUE, "Knight", tiles(4), tiles(12))])
    knight = b.units("Knight")[0].uid
    assert knight not in targets_seen(b, b.units("Giant")[0].uid, 200)


def test_g05_cannon_pulls_giant_and_protects_tower() -> None:
    b = board(H, G, spawns=[(RED, "Giant", tiles(3.25), tiles(18.5)), (BLUE, "Cannon", tiles(7), tiles(11))])
    cannon = b.units("Cannon")[0].uid
    seen = set()
    giant = b.units("Giant")[0].uid
    for _ in range(400):
        b.step(1)
        g = b.entity(giant)
        if g is None or b.entity(cannon) is None:
            break
        seen.add(g.target_uid)
    assert cannon in seen
    assert b.tower_hp(BLUE)[1] == PRINCESS_HP  # the Giant spent its time on the Cannon


def test_g06_movement_speed_classes() -> None:
    """Live-game speed classes: Giant slow (45), Knight/Archers medium (60), Minions fast (90),
    Hog very fast (120). The engine's ratios must match; absolute tiles/s are PINs."""
    def speed(card: str, deck_red: list[str]) -> float:
        b = board(H, deck_red, spawns=[(RED, card, tiles(9), tiles(24))])
        uid = b.units(card)[0].uid
        b.step(20)
        e0 = b.entity(uid)
        x0, y0 = e0.x, e0.y
        b.step(20)
        e1 = b.entity(uid)
        return ((e1.x - x0) ** 2 + (e1.y - y0) ** 2) ** 0.5 / TILE  # tiles per second (20 ticks = 1 s)

    s = {c: speed(c, G) for c in ("Giant", "Knight", "Archer", "Minions")}
    s["HogRider"] = speed("HogRider", H)
    assert s["Knight"] == pytest.approx(s["Archer"], rel=0.01)
    assert s["Minions"] / s["Knight"] == pytest.approx(1.5, rel=0.03)
    assert s["HogRider"] / s["Knight"] == pytest.approx(2.0, rel=0.03)
    assert s["Giant"] / s["Knight"] == pytest.approx(0.75, rel=0.05)
    assert s["Knight"] == pytest.approx(1.188, abs=0.01)  # PIN: medium speed in tiles/s


# ---------------------------------------------------------------------------- Minions


def test_g07_minions_fly_over_ground_counters() -> None:
    hits = tower_hits("Minions", 3.5, 14)
    assert hits and hits[0][1] == 107  # PIN (reference pending)
    # Immune to The Log (rolls along the ground).
    b = board(lead(H, "Log"), G, spawns=[(RED, "Minions", tiles(9), tiles(12)), (RED, "Minions", tiles(9.6), tiles(12.5))])
    uids = [u.uid for u in b.units("Minions")]
    b.play(BLUE, "Log", tiles(9.5), tiles(9.5))
    b.step(10)
    assert all(b.entity(u) is not None and b.entity(u).hp == 230 for u in uids)
    # The Cannon ignoring air is f09 (Hog fidelity); Musketeer + tower defend a Minions push.
    b = board(H, G, spawns=[(RED, "Minions", tiles(4), tiles(16)), (RED, "Minions", tiles(3.4), tiles(16.4)),
                            (RED, "Minions", tiles(4.6), tiles(16.4)), (BLUE, "Musketeer", tiles(4.5), tiles(9))])
    s = b.run_until(lambda s: not b.units("Minions"), 400)
    assert s is not None and b.units("Musketeer", BLUE) and b.tower_hp(BLUE)[1] == PRINCESS_HP


# ---------------------------------------------------------------------------- Zap


def test_g08_zap_damage_stun_and_small_unit_kills() -> None:
    b = board(lead(G, "Zap"), H, spawns=[(RED, "Knight", tiles(9), tiles(24)), (RED, "Skeletons", tiles(10), tiles(24)),
                                        (RED, "Skeletons", tiles(10.5), tiles(24.3)), (RED, "IceSpirits", tiles(8.4), tiles(24.5))])
    knight = b.units("Knight")[0].uid
    spirit = b.units("IceSpirits")[0].uid
    r = b.play(BLUE, "Zap", tiles(9.5), tiles(24.5))
    assert r.status == DeployStatus.OK
    s = b.run_until(lambda s: b.entity(knight).hp < 1766, 10)
    assert s is not None and s.tick - r.tick <= 3  # near-instant
    k = b.entity(knight)
    assert 1766 - k.hp == 192  # PIN (reference pending)
    assert not b.units("Skeletons", RED)  # 81 HP: always dies to Zap
    # PIN (reference pending): Ice Spirit 215 HP survives a 192 Zap at equal level.
    assert b.entity(spirit) is not None and b.entity(spirit).hp == 215 - 192
    stunned = 1  # the landing tick
    while b.entity(knight).stun_ticks > 0:
        b.step(1)
        stunned += 1
    assert stunned == 10  # ref: stun 0.5 s


def test_g09_zap_reduced_crown_tower_damage() -> None:
    b = board(lead(G, "Zap"), H)
    t = b.tower(RED, 1)
    b.play(BLUE, "Zap", t.x, t.y)
    b.step(30)
    assert PRINCESS_HP - b.tower_hp(RED)[1] == 48  # ref: official, June 2026 balance (58 -> 48)


@pytest.mark.parametrize("offset", [5, 25])
def test_g10_zap_pauses_hog_attack_and_forces_retarget(offset: int) -> None:
    """Official model since 2017-03-13: 'All stun/freeze effects will now pause the target's
    attack, causing them to retarget when they resume' (engine key
    status.STUN_ATTACK_TIMER_MODEL = pause). So the next hit comes exactly one stun (10 ticks)
    late whatever point of the swing the Zap lands on, and the target is dropped meanwhile."""
    b = board(lead(G, "Zap"), H, spawns=[(RED, "HogRider", tiles(3.25), tiles(18.5))])
    assert b.engine.calibration.value("status.STUN_ATTACK_TIMER_MODEL") == "pause"
    hog = b.units("HogRider")[0].uid
    last, hits, zapped, dropped = PRINCESS_HP, [], False, False
    for _ in range(300):
        b.step(1)
        h = b.entity(hog)
        hp = b.tower_hp(BLUE)[1]
        if hp < last:
            hits.append(b.tick)
            last = hp
        if len(hits) == 1 and not zapped and b.tick - hits[0] == offset:
            b.play(BLUE, "Zap", h.x, h.y)
            zapped = True
        dropped |= zapped and h.target_uid == -1
        if len(hits) == 2:
            break
    assert hits[1] - hits[0] == 32 + 10
    assert dropped


# ---------------------------------------------------------------------------- matchup-critical


def test_g11_giant_musketeer_push_vs_cannon_and_ice_golem() -> None:
    """The Cannon pulls the Giant, the Ice Golem draws the Musketeer, and the tower is far
    healthier at a fixed time than against the same push undefended."""
    def run(defend: bool):
        sp = [(RED, "Giant", tiles(3.25), tiles(18.5)), (RED, "Musketeer", tiles(3.5), tiles(21))]
        if defend:
            sp += [(BLUE, "Cannon", tiles(7), tiles(11)), (BLUE, "IceGolemite", tiles(4), tiles(13.5))]
        b = board(H, G, spawns=sp)
        g, m = b.units("Giant")[0].uid, b.units("Musketeer", RED)[0].uid
        own = {n: (b.units(n, BLUE)[0].uid if b.units(n, BLUE) else None) for n in ("Cannon", "IceGolemite")}
        gt, mt = set(), set()
        for _ in range(300):
            b.step(1)
            if b.entity(g):
                gt.add(b.entity(g).target_uid)
            if b.entity(m):
                mt.add(b.entity(m).target_uid)
        return b.tower_hp(BLUE)[1], gt, mt, own

    hp_open, *_ = run(False)
    hp_def, gt, mt, own = run(True)
    assert own["Cannon"] in gt and own["IceGolemite"] in mt
    assert hp_def - hp_open >= 1500, (hp_open, hp_def)


def test_g12_fireball_on_archers_and_musketeer() -> None:
    """Fireball (688) kills both Archers (304) and leaves a Musketeer (721) on 33 HP."""
    b = board(lead(H, "Fireball"), G, spawns=[(RED, "Archer", tiles(9), tiles(24)), (RED, "Archer", tiles(10), tiles(24)),
                                             (RED, "Musketeer", tiles(9.5), tiles(25))])
    musk = b.units("Musketeer", RED)[0].uid
    assert b.entity(musk).hp == 721  # PIN (reference pending)
    b.play(BLUE, "Fireball", tiles(9.5), tiles(24.5))
    b.run_until(lambda s: not s.spells, 80)
    b.step(2)
    assert not b.units("Archer", RED)
    assert b.entity(musk).hp == 721 - 688
