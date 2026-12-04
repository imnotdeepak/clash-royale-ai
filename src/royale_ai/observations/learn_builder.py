"""KB-001 seat-symmetry adapter as a RoyaleGym observation builder (D-005, MASTER_PLAN §6.2).

RoyaleLearn builds its environments from component paths, so the adapter that the evaluation
code applies after the fact (``symmetry.SymmetricObservations``) is applied here inside
``build``: the learner's ``action_mask`` (which it samples from) and its ``spatial`` planes are
already symmetrized. The narrowed mask is a subset of the env's, so every sampled action stays
legal. Name it in a run config as
``royale_ai.observations.learn_builder.SymmetricSpatialObsBuilder``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from royalegym.obs import SpatialObsBuilder

from royale_ai.observations.symmetry import ENEMY_KING_BOX, ENEMY_TROOP_ZONE_CHANNEL, own_king_box_actions


class SymmetricSpatialObsBuilder(SpatialObsBuilder):
    def bind(self, engine, action_parser) -> None:
        super().bind(engine, action_parser)
        self._troop_ids = {c.card_id for c in engine.cards() if c.card_kind == "TROOP"}
        self._zone = list(self.channel_names()).index(ENEMY_TROOP_ZONE_CHANNEL)

    def build(self, state, team: int, action_mask: np.ndarray) -> dict[str, Any]:
        slots = [i for i, cid in enumerate(state.players[team].hand) if cid in self._troop_ids]
        mask = np.array(action_mask, copy=True)
        if slots:
            mask[own_king_box_actions(slots)] = 0
        out = super().build(state, team, mask)
        out["spatial"][self._zone][ENEMY_KING_BOX] = 0
        return out
