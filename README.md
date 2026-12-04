# clash-royale-ai

An offline reinforcement-learning agent for a Clash Royale–style card battler, trained entirely in simulation with [RoyaleGym](https://pypi.org/project/royalegym/) / RoyaleSim. It starts with a single deck (Hog 2.6). The long-term goal is a deck-agnostic agent.

This project never interacts with the live game.

## Status

**Phase P2: Hog 2.6 RL (starting).** P0 (simulator and environment verification) and P1 (baselines) are complete. Three decks are audited and admitted as opponents (Hog 2.6, Starter Giant, a Tesla control deck); scripted pilots have measured strength ratings; train/validation/test deck splits are frozen (`deck_splits_v1`) with held-out combinations of familiar cards. Imitation learning was skipped: training goes straight to masked PPO. The test suite covers installation, the action/mask contract, fair observations, seat mapping and symmetry, replay determinism, match-end rules, reward-shaping math, deck splits, the benchmark registry, the trainer audit, card-fidelity fixtures for all three decks, the scripted pilots and the baseline tooling. No neural-network training has started yet.

## Docs

- The design spec (`docs/MASTER_PLAN.md`) is kept locally and is not published in this repo.

## Setup (Windows 11, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# CPU-only PyTorch (no NVIDIA GPU on the dev machine):
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev,train]"
.\.venv\Scripts\python.exe scripts\verify_install.py
```

## Common commands

```powershell
.\.venv\Scripts\python.exe -m pytest -q             # full suite (~1 min on CPU)
.\.venv\Scripts\python.exe scripts\play_random.py   # seeded Hog 2.6 match -> verified replay + manifest in runs/
.\.venv\Scripts\python.exe scripts\run_baselines.py # pilot round-robin on frozen validation seeds -> runs/p1_baselines
```

## Layout

- `src/royale_ai/adapters/`: the RoyaleGym boundary (seats, action schema `tiles_18x32_v1`, episode ends)
- `src/royale_ai/observations/`: the seat-symmetry adapter (works around simulator issue KB-001)
- `src/royale_ai/scenarios/harness.py`: raw-engine harness for card-fidelity fixtures
- `src/royale_ai/training/pbrs.py`: outcome reward, potential-based shaping, physical-time discounting
- `src/royale_ai/benchmarks/`: benchmark, scenario and deck-split registries; frozen seed manifests
- `configs/`: decks, benchmarks, scenarios, deck splits, seeds
- `runs/` (gitignored): replays and run manifests
