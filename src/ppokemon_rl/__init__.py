"""RL training on the ppokemon battle engine.

- `engine`: which engine build this is (log it with every run) and battle seeds.
- `samples`: send a sample of training battles to the server's fuzz campaign.
- `example`: a short tour of the engine's Python API (`uv run ppk-example`).
- The PPO agent: `features` (observation → inputs), `actions` (legal choices → logits),
  `agent` (the network), `arena` (batched battles), `ppo` (`uv run ppk-train`) and
  `evaluate` (`uv run ppk-eval`).
"""
