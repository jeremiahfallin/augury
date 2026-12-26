"""RL training and search on the ppokemon battle engine (Pokémon Champions VGC Reg M-C / M-D).

- `engine`: active engine/regulation inspection, canonical dex vocab, and battle seeds.
- `features`, `structured`, `actions`: flat v2 & R17 structured observations, legal action encoding.
- `agent`, `transformer`, `batched_transformer`: MLP and Looped Entity Transformer policies/critics.
- `teams`, `limitless`: Reg M-C/M-D meta pools, Limitless OTS scraper, VGC generator, and mutations.
- `arena`, `ppo`, `league`, `cts`, `search`, `belief`, `cts_belief`, `evaluate`, `showdown_bench`:
  batched self-play, league PPO, Closed Team Sheets, Nash search, belief tracking, and evaluation.
"""
