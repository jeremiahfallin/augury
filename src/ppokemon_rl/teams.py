"""Team pools and Nessie-style mutations (Direction 2: real teams + species overrides).

Sources supported by `load_team_spec`:
- `"random"`: the engine's built-in random legal team generator (`VecEnv.from_random`).
- `"meta"`: Reg M-C official Regional Championships OTS pool (`../ppokemon-engine/pools/teams_meta.json`).
- `"mix"`: half tournament meta teams (weighted by tournament share) and half random teams.
- `<path.json>`: a JSON file containing either `{"teams": [...]}` (with optional `archetypes`
  weights) or a plain list of teams `[team1, team2, ...]`.

Nessie-style mutations (`mutate_frac > 0`):
- Set mutations: stat-point (EV) perturbation within Champions' 0..32 / 66-total budget, plus
  occasional swaps of held items, abilities, and moves drawn from the pool.
- Species overrides (engine task R05): battle-scoped `baseStats` multiplied by N(1, 0.05)
  (clamped 1..255) and occasional single-type swaps across the 18 types, applied to every
  species in the pool and its `otherFormes` (so Mega Evolutions are mutated too).
"""

import copy
import json
import random
from pathlib import Path

import ppk_py

from .engine import ENGINE_DIR, random_seed

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
TYPES = (
    "Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison", "Ground",
    "Flying", "Psychic", "Bug", "Rock", "Ghost", "Dragon", "Dark", "Steel", "Fairy",
)
MAX_STAT_POINTS = 32  # Champions stat-point cap per stat
MAX_TOTAL_POINTS = 66  # Champions total stat-point budget
META_POOL_PATH = ENGINE_DIR / "pools" / "teams_meta.json"


def load_teams_json(path: Path) -> tuple[list[list[dict]], list[float]]:
    """Load teams and optional archetype weights from a JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        teams = data
        weights = [1.0] * len(teams)
    elif isinstance(data, dict) and "teams" in data:
        teams = data["teams"]
        archetypes = data.get("archetypes")
        if isinstance(archetypes, list) and len(archetypes) == len(teams):
            weights = [float(a.get("weight", 1.0)) for a in archetypes]
        else:
            weights = [1.0] * len(teams)
    else:
        raise ValueError(f"{path}: expected a JSON list of teams or a dict with 'teams'")
    if not teams:
        raise ValueError(f"{path}: team list is empty")
    return teams, weights


def expand_weighted(teams: list[list[dict]], weights: list[float], target_size: int,
                    rng: random.Random) -> list[list[dict]]:
    """Resample `teams` into a list of `target_size` entries proportional to `weights`,
    always including every base team at least once when `target_size >= len(teams)`."""
    if target_size <= len(teams):
        return list(teams)
    out = list(teams)
    extra = target_size - len(out)
    out.extend(rng.choices(teams, weights=weights, k=extra))
    return out


def _pool_vocab(teams: list[list[dict]]) -> tuple[list[str], list[str], list[str], set[str]]:
    items, abilities, moves, species = set(), set(), set(), set()
    for team in teams:
        for mon in team:
            if mon.get("item"):
                items.add(mon["item"])
            if mon.get("ability"):
                abilities.add(mon["ability"])
            for m in mon.get("moves") or ():
                if m:
                    moves.add(m)
            if mon.get("species"):
                species.add(mon["species"])
    return sorted(items), sorted(abilities), sorted(moves), species


def _mutate_evs(evs: dict | None, rng: random.Random) -> dict[str, int]:
    cur = {k: int((evs or {}).get(k, 0)) for k in STATS}
    for k in STATS:
        cur[k] = max(0, min(MAX_STAT_POINTS, cur[k] + int(round(rng.gauss(0, 4)))))
    total = sum(cur.values())
    if total > MAX_TOTAL_POINTS:
        scale = MAX_TOTAL_POINTS / total
        cur = {k: int(v * scale) for k, v in cur.items()}
    return cur


def mutate_team(team: list[dict], rng: random.Random, items: list[str], abilities: list[str],
                moves: list[str], swap_prob: float = 0.08) -> list[dict]:
    """Return a Nessie-style mutated copy of `team` (perturbed stat points + occasional
    ability, move and non-Mega-stone item swaps)."""
    out = copy.deepcopy(team)
    for mon in out:
        mon["evs"] = _mutate_evs(mon.get("evs"), rng)
        # Keep Mega Stones intact (their names end with 'ite' / 'ite X' / 'ite Y' / 'ite Z')
        # so Mega-capable tournament sets keep exercising Mega Evolution.
        item = mon.get("item") or ""
        is_mega_stone = "ite" in item.split()[0].lower() if item else False
        if items and not is_mega_stone and rng.random() < swap_prob:
            mon["item"] = rng.choice(items)
        if abilities and rng.random() < swap_prob:
            mon["ability"] = rng.choice(abilities)
        mon_moves = mon.get("moves") or []
        if moves and mon_moves and rng.random() < swap_prob:
            idx = rng.randrange(len(mon_moves))
            cand = rng.choice(moves)
            if cand not in mon_moves:
                mon_moves[idx] = cand
    return out


_SPECIES_CACHE: dict[str, dict | None] = {}


def _get_species(name: str) -> dict | None:
    if name not in _SPECIES_CACHE:
        try:
            _SPECIES_CACHE[name] = ppk_py.species_data(name)
        except ValueError:
            _SPECIES_CACHE[name] = None
    return _SPECIES_CACHE[name]


def sample_species_overrides(species_names: set[str], rng: random.Random, stat_sigma: float = 0.05,
                             type_prob: float = 0.05) -> dict[str, dict]:
    """Sample a battle-scoped `species_overrides` dict (R05) for every species in
    `species_names` and its `otherFormes`: base stats * N(1, stat_sigma) clamped to 1..255,
    plus occasional single-type mutations."""
    all_names: set[str] = set()
    for name in sorted(species_names):
        sp = _get_species(name)
        if sp is None:
            continue
        all_names.add(sp["name"])
        all_names.update(sp["otherFormes"])

    overrides: dict[str, dict] = {}
    for name in sorted(all_names):
        sp = _get_species(name)
        if sp is None:
            continue
        base = sp["baseStats"]
        new_stats = {
            s: max(1, min(255, int(round(base[s] * rng.gauss(1.0, stat_sigma)))))
            for s in STATS
        }
        entry: dict = {"baseStats": new_stats}
        if rng.random() < type_prob:
            types = list(sp["types"])
            slot = rng.randrange(len(types))
            choices = [t for t in TYPES if t not in types]
            if choices:
                types[slot] = rng.choice(choices)
                entry["types"] = types
        overrides[name] = entry
    return overrides


def build_team_pool(spec: str, rng: random.Random, *, mutate_frac: float = 0.0,
                    pool_size: int = 2048, meta_frac: float = 0.7,
                    swap_prob: float = 0.08) -> tuple[ppk_py.TeamPool | None, set[str]]:
    """Build a `TeamPool` (or `None` for pure engine `"random"`) and the set of species
    names in it (for R05 `species_overrides`).

    When `spec == "mix"`, combines `meta_frac` Reg M-C tournament teams (weighted by tournament
    share) with `1 - meta_frac` fresh `random_team` sets without duplicate resampling.
    When `mutate_frac > 0`, that fraction of pool entries are Nessie-style set mutations.
    """
    unique_exact = False
    if spec == "random":
        if mutate_frac <= 0:
            return None, set()
        # Materialize a pool of random legal teams so we can mutate sets and collect species.
        base = [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(pool_size)]
        weights = [1.0] * len(base)
        unique_exact = True
    elif spec == "meta":
        base, weights = load_teams_json(META_POOL_PATH)
    elif spec == "mix":
        meta, meta_w = load_teams_json(META_POOL_PATH)
        n_meta = max(1, min(pool_size - 1, int(round(pool_size * meta_frac)))) if pool_size > 1 else 1
        meta_expanded = (expand_weighted(meta, meta_w, n_meta, rng) if n_meta >= len(meta)
                         else rng.choices(meta, weights=meta_w, k=n_meta))
        rand_teams = [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(pool_size - len(meta_expanded))]
        base = meta_expanded + rand_teams
        weights = [1.0] * len(base)
        unique_exact = True
    else:
        base, weights = load_teams_json(Path(spec))

    items, abilities, moves, species = _pool_vocab(base)
    n_mut = int(round(pool_size * mutate_frac)) if mutate_frac > 0 else 0
    n_clean = max(0, pool_size - n_mut)
    if unique_exact and len(base) == pool_size:
        # Preserve 100% of freshly generated random teams without lossy with-replacement draws.
        order = list(base)
        rng.shuffle(order)
        teams = order[:n_clean]
        mut_sources = order[n_clean:]
    else:
        if n_clean == 0:
            teams = []
        elif n_clean >= len(base):
            teams = expand_weighted(base, weights, n_clean, rng)
        else:
            teams = rng.choices(base, weights=weights, k=n_clean)
        mut_sources = rng.choices(base, weights=weights, k=n_mut) if n_mut > 0 else []
    if mut_sources:
        # Enrich mutation vocab with random legal sets if the base pool is small.
        if len(items) < 20:
            extra_items, extra_ab, extra_mv, _ = _pool_vocab(
                [ppk_py.random_team(random_seed(rng), fast=True) for _ in range(32)]
            )
            items = sorted(set(items) | set(extra_items))
            abilities = sorted(set(abilities) | set(extra_ab))
            moves = sorted(set(moves) | set(extra_mv))
        for src in mut_sources:
            teams.append(mutate_team(src, rng, items, abilities, moves, swap_prob=swap_prob))
    return ppk_py.TeamPool(teams), species


def build_species_overrides_list(n: int, species: set[str], mutate_frac: float,
                                 rng: random.Random, *, stat_sigma: float = 0.05,
                                 type_prob: float = 0.05) -> list[dict | None] | None:
    """Per-slot `species_overrides` list for `VecEnv(..., species_overrides=...)`: `mutate_frac`
    of slots get independent R05 base-stat/type mutations, the rest get `None`."""
    if mutate_frac <= 0 or not species:
        return None
    n_mut = int(round(n * mutate_frac))
    if n_mut <= 0:
        return None
    # Share a handful of distinct mutated dexes across mutated slots so VecEnv startup stays fast
    # while still exposing the policy to many different mutated Pokémon per update.
    n_variants = min(n_mut, 32)
    variants = [
        sample_species_overrides(species, rng, stat_sigma=stat_sigma, type_prob=type_prob)
        for _ in range(n_variants)
    ]
    out: list[dict | None] = [None] * n
    for i in range(n_mut):
        out[i] = variants[i % n_variants]
    rng.shuffle(out)
    return out
