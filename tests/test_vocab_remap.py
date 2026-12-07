"""Unit tests for active-regulation detection, Showdown format auto-detection, and
name-aligned checkpoint vocab remapping across regulations (e.g. Reg M-C -> Reg M-D)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import ppk_py
import torch

from ppokemon_rl import auxiliary, engine, ppo, showdown
from ppokemon_rl.agent import (
    AgentConfig,
    load_agent,
    make_agent,
    remap_state_dict_vocab,
    save_agent,
)
from ppokemon_rl.cts import cts_dex_maps


def test_active_regulation_and_dex_vocab_match_compiled_engine() -> None:
    reg_dir = engine.active_regulation_dir()
    assert reg_dir is not None and reg_dir.is_dir()
    fmt = engine.active_format_id()
    assert fmt.startswith("gen9championsvgc2026reg")
    if importlib.util.find_spec("poke_env") is not None:
        from ppokemon_rl import showdown_bench

        assert showdown_bench.FORMAT == fmt

    vocab = engine.active_dex_vocab()
    assert set(vocab.keys()) == {"species", "moves", "abilities", "items", "conditions"}
    assert all(v[0] == "" for v in vocab.values())

    # Every species and move index in active_dex_vocab() must match Rust ppk_py.dex_lookup 1-to-1.
    for i, sp_id in enumerate(vocab["species"]):
        if i > 0:
            assert ppk_py.dex_lookup("species", sp_id) == i
    for i, mv_id in enumerate(vocab["moves"]):
        if i > 0:
            assert ppk_py.dex_lookup("move", mv_id) == i

    # Probed item and ability IDs from cts_dex_maps must match 1-to-1 as well.
    dm = cts_dex_maps("none")
    ab_idx = {name: i for i, name in enumerate(vocab["abilities"]) if i > 0}
    it_idx = {name: i for i, name in enumerate(vocab["items"]) if i > 0}
    for name, idx in dm.ability_to_id.items():
        if name in ab_idx:
            assert ab_idx[name] == idx
    for name, idx in dm.item_to_id.items():
        if name in it_idx:
            assert it_idx[name] == idx


def test_save_and_load_agent_embeds_vocab_and_noop_roundtrips(tmp_path: Path) -> None:
    cfg = AgentConfig(
        arch="transformer",
        d_model=64,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=2,
        aux=auxiliary.parse_heads("all,cts"),
        cts=True,
    )
    agent = make_agent(cfg)
    ckpt_path = tmp_path / "cts.pt"
    save_agent(ckpt_path, agent, run="unit-test", update=1)

    loaded, meta = load_agent(ckpt_path, "cpu")
    assert "dex_vocab" in meta
    assert meta["dex_vocab"] == engine.active_dex_vocab()
    assert "_vocab_remapped" not in meta
    for k, v in agent.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v)


def test_remap_state_dict_vocab_aligns_shifted_ids_across_regulation_upgrade() -> None:
    """Simulate a Reg M-C -> Reg M-D upgrade where new species/items/abilities/moves/conditions
    are inserted alphabetically (both growing *_VOCAB and shifting existing indices)."""
    dst_vocab = engine.active_dex_vocab()
    # Construct a smaller "old" vocab by removing early-alphabet entries so every surviving
    # entry shifts to a LARGER index in `dst_vocab` (exact mirror of M-C -> M-D!).
    removed = {
        "species": dst_vocab["species"][1:6],
        "items": dst_vocab["items"][1:5],
        "abilities": dst_vocab["abilities"][1:4],
        "moves": dst_vocab["moves"][1:7],
        "conditions": dst_vocab["conditions"][1:3],
    }
    src_vocab = {
        ns: [""] + [x for x in names[1:] if x not in removed[ns]]
        for ns, names in dst_vocab.items()
    }

    cfg = AgentConfig(
        arch="transformer",
        d_model=64,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=2,
        aux=auxiliary.parse_heads("all,cts"),
        cts=True,
    )
    target_agent = make_agent(cfg)
    target_init = copy.deepcopy(target_agent.state_dict())

    # Build a synthetic old-regulation state_dict with smaller vocab tensors and unique sentinel values.
    old_sd = copy.deepcopy(target_init)
    shrink_map = {
        "species_emb.weight": ("species", len(removed["species"])),
        "item_emb.weight": ("items", len(removed["items"])),
        "ability_emb.weight": ("abilities", len(removed["abilities"])),
        "move_enc.id_emb.weight": ("moves", len(removed["moves"])),
        "aux.foe_item.weight": ("items", len(removed["items"])),
        "aux.foe_item.bias": ("items", len(removed["items"])),
        "aux.foe_ability.weight": ("abilities", len(removed["abilities"])),
        "aux.foe_ability.bias": ("abilities", len(removed["abilities"])),
        "aux.foe_moves.weight": ("moves", len(removed["moves"])),
        "aux.foe_moves.bias": ("moves", len(removed["moves"])),
    }
    torch.manual_seed(12345)
    for k, (_, drop) in shrink_map.items():
        t = old_sd[k]
        new_shape = (t.shape[0] - drop,) + tuple(t.shape[1:])
        old_sd[k] = torch.randn(new_shape, dtype=t.dtype)
    # Fixed-size cond_emb (1024) also shifts when conditions change!
    old_sd["cond_emb.weight"] = torch.randn_like(old_sd["cond_emb.weight"])

    remapped, info = remap_state_dict_vocab(
        old_sd, target_agent, src_vocab=src_vocab, dst_vocab=dst_vocab,
    )
    assert info["remapped"] is True
    assert set(info["matched"].keys()) == {"species", "items", "abilities", "moves", "conditions"}

    # Load into target_agent without error
    target_agent.load_state_dict(remapped)

    # Check exact alignment: every surviving entity moved to its shifted index; every new entity
    # kept target_init's fresh initialization (including foe_moves.bias == -4.5!).
    for key, ns in (
        ("species_emb.weight", "species"),
        ("item_emb.weight", "items"),
        ("ability_emb.weight", "abilities"),
        ("move_enc.id_emb.weight", "moves"),
        ("cond_emb.weight", "conditions"),
        ("aux.foe_item.weight", "items"),
        ("aux.foe_item.bias", "items"),
        ("aux.foe_ability.weight", "abilities"),
        ("aux.foe_ability.bias", "abilities"),
        ("aux.foe_moves.weight", "moves"),
        ("aux.foe_moves.bias", "moves"),
    ):
        # Row 0 preserved from old checkpoint
        assert torch.equal(remapped[key][0], old_sd[key][0]), key
        # Removed (newly added in dst) entries keep fresh initialization from target_init
        for new_name in removed[ns]:
            new_idx = dst_vocab[ns].index(new_name)
            assert torch.equal(remapped[key][new_idx], target_init[key][new_idx]), (key, new_name)
            if key == "aux.foe_moves.bias":
                assert float(remapped[key][new_idx]) == -4.5
        # Surviving entries match their old index's weights at the new shifted index
        sample_names = [src_vocab[ns][1], src_vocab[ns][len(src_vocab[ns]) // 2], src_vocab[ns][-1]]
        for name in sample_names:
            old_i = src_vocab[ns].index(name)
            new_i = dst_vocab[ns].index(name)
            assert new_i > old_i  # shifted!
            assert torch.equal(remapped[key][new_i], old_sd[key][old_i]), (key, name, old_i, new_i)


def test_infer_checkpoint_vocab_recovers_legacy_checkpoint() -> None:
    cfg = AgentConfig(arch="transformer", d_model=32, n_heads=4, prelude_layers=1, core_layers=1, loops=1)
    agent = make_agent(cfg)
    inferred = engine.infer_checkpoint_vocab(agent.state_dict())
    assert inferred == engine.active_dex_vocab()


def test_ppo_load_resume_handles_resized_cts_vocab_cleanly(tmp_path: Path, monkeypatch) -> None:
    """`ppo.load_resume` should remap weights and reset optimizer cleanly when a checkpoint's
    CTS aux widths / dex_vocab differ from the active engine."""
    dst_vocab = engine.active_dex_vocab()
    # Swap two adjacent species in src_vocab to force a non-trivial remap with same tensor shape
    src_vocab = copy.deepcopy(dst_vocab)
    src_vocab["species"][1], src_vocab["species"][2] = src_vocab["species"][2], src_vocab["species"][1]

    cfg = AgentConfig(
        arch="transformer",
        d_model=32,
        n_heads=4,
        prelude_layers=1,
        core_layers=1,
        loops=1,
        aux=auxiliary.parse_heads("all,cts"),
        cts=True,
    )
    src_agent = make_agent(cfg)
    with torch.no_grad():
        src_agent.species_emb.weight[1].fill_(1.25)
        src_agent.species_emb.weight[2].fill_(-2.50)
    opt_src = torch.optim.Adam(src_agent.parameters(), lr=1e-4)
    ckpt_path = tmp_path / "src.pt"
    # Simulate an older checkpoint with different recorded aux width & swapped dex_vocab
    save_agent(ckpt_path, src_agent, optimizer=opt_src.state_dict(), dex_vocab=src_vocab, run="old", update=42)

    dst_agent = make_agent(cfg)
    opt_dst = torch.optim.Adam(dst_agent.parameters(), lr=1e-4)
    info = ppo.load_resume(str(ckpt_path), dst_agent, opt_dst, "cpu")
    assert info["optimizer"] is False  # optimizer cleanly reset on vocab remap
    assert info["vocab_remapped"] is not None and info["vocab_remapped"]["remapped"] is True
    # Swapped species rows landed at their canonical indices!
    assert torch.allclose(dst_agent.species_emb.weight[1], torch.full((32,), -2.50))
    assert torch.allclose(dst_agent.species_emb.weight[2], torch.full((32,), 1.25))


def test_validator_refuses_respects_greninja_bond_legality(monkeypatch) -> None:
    team = [{"species": "Greninja", "ability": "Battle Bond", "moves": ["Protect"]}]
    monkeypatch.setattr(showdown, "greninja_bond_legal", lambda: False)
    assert showdown.validator_refuses(team) is True
    monkeypatch.setattr(showdown, "greninja_bond_legal", lambda: True)
    assert showdown.validator_refuses(team) is False
