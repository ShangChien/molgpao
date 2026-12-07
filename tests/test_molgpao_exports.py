"""Verify zero-Loom standalone imports and core modules for uni3dar-mol."""

import torch
from molgpao import (
    LoomConditioner,
    OctreeElementProcessCritic,
    OctreeProcessCritic,
    PostTreeGraphRefiner,
    TwoStageOctreeProcessCritic,
    MolGPAOEngine,
    ValenceReconciler,
)


def test_public_exports_and_modules() -> None:
    assert MolGPAOEngine is not None
    assert ValenceReconciler is not None
    cond = LoomConditioner(emb_dim=64, num_props=2, num_layers=2)
    vals = torch.randn(3, 2)
    mask = torch.ones(3, 2, dtype=torch.bool)
    gc, has_any = cond.encode_condition(vals, mask)
    assert gc.shape == (3, 64)
    assert bool(has_any.all())
    ref = PostTreeGraphRefiner(d_model=64, n_layers=2)
    assert sum(p.numel() for p in ref.parameters()) > 0
    c1 = OctreeProcessCritic(emb_dim=64, num_targets=2, hidden_dim=64)
    c2 = OctreeElementProcessCritic(emb_dim=64, num_targets=2)
    two = TwoStageOctreeProcessCritic(c1, c2)
    assert two is not None


def test_hub_registry_cli_and_safetensors_roundtrip(tmp_path) -> None:
    from molgpao import (
        PRETRAINED_MODELS,
        list_pretrained_models,
        resolve_model_name,
    )
    from molgpao.cli import main as cli_main

    models = list_pretrained_models()
    assert len(models) == 3
    assert set(models.keys()) == set(PRETRAINED_MODELS.keys())
    assert resolve_model_name("geom") == "molgpao-geom-drugs"
    assert resolve_model_name("oe62") == "molgpao-oe62-homo"
    assert resolve_model_name("qm9") == "molgpao-qm9-k6"
    for spec in models.values():
        assert len(spec.sha256) == 64
        assert spec.url.endswith(spec.filename)

    assert cli_main(["list"]) == 0

    # Tiny standalone engine + refiner + 2-stage critic safetensors save / from_pretrained round-trip
    torch.manual_seed(42)
    backbone = MolGPAOEngine._build_backbone(
        merge_level=6,
        allowed_elements=["H", "C", "N", "O", "F"],
        batch_size=2,
        emb_dim=64,
        num_head=4,
        layer=2,
        ffn_multiple=2,
    )
    engine = MolGPAOEngine(
        backbone=backbone,
        target_cols=["alpha", "mu"],
        target_units=["Bohr^3", "D"],
        mean=[75.0, 2.7],
        scale=[8.0, 1.5],
        lora_rank=4,
        lora_alpha=8.0,
    )
    engine.post_tree_refiner = PostTreeGraphRefiner(num_atom_classes=128, d_model=32, n_heads=2, n_layers=1)
    c1 = OctreeProcessCritic(emb_dim=64, num_targets=2, hidden_dim=32)
    c2 = OctreeElementProcessCritic(emb_dim=64, num_targets=2, hidden_dim=32)
    engine.process_critic = TwoStageOctreeProcessCritic(c1, c2)

    st_path = tmp_path / "tiny_molgpao.safetensors"
    engine.save_checkpoint(st_path, extra_metadata={"tag": "unit_test"})
    loaded, meta = MolGPAOEngine.from_pretrained(st_path, device="cpu", batch_size=2)
    assert meta["target_cols"] == ["alpha", "mu"]
    assert meta["metadata"]["tag"] == "unit_test"
    assert loaded.post_tree_refiner is not None
    assert loaded.process_critic is not None

    t_norm, mask = loaded.encode_property_targets({"alpha": 83.0}, batch_size=2)
    assert torch.allclose(t_norm[:, 0], torch.ones(2))
    assert bool(mask[:, 0].all()) and not bool(mask[:, 1].any())

    for k, v in engine.state_dict().items():
        assert torch.equal(v.cpu(), loaded.state_dict()[k].cpu())
    for k, v in engine.post_tree_refiner.state_dict().items():
        assert torch.equal(v.cpu(), loaded.post_tree_refiner.state_dict()[k].cpu())

