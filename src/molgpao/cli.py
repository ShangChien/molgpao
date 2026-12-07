"""Command-line interface for listing, downloading, and sampling with MolGPAO models."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence
import numpy as np
import torch

from .engine import LoomUni3DARGenerator as MolGPAOEngine
from .hub import PRETRAINED_MODELS, download_pretrained, list_pretrained_models


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def _cmd_list(_args: argparse.Namespace) -> int:
    models = list_pretrained_models()
    print(f"{'MODEL':<24} {'DOMAIN':<12} {'LEVEL':>5} {'SIZE':>8}  DESCRIPTION")
    print("-" * 100)
    for spec in models.values():
        print(f"{spec.name:<24} {spec.domain:<12} L={spec.merge_level:<3d} {spec.size_mb:>6.1f}MB  {spec.description}")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    targets = list(PRETRAINED_MODELS.keys()) if args.all else list(args.models)
    if not targets:
        print("Specify one or more model names or pass --all.", file=sys.stderr)
        return 2
    for name in targets:
        path = download_pretrained(
            name,
            cache_dir=args.cache_dir,
            force_download=args.force,
        )
        print(f"[ok] {name} -> {path}")
    return 0


def _parse_props(prop_items: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in prop_items:
        if "=" not in item:
            raise ValueError(f"Expected --prop NAME=VALUE, got '{item}'")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def _cmd_sample(args: argparse.Namespace) -> int:
    from rdkit import Chem

    device = _resolve_device(args.device)
    engine, _meta = MolGPAOEngine.from_pretrained(
        args.model,
        device=device,
        batch_size=max(1, int(args.n_mols)),
        cache_dir=args.cache_dir,
    )

    bsz = int(args.n_mols)
    if args.prop:
        targets = _parse_props(args.prop)
        targets_norm, active_mask = engine.encode_property_targets(targets, batch_size=bsz, device=device)
    else:
        targets_norm = torch.zeros((bsz, len(engine.target_cols)), dtype=torch.float32, device=device)
        active_mask = torch.zeros((bsz, len(engine.target_cols)), dtype=torch.bool, device=device)

    atom_budget = None
    if args.n_atoms is not None:
        atom_budget = np.full((bsz,), float(args.n_atoms), dtype=np.float32)

    mols, funnel = engine.generate_single_speculative(
        targets_norm,
        active_mask,
        speculative_scale=int(args.speculative_scale),
        atom_budget=atom_budget,
        seed=int(args.seed),
        enable_internal_tree=not bool(args.no_tree),
        enable_post_tree_refiner=not bool(args.no_refiner),
        cfg_scale=float(args.cfg_scale),
        use_bf16=bool(device.type == "cuda"),
    )

    valid_mols: List[Chem.Mol] = []
    n_conn = 0
    for idx, mol in enumerate(mols):
        if mol is not None:
            mol.SetProp("_Name", f"molgpao_{idx:04d}")
            valid_mols.append(mol)
            if len(Chem.GetMolFrags(mol)) == 1:
                n_conn += 1

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = Chem.SDWriter(str(out_path))
        for mol in valid_mols:
            writer.write(mol)
        writer.close()
        print(f"Wrote {len(valid_mols)}/{len(mols)} valid 3D molecules to {out_path}")

    print(
        f"Summary ({args.model}, device={device}, funnel={funnel[0]}->{funnel[1]}->{funnel[2]}): "
        f"valid={len(valid_mols)}/{len(mols)} ({100.0 * len(valid_mols) / max(len(mols), 1):.1f}%), "
        f"connected={n_conn}/{len(mols)} ({100.0 * n_conn / max(len(mols), 1):.1f}%)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="molgpao",
        description="MolGPAO: Standalone Speculative Autoregressive Octree 3D Molecular Generator CLI.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List official MolGPAO bundled release models.")
    p_list.set_defaults(func=_cmd_list)

    p_dl = sub.add_parser("download", help="Download and SHA-256 verify official checkpoints from GitHub Releases.")
    p_dl.add_argument("models", nargs="*", help="Model names or aliases (e.g. molgpao-geom-drugs, oe62, qm9)")
    p_dl.add_argument("--all", action="store_true", help="Download all official release weights")
    p_dl.add_argument("--cache-dir", type=Path, default=None)
    p_dl.add_argument("--force", action="store_true", help="Re-download even if cached")
    p_dl.set_defaults(func=_cmd_download)

    p_samp = sub.add_parser("sample", help="Generate 3D molecules with speculative octree decoding and optional SDF export.")
    p_samp.add_argument("--model", type=str, default="molgpao-qm9-k6", help="Model name, alias, or local path")
    p_samp.add_argument("-n", "--n-mols", type=int, default=4, help="Number of molecules to generate")
    p_samp.add_argument("--n-atoms", type=int, default=None, help="Optional target heavy/total atom budget")
    p_samp.add_argument("--speculative-scale", "-k", type=int, default=4, help="Speculative search tier K (1, 2, 4, 8, 12, 16)")
    p_samp.add_argument("--prop", action="append", default=[], help="Conditional property target NAME=VALUE (repeatable)")
    p_samp.add_argument("--cfg-scale", type=float, default=2.0)
    p_samp.add_argument("--no-tree", action="store_true", help="Disable internal speculative octree pruning")
    p_samp.add_argument("--no-refiner", action="store_true", help="Disable sub-millisecond SE(3) seam refiner")
    p_samp.add_argument("--device", type=str, default="auto")
    p_samp.add_argument("--seed", type=int, default=42)
    p_samp.add_argument("--cache-dir", type=Path, default=None)
    p_samp.add_argument("-o", "--output", type=Path, default=None, help="Optional output SDF file path")
    p_samp.set_defaults(func=_cmd_sample)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
