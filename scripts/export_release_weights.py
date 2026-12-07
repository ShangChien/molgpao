#!/usr/bin/env python3
"""Export pickle-free `.safetensors` MolGPAO bundled release weights + SHA256SUMS and verify bit-level parity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from molgpao import MolGPAOEngine  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _max_state_diff(sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor]) -> float:
    assert set(sd_a.keys()) == set(sd_b.keys()), "State dict key mismatch"
    return max((sd_a[k].float() - sd_b[k].float()).abs().max().item() for k in sd_a)


def export_all(pretrained_dir: Path, out_dir: Path, verify: bool = True) -> Dict[str, Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("molgpao-geom-drugs", pretrained_dir / "uni3dar_mol_geom_bundled.pt"),
        ("molgpao-oe62-homo", pretrained_dir / "uni3dar_mol_standalone_oe62_bundled.pt"),
        ("molgpao-qm9-k6", pretrained_dir / "uni3dar_mol_standalone_qm9_k6_bundled.pt"),
    ]
    manifest: Dict[str, Dict[str, Any]] = {}

    for name, src_path in specs:
        ref_engine, ref_payload = MolGPAOEngine.load_checkpoint(src_path, device="cpu", batch_size=4)
        extra_meta = dict(ref_payload.get("metadata") or {})
        extra_meta["model_name"] = name
        extra_meta["release_format"] = "molgpao_safetensors_v1"

        dst = out_dir / f"{name}.safetensors"
        ref_engine.save_checkpoint(dst, extra_metadata=extra_meta)
        dst.chmod(0o644)

        digest = _sha256(dst)
        size_mb = dst.stat().st_size / 1048576.0
        max_diff = 0.0
        if verify:
            exp_engine, exp_meta = MolGPAOEngine.from_pretrained(dst, device="cpu", batch_size=4)
            max_diff = max(
                _max_state_diff(ref_engine.state_dict(), exp_engine.state_dict()),
                _max_state_diff(ref_engine.post_tree_refiner.state_dict(), exp_engine.post_tree_refiner.state_dict()),
                _max_state_diff(
                    ref_engine.process_critic.stage1_critic.state_dict(),
                    exp_engine.process_critic.stage1_critic.state_dict(),
                ),
                _max_state_diff(
                    ref_engine.process_critic.stage2_critic.state_dict(),
                    exp_engine.process_critic.stage2_critic.state_dict(),
                ),
            )
            assert max_diff == 0.0, f"{name} tensor diff: {max_diff}"
            assert exp_meta["target_cols"] == ref_payload["target_cols"]
            assert exp_meta["target_units"] == ref_payload["target_units"]
            assert exp_meta["metadata"]["model_name"] == name
            del exp_engine

        del ref_engine, ref_payload
        manifest[name] = {
            "filename": dst.name,
            "sha256": digest,
            "size_mb": round(size_mb, 2),
            "max_diff": max_diff,
        }
        print(f"[OK] {dst.name:34s} | {size_mb:6.2f} MB | sha256={digest[:16]}... | max_diff={max_diff:.2e}")

    sums = [f"{info['sha256']}  {info['filename']}" for info in manifest.values()]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    (out_dir / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    total_mb = sum(info["size_mb"] for info in manifest.values())
    print(f"\nExported {len(manifest)} bundled MolGPAO weights ({total_mb:.2f} MB total) -> {out_dir}")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pretrained-dir", type=Path, default=REPO_ROOT / "pretrained")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "release_weights")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args()
    export_all(args.pretrained_dir, args.out_dir, verify=not args.no_verify)


if __name__ == "__main__":
    main()
