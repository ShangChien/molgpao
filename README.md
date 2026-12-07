# MolGPAO (`molgpao`)

[![arXiv](https://img.shields.io/badge/arXiv-2611.33985-b31b1b.svg)](https://arxiv.org/abs/2611.33985)
[![PyPI version](https://img.shields.io/pypi/v/molgpao.svg)](https://pypi.org/project/molgpao/)
[![Weights](https://img.shields.io/github/v/release/ShangChien/molgpao?label=weights)](https://github.com/ShangChien/molgpao/releases/tag/v1.1.0)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://pypi.org/project/molgpao/)
[![License: LGPL v3](https://img.shields.io/badge/License-LGPL_v3-blue.svg)](LICENSE)

**MolGPAO: Molecular Generative Pre-trained Autoregressive Octrees with Seamless Speculative Decoding**

Standalone, zero-external-surrogate, zero-RL, zero-inference-MLIP 3D octree autoregressive molecular generation engine (`M_out = 1`) featuring $\mathcal{O}(N \log N)$ spatial sparsity, sub-millisecond $SE(3)$ Morton-seam healing, and anti-shortcut ground-truth multipole process pruning.

![MolGPAO Architecture](https://raw.githubusercontent.com/ShangChien/molgpao/main/assets/fig1_molgpao_architecture.png)

## Pre-trained Bundled Model Zoo (GitHub Releases [`v1.1.0`](https://github.com/ShangChien/molgpao/releases/tag/v1.1.0))

Each release artifact is a **self-contained, pickle-free `.safetensors` bundle** combining the octree backbone + LoRA + property conditioner + 4-layer $SE(3)$ `PostTreeGraphRefiner` + `TwoStageOctreeProcessCritic`, with automatic download and SHA-256 verification:

| Model ID | Aliases | Octree Level | Targets / Units | Size | Download | Description |
| :--- | :--- | :---: | :--- | ---: | :--- | :--- |
| **`molgpao-geom-drugs`** | `geom`, `drugs` | `L=7` | Unconditional (14 elem) | `466.4 MB` | [safetensors](https://github.com/ShangChien/molgpao/releases/download/v1.1.0/molgpao-geom-drugs.safetensors) | Drug-scale (`N = 16..140`) generation (`86.2%` valid-connected) |
| **`molgpao-oe62-homo`** | `oe62` | `L=7` | `homo` (`eV`) | `494.8 MB` | [safetensors](https://github.com/ShangChien/molgpao/releases/download/v1.1.0/molgpao-oe62-homo.safetensors) | Organic optoelectronic HOMO inverse design (`2.0×` live DFT hit yield) |
| **`molgpao-qm9-k6`** | `qm9` | `L=6` | `alpha, gap, homo, lumo, mu, cv` | `539.0 MB` | [safetensors](https://github.com/ShangChien/molgpao/releases/download/v1.1.0/molgpao-qm9-k6.safetensors) | Unified `1×6`-property QM9 conditional generator (`100%` legality) |

Checksums are published in [`SHA256SUMS.txt`](https://github.com/ShangChien/molgpao/releases/download/v1.1.0/SHA256SUMS.txt).

## Key Innovations & Benchmark Highlights

1. **Scale-Free Global Budget Modulation (`ScaleFreeBudgetEmbedding`)** & hierarchical organic packing priors (`L5 -> L1`).
2. **Continuous Combinatorial Speculative Octree Funnel (`m_s1 -> m_s2 -> 1`)** with vectorized FlashAttention-2 pause-and-gather decoding.
3. **Anti-Shortcut Ground-Truth `TwoStageOctreeProcessCritic`** combining 64-RBF covalent edge gating and exact `SO(3)`-invariant 12-channel multipole norms (`QM9` blind mismatched-target `r = 0.9867–0.9989`).
4. **Sub-Millisecond `<0.5 ms` `SE(3)` `PostTreeGraphRefiner`** distilled strictly on synthetic Morton-seam perturbations + zero-heavy-displacement `ValenceReconciler` (`RMSD_heavy = 0.0000 Å`).
5. **Bubble-Free Stride-2 GPU Leaf Decoding** eliminating `>95%` of host-device synchronization stalls.

| Benchmark | Training Compute | Key Result |
| :--- | :---: | :--- |
| **`GEOM-Drugs`** (`10,000` mols) | **`0.49 GPU-h`** | Valid & Connected lifted **`6.78×`** (`12.70% → 86.15%`, `99.83%` atom stability); at `N=100`, **`7.3×` faster** (`1→1→1`) or `1.65×` faster with `2.0×` higher valid-connected yield (`16→4→1`) than 100-step `FlowMol` |
| **`QM9`** Disjoint `50k/50k` (`1×6` props) | **`0.43 GPU-h`** (`362×` cheaper) | Beats 6-model `PropMolFlow` on `ε_HOMO` (`221.84` vs `253.99 meV`) and dipole `μ` (`0.4902` vs `0.6202 D`) at **`100.0%` chemical legality** |
| **`OE62`** Pure Ground-Truth `HOMO` | **`0.56 GPU-h`** (`92.8×` cheaper) | `34.38%` vs `30.75%` blind clean hit yield and **`2.0×` live `GPU4PySCF PBE0/def2-TZVP` hit rate (`33.3%` vs `16.7%`)** vs `52 GPU-h` `PropMolFlow` |

## Installation

```bash
pip install molgpao
```

Or install from source:

```bash
git clone https://github.com/ShangChien/molgpao.git
cd molgpao
pip install -e .
```

## Quick Start

### 1. Command-Line Interface

```bash
# List all official bundled models
molgpao list

# Unconditional drug-scale generation on GEOM-Drugs (auto-downloads & verifies weights)
molgpao sample --model molgpao-geom-drugs --n-atoms 50 -k 8 -n 8 -o drugs_50.sdf

# OE62 organic semiconductor inverse design (HOMO = -5.8 eV)
molgpao sample --model molgpao-oe62-homo --prop homo=-5.8 -k 8 -n 8 -o oe62_homo.sdf

# Unified 6-property QM9 conditional generation (e.g. HOMO = -6.2 eV, dipole mu = 4.0 D)
molgpao sample --model molgpao-qm9-k6 --prop homo=-6.2 --prop mu=4.0 -k 8 -n 8 -o qm9_cond.sdf
```

> **Cache & Mirror Configuration**: Downloaded bundles are cached in `~/.cache/molgpao/v1.1.0` (override via `MOLGPAO_CACHE_DIR`). Set `MOLGPAO_MIRROR_URL` to a GitHub release proxy prefix if needed, or pass a local `.safetensors` / `.pt` path directly to `MolGPAOEngine.from_pretrained(...)`.

### 2. Python API

```python
import numpy as np
from molgpao import MolGPAOEngine

# Auto-downloads and SHA-256 verifies the self-contained safetensors bundle
engine, meta = MolGPAOEngine.from_pretrained("molgpao-qm9-k6", device="cuda")

# Target HOMO = -6.2 eV and dipole moment mu = 4.0 D (units in meta["target_units"])
targets_norm, active_mask = engine.encode_property_targets(
    {"homo": -6.2, "mu": 4.0},
    batch_size=8,
    device="cuda",
)

# Speculative octree decoding (m_s1 -> m_s2 -> 1) + sub-ms SE(3) seam healing
mols, funnel = engine.generate_single_speculative(
    targets_norm,
    active_mask,
    speculative_scale=8,
    cfg_scale=2.0,
    seed=42,
)
valid_mols = [m for m in mols if m is not None]
```

## Repository Structure

- `src/molgpao/`: Standalone Python package (`MolGPAOEngine`, `TwoStageOctreeProcessCritic`, `PostTreeGraphRefiner`, `ValenceReconciler`, `hub`, `cli`, and vendored `Uni-3DAR` runtime).
- `scripts/`: Standalone `GEOM-Drugs`, `QM9`, and `OE62` benchmark scripts and release weight exporter.
- `results/`: Canonical JSON benchmark records backing the arXiv study ([arXiv:2611.33985](https://arxiv.org/abs/2611.33985)).
- `tests/`: Unit test suite (`pytest -q`).
- `third_party/`: Upstream `Uni-3DAR` MIT license and vendor manifest.

## Related Repositories

- **[`molgpf`](https://github.com/ShangChien/molgpf)**: Periodic-table-wide 118-element $SE(3)$-GVP flow foundation model ([arXiv:2612.00782](https://arxiv.org/abs/2612.00782), `pip install molgpf`).
- **[`ai-loom`](https://github.com/ShangChien/loom)**: Cross-paradigm `Loom` 3D molecular weaving & Grounded RSI platform (`pip install ai-loom`).
- **[`molgen-rs`](https://github.com/ShangChien/molgen-rs)**: Unified client-side Rust + `wgpu` inference runtime (`molgpao-rs`, `molgpf-rs`, WebGPU WASM).

## Citation

If you use `MolGPAO` code or weights in your research, please cite [arXiv:2611.33985](https://arxiv.org/abs/2611.33985):

```bibtex
@article{chen2026molgpao,
  title   = {MolGPAO: Molecular Generative Pre-trained Autoregressive Octrees with Seamless Speculative Decoding},
  author  = {Chen, Shangqian and Zhao, Guojiang and Cheng, Zheng and Wang, Jiankun and Wang, Hongshuai and Gao, Zhifeng and Zhang, Linfeng},
  journal = {arXiv preprint arXiv:2611.33985},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.33985}
}
```

## License

Copyright (c) 2026 Shangqian Chen, Guojiang Zhao, Zheng Cheng, Jiankun Wang, Hongshuai Wang, Zhifeng Gao, Linfeng Zhang.

MolGPAO code and released model weights are licensed under the [GNU Lesser General Public License v3.0 (LGPL-3.0)](LICENSE) (incorporating the base terms in [licenses/GPL-3.0.txt](licenses/GPL-3.0.txt)). Vendored `Uni-3DAR` components retain their original MIT License; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [third_party/licenses/Uni-3DAR.txt](third_party/licenses/Uni-3DAR.txt).
