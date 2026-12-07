# Third-Party Notices and Upstream Licenses

MolGPAO is distributed under the [GNU Lesser General Public License v3.0 (LGPL-3.0)](LICENSE) (incorporating the base terms in [licenses/GPL-3.0.txt](licenses/GPL-3.0.txt)).

## Vendored Third-Party Code

- **Uni-3DAR** (`src/molgpao/vendor/uni3dar`, `src/molgpao/vendor/unicore`, `src/molgpao/vendor/flash_attn`):
  - Upstream copyright: Copyright (c) 2025 DP Technology
  - License: MIT License (full text preserved in [third_party/licenses/Uni-3DAR.txt](third_party/licenses/Uni-3DAR.txt) and [src/molgpao/vendor/UNI3DAR_LICENSE.txt](src/molgpao/vendor/UNI3DAR_LICENSE.txt))
  - Upstream commit & explicit local modifications are documented in [third_party/uni3dar_vendor_manifest.json](third_party/uni3dar_vendor_manifest.json).

## Upstream Benchmark & Training Datasets

| Dataset | Reference | License |
| :--- | :--- | :--- |
| **GEOM-Drugs** | Axelrod & Gómez-Bombarelli, *Scientific Data* 9, 185 (2022) | CC0 1.0 / MIT |
| **QM9** | Ramakrishnan et al., *Scientific Data* 1, 140022 (2014) | CC0 1.0 Public Domain |
| **OE62** | Stuke et al., *Scientific Data* 7, 58 (2020) | CC BY 4.0 |

External evaluation baselines (e.g., PropMolFlow `GVPRegressor` or MLIP checkpoints) are **not** bundled in this repository or its weight releases and must be obtained separately from their respective upstream repositories under their original licenses.
