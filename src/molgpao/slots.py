"""Minimal standalone generator interface and effort-tier helper for MolGPAO."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple
from rdkit import Chem
import torch
import torch.nn as nn

DEFAULT_SUPPORTED_ELEMENTS: Tuple[str, ...] = (
    "H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I",
)

EFFORT_TO_M: Dict[str, int] = {"base": 1, "low": 2, "medium": 4, "high": 8}
M_TO_EFFORT: Dict[int, str] = {v: k for k, v in EFFORT_TO_M.items()}


def resolve_effort_candidates(effort: str = "base", n_candidates: Optional[int] = None) -> Tuple[str, int]:
    """Resolve standardized effort tier and outer candidate budget M."""
    eff_key = str(effort).strip().lower() if effort else "base"
    if n_candidates is not None:
        m = int(n_candidates)
        if m < 1:
            raise ValueError(f"n_candidates must be >= 1, got {n_candidates}")
        resolved_eff = M_TO_EFFORT.get(m, eff_key if eff_key in EFFORT_TO_M else f"m{m}")
        return resolved_eff, m
    if eff_key not in EFFORT_TO_M:
        raise ValueError(f"Unsupported effort={effort!r}. Expected one of {sorted(EFFORT_TO_M)}")
    return eff_key, EFFORT_TO_M[eff_key]


class GeneratorSlot(nn.Module, ABC):
    """Base contract for 3D molecular generators."""

    slot_role: str = "generator"
    supports_exact_trajectory_logprob: bool = True
    supports_prefix_process_search: bool = False
    generator_family: str = "autoregressive"

    @property
    def allowed_elements(self) -> Tuple[str, ...]:
        if hasattr(self, "_allowed_elements") and getattr(self, "_allowed_elements"):
            return tuple(getattr(self, "_allowed_elements"))
        if hasattr(self, "args") and hasattr(self.args, "allow_atoms"):
            return tuple(str(self.args.allow_atoms).split(","))
        return DEFAULT_SUPPORTED_ELEMENTS

    def build_replay_dataset(self, mols: Sequence[Chem.Mol], *, seed: int = 42) -> Any:
        raise NotImplementedError

    def encode_molecules_batch(
        self, mols: Sequence[Chem.Mol], *, seed: int = 42, repeat_k: int = 1
    ) -> Tuple[Optional[Dict[str, Any]], List[int]]:
        raise NotImplementedError

    @abstractmethod
    def sample(
        self,
        targets_norm: torch.Tensor,
        active_mask: torch.Tensor,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        raise NotImplementedError
