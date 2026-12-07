"""MolGPAO: Standalone Speculative Octree 3D Molecular Generation Engine."""

from .chemistry.valence_reconciler import ValenceReconciler
from .conditioner import LoomConditioner
from .engine import LoomUni3DARGenerator
from .hub import (
    DEFAULT_RELEASE_BASE_URL,
    DEFAULT_RELEASE_REPO,
    DEFAULT_RELEASE_TAG,
    MODEL_ALIASES,
    PRETRAINED_MODELS,
    ModelSpec,
    download_pretrained,
    get_cache_dir,
    list_pretrained_models,
    resolve_model_name,
)
from .lora import LoRALinear, inject_uni3dar_lora, inject_xyz_head_lora
from .octree_process_critic import (
    NUM_COARSE_GEOM_FEATS,
    NUM_ELEM_CLOUD_FEATS,
    OctreeElementProcessCritic,
    OctreeProcessCritic,
    TwoStageOctreeProcessCritic,
    compute_element_cloud_features,
    fit_octree_element_process_critic,
    fit_octree_process_critic,
)
from .post_tree_refiner import PostTreeGraphRefiner, fit_post_tree_graph_refiner
from .slots import GeneratorSlot, resolve_effort_candidates

MolGPAOEngine = LoomUni3DARGenerator
Uni3DARMolEngine = MolGPAOEngine

__version__ = "1.1.0"

__all__ = [
    "MolGPAOEngine",
    "Uni3DARMolEngine",
    "LoomUni3DARGenerator",
    "ModelSpec",
    "PRETRAINED_MODELS",
    "MODEL_ALIASES",
    "DEFAULT_RELEASE_REPO",
    "DEFAULT_RELEASE_TAG",
    "DEFAULT_RELEASE_BASE_URL",
    "list_pretrained_models",
    "resolve_model_name",
    "get_cache_dir",
    "download_pretrained",
    "LoomConditioner",
    "LoRALinear",
    "inject_uni3dar_lora",
    "inject_xyz_head_lora",
    "NUM_COARSE_GEOM_FEATS",
    "NUM_ELEM_CLOUD_FEATS",
    "OctreeProcessCritic",
    "OctreeElementProcessCritic",
    "TwoStageOctreeProcessCritic",
    "compute_element_cloud_features",
    "fit_octree_process_critic",
    "fit_octree_element_process_critic",
    "PostTreeGraphRefiner",
    "fit_post_tree_graph_refiner",
    "ValenceReconciler",
    "GeneratorSlot",
    "resolve_effort_candidates",
]
