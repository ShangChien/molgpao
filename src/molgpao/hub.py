"""Lightweight GitHub Release model registry and verified local cache for MolGPAO bundled weights."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
from typing import Dict, Optional
import urllib.error
import urllib.request

DEFAULT_RELEASE_REPO = "ShangChien/molgpao"
DEFAULT_RELEASE_TAG = "v1.1.0"
DEFAULT_RELEASE_BASE_URL = f"https://github.com/{DEFAULT_RELEASE_REPO}/releases/download/{DEFAULT_RELEASE_TAG}"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing an official MolGPAO bundled checkpoint hosted on GitHub Releases."""

    name: str
    filename: str
    domain: str
    merge_level: int
    size_mb: float
    sha256: str
    description: str

    @property
    def url(self) -> str:
        base_url = os.environ.get("MOLGPAO_RELEASE_BASE_URL", DEFAULT_RELEASE_BASE_URL).rstrip("/")
        raw_url = f"{base_url}/{self.filename}"
        mirror = os.environ.get("MOLGPAO_MIRROR_URL", "").strip()
        if mirror:
            if not mirror.endswith("/"):
                mirror += "/"
            return f"{mirror}{raw_url}"
        return raw_url


PRETRAINED_MODELS: Dict[str, ModelSpec] = {
    "molgpao-geom-drugs": ModelSpec(
        name="molgpao-geom-drugs",
        filename="molgpao-geom-drugs.safetensors",
        domain="geom_drugs",
        merge_level=7,
        size_mb=466.43,
        sha256="f931e6a658ceb34d6ce86a22bd8b2a8ca16ecafc825b715089761b4321f4efcd",
        description="GEOM-Drugs 14-element unconditional drug-scale model (octree + SE(3) refiner + 2-stage critic).",
    ),
    "molgpao-oe62-homo": ModelSpec(
        name="molgpao-oe62-homo",
        filename="molgpao-oe62-homo.safetensors",
        domain="oe62",
        merge_level=7,
        size_mb=494.75,
        sha256="f91cd332b1f67ff905ef14f1109c5a7c497216df3faa3459925dd81063ad89ca",
        description="OE62 organic semiconductor HOMO (eV) inverse-design model (octree + SE(3) refiner + 2-stage critic).",
    ),
    "molgpao-qm9-k6": ModelSpec(
        name="molgpao-qm9-k6",
        filename="molgpao-qm9-k6.safetensors",
        domain="qm9",
        merge_level=6,
        size_mb=539.03,
        sha256="7b3254fa119df9c5e545ea5453517a0ce65779a8d1a5001b6f17f3cc24d39176",
        description="QM9 unified 6-property (alpha, gap, homo, lumo, mu, cv) model (octree + SE(3) refiner + 2-stage critic).",
    ),
}

MODEL_ALIASES: Dict[str, str] = {
    "geom": "molgpao-geom-drugs",
    "geom-drugs": "molgpao-geom-drugs",
    "drugs": "molgpao-geom-drugs",
    "oe62": "molgpao-oe62-homo",
    "oe62-homo": "molgpao-oe62-homo",
    "qm9": "molgpao-qm9-k6",
    "qm9-k6": "molgpao-qm9-k6",
}


def resolve_model_name(name: str) -> Optional[str]:
    """Resolve an official model name or short alias to its canonical registry key, or None."""
    key = name.strip().lower()
    if key in PRETRAINED_MODELS:
        return key
    return MODEL_ALIASES.get(key)


def list_pretrained_models() -> Dict[str, ModelSpec]:
    """Return a copy of the official MolGPAO pretrained model registry."""
    return dict(PRETRAINED_MODELS)


def get_cache_dir(cache_dir: Optional[Path | str] = None) -> Path:
    """Return the local directory used to cache downloaded MolGPAO checkpoints."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("MOLGPAO_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return root / "molgpao" / DEFAULT_RELEASE_TAG


def compute_sha256(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, *, quiet: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".download.tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "molgpao/1.1.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_pct = -1
            with tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if not quiet and total > 0:
                        pct = int(downloaded * 100 // total)
                        if pct != last_pct and (pct % 5 == 0 or pct == 100):
                            last_pct = pct
                            sys.stderr.write(
                                f"\r[molgpao] downloading {dest.name}: "
                                f"{downloaded / 1048576:.1f}/{total / 1048576:.1f} MB ({pct}%)"
                            )
                            sys.stderr.flush()
            if not quiet and total > 0:
                sys.stderr.write("\n")
                sys.stderr.flush()
    except urllib.error.URLError as exc:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(
            f"Failed to download MolGPAO checkpoint from {url}: {exc}. "
            "You can set MOLGPAO_MIRROR_URL or download the file manually from GitHub Releases."
        ) from exc
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    tmp.replace(dest)


def download_pretrained(
    name: str,
    *,
    cache_dir: Optional[Path | str] = None,
    force_download: bool = False,
    verify_sha256: bool = True,
    quiet: bool = False,
) -> Path:
    """Download an official MolGPAO bundled checkpoint from GitHub Releases into the local cache."""
    canonical = resolve_model_name(name)
    if canonical is None:
        known = ", ".join(PRETRAINED_MODELS.keys())
        raise KeyError(f"Unknown MolGPAO model '{name}'. Available models: {known}")

    spec = PRETRAINED_MODELS[canonical]
    dest = get_cache_dir(cache_dir) / spec.filename
    if dest.exists() and not force_download:
        if verify_sha256 and spec.sha256:
            actual = compute_sha256(dest)
            if actual == spec.sha256:
                return dest
            if not quiet:
                sys.stderr.write(f"[molgpao] checksum mismatch on cached {dest.name}, re-downloading...\n")
        else:
            return dest

    _download_file(spec.url, dest, quiet=quiet)

    if verify_sha256 and spec.sha256:
        actual = compute_sha256(dest)
        if actual != spec.sha256:
            dest.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 verification failed for {spec.filename}: expected {spec.sha256}, got {actual}."
            )
    return dest
