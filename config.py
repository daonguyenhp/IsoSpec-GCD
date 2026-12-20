"""Global configuration and path resolution for IsoSpec-GCD.

Dataset roots are resolved in order: `$ISOSPEC_LOCAL_DATA_ROOT`, local `./data/`,
then an optional sibling SpectralGCD checkout (`$SPECTRALGCD_ROOT`).
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

_DATASET_ALIASES = {
    "cub200": "cub",
    "cub-200": "cub",
    "cub_200_2011": "cub",
    "stanford_cars": "scars",
    "stanford-cars": "scars",
    "cars": "scars",
    "fgvc_aircraft": "aircraft",
    "fgvc-aircraft": "aircraft",
    "cifar-10": "cifar10",
    "cifar_10": "cifar10",
    "cifar-100": "cifar100",
    "cifar_100": "cifar100",
    "imagenet100": "imagenet_100",
    "imagenet-100": "imagenet_100",
}


def canonical_dataset_name(name: str) -> str:
    """Normalize common dataset aliases while passing custom dataset names through."""
    key = str(name).strip().lower()
    return _DATASET_ALIASES.get(key, key)


def _resolve_spectralgcd_root() -> Path:
    """Resolve an optional sibling SpectralGCD checkout used to share raw datasets."""
    env_root = os.environ.get("SPECTRALGCD_ROOT", "").strip()
    if env_root and Path(env_root).exists():
        return Path(env_root).resolve()

    candidates = [
        PROJECT_ROOT.parent / "SpectralGCD",
    ]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return PROJECT_ROOT


SPECTRALGCD_ROOT = _resolve_spectralgcd_root()
LOCAL_DATA_DIR = PROJECT_ROOT / "data"
SHARED_DATA_DIR = SPECTRALGCD_ROOT / "data"
DATA_ROOT = SHARED_DATA_DIR if SHARED_DATA_DIR.exists() else LOCAL_DATA_DIR

DICTIONARIES_ROOT = (
    PROJECT_ROOT / "dictionaries"
    if (PROJECT_ROOT / "dictionaries").exists()
    else (SPECTRALGCD_ROOT / "dictionaries")
)
CLASS_NAMES_ROOT = (
    PROJECT_ROOT / "dataset_class_names"
    if (PROJECT_ROOT / "dataset_class_names").exists()
    else (SPECTRALGCD_ROOT / "dataset_class_names")
)

# Working directories (SpectralGCD-compatible layout)
LOCAL_CLASS_NAMES_CACHE = PROJECT_ROOT / "dataset_class_names"
FILTERED_CONCEPTS_ROOT = PROJECT_ROOT / "filtered_concepts"
CACHE_ROOT = PROJECT_ROOT / "cache_representations"
EXP_ROOT = PROJECT_ROOT / "exps"
PAPER_OUTPUT_DIR = EXP_ROOT / "paper_outputs"

# SimGCD / SpectralGCD baseline entropy-regularization schedule (shared by baseline and IsoSpec-GCD)
DEFAULT_MEMAX_WEIGHTS = {
    "cub": 2.0,
    "scars": 2.0,
    "aircraft": 1.0,
    "cifar10": 1.0,
    "cifar100": 4.0,
    "imagenet_100": 1.0,
}

DATASET_PRIORITY = {
    "cub": ("P0", "Primary fine-grained benchmark and ablations"),
    "cifar100": ("P1", "Primary generic benchmark"),
    "scars": ("P1", "Fine-grained benchmark"),
    "aircraft": ("P1", "Fine-grained benchmark"),
    "imagenet_100": ("P2", "Large-scale benchmark"),
    "cifar10": ("P3", "Auxiliary benchmark and paper export"),
}


def _resolve_dataset_dir(subdir: str) -> Path:
    """Resolve a dataset directory by priority: env override > local > shared."""
    # 1. Explicit local mirror (e.g. fast SSD)
    for env_key in ("ISOSPEC_LOCAL_DATA_ROOT", "RESPEC_LOCAL_DATA_ROOT"):
        local_root = os.environ.get(env_key, "").strip()
        if local_root:
            candidate = Path(local_root) / subdir
            if candidate.exists():
                return candidate
    # 2. Local `./data/<subdir>` (if populated)
    local_cand = LOCAL_DATA_DIR / subdir
    if local_cand.exists() and any(local_cand.iterdir()):
        return local_cand
    # 3. Shared `$SPECTRALGCD_ROOT/data/<subdir>`
    shared_cand = SHARED_DATA_DIR / subdir
    if shared_cand.exists():
        return shared_cand
    return local_cand


def refresh_data_roots() -> None:
    """Refresh global dataset root strings in `config` and any loaded `data.*` modules."""
    global \
        cifar_10_root, \
        cifar_100_root, \
        cub_root, \
        aircraft_root, \
        car_root, \
        imagenet_root, \
        osr_split_dir
    cifar_10_root = str(_resolve_dataset_dir("cifar10"))
    cifar_100_root = str(_resolve_dataset_dir("cifar100"))
    cub_root = str(_resolve_dataset_dir("cub"))
    aircraft_root = str(_resolve_dataset_dir("fgvc_aircraft"))
    car_root = str(_resolve_dataset_dir("stanford_cars"))
    imagenet_root = str(_resolve_dataset_dir("imagenet"))
    osr_split_dir = str(_resolve_dataset_dir("ssb_splits"))

    # Propagate updated paths to already-imported data modules
    mod_updates = {
        "data.cifar": {"cifar_10_root": cifar_10_root, "cifar_100_root": cifar_100_root},
        "data.cub": {"cub_root": cub_root},
        "data.fgvc_aircraft": {"aircraft_root": aircraft_root},
        "data.imagenet": {"imagenet_root": imagenet_root},
        "data.get_datasets": {"osr_split_dir": osr_split_dir},
        "data.stanford_cars": {
            "car_dir": car_root,
            "car_root": car_root + "/cars_{}/",
            "meta_default_path": car_root + "/devkit/cars_{}.mat",
        },
    }
    for mod_name, attrs in mod_updates.items():
        mod = sys.modules.get(mod_name)
        if mod is not None:
            for k, v in attrs.items():
                setattr(mod, k, v)
            if mod_name == "data.stanford_cars" and hasattr(mod, "CarsDataset"):
                mod.CarsDataset.__init__.__defaults__ = (
                    True,
                    0,
                    attrs["car_root"],
                    attrs["meta_default_path"],
                    None,
                )


# --- Dataset roots (same names as SpectralGCD/config.py) ---
cifar_10_root = str(_resolve_dataset_dir("cifar10"))
cifar_100_root = str(_resolve_dataset_dir("cifar100"))
cub_root = str(_resolve_dataset_dir("cub"))
aircraft_root = str(_resolve_dataset_dir("fgvc_aircraft"))
car_root = str(_resolve_dataset_dir("stanford_cars"))
imagenet_root = str(_resolve_dataset_dir("imagenet"))
osr_split_dir = str(_resolve_dataset_dir("ssb_splits"))
