"""Multi-Tier Benchmark Orchestrator for IsoSpec-GCD.

Runs IsoSpec-GCD experiments in priority order (Baseline runs are executed separately and
loaded automatically by `utils/export_paper_artifacts.py` for comparison tables):
- P0 (cub): IsoSpec-GCD (Tags & OpenImagesV7) + Phase-I-only ablation (A1) + multi-seed
- P1 (cifar100, scars, aircraft): Cross-dataset primary evaluation
- P2 (imagenet_100): Large-scale evaluation
- P3 (cifar10): Near-saturated auxiliary check
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config as local_config  # noqa: E402
from train_isospec import run_experiment  # noqa: E402
from utils.export_paper_artifacts import export_all  # noqa: E402


def build_schedule(
    datasets: List[str],
    seeds: List[int],
    epochs: int = 200,
    include_openimages: bool = True,
    include_ablations: bool = True,
    include_optional_deleak: bool = False,
    batch_size: int = 128,
    num_workers: int = 4,
    cuda_dev: int = 0,
) -> List[Dict]:
    """Build deterministic fixed-budget IsoSpec-GCD benchmark queue without duplicate runs."""
    specs: List[Dict] = []
    seen = set()

    def _add(phase: str, tier: str, cfg: Dict):
        eid = cfg["exp_id"]
        if eid in seen:
            return
        seen.add(eid)
        specs.append({"phase": phase, "tier": tier, "cfg": cfg})

    primary_ds = datasets[0]
    seed0 = seeds[0]
    dicts = ["textgcd_tags_dictionary.csv"]
    if include_openimages:
        dicts.append("openimages_dictionary.csv")
    deleaks = ["none", "remove_new"] if include_optional_deleak else ["none"]

    # Tier 1A: Primary dataset Full IsoSpec-GCD (seed0)
    for d_file in dicts:
        d_stem = Path(d_file).stem
        for dl in deleaks:
            _add(
                "main",
                "tier1_primary_seed0",
                {
                    "exp_id": f"{primary_ds}_{d_stem}_isospec_deleak-{dl}_ep{epochs}_seed{seed0}",
                    "dataset_name": primary_ds,
                    "dictionary_name": d_file,
                    "deleak_mode": dl,
                    "epochs": epochs,
                    "seed": seed0,
                    "batch_size": batch_size,
                    "num_workers": num_workers,
                    "cuda_dev": cuda_dev,
                },
            )

    # Tier 1B: Component Ablation on primary dataset (Tags, none, seed0)
    if include_ablations:
        _add(
            "ablation",
            "tier1_primary_seed0",
            {
                "exp_id": f"{primary_ds}_A1_rank_safe_spectral_isospec_ep{epochs}_seed{seed0}",
                "dataset_name": primary_ds,
                "dictionary_name": "textgcd_tags_dictionary.csv",
                "deleak_mode": "none",
                "epochs": epochs,
                "seed": seed0,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "cuda_dev": cuda_dev,
                "use_semantic_anchor": False,
            },
        )

    # Tier 2: Multi-seed statistical evaluation on primary dataset
    for s in seeds[1:]:
        for d_file in dicts:
            d_stem = Path(d_file).stem
            _add(
                "main",
                "tier2_primary_multiseed",
                {
                    "exp_id": f"{primary_ds}_{d_stem}_isospec_deleak-none_ep{epochs}_seed{s}",
                    "dataset_name": primary_ds,
                    "dictionary_name": d_file,
                    "deleak_mode": "none",
                    "epochs": epochs,
                    "seed": s,
                    "batch_size": batch_size,
                    "num_workers": num_workers,
                    "cuda_dev": cuda_dev,
                },
            )

    # Tier 3: Cross-dataset benchmark expansion
    for ds in datasets[1:]:
        for s in seeds:
            _add(
                "main",
                "tier3_cross_dataset",
                {
                    "exp_id": f"{ds}_textgcd_tags_dictionary_isospec_deleak-none_ep{epochs}_seed{s}",
                    "dataset_name": ds,
                    "dictionary_name": "textgcd_tags_dictionary.csv",
                    "deleak_mode": "none",
                    "epochs": epochs,
                    "seed": s,
                    "batch_size": batch_size,
                    "num_workers": num_workers,
                    "cuda_dev": cuda_dev,
                },
            )
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run priority benchmark suite for IsoSpec-GCD")
    parser.add_argument("--datasets", nargs="+", default=["cub", "cifar100"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--cuda_dev", type=int, default=0)
    parser.add_argument("--no_openimages", action="store_true")
    parser.add_argument("--no_ablations", action="store_true")
    parser.add_argument(
        "--include_optional_deleak",
        action="store_true",
        help="Also run optional remove_new audits",
    )
    parser.add_argument("--max_tier", type=int, default=3, choices=[1, 2, 3])
    args = parser.parse_args()

    local_config.refresh_data_roots()
    schedule = build_schedule(
        datasets=args.datasets,
        seeds=args.seeds,
        epochs=args.epochs,
        include_openimages=not args.no_openimages,
        include_ablations=not args.no_ablations,
        include_optional_deleak=bool(args.include_optional_deleak),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cuda_dev=args.cuda_dev,
    )
    allowed = {"tier1_primary_seed0"}
    if args.max_tier >= 2:
        allowed.add("tier2_primary_multiseed")
    if args.max_tier >= 3:
        allowed.add("tier3_cross_dataset")
    active = [s for s in schedule if s["tier"] in allowed]
    print(f"[Schedule] Total IsoSpec-GCD runs queued: {len(active)}")

    for i, item in enumerate(active, start=1):
        print(f"\n>>> [{i}/{len(active)}] ({item['tier']}) {item['cfg']['exp_id']}")
        run_experiment(item["cfg"])
        export_all(local_config.EXP_ROOT, local_config.PAPER_OUTPUT_DIR)


if __name__ == "__main__":
    main()
