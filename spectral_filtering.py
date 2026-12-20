"""Step 1 CLI: Rank-safe Dual Gram spectral concept filtering for IsoSpec-GCD."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import config as local_config
from spectral_selection import run_stage1_selection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="IsoSpec-GCD Phase I: Exact Dual Gram Rank-Safe Concept Filtering"
    )
    parser.add_argument("--dataset_name", type=str, default="cub")
    parser.add_argument("--dictionary_name", type=str, default="textgcd_tags_dictionary.csv")
    parser.add_argument(
        "--path_to_dictionary",
        type=str,
        default=None,
        help="CLI alias for dictionary CSV",
    )
    parser.add_argument(
        "--deleak_mode",
        type=str,
        default="none",
        choices=["none", "remove_new", "remove_all_classes"],
    )
    parser.add_argument(
        "--teacher_name", type=str, default="hf-hub:laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    )
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--beta_e", type=float, default=0.95)
    parser.add_argument("--beta_c", type=float, default=0.99)
    parser.add_argument(
        "--thresholding_eig", type=float, default=None, help="CLI alias for beta_e"
    )
    parser.add_argument(
        "--thresholding_concepts", type=float, default=None, help="CLI alias for beta_c"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cuda_dev", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=str(local_config.FILTERED_CONCEPTS_ROOT))
    parser.add_argument(
        "--path_to_filtered_concepts",
        type=str,
        default=None,
        help="CLI alias for output_dir",
    )

    args = parser.parse_args()
    dict_name = (
        Path(args.path_to_dictionary).name if args.path_to_dictionary else args.dictionary_name
    )
    beta_e = args.thresholding_eig if args.thresholding_eig is not None else args.beta_e
    beta_c = args.thresholding_concepts if args.thresholding_concepts is not None else args.beta_c
    out_dir = args.path_to_filtered_concepts if args.path_to_filtered_concepts else args.output_dir

    ns = SimpleNamespace(
        dataset_name=args.dataset_name,
        dictionary_name=dict_name,
        deleak_mode=args.deleak_mode,
        teacher_name=args.teacher_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        beta_e=beta_e,
        beta_c=beta_c,
        seed=args.seed,
        cuda_dev=args.cuda_dev,
        output_dir=out_dir,
    )
    run_stage1_selection(ns)


if __name__ == "__main__":
    main()
