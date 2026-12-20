"""Step 0: Universal dataset-agnostic dictionary cleaning, leakage audit, and prompt formatting.

All filtering rules operate strictly on generic lexical structure (minimum printable
alphanumeric length >= 2 and resolution-grid noise rejection) with zero dataset-specific
alias dictionaries or hardcoded character regex branches.

Usage:
    python dictionary_hygiene.py --dataset_name cub --dictionary_name textgcd_tags_dictionary.csv
"""

import argparse
import csv
import os
import pickle
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

import config as local_config

_DOUBLE_S_MODIFIER_RE = re.compile(r"\b([a-z]{3,}s)s(?=\s+[a-z])")
_GRID_NOISE_RE = re.compile(r"^\d+\s*[x×]\s*\d+$", re.IGNORECASE)


def normalize_concept_key(text: str) -> str:
    """Normalize punctuation, underscores, hyphens, possessives, and whitespace."""
    text = str(text).strip().lower()
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"['`’]\s*s\b", "s", text)
    text = re.sub(r"\s+s\b", "s", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def canonical_dedup_key(text: str) -> str:
    """Normalize doubled possessive `-ss` modifiers without corrupting proper nouns."""
    key = normalize_concept_key(text)
    key = _DOUBLE_S_MODIFIER_RE.sub(r"\1", key)
    return key


def expand_class_key_variants(name: str) -> List[str]:
    """Generate dataset-agnostic canonical surface and possessive variants."""
    base_canon = canonical_dedup_key(name)
    base_norm = normalize_concept_key(name)
    seeds = [k for k in (base_canon, base_norm) if k]

    out: List[str] = []
    seen = set()
    for k in seeds:
        if k not in seen:
            seen.add(k)
            out.append(k)
        parts = k.split()
        if len(parts) >= 2:
            first = parts[0]
            if len(first) >= 4:
                poss = f"{first}s {' '.join(parts[1:])}"
                if poss not in seen:
                    seen.add(poss)
                    out.append(poss)
                if first.endswith("s") and not first.endswith("ss"):
                    alt = f"{first[:-1]} {' '.join(parts[1:])}"
                    if alt not in seen:
                        seen.add(alt)
                        out.append(alt)
    return out


def _load_csv_column(path: Path, col: str = "ClassName", strip: bool = True) -> List[str]:
    df = pd.read_csv(path)
    if col not in df.columns:
        col = df.columns[0]
    if strip:
        return [str(x).strip() for x in df[col].dropna().tolist()]
    return [str(x) for x in df[col].dropna().values.tolist()]


def _write_class_names_csv(path: Path, names: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".csv.tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ClassName"])
        for name in names:
            writer.writerow([name])
    os.replace(tmp_path, path)


def _auto_extract_split_class_names(dataset_name: str) -> Tuple[List[str], List[str]]:
    """Extract Old/New class names from dataset split definitions."""
    ds_key = local_config.canonical_dataset_name(dataset_name)
    try:
        from types import SimpleNamespace

        from data.get_datasets import get_class_splits
        from dataset_class_names import gen_classnames

        args = SimpleNamespace(dataset_name=ds_key, use_ssb_splits=True, prop_train_labels=0.5)
        args = get_class_splits(args)
        class_names = [str(name).replace("_", " ") for name in gen_classnames.gen(ds_key)]
        if class_names:
            old_names = [class_names[i] for i in args.train_classes if i < len(class_names)]
            new_names = [class_names[i] for i in args.unlabeled_classes if i < len(class_names)]
            if old_names and new_names:
                return old_names, new_names
    except Exception:
        pass

    if ds_key == "cifar100":
        meta_path = Path(local_config.cifar_100_root) / "cifar-100-python" / "meta"
        if meta_path.exists():
            with open(meta_path, "rb") as f:
                meta = pickle.load(f, encoding="latin1")
            raw_names = [str(x).replace("_", " ").strip() for x in meta.get("fine_label_names", [])]
            if len(raw_names) >= 100:
                return raw_names[:80], raw_names[80:100]
        return [], []

    if ds_key == "cifar10":
        meta_path = Path(local_config.cifar_10_root) / "cifar-10-batches-py" / "batches.meta"
        if meta_path.exists():
            with open(meta_path, "rb") as f:
                meta = pickle.load(f, encoding="latin1")
            raw_names = [str(x).replace("_", " ").strip() for x in meta.get("label_names", [])]
            if len(raw_names) >= 10:
                return raw_names[:5], raw_names[5:10]
        return [], []

    try:
        from types import SimpleNamespace

        from data.get_datasets import get_class_splits, get_dataset_funcs

        if ds_key not in get_dataset_funcs:
            return [], []
        args = SimpleNamespace(dataset_name=ds_key, use_ssb_splits=True, prop_train_labels=0.5)
        args = get_class_splits(args)
        datasets = get_dataset_funcs[ds_key](
            train_transform=None,
            test_transform=None,
            train_classes=args.train_classes,
            prop_train_labels=0.5,
            split_train_val=False,
        )
        cls_source = datasets.get("test") or datasets.get("train_labelled")
        all_names: List[str] = []
        if hasattr(cls_source, "uq_cls_names"):
            all_names = [str(x).replace("_", " ").strip() for x in cls_source.uq_cls_names]
        elif hasattr(cls_source, "classes"):
            all_names = [str(x).replace("_", " ").strip() for x in cls_source.classes]
        if all_names:
            old_names = [all_names[i] for i in args.train_classes if i < len(all_names)]
            new_names = [all_names[i] for i in args.unlabeled_classes if i < len(all_names)]
            return old_names, new_names
    except Exception:
        return [], []
    return [], []


def load_split_class_names(
    dataset_name: str,
    class_names_root: Path,
    cache_dir: Optional[Path] = None,
    auto_generate: bool = True,
) -> Tuple[List[str], List[str]]:
    """Load Old/New ground-truth class names (used only for auditing and Old-class seeding)."""
    ds_key = local_config.canonical_dataset_name(dataset_name)
    ds_dir = Path(class_names_root) / ds_key
    old_path = ds_dir / "old_class_names.csv"
    new_path = ds_dir / "new_class_names.csv"
    if old_path.exists() and new_path.exists():
        return _load_csv_column(old_path), _load_csv_column(new_path)

    eff_cache = Path(cache_dir) if cache_dir is not None else local_config.LOCAL_CLASS_NAMES_CACHE
    c_dir = eff_cache / ds_key
    c_old, c_new = c_dir / "old_class_names.csv", c_dir / "new_class_names.csv"
    if c_old.exists() and c_new.exists():
        return _load_csv_column(c_old), _load_csv_column(c_new)

    if auto_generate:
        old_n, new_n = _auto_extract_split_class_names(ds_key)
        if old_n and new_n:
            _write_class_names_csv(c_old, old_n)
            _write_class_names_csv(c_new, new_n)
            return old_n, new_n

    return [], []


def _is_valid_concept(concept: str, min_chars: int = 2) -> bool:
    """Universal dataset-agnostic lexical hygiene check."""
    cleaned = str(concept).strip()
    if len(cleaned) < min_chars:
        return False
    if _GRID_NOISE_RE.fullmatch(cleaned):
        return False
    alnum_chars = sum(ch.isalnum() for ch in cleaned)
    return alnum_chars >= min_chars


def _contains_forbidden(
    norm_concept: str,
    forbidden_exact: set,
    forbidden_tokens: Sequence[str],
    match_substring: bool = False,
) -> bool:
    if norm_concept in forbidden_exact:
        return True
    if match_substring:
        padded = f" {norm_concept} "
        for tok in forbidden_tokens:
            if len(tok) >= 4 and f" {tok} " in padded:
                return True
    return False


def prepare_dictionary(
    dictionary_path: Path,
    dataset_name: str,
    class_names_root: Path,
    deleak_mode: str = "none",
    append_old_classes: bool = True,
    deduplicate: bool = True,
    min_chars: int = 2,
    extra_concepts: Optional[Iterable[str]] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """Load, sanitize, deduplicate, and optionally de-leak a candidate dictionary."""
    if deleak_mode not in {"none", "remove_new", "remove_all_classes"}:
        raise ValueError(f"Unsupported deleak_mode: {deleak_mode}")

    raw_concepts = _load_csv_column(Path(dictionary_path), strip=deduplicate)
    if extra_concepts is not None:
        raw_concepts = list(raw_concepts) + [
            str(c).strip() if deduplicate else str(c) for c in extra_concepts
        ]

    ds_key = local_config.canonical_dataset_name(dataset_name)
    old_names, new_names = load_split_class_names(ds_key, class_names_root)
    old_norm = {normalize_concept_key(x) for x in old_names if x}
    new_norm = {normalize_concept_key(x) for x in new_names if x}
    old_canon = {v for x in old_names if x for v in expand_class_key_variants(x)}
    new_canon = {v for x in new_names if x for v in expand_class_key_variants(x)}

    forbidden_exact, forbidden_canon = set(), set()
    if deleak_mode == "remove_new":
        forbidden_exact, forbidden_canon = set(new_norm) | set(new_canon), set(new_canon)
    elif deleak_mode == "remove_all_classes":
        forbidden_exact = old_norm | new_norm | old_canon | new_canon
        forbidden_canon = old_canon | new_canon
    forbidden_tokens = sorted(forbidden_exact | forbidden_canon, key=len, reverse=True)

    concepts: List[str] = []
    seen_keys = set()
    n_junk, n_dup, n_deleaked = 0, 0, 0

    for item in raw_concepts:
        if deduplicate and not _is_valid_concept(item, min_chars=min_chars):
            n_junk += 1
            continue
        if deduplicate or forbidden_exact:
            norm_item = normalize_concept_key(item)
            canon_item = canonical_dedup_key(item)
            key = canon_item if deduplicate else item.lower()
        else:
            norm_item = canon_item = ""
            key = item.lower()
        if not key:
            n_junk += 1
            continue

        if forbidden_exact and (
            _contains_forbidden(
                norm_item,
                forbidden_exact,
                forbidden_tokens,
                match_substring=(deleak_mode == "remove_all_classes"),
            )
            or _contains_forbidden(
                canon_item,
                forbidden_canon,
                forbidden_tokens,
                match_substring=(deleak_mode == "remove_all_classes"),
            )
        ):
            n_deleaked += 1
            continue

        if key in seen_keys:
            n_dup += 1
            continue
        seen_keys.add(key)
        concepts.append(item.strip() if deduplicate else item)

    n_appended_old = 0
    if append_old_classes and deleak_mode != "remove_all_classes":
        for name in old_names:
            pretty = name.replace("_", " ").strip() if deduplicate else name.replace("_", " ")
            if deduplicate and not _is_valid_concept(pretty, min_chars=min_chars):
                continue
            if deduplicate:
                variants = expand_class_key_variants(pretty)
                if not variants or any(v in seen_keys for v in variants):
                    continue
                seen_keys.update(variants)
                concepts.append(pretty)
                n_appended_old += 1
            else:
                key = pretty.lower()
                if key and key not in seen_keys:
                    seen_keys.add(key)
                    concepts.append(pretty)
                    n_appended_old += 1

    key_fn = canonical_dedup_key if deduplicate else normalize_concept_key
    final_keys = {key_fn(c) for c in concepts}
    old_overlap = sum(
        1
        for x in old_names
        if x
        and (
            any(v in final_keys for v in expand_class_key_variants(x))
            if deduplicate
            else normalize_concept_key(x) in final_keys
        )
    )
    new_overlap = sum(
        1
        for x in new_names
        if x
        and (
            any(v in final_keys for v in expand_class_key_variants(x))
            if deduplicate
            else normalize_concept_key(x) in final_keys
        )
    )
    stats = {
        "raw_count": len(raw_concepts),
        "clean_count": len(concepts),
        "removed_junk": n_junk,
        "removed_duplicates": n_dup,
        "removed_deleaked": n_deleaked,
        "appended_old": n_appended_old,
        "old_overlap_count": old_overlap,
        "new_overlap_count": new_overlap,
        "old_total": len(old_norm),
        "new_total": len(new_norm),
    }
    return concepts, stats


def format_concept_prompts(
    concepts: Sequence[str],
    dataset_name: str,
    use_specialized_template: bool = True,
) -> List[str]:
    """Format concept prompts as in SpectralGCD (`extract_dictionary_text_features`)."""
    ds_key = local_config.canonical_dataset_name(dataset_name)
    if use_specialized_template:
        if ds_key == "cub":
            return [f"a photo of a {c}, a type of bird." for c in concepts]
        if ds_key == "aircraft":
            return [f"a photo of a {c}, a type of aircraft." for c in concepts]
    return [f"a photo of a {c} ." for c in concepts]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect and audit IsoSpec-GCD concept dictionary")
    parser.add_argument("--dataset_name", type=str, default="cub")
    parser.add_argument("--dictionary_name", type=str, default="textgcd_tags_dictionary.csv")
    parser.add_argument(
        "--deleak_mode",
        type=str,
        default="none",
        choices=["none", "remove_new", "remove_all_classes"],
    )
    args = parser.parse_args()

    local_config.refresh_data_roots()
    dict_path = local_config.DICTIONARIES_ROOT / args.dictionary_name
    concepts, stats = prepare_dictionary(
        dictionary_path=dict_path,
        dataset_name=args.dataset_name,
        class_names_root=local_config.CLASS_NAMES_ROOT,
        deleak_mode=args.deleak_mode,
    )
    print(
        f"[Dictionary Hygiene] dataset={args.dataset_name} dict={args.dictionary_name} deleak={args.deleak_mode}"
    )
    print(f"Stats: {stats}")
    print(
        f"Sample Stage-II prompts: {format_concept_prompts(concepts[:5], args.dataset_name, True)}"
    )
