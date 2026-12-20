"""Step 1 / Phase I of IsoSpec-GCD: Exact Dual Gram Eigendecomposition & Rank-Safe Internal Seeding.

Upgrades `SpectralGCD`'s `spectral_filtering.py` with two theoretically grounded mechanisms:
    1. Exact Dual Gram Spectral Equivalence (Proposition 2):
       Computes the exact principal eigenpairs (lambda_m, v_m) of the centered cross-modal
       concept covariance C = (1 / (N - 1)) P_c^T P_c via the N x N Dual Gram matrix
       G = (1 / (N - 1)) P_c P_c^T whenever N < M, reducing complexity from O(M^3) to
       O(N^2 M + N^3) while yielding identical spectral energy scores
       s_c = sum_{m=1}^{k*} lambda_m v_{m,c}^2 to machine precision.
    2. Rank-Safe Spectral Selection & Supervised Old-Class Boundary Completion (Proposition 1):
       Enforces the linear-separability rank lower bound B = min(M, max(j*, K_total)) to prevent
       Simplex ETF subspace rank collapse when j* < K_total. It selects the top-B unique
       canonical concepts by descending spectral energy s_c (so zero high-energy novel-class
       concepts in the top-B are displaced), and then completes the basis via the union
       C = C_{top-B} U Y_{old} with any remaining labeled Old categories present in the
       dictionary, ordered by descending spectral energy s_c.

Usage:
    python spectral_selection.py --dataset_name cub --dictionary_name textgcd_tags_dictionary.csv
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy("file_system")
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config as local_config  # noqa: E402
from dictionary_hygiene import (  # noqa: E402
    expand_class_key_variants,
    format_concept_prompts,
    load_split_class_names,
    prepare_dictionary,
)


@torch.no_grad()
def extract_and_cache_teacher_embeddings(
    teacher_model,
    dataloader: DataLoader,
    prompts: Sequence[str],
    tokenize_fn,
    cache_dir: Optional[Path],
    cache_tag: str,
    device: torch.device,
    use_fp16: bool = False,
    text_batch_size: int = 512,
    img_cache_tag: Optional[str] = None,
    stage1_prompts: Optional[Sequence[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Encode images, Stage-II prompts, and neutral Stage-I prompts once with disk caching."""
    prompt_hash = hashlib.md5("\n".join(prompts).encode("utf-8")).hexdigest()[:12]
    s1_hash = (
        hashlib.md5("\n".join(stage1_prompts).encode("utf-8")).hexdigest()[:12]
        if stage1_prompts is not None
        else None
    )
    target_dtype = torch.float16 if use_fp16 else torch.float32

    cache_path, img_cache_path, existing_payload = None, None, None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{cache_tag}_teacher_emb.pt"
        if cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            ok_dtype = (
                "txt_feats" in payload
                and "img_feats" in payload
                and payload["txt_feats"].dtype == target_dtype
                and payload["img_feats"].dtype == target_dtype
            )
            ok_p = (
                ok_dtype
                and payload.get("num_prompts") == len(prompts)
                and payload.get("prompt_hash") == prompt_hash
            )
            ok_s1 = (stage1_prompts is None) or (
                "stage1_txt_feats" in payload
                and payload["stage1_txt_feats"].dtype == target_dtype
                and payload.get("num_stage1_prompts") == len(stage1_prompts)
                and payload.get("stage1_hash") == s1_hash
            )
            if ok_p and ok_s1:
                return payload
            if ok_p:
                existing_payload = payload
        if img_cache_tag:
            img_cache_path = cache_dir / f"{img_cache_tag}_teacher_img_emb.pt"

    teacher_model.eval()
    amp_enabled = use_fp16 and device.type == "cuda"

    def _amp_ctx():
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.float16)
        return torch.cuda.amp.autocast(enabled=amp_enabled)

    def _encode_texts(text_list: Sequence[str], desc: str) -> torch.Tensor:
        chunks = []
        for start in tqdm(range(0, len(text_list), text_batch_size), desc=desc):
            toks = tokenize_fn(list(text_list[start : start + text_batch_size])).to(device)
            with _amp_ctx():
                t_feats = teacher_model.encode_text(toks)
            norm_t = F.normalize(t_feats.float(), dim=-1).cpu()
            chunks.append(norm_t.half() if use_fp16 else norm_t)
        return torch.cat(chunks, dim=0) if chunks else torch.empty(0, 0, dtype=target_dtype)

    if existing_payload is not None:
        img_payload = {
            "img_feats": existing_payload["img_feats"],
            "uqidxs": existing_payload["uqidxs"],
            "labels": existing_payload["labels"],
            "mask_lab": existing_payload["mask_lab"],
        }
        txt_feats_t = existing_payload["txt_feats"]
    else:
        img_payload = None
        expected_n = (
            len(dataloader.dataset)
            if hasattr(dataloader, "dataset") and dataloader.dataset is not None
            else None
        )
        if img_cache_path is not None and img_cache_path.exists():
            cand = torch.load(img_cache_path, map_location="cpu", weights_only=False)
            if (
                expected_n is None or int(cand["uqidxs"].numel()) == int(expected_n)
            ) and cand["img_feats"].dtype == target_dtype:
                img_payload = cand

        if img_payload is None:
            feats_l, uq_l, lab_l, mask_l = [], [], [], []
            for images, labels, uqidxs, mask_lab in tqdm(
                dataloader, desc="Teacher image encoding"
            ):
                images = images.to(device, non_blocking=True)
                with _amp_ctx():
                    feats = teacher_model.encode_image(images)
                norm_f = F.normalize(feats.float(), dim=-1).cpu()
                feats_l.append(norm_f.half() if use_fp16 else norm_f)
                uq_l.append(uqidxs.cpu())
                lab_l.append(labels.cpu())
                mask_l.append(mask_lab.view(-1).bool().cpu())
            img_payload = {
                "img_feats": torch.cat(feats_l, dim=0),
                "uqidxs": torch.cat(uq_l, dim=0),
                "labels": torch.cat(lab_l, dim=0),
                "mask_lab": torch.cat(mask_l, dim=0),
            }
            if img_cache_path is not None:
                tmp = img_cache_path.with_suffix(".pt.tmp")
                torch.save(img_payload, tmp)
                os.replace(tmp, img_cache_path)

        txt_feats_t = _encode_texts(prompts, "Teacher Stage-II text encoding")

    payload = {
        "img_feats": img_payload["img_feats"],
        "txt_feats": txt_feats_t,
        "uqidxs": img_payload["uqidxs"],
        "labels": img_payload["labels"],
        "mask_lab": img_payload["mask_lab"],
        "num_prompts": len(prompts),
        "prompt_hash": prompt_hash,
    }

    if (
        existing_payload is not None
        and "stage1_txt_feats" in existing_payload
        and existing_payload.get("stage1_hash") == s1_hash
    ):
        payload["stage1_txt_feats"] = existing_payload["stage1_txt_feats"]
        payload["num_stage1_prompts"] = existing_payload["num_stage1_prompts"]
        payload["stage1_hash"] = existing_payload["stage1_hash"]
    elif stage1_prompts is not None:
        payload["stage1_txt_feats"] = _encode_texts(
            stage1_prompts, "Teacher Stage-I text encoding"
        )
        payload["num_stage1_prompts"] = len(stage1_prompts)
        payload["stage1_hash"] = s1_hash

    if cache_path is not None:
        tmp = cache_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, cache_path)
    return payload


@torch.no_grad()
def _streaming_exact_covariance_eigh(
    f_img: torch.Tensor,
    f_txt: torch.Tensor,
    temp: float,
    beta_e: float,
    batch_size: int = 512,
    min_k: int = 1,
    clamp_negative: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Exact top-`k*` descending eigenpairs of centered cross-modal softmax covariance.

    By Proposition 2 (Exact Dual Gram Spectral Equivalence):
    - When `N < M`: solves the N x N Dual Gram matrix `G = P_c P_c^T / (N - 1)` and
      recovers exact right eigenvectors `V_k = P_c^T U_k / sqrt((N - 1) * lambda_k)`
      in `O(N^2 M + N^3)`.
    - When `M <= N`: solves the M x M primal covariance matrix `C = P_c^T P_c / (N - 1)`
      in `O(N M^2 + M^3)`.
    """
    n_img, n_txt = f_img.shape[0], f_txt.shape[0]
    dev = f_img.device

    sum_q = torch.zeros(n_txt, device=dev, dtype=torch.float32)
    for start in range(0, n_img, batch_size):
        end = min(start + batch_size, n_img)
        q_b = F.softmax((f_img[start:end] @ f_txt.T) / temp, dim=1)
        sum_q += q_b.sum(dim=0)
    mean_q = sum_q / max(1, n_img)
    denom = float(max(1, n_img - 1))

    if n_img < n_txt:
        use_cpu_gram = False
        if dev.type == "cuda":
            try:
                free_bytes, _ = torch.cuda.mem_get_info(dev)
                est_bytes = (n_img * n_txt * 4) + (n_img * n_img * 4 * 3)
                if free_bytes < est_bytes:
                    use_cpu_gram = True
            except Exception:
                pass
        comp_dev = torch.device("cpu") if use_cpu_gram else dev
        q_centered = torch.empty((n_img, n_txt), device=comp_dev, dtype=torch.float32)
        for start in range(0, n_img, batch_size):
            end = min(start + batch_size, n_img)
            qb = F.softmax((f_img[start:end] @ f_txt.T) / temp, dim=1) - mean_q.unsqueeze(0)
            q_centered[start:end] = qb.to(comp_dev)

        gram = (q_centered @ q_centered.T) / denom
        try:
            eigvals_asc, u_asc = torch.linalg.eigh(gram)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            q_centered = q_centered.cpu()
            gram = gram.cpu()
            eigvals_asc, u_asc = torch.linalg.eigh(gram)

        eigvals = torch.flip(eigvals_asc, dims=[0])
        if clamp_negative:
            eigvals = eigvals.clamp(min=0.0)
        u_desc = torch.flip(u_asc, dims=[1])

        pos_vals = eigvals.clamp(min=0.0)
        cum_e = torch.cumsum(pos_vals, dim=0)
        cum_e = cum_e / (cum_e[-1] + 1e-12)
        k_star = int(torch.searchsorted(cum_e, beta_e).item()) + 1
        k_star = max(min_k, min(k_star, eigvals.shape[0]))

        lam_k = pos_vals[:k_star].clamp(min=1e-12)
        v_k = (q_centered.T @ u_desc[:, :k_star]) / torch.sqrt(lam_k * denom).unsqueeze(0)
        return eigvals[:k_star].to(dev), v_k.to(dev), k_star

    use_cpu_cov = False
    if dev.type == "cuda" and n_txt > 8192:
        try:
            free_bytes, _ = torch.cuda.mem_get_info(dev)
            if free_bytes < (n_txt * n_txt * 4 * 3):
                use_cpu_cov = True
        except Exception:
            pass
    cov_dev = torch.device("cpu") if use_cpu_cov else dev
    cov_mat = torch.zeros(n_txt, n_txt, device=cov_dev, dtype=torch.float32)
    for start in range(0, n_img, batch_size):
        end = min(start + batch_size, n_img)
        q_b = F.softmax((f_img[start:end] @ f_txt.T) / temp, dim=1) - mean_q.unsqueeze(0)
        if use_cpu_cov:
            q_cpu = q_b.cpu()
            cov_mat += q_cpu.T @ q_cpu
        else:
            cov_mat += q_b.T @ q_b
    cov_mat = cov_mat / denom

    try:
        eigvals_asc, eigvecs_asc = torch.linalg.eigh(cov_mat)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        eigvals_asc, eigvecs_asc = torch.linalg.eigh(cov_mat.cpu())

    eigvals = torch.flip(eigvals_asc, dims=[0]).to(dev)
    if clamp_negative:
        eigvals = eigvals.clamp(min=0.0)
    eigvecs = torch.flip(eigvecs_asc, dims=[1]).to(dev)
    cum_e = torch.cumsum(eigvals, dim=0)
    cum_e = cum_e / (cum_e[-1] if not clamp_negative else (eigvals.sum() + 1e-12))
    k_star = int(torch.searchsorted(cum_e, beta_e).item()) + 1
    k_star = max(min_k, min(k_star, eigvals.shape[0]))
    return eigvals[:k_star], eigvecs[:, :k_star], k_star


@torch.no_grad()
def rank_safe_spectral_select(
    img_feats: torch.Tensor,
    txt_feats: torch.Tensor,
    num_total_classes: int,
    temperature: float = 0.01,
    beta_e: float = 0.95,
    beta_c: float = 0.99,
    target_budget: Optional[int] = None,
    batch_size: int = 512,
    device: str = "cpu",
    concepts: Optional[Sequence[str]] = None,
    old_class_names: Optional[Sequence[str]] = None,
    seeding_mode: str = "boundary_completion",
) -> Dict[str, object]:
    """Run IsoSpec-GCD Phase I Rank-Safe Dual Gram Spectral Selection.

    1. Solves exact covariance eigendecomposition (via Dual Gram when N < M) to obtain
       eigenpairs (lambda_m, v_m) at cumulative variance threshold beta_e = 0.95 (k*)
       and spectral energy knee j* at threshold beta_c = 0.99.
    2. Enforces rank-safe budget floor B = min(M, max(j*, K_total)) (Proposition 1).
    3. Selects the top-B unique canonical concepts strictly in descending order of spectral
       energy s_c (C_{top-B}), ensuring zero displacement of high-energy novel-class concepts.
    4. Completes the supervised boundary C = C_{top-B} U Y_{old} by appending any remaining
       known labeled Old classes present in the dictionary (ordered by descending s_c).
    """
    dev = torch.device(device)
    f_img = F.normalize(img_feats.float(), dim=-1).to(dev)
    f_txt = F.normalize(txt_feats.float(), dim=-1).to(dev)
    n_txt = f_txt.shape[0]

    eigvals, eigvecs, k_star = _streaming_exact_covariance_eigh(
        f_img=f_img,
        f_txt=f_txt,
        temp=temperature,
        beta_e=beta_e,
        batch_size=batch_size,
        min_k=1,
    )
    eig_basis = eigvecs[:, :k_star] * torch.sqrt(eigvals[:k_star].clamp(min=1e-12)).unsqueeze(0)
    raw_scores = (eig_basis**2).sum(dim=1)

    sorted_scores, sorted_idx = torch.sort(raw_scores, descending=True)
    cum_c = torch.cumsum(sorted_scores, dim=0) / (sorted_scores.sum() + 1e-12)
    j_star = min(n_txt, int(torch.searchsorted(cum_c, beta_c).item()) + 1)

    if target_budget is not None and target_budget > 0:
        budget = min(n_txt, int(target_budget))
    else:
        budget = min(n_txt, max(j_star, int(num_total_classes)))

    chosen_list: List[int] = []
    seen_idx = set()
    seen_keys = set()
    num_seeded_old = 0

    if seeding_mode in ("internal_strict", "internal_append") and concepts is not None and len(concepts) == n_txt and old_class_names:
        # Internal Seeding: place present Old classes inside budget B first, then fill remaining slots up to B by s_c
        variant_to_idx: Dict[str, int] = {}
        for i in sorted_idx.tolist():
            for v in expand_class_key_variants(concepts[i]):
                if v not in variant_to_idx:
                    variant_to_idx[v] = i
        for name in old_class_names:
            if len(chosen_list) >= budget and seeding_mode == "internal_strict":
                break
            variants = expand_class_key_variants(name)
            matched_idx = next((variant_to_idx[v] for v in variants if v in variant_to_idx), None)
            if matched_idx is None or matched_idx in seen_idx:
                continue
            c_variants = expand_class_key_variants(concepts[matched_idx])
            if any(v in seen_keys for v in c_variants):
                continue
            chosen_list.append(int(matched_idx))
            seen_idx.add(int(matched_idx))
            seen_keys.update(variants)
            seen_keys.update(c_variants)
            num_seeded_old += 1

        for ci in sorted_idx.tolist():
            if len(chosen_list) >= budget:
                break
            if ci in seen_idx:
                continue
            c_variants = expand_class_key_variants(concepts[ci])
            if any(v in seen_keys for v in c_variants):
                continue
            seen_keys.update(c_variants)
            chosen_list.append(int(ci))
            seen_idx.add(int(ci))

        if seeding_mode == "internal_append":
            for name in old_class_names:
                variants = expand_class_key_variants(name)
                if any(v in seen_keys for v in variants):
                    continue
                matched_idx = next((variant_to_idx[v] for v in variants if v in variant_to_idx), None)
                if matched_idx is not None and matched_idx not in seen_idx:
                    chosen_list.append(int(matched_idx))
                    seen_idx.add(int(matched_idx))
                    seen_keys.update(variants)
                    seen_keys.update(expand_class_key_variants(concepts[matched_idx]))
                    num_seeded_old += 1
    else:
        # Step 3: Select top-B unique canonical concepts in descending order of s_c (no displacement!)
        for ci in sorted_idx.tolist():
            if len(chosen_list) >= budget:
                break
            if ci in seen_idx:
                continue
            if concepts is not None and len(concepts) == n_txt:
                c_variants = expand_class_key_variants(concepts[ci])
                if any(v in seen_keys for v in c_variants):
                    continue
                seen_keys.update(c_variants)
            chosen_list.append(int(ci))
            seen_idx.add(int(ci))

        # Guarantee at least budget B concepts if aggressively deduplicated
        if len(chosen_list) < budget:
            for ci in sorted_idx.tolist():
                if len(chosen_list) >= budget:
                    break
                if ci not in seen_idx:
                    chosen_list.append(int(ci))
                    seen_idx.add(int(ci))

        # Step 4: Supervised boundary completion C = C_{top-B} U Y_{old} ordered by descending s_c
        if concepts is not None and len(concepts) == n_txt and old_class_names:
            variant_to_idx = {}
            for i in sorted_idx.tolist():
                for v in expand_class_key_variants(concepts[i]):
                    if v not in variant_to_idx:
                        variant_to_idx[v] = i

            missing_old_set = set()
            for name in old_class_names:
                variants = expand_class_key_variants(name)
                if any(v in seen_keys for v in variants):
                    num_seeded_old += 1
                    continue
                matched_idx = next((variant_to_idx[v] for v in variants if v in variant_to_idx), None)
                if matched_idx is not None and matched_idx not in seen_idx:
                    missing_old_set.add(int(matched_idx))

            missing_old_ordered = sorted(
                missing_old_set,
                key=lambda idx: float(raw_scores[idx].item()),
                reverse=True,
            )
            for matched_idx in missing_old_ordered:
                c_variants = expand_class_key_variants(concepts[matched_idx])
                if any(v in seen_keys for v in c_variants):
                    continue
                chosen_list.append(int(matched_idx))
                seen_idx.add(int(matched_idx))
                seen_keys.update(c_variants)
                num_seeded_old += 1

    selected_indices = np.array(chosen_list, dtype=np.int64)

    return {
        "selected_indices": selected_indices,
        "scores": raw_scores.detach().cpu(),
        "j_star_spectral": int(j_star),
        "k_star": int(k_star),
        "budget": int(len(selected_indices)),
        "pool_size": int(len(selected_indices)),
        "num_seeded_old": int(num_seeded_old),
        "regime": "dual_gram" if f_img.shape[0] < n_txt else "primal_cov",
    }


spectral_submodular_select = rank_safe_spectral_select


def run_stage1_selection(args: SimpleNamespace) -> Dict[str, object]:
    """Standalone Step-1 runner producing filtered concepts CSV & teacher embedding cache."""
    if str(local_config.SPECTRALGCD_ROOT) not in sys.path:
        sys.path.append(str(local_config.SPECTRALGCD_ROOT))
    from clip import clip as openai_clip  # noqa: E402
    from data.augmentations import get_transform  # noqa: E402
    from data.get_datasets import get_class_splits, get_datasets  # noqa: E402
    from model import ContrastiveLearningViewGenerator  # noqa: E402
    import open_clip  # noqa: E402

    device = torch.device(f"cuda:{args.cuda_dev}" if torch.cuda.is_available() else "cpu")
    args.interpolation, args.crop_pct, args.n_views, args.transform = 3, 0.875, 2, "imagenet"
    args.use_ssb_splits, args.prop_train_labels = True, 0.5
    args = get_class_splits(args)
    args.image_size = 224
    num_old = len(args.train_classes)
    num_total = num_old + len(args.unlabeled_classes)
    append_old = args.deleak_mode != "remove_all_classes"

    local_config.refresh_data_roots()
    train_tf, test_tf = get_transform(args.transform, image_size=args.image_size, args=args)
    _, _, _, _, train_examples_test = get_datasets(
        args.dataset_name, ContrastiveLearningViewGenerator(train_tf, args.n_views), test_tf, args
    )
    teacher_loader = DataLoader(
        train_examples_test,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
    )

    concepts, dict_stats = prepare_dictionary(
        dictionary_path=local_config.DICTIONARIES_ROOT / args.dictionary_name,
        dataset_name=args.dataset_name,
        class_names_root=local_config.CLASS_NAMES_ROOT,
        deleak_mode=args.deleak_mode,
        append_old_classes=append_old,
        deduplicate=True,
        min_chars=2,
    )
    prompts = format_concept_prompts(concepts, args.dataset_name, use_specialized_template=True)
    s1_raw = format_concept_prompts(concepts, args.dataset_name, use_specialized_template=False)
    stage1_prompts = s1_raw if s1_raw != prompts else None

    dict_stem = Path(args.dictionary_name).stem
    cache_tag = f"{args.dataset_name}_{dict_stem}_deleak-{args.deleak_mode}_appendOld-{int(append_old)}_isospec"
    teacher_clip, _, _ = open_clip.create_model_and_transforms(args.teacher_name)
    teacher_clip = teacher_clip.to(device).eval()
    for p in teacher_clip.parameters():
        p.requires_grad = False
    payload = extract_and_cache_teacher_embeddings(
        teacher_model=teacher_clip,
        dataloader=teacher_loader,
        prompts=prompts,
        tokenize_fn=lambda x: openai_clip.tokenize(x, truncate=True),
        cache_dir=local_config.CACHE_ROOT,
        cache_tag=cache_tag,
        device=device,
        use_fp16=False,
        img_cache_tag=args.dataset_name,
        stage1_prompts=stage1_prompts,
    )
    del teacher_clip
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t_img = payload["img_feats"].float()
    t_s1 = (
        payload["stage1_txt_feats"].float()
        if (stage1_prompts and "stage1_txt_feats" in payload)
        else payload["txt_feats"].float()
    )
    old_cls_names, _ = load_split_class_names(args.dataset_name, local_config.CLASS_NAMES_ROOT)

    sel_res = rank_safe_spectral_select(
        img_feats=t_img,
        txt_feats=t_s1,
        num_total_classes=num_total,
        temperature=0.01,
        beta_e=args.beta_e,
        beta_c=args.beta_c,
        device=str(device),
        concepts=concepts,
        old_class_names=old_cls_names if append_old else None,
    )
    sel_idx = sel_res["selected_indices"]
    meta = {
        k: sel_res[k]
        for k in ["j_star_spectral", "k_star", "budget", "pool_size", "num_seeded_old", "regime"]
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = (
        out_dir
        / f"{args.dataset_name}_isospec_{dict_stem}_deleak-{args.deleak_mode}_concepts.csv"
    )
    pd.DataFrame({"ClassName": [concepts[i] for i in sel_idx], "DictIndex": sel_idx}).to_csv(
        csv_path, index=False
    )
    meta_path = csv_path.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {"stage1_meta": meta, "dict_stats": dict_stats, "selected_count": int(len(sel_idx))},
            f,
            indent=2,
        )
    print(f"[Step 1 Done] Saved {len(sel_idx)} concepts to {csv_path} (meta: {meta})")
    return {"csv_path": str(csv_path), "selected_count": len(sel_idx), "meta": meta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Step 1: Exact Dual Gram Rank-Safe Spectral Concept Filtering for IsoSpec-GCD"
    )
    parser.add_argument("--dataset_name", type=str, default="cub")
    parser.add_argument("--dictionary_name", type=str, default="textgcd_tags_dictionary.csv")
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
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--beta_e", type=float, default=0.95)
    parser.add_argument("--beta_c", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cuda_dev", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default=str(local_config.FILTERED_CONCEPTS_ROOT))
    run_stage1_selection(parser.parse_args())
