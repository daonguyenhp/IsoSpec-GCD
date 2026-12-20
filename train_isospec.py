"""Phase II Training & Evaluation Engine for IsoSpec-GCD.

Integrates the two parameter-free pillars of IsoSpec-GCD:
- Phase I: Exact Dual Gram Eigendecomposition & Rank-Safe Internal Seeding
  (`B = min(M, max(j*, K_total))`, `|C| = B` strictly, ordered by descending spectral
  energy `s_c`), or loads a pre-computed CSV from `spectral_selection.py` via
  `--path_to_filtered_concepts`.
- Phase II: Cayley-Orthogonal Semantic-Anchored Projection (`Q in St(768, 512)` via
  skew-symmetric Cayley parameterization, zero-initialized Flamingo `tanh(alpha)` residual
  gate, and smooth semantic mixture temperature scale `gamma = tau_KD / tau_cls = 0.10`)
  with global bidirectional KL co-distillation and standard two-group SGD optimization.

Can be executed directly from CLI (`python train_isospec.py --dataset_name cub ...`)
or imported by priority notebooks and `scripts/run_benchmark_suite.py`.
"""

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy("file_system")
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score
from torch.optim import SGD
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config as local_config  # noqa: E402

if str(local_config.SPECTRALGCD_ROOT) not in sys.path:
    sys.path.append(str(local_config.SPECTRALGCD_ROOT))

from data.augmentations import get_transform  # noqa: E402
from data.get_datasets import get_class_splits, get_datasets  # noqa: E402
from utils.cluster_and_log_utils import split_cluster_acc_v2  # noqa: E402

from dictionary_hygiene import (  # noqa: E402
    canonical_dedup_key,
    expand_class_key_variants,
    format_concept_prompts,
    load_split_class_names,
    normalize_concept_key,
    prepare_dictionary,
)
from model import (  # noqa: E402
    ContrastiveLearningViewGenerator,
    CustomCosineAnnealingLR,
    DINOHead,
    DistillLoss,
    IsometricSemanticAnchoredProjection,
    SupConLoss,
    global_kl_distillation,
    info_nce_logits,
)
from spectral_selection import (  # noqa: E402
    extract_and_cache_teacher_embeddings,
    rank_safe_spectral_select,
)
from utils.export_paper_artifacts import export_all  # noqa: E402


def _get_openai_clip():
    try:
        from clip import clip as openai_clip  # noqa: E402

        return openai_clip
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Missing dependency ({exc.name}) for CLIP tokenization/loading. Install with: pip install ftfy regex"
        ) from exc


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, PyTorch, and cuDNN."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def setup_trainable_student_clip(clip_model: nn.Module, grad_from_block: int = 11) -> nn.Module:
    """Freeze CLIP text encoder and visual blocks < `grad_from_block` (SpectralGCD parity)."""
    for p in clip_model.parameters():
        p.requires_grad = False
    for name, p in clip_model.named_parameters():
        if "visual.transformer.resblocks" in name:
            if int(name.split(".")[3]) >= grad_from_block:
                p.requires_grad = True
    return clip_model


@torch.no_grad()
def encode_student_texts(
    clip_model: nn.Module,
    prompts: Sequence[str],
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    """Encode concept prompts with frozen CLIP student text encoder."""
    openai_clip = _get_openai_clip()
    clip_model.eval()
    feats = []
    for start in range(0, len(prompts), batch_size):
        toks = openai_clip.tokenize(list(prompts[start : start + batch_size]), truncate=True).to(
            device
        )
        t = clip_model.encode_text(toks).float()
        feats.append(t)
    all_t = torch.cat(feats, dim=0).to(device) if feats else torch.empty(0, 0, device=device)
    return all_t / all_t.norm(dim=-1, keepdim=True)


@torch.no_grad()
def predict_on_loader(
    backbone: nn.Module,
    proj_head: IsometricSemanticAnchoredProjection,
    projector: DINOHead,
    norm_student_txt: torch.Tensor,
    dataloader: DataLoader,
    num_labeled_classes: int,
    device: torch.device,
    temperature: float = 0.01,
) -> Dict[str, object]:
    """Evaluate All/Old/New Hungarian clustering accuracy and New-class Silhouette."""
    backbone.eval()
    proj_head.eval()
    projector.eval()

    all_preds, all_targets, all_probs, all_cm, all_proj_feats = [], [], [], [], []
    for batch in dataloader:
        images, labels = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        img_feats = F.normalize(backbone.encode_image(images).float(), dim=-1)
        cm_logits = (img_feats @ norm_student_txt.T) / temperature
        proj_cm = proj_head(cm_logits)
        _, cls_logits = projector(proj_cm)

        all_preds.append(cls_logits.argmax(dim=-1).cpu().numpy())
        all_targets.append(labels.cpu().numpy())
        all_probs.append(F.softmax(cls_logits / 0.1, dim=-1).cpu())
        all_cm.append(cm_logits.cpu())
        all_proj_feats.append(F.normalize(proj_cm, dim=-1).cpu().numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    mask_old = np.array([int(t) < num_labeled_classes for t in targets], dtype=bool)
    all_acc, old_acc, new_acc = split_cluster_acc_v2(targets, preds, mask_old)

    proj_np = np.concatenate(all_proj_feats, axis=0)
    new_mask = ~mask_old
    sil_new = 0.0
    if int(new_mask.sum()) > 10 and len(np.unique(targets[new_mask])) > 1:
        sil_new = float(
            silhouette_score(
                proj_np[new_mask],
                targets[new_mask],
                sample_size=min(5000, int(new_mask.sum())),
                random_state=42,
            )
        )

    return {
        "all_acc": float(all_acc),
        "old_acc": float(old_acc),
        "new_acc": float(new_acc),
        "sil_new": sil_new,
        "preds": preds,
        "targets": targets,
        "probs": torch.cat(all_probs, dim=0),
        "cm_logits": torch.cat(all_cm, dim=0),
        "proj_feats": proj_np,
        "mask_old": mask_old,
    }


def compute_dictionary_diagnostics(
    selected_concepts: Sequence[str],
    selected_txt_feats: torch.Tensor,
    student_cm_logits: torch.Tensor,
    teacher_cm_logits: torch.Tensor,
    new_class_names: Sequence[str],
) -> Dict[str, float]:
    """Compute Vendi diversity, >0.90 redundancy, New-overlap audit, and Spearman rho."""
    norm_txt = F.normalize(selected_txt_feats.float().cpu(), dim=-1)
    sim = norm_txt @ norm_txt.T
    tri_i, tri_j = torch.triu_indices(sim.shape[0], sim.shape[0], offset=1)
    pair_sims = sim[tri_i, tri_j]

    gram = norm_txt @ norm_txt.T
    eigs = torch.linalg.eigvalsh(gram / float(max(1, norm_txt.shape[0]))).clamp(min=1e-12)
    vendi = float(torch.exp(-torch.sum(eigs * torch.log(eigs))).item())

    sel_keys = {v for c in selected_concepts for v in expand_class_key_variants(c)}
    new_overlap_cnt = sum(
        1
        for c in new_class_names
        if c and any(v in sel_keys for v in expand_class_key_variants(c))
    )

    s_np = student_cm_logits.float().cpu().numpy()
    t_np = teacher_cm_logits.float().cpu().numpy()
    rhos = []
    for idx in range(min(500, s_np.shape[0])):
        r, _ = spearmanr(s_np[idx], t_np[idx])
        if not np.isnan(r):
            rhos.append(float(r))

    return {
        "num_concepts": len(selected_concepts),
        "redundant_pairs_gt_0.85": int((pair_sims > 0.85).sum().item()),
        "redundant_pairs_gt_0.90": int((pair_sims > 0.90).sum().item()),
        "redundancy_pair_rate": (
            float((pair_sims > 0.90).float().mean().item()) if pair_sims.numel() > 0 else 0.0
        ),
        "vendi_diversity": vendi,
        "new_class_name_overlap": new_overlap_cnt,
        "spearman_rho": float(np.mean(rhos)) if rhos else 0.0,
    }


def _load_prefiltered_csv(csv_path: Path, full_concepts: Sequence[str]) -> np.ndarray:
    """Map pre-filtered CSV from Step 1 back onto candidate dictionary indices."""
    df = pd.read_csv(csv_path)
    norm_to_idx, canon_to_idx = {}, {}
    for i, c in enumerate(full_concepts):
        nk, ck = normalize_concept_key(c), canonical_dedup_key(c)
        if nk and nk not in norm_to_idx:
            norm_to_idx[nk] = i
        if ck and ck not in canon_to_idx:
            canon_to_idx[ck] = i

    sel_list = []
    seen = set()
    has_idx = "DictIndex" in df.columns
    for _, row in df.iterrows():
        c_name = str(row["ClassName"]).strip()
        idx = (
            int(row["DictIndex"])
            if has_idx
            and int(row["DictIndex"]) < len(full_concepts)
            and full_concepts[int(row["DictIndex"])] == c_name
            else None
        )
        if idx is None:
            idx = norm_to_idx.get(
                normalize_concept_key(c_name), canon_to_idx.get(canonical_dedup_key(c_name))
            )
        if idx is None or idx in seen:
            continue
        seen.add(idx)
        sel_list.append(idx)
    return np.array(sel_list, dtype=np.int64)


def run_experiment(cfg: Optional[Dict] = None) -> Dict[str, object]:
    """Run IsoSpec-GCD Phase I & Phase II training and evaluation."""
    defaults = {
        "method": "isospec",
        "dataset_name": "cub",
        "dictionary_name": "textgcd_tags_dictionary.csv",
        "deleak_mode": "none",
        "teacher_name": "hf-hub:laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        "path_to_filtered_concepts": None,
        "use_ssb_splits": True,
        "prop_train_labels": 0.5,
        "batch_size": 128,
        "num_workers": 2,
        "epochs": 200,
        "lr": 0.1,
        "lr_backbone": 0.005,
        "lr_eta_min": 1e-3,
        "momentum": 0.9,
        "weight_decay": 5e-5,
        "sup_weight": 0.35,
        "memax_weight": None,
        "warmup_teacher_temp": 0.07,
        "teacher_temp": 0.04,
        "warmup_teacher_temp_epochs": 30,
        "temperature": 0.01,
        "cls_temperature": 0.10,
        "beta_e": 0.95,
        "beta_c": 0.99,
        "use_semantic_anchor": True,
        "smooth_temp_scale": None,
        "anchor_gate_scale": 1.0,
        "anchor_lr": None,
        "seeding_mode": "boundary_completion",
        "append_old_classes": None,
        "seed": 0,
        "cuda_dev": 0,
        "test_frequency": 5,
        "checkpoint_freq": 5,
        "resume": True,
        "use_fp16": False,
        "exp_id": None,
    }
    if cfg:
        defaults.update(cfg)
    args = SimpleNamespace(**defaults)
    args.method = "isospec"
    if args.append_old_classes is None:
        args.append_old_classes = args.deleak_mode != "remove_all_classes"
    args.append_old_classes = bool(args.append_old_classes)
    set_seed(args.seed)

    local_config.refresh_data_roots()
    device = torch.device(f"cuda:{args.cuda_dev}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch.empty(0, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    args.interpolation, args.crop_pct, args.n_views, args.transform = 3, 0.875, 2, "imagenet"
    args = get_class_splits(args)
    args.image_size = 224
    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    num_total_classes = args.num_labeled_classes + args.num_unlabeled_classes
    if args.memax_weight is None:
        args.memax_weight = local_config.DEFAULT_MEMAX_WEIGHTS.get(args.dataset_name, 2.0)

    if args.exp_id is None:
        dict_stem = Path(args.dictionary_name).stem
        args.exp_id = f"{args.dataset_name}_{dict_stem}_isospec_deleak-{args.deleak_mode}_ep{args.epochs}_seed{args.seed}"

    out_dir = local_config.EXP_ROOT / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    final_eval_path = out_dir / "final_eval.pt"

    if args.resume and summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if (
            cached.get("version") == "isospec"
            and cached.get("exp_id") == args.exp_id
            and int(cached.get("epochs", -1)) == int(args.epochs)
            and int(cached.get("seed", -1)) == int(args.seed)
        ):
            cached["final_eval"] = (
                torch.load(final_eval_path, map_location="cpu", weights_only=False)
                if final_eval_path.exists()
                else None
            )
            print(
                f"[SKIP DONE] {args.exp_id} -> All={cached['final_all_acc']:.2f}% Old={cached['final_old_acc']:.2f}% New={cached['final_new_acc']:.2f}%"
            )
            return cached

    t0 = time.time()
    train_tf, test_tf = get_transform(args.transform, image_size=args.image_size, args=args)
    train_ds, _, unlabelled_test_ds, _, train_examples_test = get_datasets(
        args.dataset_name, ContrastiveLearningViewGenerator(train_tf, args.n_views), test_tf, args
    )

    label_len, unlabelled_len = len(train_ds.labelled_dataset), len(train_ds.unlabelled_dataset)
    weights = [
        1.0 if i < label_len else label_len / max(1, unlabelled_len) for i in range(len(train_ds))
    ]
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.DoubleTensor(weights), num_samples=len(train_ds)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    eval_loader = DataLoader(
        unlabelled_test_ds, batch_size=256, shuffle=False, num_workers=args.num_workers
    )
    teacher_loader = DataLoader(
        train_examples_test,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
    )

    # Step 0: Universal dataset-agnostic dictionary hygiene
    dict_path = local_config.DICTIONARIES_ROOT / args.dictionary_name
    concepts, dict_stats = prepare_dictionary(
        dictionary_path=dict_path,
        dataset_name=args.dataset_name,
        class_names_root=local_config.CLASS_NAMES_ROOT,
        deleak_mode=args.deleak_mode,
        append_old_classes=args.append_old_classes,
        deduplicate=True,
        min_chars=2,
    )
    prompts = format_concept_prompts(concepts, args.dataset_name, use_specialized_template=True)
    s1_raw = format_concept_prompts(concepts, args.dataset_name, use_specialized_template=False)
    stage1_prompts = s1_raw if s1_raw != prompts else None

    p_hash = hashlib.md5("\n".join(prompts).encode("utf-8")).hexdigest()[:12]
    s1_hash = (
        hashlib.md5("\n".join(stage1_prompts).encode("utf-8")).hexdigest()[:12]
        if stage1_prompts
        else None
    )
    cache_tag = f"{args.dataset_name}_{Path(args.dictionary_name).stem}_deleak-{args.deleak_mode}_appendOld-{int(args.append_old_classes)}_isospec"
    cache_file = local_config.CACHE_ROOT / f"{cache_tag}_teacher_emb.pt"

    teacher_payload = None
    target_cache_dtype = torch.float16 if args.use_fp16 else torch.float32
    if cache_file.exists():
        p = torch.load(cache_file, map_location="cpu", weights_only=False)
        ok_dtype = (
            "txt_feats" in p
            and "img_feats" in p
            and p["txt_feats"].dtype == target_cache_dtype
            and p["img_feats"].dtype == target_cache_dtype
        )
        ok_p = ok_dtype and p.get("num_prompts") == len(prompts) and p.get("prompt_hash") == p_hash
        ok_s1 = (stage1_prompts is None) or (
            "stage1_txt_feats" in p
            and p["stage1_txt_feats"].dtype == target_cache_dtype
            and p.get("num_stage1_prompts") == len(stage1_prompts)
            and p.get("stage1_hash") == s1_hash
        )
        if ok_p and ok_s1:
            teacher_payload = p

    if teacher_payload is None:
        import open_clip

        openai_clip = _get_openai_clip()
        teacher_clip, _, _ = open_clip.create_model_and_transforms(args.teacher_name)
        teacher_clip = teacher_clip.to(device).eval()
        for p in teacher_clip.parameters():
            p.requires_grad = False
        teacher_payload = extract_and_cache_teacher_embeddings(
            teacher_model=teacher_clip,
            dataloader=teacher_loader,
            prompts=prompts,
            tokenize_fn=lambda x: openai_clip.tokenize(x, truncate=True),
            cache_dir=local_config.CACHE_ROOT,
            cache_tag=cache_tag,
            device=device,
            use_fp16=args.use_fp16,
            img_cache_tag=args.dataset_name,
            stage1_prompts=stage1_prompts,
        )
        del teacher_clip
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    t_img_feats = teacher_payload["img_feats"].float()
    t_txt_feats = teacher_payload["txt_feats"].float()
    t_stage1_feats = (
        teacher_payload["stage1_txt_feats"].float()
        if (stage1_prompts and "stage1_txt_feats" in teacher_payload)
        else t_txt_feats
    )
    uq_to_row = {int(u): i for i, u in enumerate(teacher_payload["uqidxs"].tolist())}
    old_cls_names, new_cls_names = load_split_class_names(
        args.dataset_name, local_config.CLASS_NAMES_ROOT
    )

    # Phase I: Exact Dual Gram Rank-Safe Spectral Selection (|C| = B = min(M, max(j*, K_total)))
    t_s1_start = time.time()
    if args.path_to_filtered_concepts and Path(args.path_to_filtered_concepts).exists():
        sel_idx = _load_prefiltered_csv(Path(args.path_to_filtered_concepts), concepts)
        stage1_meta = {
            "loaded_from_csv": str(args.path_to_filtered_concepts),
            "budget": int(len(sel_idx)),
        }
    else:
        sel_res = rank_safe_spectral_select(
            img_feats=t_img_feats,
            txt_feats=t_stage1_feats,
            num_total_classes=num_total_classes,
            temperature=args.temperature,
            beta_e=args.beta_e,
            beta_c=args.beta_c,
            device=str(device),
            concepts=concepts,
            old_class_names=old_cls_names if args.append_old_classes else None,
            seeding_mode=args.seeding_mode,
        )
        sel_idx = sel_res["selected_indices"]
        stage1_meta = {
            k: sel_res[k]
            for k in [
                "j_star_spectral",
                "k_star",
                "budget",
                "pool_size",
                "num_seeded_old",
                "regime",
            ]
        }

    selected_concepts = [concepts[i] for i in sel_idx]
    selected_prompts = [prompts[i] for i in sel_idx]
    stage1_sec = float(time.time() - t_s1_start)
    t_s2_start = time.time()
    pd.DataFrame({"ClassName": selected_concepts, "DictIndex": sel_idx}).to_csv(
        out_dir / "selected_concepts_init.csv", index=False
    )

    def _build_teacher_cm(indices: np.ndarray) -> torch.Tensor:
        return (
            F.normalize(t_img_feats, dim=-1) @ F.normalize(t_txt_feats[indices], dim=-1).T
        ) / args.temperature

    teacher_cm_all = _build_teacher_cm(sel_idx)

    # Phase II: Student CLIP ViT-B/16 + DINOHead + IsometricSemanticAnchoredProjection
    set_seed(args.seed)
    amp_enabled = bool(args.use_fp16) and (device.type == "cuda")
    student_clip, _ = _get_openai_clip().load("ViT-B/16", device=device)
    if amp_enabled or device.type == "cpu":
        student_clip = student_clip.float()
    student_clip = setup_trainable_student_clip(student_clip, grad_from_block=11)
    norm_student_txt = encode_student_texts(student_clip, selected_prompts, device=device)

    # Temperature scaling ratio gamma (defaults to tau_KD / tau_cls = 0.01 / 0.10 = 0.10)
    smooth_temp_scale = (
        float(args.smooth_temp_scale)
        if args.smooth_temp_scale is not None
        else float(args.temperature) / float(args.cls_temperature)
    )

    projector = DINOHead(in_dim=768, out_dim=num_total_classes, nlayers=3).to(device)
    proj_head = IsometricSemanticAnchoredProjection(
        student_text_features=norm_student_txt,
        out_dim=768,
        use_semantic_anchor=args.use_semantic_anchor,
        smooth_temp_scale=smooth_temp_scale,
        gate_scale=float(args.anchor_gate_scale),
        seed=args.seed,
    ).to(device)

    backbone_params = [p for p in student_clip.parameters() if p.requires_grad]
    anchor_params = []
    if args.use_semantic_anchor and proj_head.text_proj is not None:
        anchor_params.extend(list(proj_head.text_proj.parameters()))
        if proj_head.anchor_gate is not None:
            anchor_params.append(proj_head.anchor_gate)
    head_params = list(projector.parameters()) + list(proj_head.w_res.parameters())
    if args.anchor_lr is not None and len(anchor_params) > 0:
        lr_anc = float(args.anchor_lr)
        param_groups = [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr},
            {"params": anchor_params, "lr": lr_anc},
        ]
        eta_mins = [
            args.lr_backbone * args.lr_eta_min,
            args.lr * args.lr_eta_min,
            lr_anc * args.lr_eta_min,
        ]
    else:
        param_groups = [
            {"params": backbone_params + anchor_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr},
        ]
        eta_mins = [args.lr_backbone * args.lr_eta_min, args.lr * args.lr_eta_min]

    optimizer = SGD(
        param_groups,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scheduler = CustomCosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs),
        eta_mins=eta_mins,
    )
    cluster_criterion = DistillLoss(
        min(args.warmup_teacher_temp_epochs, args.epochs),
        args.epochs,
        args.n_views,
        args.warmup_teacher_temp,
        args.teacher_temp,
    )
    sup_con_criterion = SupConLoss()

    scaler = (
        (
            torch.amp.GradScaler("cuda", enabled=True)
            if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
            else torch.cuda.amp.GradScaler(enabled=True)
        )
        if amp_enabled
        else None
    )

    def _amp_ctx():
        return (
            torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.float16)
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast")
            else torch.cuda.amp.autocast(enabled=amp_enabled)
        )

    history = []
    best_all, best_old, best_new, eval_res = 0.0, 0.0, 0.0, None
    start_epoch, prev_elapsed, prev_stage2_sec = 0, 0.0, 0.0
    ckpt_path = out_dir / "checkpoint_last.pt"

    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if (
            ckpt.get("version") == "isospec"
            and ckpt.get("exp_id") == args.exp_id
            and int(ckpt.get("target_epochs", -1)) == int(args.epochs)
        ):
            sel_idx = np.asarray(ckpt["sel_idx"], dtype=np.int64)
            selected_concepts = list(ckpt["selected_concepts"])
            selected_prompts = list(ckpt["selected_prompts"])
            student_clip.load_state_dict(ckpt["student_clip_trainable"], strict=False)
            norm_student_txt = encode_student_texts(student_clip, selected_prompts, device=device)
            teacher_cm_all = _build_teacher_cm(sel_idx)
            proj_head.load_state_dict(ckpt["proj_head_state"])
            projector.load_state_dict(ckpt["projector_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            if amp_enabled and scaler is not None and ckpt.get("scaler_state") is not None:
                scaler.load_state_dict(ckpt["scaler_state"])
            history = list(ckpt.get("history", []))
            best_all, best_old, best_new = (
                float(ckpt.get("best_all", 0.0)),
                float(ckpt.get("best_old", 0.0)),
                float(ckpt.get("best_new", 0.0)),
            )
            prev_elapsed = float(ckpt.get("elapsed_sec", 0.0))
            prev_stage2_sec = float(ckpt.get("stage2_elapsed_sec", prev_elapsed))
            start_epoch = int(ckpt["epoch"]) + 1
            print(
                f"[RESUME] {args.exp_id} from epoch {start_epoch}/{args.epochs} (|C|={len(sel_idx)})"
            )

    for epoch in range(start_epoch, args.epochs):
        student_clip.train()
        proj_head.train()
        projector.train()
        loss_acc, n_steps = 0.0, 0

        for images, class_labels, uq_idxs, mask_lab in train_loader:
            mask_lab = mask_lab[:, 0].to(device, non_blocking=True).bool()
            class_labels = class_labels.to(device, non_blocking=True)
            images = torch.cat(images, dim=0).to(device, non_blocking=True)

            row_idx = torch.tensor([uq_to_row[int(u)] for u in uq_idxs.tolist()], dtype=torch.long)
            t_cm = teacher_cm_all[row_idx].to(device, non_blocking=True)
            t_cm = torch.cat([t_cm, t_cm], dim=0)

            with _amp_ctx():
                img_feats = F.normalize(student_clip.encode_image(images).float(), dim=-1)
                cm_rep = (img_feats @ norm_student_txt.T) / args.temperature
                fd_loss, rd_loss = global_kl_distillation(cm_rep, t_cm)
                proj_cm = proj_head(cm_rep)
                student_proj, student_out = projector(proj_cm)
                teacher_out = student_out.detach()

                if mask_lab.any():
                    sup_logits = torch.cat(
                        [f[mask_lab] for f in (student_out / args.cls_temperature).chunk(2)], dim=0
                    )
                    sup_labels = torch.cat([class_labels[mask_lab] for _ in range(2)], dim=0)
                    cls_loss = nn.CrossEntropyLoss()(sup_logits, sup_labels)
                    sup_proj = F.normalize(
                        torch.cat(
                            [f[mask_lab].unsqueeze(1) for f in student_proj.chunk(2)], dim=1
                        ),
                        dim=-1,
                    )
                    sup_con_loss = sup_con_criterion(
                        sup_proj, labels=class_labels[mask_lab], device=str(device)
                    )
                else:
                    cls_loss = torch.zeros((), device=device)
                    sup_con_loss = torch.zeros((), device=device)

                cluster_loss = cluster_criterion(student_out, teacher_out, epoch)
                avg_probs = (student_out / args.cls_temperature).softmax(dim=1).mean(dim=0)
                me_max = -torch.sum(torch.log(avg_probs ** (-avg_probs))) + math.log(
                    float(len(avg_probs))
                )
                cluster_loss = cluster_loss + args.memax_weight * me_max

                con_logits, con_labels = info_nce_logits(student_proj, device=str(device))
                con_loss = nn.CrossEntropyLoss()(con_logits, con_labels)
                loss = (
                    (1.0 - args.sup_weight) * (cluster_loss + con_loss)
                    + args.sup_weight * (cls_loss + sup_con_loss)
                    + (fd_loss + rd_loss)
                )

            optimizer.zero_grad()
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_acc += float(loss.item())
            n_steps += 1

        scheduler.step()

        if (epoch % args.test_frequency == 0) or (epoch == args.epochs - 1):
            eval_res = predict_on_loader(
                student_clip,
                proj_head,
                projector,
                norm_student_txt,
                eval_loader,
                args.num_labeled_classes,
                device,
                args.temperature,
            )
            all_acc, old_acc, new_acc = (
                eval_res["all_acc"],
                eval_res["old_acc"],
                eval_res["new_acc"],
            )
            if all_acc > best_all:
                best_all, best_old, best_new = all_acc, old_acc, new_acc
            row = {
                "epoch": epoch,
                "loss": loss_acc / max(1, n_steps),
                "all_acc": all_acc * 100.0,
                "old_acc": old_acc * 100.0,
                "new_acc": new_acc * 100.0,
                "sil_new": eval_res["sil_new"],
                "dict_size": len(selected_concepts),
            }
            history.append(row)
            print(
                f"[{args.exp_id}] Ep {epoch:03d}/{args.epochs} | Loss {row['loss']:.4f} | All {row['all_acc']:.2f}% | Old {row['old_acc']:.2f}% | New {row['new_acc']:.2f}% | Sil {row['sil_new']:.3f} | |C|={row['dict_size']}"
            )

        if (
            ((epoch + 1) % max(1, int(args.checkpoint_freq)) == 0)
            or (epoch % args.test_frequency == 0)
            or (epoch == args.epochs - 1)
        ):
            payload = {
                "version": "isospec",
                "exp_id": args.exp_id,
                "epoch": int(epoch),
                "target_epochs": int(args.epochs),
                "sel_idx": sel_idx,
                "selected_concepts": selected_concepts,
                "selected_prompts": selected_prompts,
                "student_clip_trainable": {
                    k: v.detach().cpu()
                    for k, v in student_clip.named_parameters()
                    if v.requires_grad
                },
                "proj_head_state": {k: v.detach().cpu() for k, v in proj_head.state_dict().items()},
                "projector_state": {k: v.detach().cpu() for k, v in projector.state_dict().items()},
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if amp_enabled else None,
                "history": history,
                "best_all": float(best_all),
                "best_old": float(best_old),
                "best_new": float(best_new),
                "elapsed_sec": float(prev_elapsed + (time.time() - t0)),
                "stage2_elapsed_sec": float(prev_stage2_sec + (time.time() - t_s2_start)),
            }
            tmp = ckpt_path.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            os.replace(tmp, ckpt_path)

    if eval_res is None:
        eval_res = predict_on_loader(
            student_clip,
            proj_head,
            projector,
            norm_student_txt,
            eval_loader,
            args.num_labeled_classes,
            device,
            args.temperature,
        )
    train_eval = predict_on_loader(
        student_clip,
        proj_head,
        projector,
        norm_student_txt,
        teacher_loader,
        args.num_labeled_classes,
        device,
        args.temperature,
    )
    diag = compute_dictionary_diagnostics(
        selected_concepts,
        t_txt_feats[sel_idx],
        train_eval["cm_logits"],
        teacher_cm_all,
        new_cls_names,
    )

    final_row = (
        history[-1]
        if history
        else {
            "all_acc": eval_res["all_acc"] * 100.0,
            "old_acc": eval_res["old_acc"] * 100.0,
            "new_acc": eval_res["new_acc"] * 100.0,
            "sil_new": eval_res["sil_new"],
        }
    )
    all_modules = [student_clip, proj_head, projector]
    total_params = int(sum(p.numel() for m in all_modules for p in m.parameters()))
    trainable_params = int(
        sum(p.numel() for m in all_modules for p in m.parameters() if p.requires_grad)
    )
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
        if torch.cuda.is_available()
        else 0.0
    )
    summary = {
        "version": "isospec",
        "exp_id": args.exp_id,
        "method": "isospec",
        "dataset_name": args.dataset_name,
        "dictionary_name": args.dictionary_name,
        "deleak_mode": args.deleak_mode,
        "epochs": int(args.epochs),
        "seed": int(args.seed),
        "use_semantic_anchor": args.use_semantic_anchor,
        "final_all_acc": final_row["all_acc"],
        "final_old_acc": final_row["old_acc"],
        "final_new_acc": final_row["new_acc"],
        "best_all_acc": best_all * 100.0,
        "best_old_acc": best_old * 100.0,
        "best_new_acc": best_new * 100.0,
        "final_sil_new": final_row["sil_new"],
        "elapsed_sec": float(prev_elapsed + (time.time() - t0)),
        "stage1_sec": stage1_sec,
        "stage2_sec": float(prev_stage2_sec + (time.time() - t_s2_start)),
        "peak_vram_mb": peak_vram_mb,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "stage1_meta": stage1_meta,
        "dict_stats": dict_stats,
        "diagnostics": diag,
        "history": history,
        "selected_concepts_sample": selected_concepts[:40],
        "final_eval": {
            "proj_feats": eval_res["proj_feats"],
            "targets": eval_res["targets"],
            "mask_old": eval_res["mask_old"],
        },
    }
    fe_tmp = final_eval_path.with_suffix(".pt.tmp")
    torch.save(summary["final_eval"], fe_tmp)
    os.replace(fe_tmp, final_eval_path)

    with open(summary_path.with_suffix(".json.tmp"), "w", encoding="utf-8") as f:
        json.dump(
            {k: v for k, v in summary.items() if k != "final_eval"},
            f,
            indent=2,
            ensure_ascii=False,
        )
    os.replace(summary_path.with_suffix(".json.tmp"), summary_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train & Evaluate IsoSpec-GCD")
    parser.add_argument("--dataset_name", type=str, default="cub")
    parser.add_argument("--dictionary_name", type=str, default="textgcd_tags_dictionary.csv")
    parser.add_argument(
        "--deleak_mode",
        type=str,
        default="none",
        choices=["none", "remove_new", "remove_all_classes"],
    )
    parser.add_argument(
        "--path_to_filtered_concepts",
        type=str,
        default=None,
        help="Optional Step-1 CSV from spectral_selection.py",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--lr_backbone", type=float, default=0.005)
    parser.add_argument("--sup_weight", type=float, default=0.35)
    parser.add_argument("--memax_weight", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cuda_dev", type=int, default=0)
    parser.add_argument(
        "--beta_e", type=float, default=0.95, help="Variance threshold for eigenvalues"
    )
    parser.add_argument(
        "--beta_c", type=float, default=0.99, help="Variance threshold for concepts"
    )
    parser.add_argument(
        "--thresholding_eig", type=float, default=None, help="SpectralGCD CLI alias for beta_e"
    )
    parser.add_argument(
        "--thresholding_concepts",
        type=float,
        default=None,
        help="SpectralGCD CLI alias for beta_c",
    )
    parser.add_argument("--no_semantic_anchor", action="store_true")
    parser.add_argument(
        "--smooth_temp_scale",
        type=float,
        default=None,
        help="Semantic mixture temperature scale gamma (default: tau_KD/tau_cls = 0.10; e.g. 0.05, 0.10, 0.20, 0.50)",
    )
    parser.add_argument(
        "--anchor_gate_scale",
        type=float,
        default=1.0,
        help="Bounded tanh gate scale (e.g. 0.5 or 1.0)",
    )
    parser.add_argument(
        "--anchor_lr",
        type=float,
        default=None,
        help="Optional dedicated learning rate for Stiefel-Cayley anchor (e.g. 0.02; None uses lr_backbone=0.005)",
    )
    parser.add_argument(
        "--seeding_mode",
        type=str,
        default="boundary_completion",
        choices=["boundary_completion", "internal_strict", "internal_append"],
        help="Phase-I Old-class seeding mode",
    )
    parser.add_argument("--exp_id", type=str, default=None)
    parser.add_argument("--no_resume", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    beta_e = args.thresholding_eig if args.thresholding_eig is not None else args.beta_e
    beta_c = args.thresholding_concepts if args.thresholding_concepts is not None else args.beta_c
    cfg = {
        "beta_e": beta_e,
        "beta_c": beta_c,
        "dataset_name": args.dataset_name,
        "dictionary_name": args.dictionary_name,
        "deleak_mode": args.deleak_mode,
        "path_to_filtered_concepts": args.path_to_filtered_concepts,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "lr": args.lr,
        "lr_backbone": args.lr_backbone,
        "sup_weight": args.sup_weight,
        "memax_weight": args.memax_weight,
        "seed": args.seed,
        "cuda_dev": args.cuda_dev,
        "use_semantic_anchor": not args.no_semantic_anchor,
        "smooth_temp_scale": args.smooth_temp_scale,
        "anchor_gate_scale": args.anchor_gate_scale,
        "anchor_lr": args.anchor_lr,
        "seeding_mode": args.seeding_mode,
        "exp_id": args.exp_id,
        "resume": not args.no_resume,
    }
    res = run_experiment(cfg)
    export_all(local_config.EXP_ROOT, local_config.PAPER_OUTPUT_DIR)
    print(
        f"Done: All={res['final_all_acc']:.2f}% | Old={res['final_old_acc']:.2f}% | New={res['final_new_acc']:.2f}%"
    )


if __name__ == "__main__":
    main()
