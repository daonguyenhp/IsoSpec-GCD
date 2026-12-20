"""Functional wrapper for IsoSpec-GCD Phase I rank-safe Dual Gram spectral concept filtering."""

from typing import Dict, List, Optional, Union

import numpy as np
import torch

from spectral_selection import rank_safe_spectral_select


def isospec_filter(
    image_features: Union[np.ndarray, torch.Tensor],
    text_features: Union[np.ndarray, torch.Tensor],
    concept_names: List[str],
    num_total_classes: int,
    temperature: float = 0.01,
    beta_e: float = 0.95,
    beta_c: float = 0.99,
    device: str = "cpu",
    old_class_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """IsoSpec-GCD Phase I: rank-safe Dual Gram spectral concept selection preserving |C| = B."""
    img_t = (
        torch.from_numpy(image_features)
        if isinstance(image_features, np.ndarray)
        else image_features
    )
    txt_t = (
        torch.from_numpy(text_features) if isinstance(text_features, np.ndarray) else text_features
    )
    res = rank_safe_spectral_select(
        img_feats=img_t,
        txt_feats=txt_t,
        num_total_classes=num_total_classes,
        temperature=temperature,
        beta_e=beta_e,
        beta_c=beta_c,
        device=str(device),
        concepts=concept_names,
        old_class_names=old_class_names,
    )
    sel_idx = res["selected_indices"]
    res["selected_concepts"] = [concept_names[int(i)] for i in sel_idx]
    return res


__all__ = ["isospec_filter"]
