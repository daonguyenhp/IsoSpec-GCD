"""Model components for IsoSpec-GCD Phase II: Cayley-Orthogonal Semantic Anchoring.

- `IsometricSemanticAnchoredProjection`: concept-bottleneck projection combining an
  unconstrained linear residual branch `W_res z_cm` with a zero-initialized Flamingo
  `tanh(alpha)` residual gate over a Stiefel-Cayley semi-orthogonal semantic anchor
  `Q u(x)` (`Q^T Q = I_{d_text}`, `||Q u(x)||_2 = ||u(x)||_2 = 1`).
- `global_kl_distillation`: bidirectional global KL co-distillation between student and
  teacher concept logits.
- `DINOHead`, `SupConLoss`, `DistillLoss`, `info_nce_logits`, `CustomCosineAnnealingLR`:
  standard GCD components matching SimGCD / SpectralGCD.
"""

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class IsometricSemanticAnchoredProjection(nn.Module):
    """Isometric Cayley-Orthogonal Semantic-Anchored Projection (`[B, |C|] -> [B, out_dim]`).

    Given cross-modal student concept logits `z_cm = (f_v @ T_C^T) / tau_KD`:
      1. Unconstrained residual branch:
           out_res = W_res z_cm + b_res
      2. Smooth semantic mixture anchor (`gamma = tau_KD / tau_cls = 0.01 / 0.10 = 0.10`,
         reusing the native distillation and classification temperatures with zero extra
         temperature hyperparameters):
           p^{(gamma)}(c | x) = softmax(gamma * z_cm)
           u(x) = normalize(p^{(gamma)} T_C - mu_T) in S^{d_text - 1}
      3. Exact Stiefel isometric projection `Q in St(out_dim, d_text)` parameterized via
         the skew-symmetric Cayley transform `Q = (I - A)(I + A)^{-1} I_{out_dim x d_text}`:
           s(x) = Q u(x)
         Because `Q^T Q = I_{d_text}` and `||u(x)||_2 = 1`, `||s(x)||_2 = 1` holds
         identically without redundant post-projection normalization.
      4. Zero-initialized Flamingo residual gate (`alpha_0 = 0`, `tanh(alpha_0) = 0`):
           proj(z_cm) = out_res + tanh(alpha) * ||out_res||_2 * (Q u(x))
    """

    def __init__(
        self,
        student_text_features: torch.Tensor,
        out_dim: int = 768,
        use_semantic_anchor: bool = True,
        smooth_temp_scale: float = 0.10,
        gate_scale: float = 1.0,
        seed: Optional[int] = None,
    ):
        super().__init__()
        norm_txt = F.normalize(student_text_features.float(), dim=-1)
        self.register_buffer("concept_text_embeds", norm_txt)
        self.register_buffer("concept_mean", norm_txt.mean(dim=0, keepdim=True))
        self.out_dim = int(out_dim)
        self.text_dim = int(norm_txt.shape[1])
        self.use_semantic_anchor = bool(use_semantic_anchor)
        self.smooth_temp_scale = float(smooth_temp_scale)
        self.gate_scale = float(gate_scale)

        num_concepts = int(norm_txt.shape[0])
        self.w_res = nn.Linear(num_concepts, out_dim)

        if self.use_semantic_anchor:
            fork_devs = [norm_txt.device] if norm_txt.device.type == "cuda" else []
            with torch.random.fork_rng(devices=fork_devs):
                raw_proj = nn.Linear(self.text_dim, out_dim, bias=False)
                if seed is not None:
                    gen = torch.Generator(device="cpu").manual_seed(int(seed))
                    rand_mat = torch.randn(out_dim, self.text_dim, generator=gen)
                else:
                    rand_mat = torch.randn(out_dim, self.text_dim)
                q_mat, _ = torch.linalg.qr(rand_mat if out_dim >= self.text_dim else rand_mat.T)
                iso_w = (
                    q_mat[:out_dim, : self.text_dim]
                    if out_dim >= self.text_dim
                    else q_mat.T[:out_dim, : self.text_dim]
                )
                with torch.no_grad():
                    raw_proj.weight.copy_(
                        iso_w.to(device=raw_proj.weight.device, dtype=raw_proj.weight.dtype)
                    )
                self.text_proj = nn.utils.parametrizations.orthogonal(
                    raw_proj, name="weight", orthogonal_map="cayley"
                )
            self.anchor_gate = nn.Parameter(torch.tensor(0.0))
        else:
            self.text_proj = None
            self.anchor_gate = None

    @property
    def num_concepts(self) -> int:
        return int(self.concept_text_embeds.shape[0])

    @torch.no_grad()
    def orthogonality_error(self) -> float:
        """Return Frobenius Stiefel deviation `||Q^T Q - I_{d_text}||_F`."""
        if self.text_proj is None:
            return 0.0
        q_weight = self.text_proj.weight
        gram = q_weight.t() @ q_weight
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        return float(torch.norm(gram - eye, p="fro").item())

    def _semantic_mixture(self, logits: torch.Tensor) -> torch.Tensor:
        """Compute smooth semantic mixture `p^{(gamma)} T_C` (`[B, |C|] -> [B, D_text]`)."""
        if self.num_concepts == 0:
            return torch.zeros(
                logits.shape[0], self.text_dim, device=logits.device, dtype=logits.dtype
            )
        weights = F.softmax(logits.float() * self.smooth_temp_scale, dim=-1).to(
            self.concept_text_embeds.dtype
        )
        return (weights @ self.concept_text_embeds).to(logits.dtype)

    def forward(self, cross_modal_logits: torch.Tensor) -> torch.Tensor:
        out = self.w_res(cross_modal_logits)
        if self.use_semantic_anchor and self.text_proj is not None:
            with torch.amp.autocast(device_type=out.device.type, enabled=False):
                logits_f = cross_modal_logits.float()
                centered = self._semantic_mixture(logits_f) - self.concept_mean.float()
                sem_dir = F.normalize(centered, dim=-1)
                sem_vec = F.normalize(self.text_proj(sem_dir), dim=-1)
                gate = (
                    self.gate_scale * torch.tanh(self.anchor_gate.float())
                    if self.anchor_gate is not None
                    else torch.zeros((), device=out.device, dtype=torch.float32)
                )
            res_norm = out.norm(dim=-1, keepdim=True).detach().clamp(min=1.0)
            out = out + (gate.to(out.dtype) * res_norm) * sem_vec.to(out.dtype)
        return out


def global_kl_distillation(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bidirectional global KL co-distillation loss (`L_fd`, `L_rd`) between student and teacher."""
    s_global = F.log_softmax(student_logits.float(), dim=-1)
    t_global = F.log_softmax(teacher_logits.float(), dim=-1)
    fd_global = F.kl_div(s_global, t_global, log_target=True, reduction="batchmean")
    rd_global = F.kl_div(t_global, s_global, log_target=True, reduction="batchmean")
    return fd_global, rd_global


class DINOHead(nn.Module):
    """Projection MLP with a cosine-normalized prototype classifier (as in SpectralGCD)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        use_bn: bool = False,
        norm_last_layer: bool = True,
        nlayers: int = 3,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
    ):
        super().__init__()
        nlayers = max(nlayers, 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(nlayers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)
        self.apply(self._init_weights)

        self.last_layer = nn.utils.weight_norm(nn.Linear(in_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor):
        x_proj = self.mlp(x)
        x_norm = F.normalize(x, dim=-1, p=2)
        logits = self.last_layer(x_norm)
        return x_proj, logits


class ContrastiveLearningViewGenerator:
    """Take `n_views` random augmentations of one image."""

    def __init__(self, base_transform, n_views: int = 2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transform(x) for _ in range(self.n_views)]


class SupConLoss(nn.Module):
    """Supervised contrastive loss over multi-view embeddings."""

    def __init__(
        self, temperature: float = 0.07, contrast_mode: str = "all", base_temperature: float = 0.07
    ):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(
        self,
        features: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        mask=None,
        device: str = "cuda",
    ):
        features = features.to(device)
        if len(features.shape) < 3:
            raise ValueError("`features` needs to be [bsz, n_views, ...]")
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None:
            labels = labels.contiguous().view(-1, 1).to(device)
            if labels.shape[0] != batch_size:
                raise ValueError("Num of labels does not match num of features")
            mask = torch.eq(labels, labels.T).float().to(device)
        elif mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32, device=device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == "one":
            anchor_feature, anchor_count = features[:, 0], 1
        else:
            anchor_feature, anchor_count = contrast_feature, contrast_count

        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T), self.temperature
        )
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count, device=device).view(-1, 1),
            0,
        )
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.view(anchor_count, batch_size).mean()


def info_nce_logits(
    features: torch.Tensor, n_views: int = 2, temperature: float = 1.0, device: str = "cuda"
):
    """Self-supervised InfoNCE logits and targets (as in SimGCD / SpectralGCD)."""
    b_ = 0.5 * int(features.size(0))
    labels = torch.cat([torch.arange(b_) for _ in range(n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(device)

    features = F.normalize(features, dim=1)
    similarity_matrix = torch.matmul(features, features.T)
    mask = torch.eye(labels.shape[0], dtype=torch.bool, device=device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)

    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)
    logits = torch.cat([positives, negatives], dim=1) / temperature
    con_labels = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
    return logits, con_labels


class DistillLoss(nn.Module):
    """Self-distillation clustering loss with linear teacher temperature warmup."""

    def __init__(
        self,
        warmup_teacher_temp_epochs: int,
        nepochs: int,
        ncrops: int,
        warmup_teacher_temp: float,
        teacher_temp: float,
        student_temp: float = 0.1,
    ):
        super().__init__()
        self.student_temp = student_temp
        self.ncrops = ncrops
        self.teacher_temp_schedule = np.concatenate(
            (
                np.linspace(warmup_teacher_temp, teacher_temp, warmup_teacher_temp_epochs),
                np.ones(max(0, nepochs - warmup_teacher_temp_epochs)) * teacher_temp,
            )
        )

    def forward(
        self, student_output: torch.Tensor, teacher_output: torch.Tensor, epoch: int
    ) -> torch.Tensor:
        student_out = (student_output / self.student_temp).chunk(self.ncrops)
        temp = float(self.teacher_temp_schedule[min(epoch, len(self.teacher_temp_schedule) - 1)])
        teacher_out = F.softmax(teacher_output / temp, dim=-1).detach().chunk(2)
        total_loss, n_loss_terms = 0.0, 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v != iq:
                    loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                    total_loss += loss.mean()
                    n_loss_terms += 1
        return total_loss / max(1, n_loss_terms)


class CustomCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    """Per-param-group cosine annealing (as in SpectralGCD)."""

    def __init__(self, optimizer, T_max: int, eta_mins: list, last_epoch: int = -1):
        self.T_max = T_max
        self.eta_mins = eta_mins
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [
            eta_min
            + (base_lr - eta_min) * (1 + math.cos(math.pi * self.last_epoch / self.T_max)) / 2
            for base_lr, eta_min in zip(self.base_lrs, self.eta_mins)
        ]
