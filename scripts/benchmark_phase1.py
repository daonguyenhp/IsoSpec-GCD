"""Controlled Phase-I benchmark: Primal (SpectralGCD) vs. Low-rank (approx.) vs. Dual Gram (IsoSpec-GCD).

All solvers consume the *same* cached teacher features, so teacher feature extraction (identical
for both methods) is excluded. We time only the spectral solve + concept scoring, and verify that
the Dual Gram solution is numerically identical to the exact primal solution.

Measured per (dataset, dictionary, M):
  * wall time (median of --repeats, CUDA-synchronised) and peak GPU memory of each solver
  * exactness: rel. error of top-k* eigenvalues, Spearman rho of concept scores s,
    Jaccard overlap of the selected top-j* concept set vs. exact primal

Usage (on the GPU server, from the ISO project root):
    python scripts/benchmark_phase1.py --datasets cub scars aircraft --cuda_dev 0
Outputs:
    exps/paper_outputs/phase1_benchmark.csv
"""

import argparse
import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import config as local_config  # noqa: E402

TEMP, BETA_E, BETA_C = 0.01, 0.95, 0.99


def centered_posteriors(f_img, f_txt, bs=512):
    n = f_img.shape[0]
    q = torch.empty((n, f_txt.shape[0]), device=f_img.device, dtype=torch.float32)
    for s in range(0, n, bs):
        q[s : s + bs] = F.softmax((f_img[s : s + bs] @ f_txt.T) / TEMP, dim=1)
    return q - q.mean(dim=0, keepdim=True)


def k_star_from(eigvals_desc, total_energy):
    cum = torch.cumsum(eigvals_desc.clamp(min=0), 0) / total_energy
    return int(torch.searchsorted(cum, BETA_E).item()) + 1


def select(eigvals, eigvecs, k):
    s = (eigvecs[:, :k] ** 2 * eigvals[:k].clamp(min=0).unsqueeze(0)).sum(1)
    order = torch.argsort(s, descending=True)
    cum = torch.cumsum(s[order], 0) / (s.sum() + 1e-12)
    j = int(torch.searchsorted(cum, BETA_C).item()) + 1
    return s, order[:j]


def solve_primal(qc):
    n = qc.shape[0]
    cov = (qc.T @ qc) / (n - 1)
    ev, V = torch.linalg.eigh(cov)
    ev, V = torch.flip(ev, [0]), torch.flip(V, [1])
    k = k_star_from(ev, ev.clamp(min=0).sum())
    return ev, V, k


def solve_dual(qc):
    n = qc.shape[0]
    gram = (qc @ qc.T) / (n - 1)
    ev, U = torch.linalg.eigh(gram)
    ev, U = torch.flip(ev, [0]).clamp(min=0), torch.flip(U, [1])
    k = k_star_from(ev, ev.sum())
    V = (qc.T @ U[:, :k]) / torch.sqrt(ev[:k].clamp(min=1e-12) * (n - 1)).unsqueeze(0)
    return ev, V, k


def solve_lowrank(qc, k_target, oversample=10, niter=4):
    """Randomised top-k approximation (the route SpectralGCD reports for 60K dictionaries)."""
    n = qc.shape[0]
    q = min(k_target + oversample, min(qc.shape))
    _, S, Vr = torch.svd_lowrank(qc, q=q, niter=niter)
    ev = (S**2) / (n - 1)
    total = (qc.pow(2).sum() / (n - 1)).item()  # trace(C), exact and cheap
    k = min(k_star_from(ev, total), ev.shape[0])
    return ev, Vr, k


def timed(fn, dev, repeats):
    times, peaks, out = [], [], None
    for _ in range(repeats):
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(dev)
            base = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        out = fn()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            peaks.append((torch.cuda.max_memory_allocated(dev) - base) / 2**20)
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times), (max(peaks) if peaks else float("nan"))


def spearman(a, b):
    ra = torch.argsort(torch.argsort(a)).double()
    rb = torch.argsort(torch.argsort(b)).double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra @ rb) / (ra.norm() * rb.norm()))


def jaccard(a, b):
    sa, sb = set(a.tolist()), set(b.tolist())
    return len(sa & sb) / max(1, len(sa | sb))


def find_payloads(dataset):
    pats = glob.glob(str(Path(local_config.CACHE_ROOT) / f"{dataset}_*_teacher_emb.pt"))
    return sorted(p for p in pats if "deleak-none" in p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["cub", "scars", "aircraft"])
    ap.add_argument("--m_sweep", nargs="+", type=int, default=[2000, 5000, 10000, 15000])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cuda_dev", type=int, default=0)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "exps" / "paper_outputs" / "phase1_benchmark.csv"))
    args = ap.parse_args()

    dev = torch.device(f"cuda:{args.cuda_dev}" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False  # exactness check needs full fp32
    rows = []
    for ds in args.datasets:
        payloads = find_payloads(ds)
        if not payloads:
            print(f"[skip] no cached payload for {ds} in {local_config.CACHE_ROOT}")
            continue
        for path in payloads:
            p = torch.load(path, map_location="cpu", weights_only=False)
            f_img = F.normalize(p["img_feats"].float(), dim=-1).to(dev)
            txt = p.get("stage1_txt_feats", p["txt_feats"])
            f_txt_full = F.normalize(txt.float(), dim=-1).to(dev)
            m_full = f_txt_full.shape[0]
            dict_name = Path(path).name.split(f"{ds}_", 1)[1].split("_deleak")[0]
            gen = torch.Generator().manual_seed(0)
            sizes = sorted({m for m in args.m_sweep if m < m_full} | {m_full})
            for m in sizes:
                idx = torch.randperm(m_full, generator=gen)[:m].to(dev) if m < m_full else None
                f_txt = f_txt_full[idx] if idx is not None else f_txt_full
                qc = centered_posteriors(f_img, f_txt)
                n = qc.shape[0]
                row = {"dataset": ds, "dictionary": dict_name, "N": n, "M": m}

                (ev_p, V_p, k_p), t_p, mem_p = timed(lambda: solve_primal(qc), dev, args.repeats)
                s_p, sel_p = select(ev_p, V_p, k_p)

                if n < m:
                    (ev_d, V_d, k_d), t_d, mem_d = timed(lambda: solve_dual(qc), dev, args.repeats)
                    s_d, sel_d = select(ev_d, V_d, k_d)
                    kk = min(k_p, k_d)
                    row.update(
                        t_dual_s=t_d, mem_dual_mb=mem_d, k_dual=k_d,
                        eig_relerr=float(((ev_d[:kk] - ev_p[:kk]).abs() / ev_p[:kk].abs().clamp(min=1e-12)).max()),
                        rho_dual=spearman(s_d.cpu(), s_p.cpu()),
                        jaccard_dual=jaccard(sel_d.cpu(), sel_p.cpu()),
                        j_dual=int(sel_d.numel()),
                    )

                (ev_l, V_l, k_l), t_l, mem_l = timed(lambda: solve_lowrank(qc, k_p), dev, args.repeats)
                s_l, sel_l = select(ev_l, V_l, k_l)
                row.update(
                    t_primal_s=t_p, mem_primal_mb=mem_p, k_primal=k_p, j_primal=int(sel_p.numel()),
                    t_lowrank_s=t_l, mem_lowrank_mb=mem_l,
                    rho_lowrank=spearman(s_l.cpu(), s_p.cpu()),
                    jaccard_lowrank=jaccard(sel_l.cpu(), sel_p.cpu()),
                )
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
                rows.append(row)
                del qc
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

    if rows:
        import pandas as pd

        os.makedirs(Path(args.out).parent, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"[done] wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
