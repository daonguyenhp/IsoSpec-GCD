"""Step 3: Publication-Grade Paper Table, Statistical Test, LaTeX & Figure Exporter for IsoSpec-GCD.

Automatically scans `IsoSpecGCD/exps/*/summary.json` (and optional `final_eval.pt`)
to produce:
1. CSV Summaries:
   - `all_runs.csv`: Flat table of all individual runs
   - `main_aggregated.csv`: Mean +/- Std across seeds for every dataset/corpus/deleak/method
   - `paired_ttest.csv`: Paired t-test p-values & deltas on matched seeds
   - `ablation_summary.csv`: Orthogonal component ablation ladder (Baseline -> A1 -> A2 -> A3 -> Full)
   - `sota_multimodal_reference.csv` & `sota_unimodal_reference.csv`
2. Ready-to-Compile LaTeX Tables (`latex_tables.tex`):
   - Table 1: Main Multimodal CLIP SOTA comparison across 6 datasets
   - Table 2: Open-World Corpus & De-Leaking Audit (Tags vs OpenImagesV7, none vs remove_new)
   - Table 3: Component-wise Ablation Study + Mechanistic Diagnostics (Spearman rho, Vendi, Redundancy)
3. High-Resolution Publication Figures (`figures/*.pdf` & `*.png`, 300 DPI):
   - Fig 1 (`{ds}_learning_curves`): Multi-seed Mean +/- Std accuracy curves (`All`, `Old`, `New`)
   - Fig 2 (`ablation_progression`): Bar + line chart of `Baseline -> A1 -> A2 -> A3 -> Full IsoSpec-GCD`
   - Fig 3 (`dictionary_diagnostics`): 3-panel comparison of `Spearman rho`, `Vendi Diversity`, and `Redundant Pairs (>0.90)`
   - Fig 4 (`corpus_robustness`): `Old` vs `New` accuracy balance across `Tags` & `OpenImagesV7` (`none` / `remove_new`)
   - Fig 5 (`{ds}_tsne_comparison`): Side-by-side 2D t-SNE of bottleneck features (`Old` vs `New` classes)
   - Fig 6 (`hyperparam_sensitivity`): Sensitivity curves for `lambda_cov` and `comm_kd_weight` (when present)
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    from scipy.stats import ttest_rel
except ImportError:
    ttest_rel = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config as local_config  # noqa: E402
from utils.sota_benchmarks import MULTIMODAL_CLIP_SOTA, UNIMODAL_SOTA  # noqa: E402

# Publication styling
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

PALETTE = {
    "baseline": "#5C6BC0",   # Indigo slate
    "isospec": "#D84315",    # Deep coral / crimson
    "old": "#1E88E5",
    "new": "#43A047",
    "all": "#E53935",
}


def _is_ablation_or_sens(exp_id: str) -> bool:
    return any(tag in exp_id for tag in ("_A1_", "_A2_", "_A3_", "_sens_", "_grid_"))


def _import_external_spectralgcd_logs(exp_root: Path) -> None:
    """Auto-import sibling SpectralGCD `exps/SpectralGCD/log/*/log.txt` into `exp_root/*/summary.json`."""
    import re

    candidates = [
        exp_root.parent.parent / "SpectralGCD" / "exps" / "SpectralGCD" / "log",
        local_config.SPECTRALGCD_ROOT / "exps" / "SpectralGCD" / "log",
    ]
    for log_root in candidates:
        if not log_root.exists():
            continue
        for lf in sorted(log_root.glob("*/log.txt")):
            folder_name = lf.parent.name
            m_ds = re.match(r"([a-zA-Z0-9_]+)_official_seed(\d+)", folder_name)
            if not m_ds:
                continue
            ds, seed = m_ds.group(1), int(m_ds.group(2))
            txt = lf.read_text(encoding="utf-8", errors="ignore")
            matches = re.findall(
                r"Train Accuracies\(sum\):\s*All\s*([0-9.]+)\s*\|\s*Old\s*([0-9.]+)\s*\|\s*New\s*([0-9.]+)",
                txt,
            )
            if not matches:
                continue
            arr = np.array([[float(x) * 100.0 for x in tup] for tup in matches])
            fa, fo, fn = arr[-1]
            best_idx = int(np.argmax(arr[:, 0]))
            ba, bo, bn = arr[best_idx]
            history = [
                {
                    "epoch": int(i * 5 if len(arr) <= 45 else i),
                    "all_acc": float(row[0]),
                    "old_acc": float(row[1]),
                    "new_acc": float(row[2]),
                    "sil_new": 0.0,
                }
                for i, row in enumerate(arr)
            ]
            exp_id = f"{ds}_textgcd_tags_dictionary_baseline_deleak-none_ep200_seed{seed}"
            out_dir = exp_root / exp_id
            out_dir.mkdir(parents=True, exist_ok=True)
            sum_p = out_dir / "summary.json"
            payload = {
                "version": "baseline_official",
                "exp_id": exp_id,
                "method": "baseline",
                "dataset_name": ds,
                "dictionary_name": "textgcd_tags_dictionary.csv",
                "deleak_mode": "none",
                "epochs": 200,
                "seed": seed,
                "final_all_acc": float(fa),
                "final_old_acc": float(fo),
                "final_new_acc": float(fn),
                "best_all_acc": float(ba),
                "best_old_acc": float(bo),
                "best_new_acc": float(bn),
                "final_sil_new": 0.0,
                "history": history,
                "diagnostics": {},
                "stage1_meta": {},
            }
            with open(sum_p, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)


def collect_summaries(exp_root: Path) -> pd.DataFrame:
    """Scan all `summary.json` files under `exp_root` across datasets & teammates."""
    raw_items = []
    if not exp_root.exists():
        return pd.DataFrame()
    _import_external_spectralgcd_logs(exp_root)
    for p in sorted(exp_root.glob("*/summary.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
        except Exception:
            continue
        if d.get("version") == "isospec_v1":
            continue
        raw_items.append((p, d))

    # Keep fresh IsoSpec runs ("version" == "isospec") while preserving separately executed Baselines
    rows = []
    for p, d in raw_items:
        meth_raw = str(d.get("method", "isospec"))
        meth_norm = "isospec" if meth_raw in {"isospec", "respec"} else "baseline"
        if meth_norm == "isospec" and d.get("version") != "isospec":
            continue
        diag = d.get("diagnostics", {})
        swaps = d.get("swap_logs", d.get("evolution_logs", []))
        stage1 = d.get("stage1_meta", {})
        rows.append(
            {
                "exp_id": d["exp_id"],
                "exp_dir": str(p.parent),
                "dataset": d["dataset_name"],
                "dictionary": Path(d["dictionary_name"]).stem,
                "deleak_mode": d["deleak_mode"],
                "method": meth_norm,
                "seed": int(d["seed"]),
                "epochs": int(d["epochs"]),
                "all_acc": float(d["final_all_acc"]),
                "old_acc": float(d["final_old_acc"]),
                "new_acc": float(d["final_new_acc"]),
                "best_all_acc": float(d.get("best_all_acc", d["final_all_acc"])),
                "best_old_acc": float(d.get("best_old_acc", d["final_old_acc"])),
                "best_new_acc": float(d.get("best_new_acc", d["final_new_acc"])),
                "sil_new": float(d.get("final_sil_new", 0.0)),
                "spearman_rho": float(diag.get("spearman_rho", 0.0)),
                "num_concepts": int(diag.get("num_concepts", stage1.get("budget", 0))),
                "j_star": int(stage1.get("j_star_spectral", diag.get("num_concepts", 0))),
                "redundant_085": int(diag.get("redundant_pairs_gt_0.85", 0)),
                "redundant_090": int(diag.get("redundant_pairs_gt_0.90", 0)),
                "redundancy_rate": float(diag.get("redundancy_pair_rate", 0.0)),
                "vendi_diversity": float(diag.get("vendi_diversity", 0.0)),
                "new_overlap": int(diag.get("new_class_name_overlap", 0)),
                "swapped_k": int(sum(s.get("swapped_k", s.get("added_k", 0)) for s in swaps)),
                "res_before": float(swaps[0].get("mean_residual_before", 0.0)) if swaps else 0.0,
                "res_after": float(swaps[0].get("mean_residual_after", 0.0)) if swaps else 0.0,
                "evicted_sample": swaps[0].get("evicted_sample", []) if swaps else [],
                "added_sample": swaps[0].get("added_sample", []) if swaps else [],
                "stage1_sec": float(d.get("stage1_sec", 0.0)),
                "stage2_sec": float(d.get("stage2_sec", 0.0)),
                "peak_vram_mb": float(d.get("peak_vram_mb", 0.0)),
                "trainable_params_m": float(d.get("trainable_params", 0)) / 1e6,
                "total_params_m": float(d.get("total_params", 0)) / 1e6,
                "elapsed_min": float(d.get("elapsed_sec", 0.0)) / 60.0,
                "history": d.get("history", []),
            }
        )
    return pd.DataFrame(rows)


def _fmt_mean_std(mean_val: float, std_val: float, n_seeds: int, bold: bool = False) -> str:
    txt = f"{mean_val:.2f}" if n_seeds <= 1 else f"{mean_val:.2f}$\\pm${std_val:.2f}"
    return f"\\textbf{{{txt}}}" if bold else txt


def _tex_escape(txt: object) -> str:
    return str(txt).replace("_", "\\_")


def _write_latex_tables(
    agg_df: pd.DataFrame,
    abl_df: pd.DataFrame,
    eff_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Export ready-to-compile Booktabs LaTeX tables for the paper."""
    lines: List[str] = [
        "% Auto-generated by IsoSpec-GCD utils/export_paper_artifacts.py",
        "% Requires: \\usepackage{booktabs, multirow, xcolor}",
        "",
    ]

    # --- Table 1: Multimodal SOTA + Our Aggregated Results ---
    lines.extend(
        [
            "% ==========================================================================",
            "% TABLE 1: Main Multimodal CLIP Comparison Across 6 GCD Benchmarks",
            "% ==========================================================================",
            "\\begin{table*}[t]",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{4.5pt}",
            "\\caption{\\textbf{Comparison with state-of-the-art Multimodal CLIP methods} across six benchmarks (All / Old / New $\\%$).}",
            "\\begin{tabular}{llcccccc}",
            "\\toprule",
            "\\textbf{Method} & \\textbf{Venue / Source} & \\textbf{CUB-200} & \\textbf{Stanford Cars} & \\textbf{FGVC-Aircraft} & \\textbf{CIFAR-10} & \\textbf{CIFAR-100} & \\textbf{ImageNet-100} \\\\",
            "\\midrule",
        ]
    )
    ds_order = ["cub", "scars", "aircraft", "cifar10", "cifar100", "imagenet_100"]
    for entry in MULTIMODAL_CLIP_SOTA:
        cells = []
        for ds in ds_order:
            vals = entry.get(ds)
            cells.append(f"{vals[0]:.1f} / {vals[1]:.1f} / {vals[2]:.1f}" if vals else "---")
        lines.append(f"{entry['method']} & {entry['venue']} ({entry['source']}) & " + " & ".join(cells) + " \\\\")

    if not agg_df.empty:
        lines.append("\\midrule")
        for corpus_label in ["Tags", "OpenImagesV7"]:
            sub = agg_df[(agg_df["Corpus"] == corpus_label) & (agg_df["Deleak"] == "none")]
            if sub.empty:
                continue
            for m_label in ["SpectralGCD (Baseline)", "IsoSpec-GCD"]:
                m_sub = sub[sub["Method"] == m_label].set_index("Dataset_Key")
                if m_sub.empty:
                    continue
                row_cells = []
                is_ours = m_label == "IsoSpec-GCD"
                for ds in ds_order:
                    if ds in m_sub.index:
                        r = m_sub.loc[ds]
                        s_txt = f"{r['All_Mean']:.2f} / {r['Old_Mean']:.2f} / {r['New_Mean']:.2f}"
                        row_cells.append(f"\\textbf{{{s_txt}}}" if is_ours else s_txt)
                    else:
                        row_cells.append("---")
                disp_name = f"\\textbf{{{m_label} (Ours)}}" if is_ours else f"{m_label} (Reprod.)"
                lines.append(f"{disp_name} & {corpus_label} & " + " & ".join(row_cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    # --- Table 2: Corpus & De-Leaking Audit Table ---
    if not agg_df.empty:
        lines.extend(
            [
                "% ==========================================================================",
                "% TABLE 2: Dictionary Corpus & De-Leaking Audit + Mechanistic Diagnostics",
                "% ==========================================================================",
                "\\begin{table*}[t]",
                "\\centering",
                "\\small",
                "\\caption{\\textbf{Open-world corpus robustness and de-leaking audit} ($|\\mathcal{C}|$, student-teacher Spearman $\\rho$, Vendi diversity, and clustering accuracy).}",
                "\\begin{tabular}{llllccccccc}",
                "\\toprule",
                "\\textbf{Dataset} & \\textbf{Corpus} & \\textbf{De-leak} & \\textbf{Method} & $|\\mathcal{C}|$ & \\textbf{Swap} & $\\rho \\uparrow$ & \\textbf{Vendi} $\\uparrow$ & \\textbf{All (\\%)} & \\textbf{Old (\\%)} & \\textbf{New (\\%)} \\\\",
                "\\midrule",
            ]
        )
        for _, r in agg_df.iterrows():
            is_ours = r["Method"] == "IsoSpec-GCD"
            n_s = int(r["Seeds"])
            all_s = _fmt_mean_std(r["All_Mean"], r["All_Std"], n_s, bold=is_ours)
            old_s = _fmt_mean_std(r["Old_Mean"], r["Old_Std"], n_s, bold=is_ours)
            new_s = _fmt_mean_std(r["New_Mean"], r["New_Std"], n_s, bold=is_ours)
            m_disp = f"\\textbf{{{r['Method']}}}" if is_ours else r["Method"]
            lines.append(
                f"{_tex_escape(r['Dataset'])} & {_tex_escape(r['Corpus'])} & \\texttt{{{_tex_escape(r['Deleak'])}}} & {m_disp} & "
                f"{r['Concepts_Mean']:.0f} & {r['Swapped_Mean']:.1f} & {r['Spearman_Mean']:.3f} & "
                f"{r['Vendi_Mean']:.1f} & {all_s} & {old_s} & {new_s} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    # --- Table 3: Orthogonal Component Ablations ---
    if not abl_df.empty:
        lines.extend(
            [
                "% ==========================================================================",
                "% TABLE 3: Component-Wise Ablation Study (CUB-200, Seed 0)",
                "% ==========================================================================",
                "\\begin{table}[t]",
                "\\centering",
                "\\small",
                "\\caption{\\textbf{Orthogonal component ablation ladder on CUB-200.} Each row adds one theoretically grounded mechanism at fixed budget $|\\mathcal{C}|$.}",
                "\\begin{tabular}{lcccccc}",
                "\\toprule",
                "\\textbf{Configuration} & $|\\mathcal{C}|$ & $\\rho \\uparrow$ & \\textbf{Vendi} $\\uparrow$ & \\textbf{All (\\%)} & \\textbf{Old (\\%)} & \\textbf{New (\\%)} \\\\",
                "\\midrule",
            ]
        )
        for _, r in abl_df.iterrows():
            lines.append(
                f"{r['Stage_Label']} & {int(r['num_concepts'])} & {r['spearman_rho']:.3f} & "
                f"{r['vendi_diversity']:.1f} & {r['all_acc']:.2f} & {r['old_acc']:.2f} & {r['new_acc']:.2f} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    # --- Table 4: Computational Efficiency & Resource Overhead ---
    if not eff_df.empty:
        lines.extend(
            [
                "% ==========================================================================",
                "% TABLE 4: Runtime, Parameter & Memory Efficiency Comparison",
                "% ==========================================================================",
                "\\begin{table}[t]",
                "\\centering",
                "\\small",
                "\\caption{\\textbf{Computational efficiency comparison} (Stage-I filtering time, total 200-epoch wall time, peak VRAM, and trainable parameters).}",
                "\\begin{tabular}{llccccc}",
                "\\toprule",
                "\\textbf{Dataset} & \\textbf{Method} & $|\\mathcal{C}|$ & \\textbf{Stage I (s)} & \\textbf{Total (min)} & \\textbf{VRAM (GB)} & \\textbf{Trainable (M)} \\\\",
                "\\midrule",
            ]
        )
        for _, r in eff_df.iterrows():
            vram_gb = r["Peak_VRAM_MB"] / 1024.0 if r["Peak_VRAM_MB"] > 0 else 0.0
            lines.append(
                f"{_tex_escape(r['Dataset'])} & {r['Method']} & {r['Concepts_Mean']:.0f} & "
                f"{r['Stage1_Sec']:.1f} & {r['Time_Min']:.1f} & {vram_gb:.2f} & {r['Trainable_M']:.2f} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_learning_curves(main_runs: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 1: Multi-seed Mean +/- Std learning curves per dataset & corpus."""
    for (ds, dic), grp in main_runs.groupby(["dataset", "dictionary"]):
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9), dpi=220)
        corpus_name = "Tags" if "tags" in dic else ("OpenImagesV7" if "openimages" in dic else dic)
        for ax, metric, title in zip(
            axes,
            ["all_acc", "old_acc", "new_acc"],
            ["All Accuracy (%)", "Old Accuracy (%)", "New Accuracy (%)"],
        ):
            for (meth, dl), m_grp in grp.groupby(["method", "deleak_mode"]):
                epoch_grid: Dict[int, List[float]] = {}
                for _, r in m_grp.iterrows():
                    for h in r["history"]:
                        ep = int(h["epoch"])
                        val = float(h[metric])
                        if val <= 1.0:
                            val *= 100.0
                        epoch_grid.setdefault(ep, []).append(val)
                if not epoch_grid:
                    continue
                eps = sorted(epoch_grid.keys())
                means = np.array([np.mean(epoch_grid[e]) for e in eps])
                stds = np.array([np.std(epoch_grid[e], ddof=1) if len(epoch_grid[e]) > 1 else 0.0 for e in eps])
                color = PALETTE["isospec"] if meth == "isospec" else PALETTE["baseline"]
                ls = "-" if dl == "none" else "--"
                m_lbl = "IsoSpec-GCD" if meth == "isospec" else "SpectralGCD"
                lbl = f"{m_lbl} ({dl}, n={len(m_grp)})"
                ax.plot(eps, means, linestyle=ls, linewidth=2.0, color=color, label=lbl)
                if np.any(stds > 0):
                    ax.fill_between(eps, means - stds, means + stds, color=color, alpha=0.15)
            ax.axvline(15, color="#424242", linestyle=":", linewidth=1.1, alpha=0.75, label="Epoch 15 Swap")
            ax.set_title(f"{ds.upper()} ({corpus_name}) — {title}", fontweight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Accuracy (%)")
            ax.grid(True, linestyle="--", alpha=0.3)
        axes[-1].legend(loc="lower right", frameon=True)
        fig.tight_layout()
        stem = f"{ds}_{corpus_name.lower()}_learning_curves"
        fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)


def _plot_ablation_ladder(abl_ordered: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 2: Orthogonal Ablation Ladder bar + Spearman line chart."""
    if len(abl_ordered) < 2:
        return
    fig, ax1 = plt.subplots(figsize=(8.8, 4.4), dpi=220)
    x = np.arange(len(abl_ordered))
    w = 0.25

    ax1.bar(x - w, abl_ordered["all_acc"], width=w, color=PALETTE["all"], alpha=0.9, label="All Acc (%)")
    ax1.bar(x, abl_ordered["old_acc"], width=w, color=PALETTE["old"], alpha=0.85, label="Old Acc (%)")
    ax1.bar(x + w, abl_ordered["new_acc"], width=w, color=PALETTE["new"], alpha=0.85, label="New Acc (%)")

    for i, v in enumerate(abl_ordered["all_acc"]):
        ax1.text(i - w, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ymin = max(0.0, float(abl_ordered[["all_acc", "old_acc", "new_acc"]].min().min()) - 4.0)
    ymax = min(100.0, float(abl_ordered[["all_acc", "old_acc", "new_acc"]].max().max()) + 3.0)
    ax1.set_ylim(ymin, ymax)
    ax1.set_xticks(x)
    ax1.set_xticklabels(abl_ordered["Short_Label"], rotation=12, ha="right")
    ax1.set_ylabel("Clustering Accuracy (%)")
    ax1.set_title("Orthogonal Component Ablation Ladder (CUB-200)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, abl_ordered["spearman_rho"], color="#6A1B9A", marker="o", linewidth=2.0, linestyle="-.", label="Spearman $\\rho$")
    ax2.set_ylabel("Student-Teacher Spearman $\\rho$", color="#6A1B9A")
    ax2.tick_params(axis="y", labelcolor="#6A1B9A")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_progression.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "ablation_progression.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_dictionary_diagnostics(agg_df: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 3: Mechanistic Dictionary Diagnostics (Spearman rho, Vendi Diversity, Redundancy)."""
    if agg_df.empty:
        return
    sub = agg_df[agg_df["Deleak"] == "none"].copy()
    if sub.empty:
        sub = agg_df.copy()
    sub["Setting"] = sub["Dataset"] + "\n(" + sub["Corpus"] + ")"
    settings = list(dict.fromkeys(sub["Setting"].tolist()))
    if not settings:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=220)
    metrics = [
        ("Spearman_Mean", "Student-Teacher Spearman $\\rho$ ($\\uparrow$)"),
        ("Vendi_Mean", "Vendi Spectral Diversity ($\\uparrow$)"),
        ("Redund090_Mean", "Collinear Pairs $\\cos > 0.90$ ($\\downarrow$)"),
    ]
    x = np.arange(len(settings))
    w = 0.35

    for ax, (col, title) in zip(axes, metrics):
        base_vals, iso_vals = [], []
        for st in settings:
            b_r = sub[(sub["Setting"] == st) & (sub["Method"] == "SpectralGCD (Baseline)")]
            i_r = sub[(sub["Setting"] == st) & (sub["Method"] == "IsoSpec-GCD")]
            base_vals.append(float(b_r[col].iloc[0]) if not b_r.empty else 0.0)
            iso_vals.append(float(i_r[col].iloc[0]) if not i_r.empty else 0.0)

        ax.bar(x - w / 2, base_vals, width=w, color=PALETTE["baseline"], label="SpectralGCD")
        ax.bar(x + w / 2, iso_vals, width=w, color=PALETTE["isospec"], label="IsoSpec-GCD (Ours)")
        ax.set_xticks(x)
        ax.set_xticklabels(settings)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
    axes[-1].legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "dictionary_diagnostics.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "dictionary_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)


def _plot_corpus_robustness(agg_df: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 4: Old/New Balance & De-leaking Robustness across Tags & OpenImagesV7."""
    if agg_df.empty:
        return
    for ds, grp in agg_df.groupby("Dataset"):
        if len(grp) < 2:
            continue
        grp = grp.copy()
        grp["Cond"] = grp["Corpus"] + "\n[" + grp["Deleak"] + "]"
        conds = list(dict.fromkeys(grp["Cond"].tolist()))
        x = np.arange(len(conds))
        w = 0.35

        fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), dpi=220)
        for ax, (col, std_col, title) in zip(
            axes,
            [
                ("All_Mean", "All_Std", "All Classes (%)"),
                ("Old_Mean", "Old_Std", "Old Classes (%)"),
                ("New_Mean", "New_Std", "New Classes (%)"),
            ],
        ):
            b_m, b_s, i_m, i_s = [], [], [], []
            for c in conds:
                br = grp[(grp["Cond"] == c) & (grp["Method"] == "SpectralGCD (Baseline)")]
                ir = grp[(grp["Cond"] == c) & (grp["Method"] == "IsoSpec-GCD")]
                b_m.append(float(br[col].iloc[0]) if not br.empty else 0.0)
                b_s.append(float(br[std_col].iloc[0]) if not br.empty else 0.0)
                i_m.append(float(ir[col].iloc[0]) if not ir.empty else 0.0)
                i_s.append(float(ir[std_col].iloc[0]) if not ir.empty else 0.0)

            ax.bar(x - w / 2, b_m, yerr=b_s, width=w, capsize=3, color=PALETTE["baseline"], label="SpectralGCD")
            ax.bar(x + w / 2, i_m, yerr=i_s, width=w, capsize=3, color=PALETTE["isospec"], label="IsoSpec-GCD (Ours)")
            vals = [v for v in (b_m + i_m) if v > 0]
            if vals:
                ax.set_ylim(max(0.0, min(vals) - 5.0), min(100.0, max(vals) + 3.5))
            ax.set_xticks(x)
            ax.set_xticklabels(conds)
            ax.set_title(f"{ds} — {title}", fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.3)
        axes[-1].legend(loc="lower right", frameon=True)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{ds.lower()}_corpus_robustness.png", dpi=300, bbox_inches="tight")
        fig.savefig(fig_dir / f"{ds.lower()}_corpus_robustness.pdf", bbox_inches="tight")
        plt.close(fig)


def _load_eval_payload(exp_dir: Path) -> Optional[Dict]:
    """Load `final_eval.pt` or `final_eval.npz` if available for t-SNE visualization."""
    npz_p = exp_dir / "final_eval.npz"
    if npz_p.exists():
        d = np.load(npz_p)
        return {"proj_feats": d["proj_feats"], "targets": d["targets"], "mask_old": d["mask_old"]}
    pt_p = exp_dir / "final_eval.pt"
    if pt_p.exists():
        try:
            import torch
            return torch.load(pt_p, map_location="cpu", weights_only=False)
        except Exception:
            return None
    return None


def _plot_tsne_comparisons(main_runs: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 5: Side-by-side 2D t-SNE of bottleneck embeddings (Baseline vs IsoSpec-GCD)."""
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        return

    seed0_runs = main_runs[(main_runs["seed"] == 0) & (main_runs["deleak_mode"] == "none")]
    for (ds, dic), grp in seed0_runs.groupby(["dataset", "dictionary"]):
        b_rows = grp[grp["method"] == "baseline"]
        i_rows = grp[grp["method"] == "isospec"]
        if b_rows.empty or i_rows.empty:
            continue
        b_pay = _load_eval_payload(Path(b_rows.iloc[0]["exp_dir"]))
        i_pay = _load_eval_payload(Path(i_rows.iloc[0]["exp_dir"]))
        if b_pay is None or i_pay is None:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=220)
        plotted = 0
        for ax, pay, row, title_prefix in [
            (axes[0], b_pay, b_rows.iloc[0], "SpectralGCD (Baseline)"),
            (axes[1], i_pay, i_rows.iloc[0], "IsoSpec-GCD (Ours)"),
        ]:
            feats = np.asarray(pay["proj_feats"], dtype=np.float32)
            targets = np.asarray(pay["targets"], dtype=np.int64)
            mask_old = np.asarray(pay["mask_old"], dtype=bool)

            old_cls = np.unique(targets[mask_old])[:10]
            new_cls = np.unique(targets[~mask_old])[:10]
            keep_cls = np.concatenate([old_cls, new_cls])
            keep_mask = np.isin(targets, keep_cls)
            if int(keep_mask.sum()) < 30:
                continue

            sub_f = feats[keep_mask]
            sub_t = targets[keep_mask]
            sub_old = mask_old[keep_mask]
            if sub_f.shape[0] > 2000:
                rng = np.random.RandomState(42)
                idx = rng.choice(sub_f.shape[0], size=2000, replace=False)
                sub_f, sub_t, sub_old = sub_f[idx], sub_t[idx], sub_old[idx]

            perp = min(30.0, max(5.0, float(sub_f.shape[0] // 5)))
            emb2d = TSNE(n_components=2, perplexity=perp, random_state=42, init="pca", learning_rate="auto").fit_transform(sub_f)
            ax.scatter(
                emb2d[sub_old, 0], emb2d[sub_old, 1],
                c=sub_t[sub_old], cmap="tab20", s=12, alpha=0.65, marker="o", label="Old Classes"
            )
            ax.scatter(
                emb2d[~sub_old, 0], emb2d[~sub_old, 1],
                c=sub_t[~sub_old], cmap="Set2", s=20, alpha=0.90, marker="^", edgecolors="k", linewidths=0.25, label="New Classes"
            )
            ax.set_title(
                f"{title_prefix}\nAll={row['all_acc']:.2f}% | New={row['new_acc']:.2f}% | Sil={row['sil_new']:.3f}",
                fontweight="bold",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.legend(loc="upper right", frameon=True)
            plotted += 1

        if plotted < 2:
            plt.close(fig)
            continue
        fig.suptitle(f"{ds.upper()} ({dic[:12]}) — Bottleneck Representation t-SNE", fontweight="bold")
        fig.tight_layout()
        stem = f"{ds}_{Path(dic).stem[:10]}_tsne"
        fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)


def _plot_gamma_and_seeding_grid(df_flat: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 7: 5-point vMF Concentration Temperature Curve (gamma in {0, 0.05, 0.10, 0.20, 0.50}) & Seeding Pareto."""
    if df_flat.empty:
        return
    datasets = [ds for ds in ["cub", "aircraft", "scars"] if ds in df_flat["dataset"].unique()]
    if not datasets:
        return

    fig, axes = plt.subplots(1, len(datasets), figsize=(4.6 * len(datasets), 4.0), dpi=220)
    if len(datasets) == 1:
        axes = [axes]

    gamma_points = [
        (0.00, "_A1_"),
        (0.05, "grid_C3_gamma005"),
        (0.10, "DEFAULT_C0"),
        (0.20, "grid_C3_gamma020"),
        (0.50, "grid_C3_gamma050"),
    ]

    grid_rows = []
    for ax, ds in zip(axes, datasets):
        ds_sub = df_flat[(df_flat["dataset"] == ds) & (df_flat["dictionary"] == "textgcd_tags_dictionary") & (df_flat["deleak_mode"] == "none")]
        xs, all_m, all_s, old_m, old_s, new_m, new_s = [], [], [], [], [], [], []
        for g_val, tag in gamma_points:
            if tag == "DEFAULT_C0":
                m = ds_sub[(ds_sub["method"] == "isospec") & (~ds_sub["exp_id"].apply(_is_ablation_or_sens))]
            else:
                m = ds_sub[ds_sub["exp_id"].str.contains(tag)]
            if m.empty:
                continue
            xs.append(g_val)
            all_m.append(float(m["all_acc"].mean()))
            all_s.append(float(m["all_acc"].std(ddof=1)) if len(m) > 1 else 0.0)
            old_m.append(float(m["old_acc"].mean()))
            old_s.append(float(m["old_acc"].std(ddof=1)) if len(m) > 1 else 0.0)
            new_m.append(float(m["new_acc"].mean()))
            new_s.append(float(m["new_acc"].std(ddof=1)) if len(m) > 1 else 0.0)
            grid_rows.append(
                {
                    "Dataset": ds.upper(),
                    "Config": f"gamma={g_val:.2f}",
                    "Seeds": len(m),
                    "All_Mean": all_m[-1],
                    "All_Std": all_s[-1],
                    "Old_Mean": old_m[-1],
                    "Old_Std": old_s[-1],
                    "New_Mean": new_m[-1],
                    "New_Std": new_s[-1],
                }
            )
        for c_tag, c_lbl in [("grid_C1_", "C1: Internal-Append (gamma=0.20, lr=0.02)"), ("grid_C2_", "C2: Strict-B (gamma=0.20, lr=0.02)")]:
            mc = ds_sub[ds_sub["exp_id"].str.contains(c_tag)]
            if not mc.empty:
                grid_rows.append(
                    {
                        "Dataset": ds.upper(),
                        "Config": c_lbl,
                        "Seeds": len(mc),
                        "All_Mean": float(mc["all_acc"].mean()),
                        "All_Std": float(mc["all_acc"].std(ddof=1)) if len(mc) > 1 else 0.0,
                        "Old_Mean": float(mc["old_acc"].mean()),
                        "Old_Std": float(mc["old_acc"].std(ddof=1)) if len(mc) > 1 else 0.0,
                        "New_Mean": float(mc["new_acc"].mean()),
                        "New_Std": float(mc["new_acc"].std(ddof=1)) if len(mc) > 1 else 0.0,
                    }
                )

        if len(xs) >= 2:
            xs_arr = np.array(xs)
            for y_m, y_s, col, mk, ls, lbl in [
                (all_m, all_s, PALETTE["all"], "o", "-", "All ACC (%)"),
                (old_m, old_s, PALETTE["old"], "s", "--", "Old ACC (%)"),
                (new_m, new_s, PALETTE["new"], "^", "-.", "New ACC (%)"),
            ]:
                ym, ys = np.array(y_m), np.array(y_s)
                ax.plot(xs_arr, ym, marker=mk, linestyle=ls, linewidth=2.0, color=col, label=lbl)
                if np.any(ys > 0):
                    ax.fill_between(xs_arr, ym - ys, ym + ys, color=col, alpha=0.14)
            base_m = ds_sub[ds_sub["method"] == "baseline"]
            if not base_m.empty:
                b_all = float(base_m["all_acc"].mean())
                ax.axhline(b_all, color=PALETTE["baseline"], linestyle=":", linewidth=1.4, label=f"SpectralGCD All ({b_all:.2f}%)")
        ax.set_title(f"{ds.upper()} — vMF Scale $\\gamma$ Sensitivity", fontweight="bold")
        ax.set_xlabel("Semantic Mixture Scale $\\gamma = \\tau_{\\text{KD}} / \\tau_{\\text{mix}}$")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "gamma_sensitivity_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "gamma_sensitivity_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    if grid_rows:
        pd.DataFrame(grid_rows).to_csv(fig_dir.parent / "grid_sensitivity_summary.csv", index=False)


def _plot_sensitivity(df_flat: pd.DataFrame, fig_dir: Path) -> None:
    """Fig 6: Hyperparameter sensitivity curves for `lambda_cov` and `comm_kd_weight`."""
    sens = df_flat[df_flat["exp_id"].str.contains("_sens_")].copy()
    if sens.empty:
        return
    # Also locate default full CUB seed=0 run so user does not have to re-run (0.50, 0.25)
    default_full = df_flat[
        (df_flat["dataset"] == "cub")
        & (df_flat["dictionary"] == "textgcd_tags_dictionary")
        & (df_flat["deleak_mode"] == "none")
        & (df_flat["method"] == "isospec")
        & (df_flat["seed"] == 0)
        & (~df_flat["exp_id"].apply(_is_ablation_or_sens))
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=220)
    for ax, prefix, default_val, param_lbl in [
        (axes[0], "lcov", 0.50, "$\\lambda_{\\text{cov}}$ (Phase-I Coverage)"),
        (axes[1], "ckd", 0.25, "$\\lambda_{\\text{comm}}$ (Phase-II Chain-Rule KD)"),
    ]:
        sub = sens[sens["exp_id"].str.contains(f"_sens_{prefix}")].copy()
        if sub.empty:
            ax.set_visible(False)
            continue
        vals = []
        for eid in sub["exp_id"]:
            try:
                tok = [t for t in eid.split("_") if t.startswith(prefix)][0]
                vals.append(float(tok.replace(prefix, "")))
            except Exception:
                vals.append(0.0)
        sub["param_val"] = vals
        if (not default_full.empty) and all(abs(v - default_val) > 1e-6 for v in vals):
            d_row = default_full.iloc[0].copy()
            d_row["param_val"] = default_val
            sub = pd.concat([sub, pd.DataFrame([d_row])], ignore_index=True)

        sub = sub.sort_values("param_val")
        ax.plot(sub["param_val"], sub["all_acc"], marker="o", linewidth=2.0, color=PALETTE["all"], label="All (%)")
        ax.plot(sub["param_val"], sub["old_acc"], marker="s", linewidth=1.8, color=PALETTE["old"], linestyle="--", label="Old (%)")
        ax.plot(sub["param_val"], sub["new_acc"], marker="^", linewidth=1.8, color=PALETTE["new"], linestyle="-.", label="New (%)")
        ax.axvline(default_val, color="#212121", linestyle=":", linewidth=1.1, alpha=0.8, label=f"Default ({default_val})")
        ax.set_xlabel(param_lbl)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"Sensitivity to {param_lbl}", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "hyperparam_sensitivity.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "hyperparam_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def build_ablation_table(df_flat: pd.DataFrame) -> pd.DataFrame:
    """Assemble ordered Baseline -> A1 -> A2 -> A3 -> Full IsoSpec-GCD ladder."""
    if df_flat.empty:
        return pd.DataFrame()
    rows = []
    # 1. Baseline (cub, tags, none, seed 0)
    b = df_flat[
        (df_flat["dataset"] == "cub")
        & (df_flat["dictionary"] == "textgcd_tags_dictionary")
        & (df_flat["deleak_mode"] == "none")
        & (df_flat["method"] == "baseline")
        & (df_flat["seed"] == 0)
        & (~df_flat["exp_id"].apply(_is_ablation_or_sens))
    ]
    if not b.empty:
        r = b.iloc[0].to_dict()
        r["Stage_Label"] = "0. SpectralGCD (Baseline)"
        r["Short_Label"] = "Baseline"
        rows.append(r)

    for code, full_lbl, short_lbl in [
        ("_A1_", "1. + Rank-Safe Spectral Parity ($B=\\max(j^*, K)$, $|\\mathcal{C}|=B$)", "+Rank-Safe Spec (A1)"),
        ("_A2_", "2. + Phase II Chain-Rule Community KD ($\\lambda_{\\text{comm}}$)", "+Chain KD (A2)"),
        ("_A3_", "3. + Phase II QR-Isometric Semantic Anchor ($Q_{\\text{iso}}$)", "+QR Anchor (A3)"),
    ]:
        m = df_flat[(df_flat["dataset"] == "cub") & (df_flat["exp_id"].str.contains(code))]
        if not m.empty:
            r = m.iloc[0].to_dict()
            r["Stage_Label"] = full_lbl
            r["Short_Label"] = short_lbl
            rows.append(r)

    full = df_flat[
        (df_flat["dataset"] == "cub")
        & (df_flat["dictionary"] == "textgcd_tags_dictionary")
        & (df_flat["deleak_mode"] == "none")
        & (df_flat["method"] == "isospec")
        & (df_flat["seed"] == 0)
        & (~df_flat["exp_id"].apply(_is_ablation_or_sens))
    ]
    if not full.empty:
        r = full.iloc[0].to_dict()
        has_swap = int(r.get("swapped_k", 0)) > 0
        r["Stage_Label"] = (
            "\\textbf{Full IsoSpec-GCD (+ Phase III Residual Swap)}"
            if has_swap
            else "\\textbf{2. Full IsoSpec-GCD (+ Cayley-Isometric Semantic Anchor)}"
        )
        r["Short_Label"] = "Full IsoSpec-GCD"
        rows.append(r)

    return pd.DataFrame(rows)


def export_all(exp_root: Path, out_dir: Path) -> Dict[str, Path]:
    """Generate all CSV tables, paired t-tests, LaTeX tables, and publication plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = collect_summaries(exp_root)
    if df.empty:
        return {}

    df_flat = df.drop(columns=["history", "exp_dir", "evicted_sample", "added_sample"])
    df_flat.to_csv(out_dir / "all_runs.csv", index=False)

    # 1. Aggregated Mean +/- Std table (Main runs excluding A1..A3 / sensitivity)
    main_mask = ~df["exp_id"].apply(_is_ablation_or_sens)
    main_runs = df[main_mask].copy()
    main_flat = df_flat[main_mask].copy()

    agg_rows, eff_rows = [], []
    for (ds, dic, dl, meth), grp in main_flat.groupby(["dataset", "dictionary", "deleak_mode", "method"]):
        m_disp = "IsoSpec-GCD" if meth == "isospec" else "SpectralGCD (Baseline)"
        agg_rows.append(
            {
                "Dataset_Key": ds,
                "Dataset": ds.upper(),
                "Corpus": "Tags" if "tags" in dic else ("OpenImagesV7" if "openimages" in dic else dic),
                "Deleak": dl,
                "Method": m_disp,
                "Seeds": len(grp),
                "All_Mean": grp["all_acc"].mean(),
                "All_Std": grp["all_acc"].std(ddof=1) if len(grp) > 1 else 0.0,
                "Old_Mean": grp["old_acc"].mean(),
                "Old_Std": grp["old_acc"].std(ddof=1) if len(grp) > 1 else 0.0,
                "New_Mean": grp["new_acc"].mean(),
                "New_Std": grp["new_acc"].std(ddof=1) if len(grp) > 1 else 0.0,
                "Sil_Mean": grp["sil_new"].mean(),
                "Spearman_Mean": grp["spearman_rho"].mean(),
                "Concepts_Mean": grp["num_concepts"].mean(),
                "Swapped_Mean": grp["swapped_k"].mean(),
                "Redund090_Mean": grp["redundant_090"].mean(),
                "Vendi_Mean": grp["vendi_diversity"].mean(),
                "Time_Min": grp["elapsed_min"].mean(),
            }
        )
        if dl == "none" and "tags" in dic:
            eff_rows.append(
                {
                    "Dataset": ds.upper(),
                    "Method": m_disp,
                    "Concepts_Mean": grp["num_concepts"].mean(),
                    "Stage1_Sec": grp["stage1_sec"].mean(),
                    "Stage2_Min": grp["stage2_sec"].mean() / 60.0,
                    "Time_Min": grp["elapsed_min"].mean(),
                    "Peak_VRAM_MB": grp["peak_vram_mb"].max(),
                    "Trainable_M": grp["trainable_params_m"].mean(),
                    "Total_M": grp["total_params_m"].mean(),
                }
            )
    agg_df = pd.DataFrame(agg_rows)
    if not agg_df.empty:
        agg_df.to_csv(out_dir / "main_aggregated.csv", index=False)
    eff_df = pd.DataFrame(eff_rows)
    if not eff_df.empty:
        eff_df.to_csv(out_dir / "efficiency_comparison.csv", index=False)

    # 1B. Phase-III Residual Swapping Quantitative & Qualitative Case Studies
    swap_rows, md_lines = [], ["# Phase-III Residual Swapping Case Studies", ""]
    for _, r in main_runs[(main_runs["method"] == "isospec") & (main_runs["swapped_k"] > 0)].iterrows():
        red_pct = (1.0 - r["res_after"] / max(r["res_before"], 1e-8)) * 100.0 if r["res_before"] > 0 else 0.0
        swap_rows.append(
            {
                "Exp_Id": r["exp_id"],
                "Dataset": r["dataset"].upper(),
                "Corpus": r["dictionary"],
                "Deleak": r["deleak_mode"],
                "Seed": r["seed"],
                "Concepts": r["num_concepts"],
                "Swapped_k": r["swapped_k"],
                "Residual_Before": r["res_before"],
                "Residual_After": r["res_after"],
                "Residual_Reduction_Pct": red_pct,
                "Evicted_Sample": "; ".join(r["evicted_sample"][:8]),
                "Added_Sample": "; ".join(r["added_sample"][:8]),
            }
        )
        delta_str = f"-{red_pct:.2f}%" if red_pct >= 0 else f"+{abs(red_pct):.2f}%"
        md_lines.extend(
            [
                f"## {r['exp_id']} (`|C|={r['num_concepts']}`, swapped `{r['swapped_k']}` slots)",
                f"- **Orthogonal Residual Norm:** `{r['res_before']:.4f}` -> `{r['res_after']:.4f}` (`{delta_str}`)",
                f"- **Evicted Dead Concepts:** `{r['evicted_sample'][:8]}`",
                f"- **Swapped-In Residual Rescues:** `{r['added_sample'][:8]}`",
                "",
            ]
        )
    if swap_rows:
        pd.DataFrame(swap_rows).to_csv(out_dir / "swap_analysis.csv", index=False)
        (out_dir / "swap_case_studies.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 2. Paired t-test across matching seeds
    stat_rows = []
    for (ds, dic, dl), pair_df in main_flat.groupby(["dataset", "dictionary", "deleak_mode"]):
        b = pair_df[pair_df["method"] == "baseline"].set_index("seed")
        s = pair_df[pair_df["method"] == "isospec"].set_index("seed")
        common = sorted(set(b.index) & set(s.index))
        if len(common) >= 1:
            b_all = b.loc[common, "all_acc"]
            s_all = s.loc[common, "all_acc"]
            p_val = float(ttest_rel(s_all, b_all)[1]) if (ttest_rel is not None and len(common) >= 2) else np.nan
            stat_rows.append(
                {
                    "Dataset": ds.upper(),
                    "Corpus": "Tags" if "tags" in dic else ("OpenImagesV7" if "openimages" in dic else dic),
                    "Deleak": dl,
                    "Seeds": len(common),
                    "Baseline_All": float(b_all.mean()),
                    "IsoSpec_All": float(s_all.mean()),
                    "Delta_All": float(s_all.mean() - b_all.mean()),
                    "Baseline_New": float(b.loc[common, "new_acc"].mean()),
                    "IsoSpec_New": float(s.loc[common, "new_acc"].mean()),
                    "Delta_New": float(s.loc[common, "new_acc"].mean() - b.loc[common, "new_acc"].mean()),
                    "p_value": p_val,
                }
            )
    if stat_rows:
        pd.DataFrame(stat_rows).to_csv(out_dir / "paired_ttest.csv", index=False)

    # 3. Ablation Summary
    abl_df = build_ablation_table(df_flat)
    if not abl_df.empty:
        abl_df.to_csv(out_dir / "ablation_summary.csv", index=False)

    # 4. SOTA Reference CSVs (Multimodal CLIP & Unimodal DINO)
    for sota_list, fname in [
        (MULTIMODAL_CLIP_SOTA, "sota_multimodal_reference.csv"),
        (UNIMODAL_SOTA, "sota_unimodal_reference.csv"),
    ]:
        sota_rows = []
        for entry in sota_list:
            row = {
                "Method": entry["method"],
                "Venue": entry["venue"],
                "Backbone": entry["backbone"],
                "Source": entry.get("source", "Visual Only"),
            }
            for ds in ["cub", "scars", "aircraft", "cifar10", "cifar100", "imagenet_100"]:
                vals = entry.get(ds)
                row[f"{ds}_All"] = vals[0] if vals else np.nan
                row[f"{ds}_Old"] = vals[1] if vals else np.nan
                row[f"{ds}_New"] = vals[2] if vals else np.nan
            sota_rows.append(row)
        pd.DataFrame(sota_rows).to_csv(out_dir / fname, index=False)

    # 5. Ready-to-paste LaTeX tables
    _write_latex_tables(agg_df, abl_df, eff_df, out_dir / "latex_tables.tex")

    # 6. Publication Figures
    if not main_runs.empty:
        _plot_learning_curves(main_runs, fig_dir)
    if not abl_df.empty:
        _plot_ablation_ladder(abl_df, fig_dir)
    if not agg_df.empty:
        _plot_dictionary_diagnostics(agg_df, fig_dir)
        _plot_corpus_robustness(agg_df, fig_dir)
    if not main_runs.empty:
        _plot_tsne_comparisons(main_runs, fig_dir)
    _plot_gamma_and_seeding_grid(df_flat, fig_dir)
    _plot_sensitivity(df_flat, fig_dir)

    return {
        "all_runs": out_dir / "all_runs.csv",
        "main_aggregated": out_dir / "main_aggregated.csv",
        "paired_ttest": out_dir / "paired_ttest.csv",
        "ablation_summary": out_dir / "ablation_summary.csv",
        "efficiency_comparison": out_dir / "efficiency_comparison.csv",
        "swap_analysis": out_dir / "swap_analysis.csv",
        "swap_case_studies": out_dir / "swap_case_studies.md",
        "latex_tables": out_dir / "latex_tables.tex",
        "figures_dir": fig_dir,
    }


if __name__ == "__main__":
    paths = export_all(local_config.EXP_ROOT, local_config.PAPER_OUTPUT_DIR)
    print(f"Exported IsoSpec-GCD paper tables, LaTeX, and plots to: {local_config.PAPER_OUTPUT_DIR}")
    for k, v in paths.items():
        print(f"  - {k}: {v}")
