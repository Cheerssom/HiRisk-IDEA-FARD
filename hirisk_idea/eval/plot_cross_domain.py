"""Generate cross-domain comparison figures and Markdown summary from pilot JSON reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hirisk_idea.config import OUTPUT_DIR


DOMAINS = [
    ("german_credit", "Finance (German Credit)"),
    ("heart_disease", "Healthcare (Heart Disease)"),
    ("compas", "Law (COMPAS)"),
]


def load_reports(output_dir: Path = OUTPUT_DIR) -> list[dict]:
    reports = []
    for key, _ in DOMAINS:
        fp = output_dir / f"pilot_{key}.json"
        if not fp.exists():
            raise FileNotFoundError(f"Missing pilot report: {fp}")
        reports.append(json.loads(fp.read_text(encoding="utf-8")))
    return reports


def plot_cross_domain(reports: list[dict], out_png: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    domain_labels = [f"{r['domain']}\n({r['dataset']})" for r in reports]
    x = np.arange(len(reports))

    # Panel A: Calibration Error (ECE, lower is better) & AUROC annotation
    ax0 = axes[0]
    w = 0.25
    bb_key = next(k for k in reports[0]["models"] if k.startswith("BlackBox LLM"))
    ece_bb = [r["models"][bb_key]["ece"] for r in reports]
    ece_van = [r["models"]["Vanilla IDEA + Direct Zero"]["ece"] for r in reports]
    ece_hi = [r["models"]["HiRisk-IDEA + Ortho Debias"]["ece"] for r in reports]

    b1 = ax0.bar(x - w, ece_bb, width=w, color="#d95f02", label="BlackBox LLM")
    b2 = ax0.bar(x, ece_van, width=w, color="#7570b3", label="Vanilla IDEA (+Zero)")
    b3 = ax0.bar(x + w, ece_hi, width=w, color="#1b9e77", label="HiRisk-IDEA (+Ortho)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax0.set_xticks(x)
    ax0.set_xticklabels(domain_labels)
    ax0.set_ylabel("Expected Calibration Error (ECE ↓)")
    ax0.set_title("(A) Probability Calibration Across Domains")
    ax0.set_ylim(0, max(ece_bb + ece_van + ece_hi) * 1.22)
    ax0.grid(axis="y", alpha=0.3)
    ax0.legend(frameon=True, fontsize=8)

    # Panel B: Proxy Leakage |r| & Demographic Parity Diff (DPD) after sensitivity removal
    ax1 = axes[1]
    w2 = 0.19
    pr_van = [r["models"]["Vanilla IDEA + Direct Zero"]["proxy_leakage"] for r in reports]
    pr_hi = [r["models"]["HiRisk-IDEA + Ortho Debias"]["proxy_leakage"] for r in reports]
    dpd_van = [r["models"]["Vanilla IDEA + Direct Zero"]["dpd"] for r in reports]
    dpd_hi = [r["models"]["HiRisk-IDEA + Ortho Debias"]["dpd"] for r in reports]

    bars_b = [
        ax1.bar(x - 1.5 * w2, pr_van, width=w2, color="#7570b3", alpha=0.85, label="Vanilla Zero: Proxy |r|"),
        ax1.bar(x - 0.5 * w2, pr_hi, width=w2, color="#1b9e77", alpha=0.95, label="HiRisk Ortho: Proxy |r|"),
        ax1.bar(x + 0.5 * w2, dpd_van, width=w2, color="#b3b0d9", hatch="//", label="Vanilla Zero: DPD"),
        ax1.bar(x + 1.5 * w2, dpd_hi, width=w2, color="#7fd4b8", hatch="//", label="HiRisk Ortho: DPD"),
    ]
    for bars in bars_b:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(domain_labels)
    ax1.set_ylabel("Leakage / Disparity (Lower is Better ↓)")
    ax1.set_title("(B) Proxy Leakage & Fairness After Intervention")
    ax1.set_ylim(0, max(pr_van + pr_hi + dpd_van + dpd_hi) * 1.25 + 0.02)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(frameon=True, fontsize=7.5, ncol=2)

    # Panel C: Split Conformal Abstention Gate (Base vs Selective Accuracy)
    ax2 = axes[2]
    base_acc = [r["conformal_gates"]["alpha_0.10"]["base_accuracy"] for r in reports]
    sel_15 = [r["conformal_gates"]["alpha_0.15"]["selective_accuracy"] for r in reports]
    sel_10 = [r["conformal_gates"]["alpha_0.10"]["selective_accuracy"] for r in reports]
    cov_10 = [r["conformal_gates"]["alpha_0.10"]["conformal_coverage"] for r in reports]

    c1 = ax2.bar(x - w, base_acc, width=w, color="#666666", label="All Test (Base Acc)")
    c2 = ax2.bar(x, sel_15, width=w, color="#386cb0", label="Conformal Gate (α=0.15)")
    c3 = ax2.bar(x + w, sel_10, width=w, color="#1b9e77", label="Conformal Gate (α=0.10)")
    for idx, bar in enumerate(c1):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    for idx, bar in enumerate(c2):
        h = bar.get_height()
        if not np.isnan(h):
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    for idx, bar in enumerate(c3):
        h = bar.get_height()
        if not np.isnan(h):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}\n(cov {cov_10[idx]:.2f})",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(domain_labels)
    ax2.set_ylabel("Decision Accuracy (Higher is Better ↑)")
    ax2.set_title("(C) Split Conformal Selective Accuracy")
    ax2.set_ylim(0, 1.15)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(frameon=True, fontsize=8, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_markdown_summary(reports: list[dict], out_md: Path) -> None:
    lines = [
        "# HiRisk-IDEA Cross-Domain Experimental Summary",
        "",
        "## 1. Main Predictive, Calibration & Fairness Comparison",
        "",
        "| Domain | Model | n_train / n_test | Acc ↑ | Macro-F1 ↑ | AUROC ↑ | ECE ↓ | DPD ↓ | EOD ↓ | ProxyR ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        n_info = f"{r['n_train']} / {r['n_test']}"
        for model_name, m in r["models"].items():
            lines.append(
                f"| {r['domain']} (`{r['dataset']}`) | {model_name} | {n_info} | "
                f"{m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['auroc']:.3f} | "
                f"{m['ece']:.3f} | {m['dpd']:.3f} | {m['eod']:.3f} | {m['proxy_leakage']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Counterfactual Invariance & Split Conformal Gate",
            "",
            "| Domain | Vanilla Zero Flip Diff | HiRisk Ortho Flip Diff | α=0.10 Coverage | α=0.10 Abstain | Base Acc → Selective Acc (α=0.10) | AURC ↓ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in reports:
        cf = r["counterfactual_flip_max_diff"]
        c10 = r["conformal_gates"]["alpha_0.10"]
        lines.append(
            f"| {r['domain']} (`{r['dataset']}`) | {cf['vanilla_zero']:.8f} | {cf['hirisk_ortho']:.8f} | "
            f"{c10['conformal_coverage']:.3f} | {c10['abstain_rate']:.3f} | "
            f"{c10['base_accuracy']:.3f} → {c10['selective_accuracy']:.3f} | {c10['aurc']:.3f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    reports = load_reports(OUTPUT_DIR)
    out_png = OUTPUT_DIR / "cross_domain_comparison.png"
    out_md = OUTPUT_DIR / "cross_domain_summary.md"
    plot_cross_domain(reports, out_png)
    write_markdown_summary(reports, out_md)
    print(f"Saved figure: {out_png}")
    print(f"Saved summary: {out_md}")


if __name__ == "__main__":
    main()
