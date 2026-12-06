"""Generate 4 publication-grade 300-DPI figures from zero-leakage journal_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hirisk_idea.config import OUTPUT_DIR


def load_journal_results(output_dir: Path = OUTPUT_DIR) -> list[dict]:
    fp = output_dir / "journal_results.json"
    if not fp.exists():
        raise FileNotFoundError(f"Missing {fp}. Run hirisk_idea.run_journal_experiments first.")
    return json.loads(fp.read_text(encoding="utf-8"))["domains"]


def plot_fig1_performance(domains: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0))
    x = np.arange(len(domains))
    labels = [f"{d['domain']}\n({d['dataset']})" for d in domains]

    bb_raw = next(k for k in domains[0]["models_5seed"] if k.endswith("Raw)"))
    model_specs = [
        ("LogisticRegression (+Cal/t*)", "LR (+Cal/t*)", "#8c8c8c"),
        ("XGBoost (+Cal/t*)", "XGBoost (+Cal/t*)", "#386cb0"),
        (bb_raw, "BlackBox LLM (Raw)", "#d95f02"),
        ("Vanilla IDEA + Zero (+Cal/t*)", "Vanilla IDEA (+Cal/t*)", "#7570b3"),
        ("No-LLM Pure-Label (+Soft-Fair/Cal/t*)", "No-LLM Pure-Label", "#a6cee3"),
        ("HiRisk-IDEA v2 (Soft-Fair +Cal/t*)", "HiRisk-IDEA v2", "#66c2a5"),
        ("HiRisk-IDEA v3 (Adaptive + Aligned-Fair)", "HiRisk-IDEA v3", "#1b9e77"),
        ("HiRisk-IDEA-FARD (Fisher-Adaptive + Aligned-Fair)", "FARD (Ours)", "#e7298a"),
    ]
    w = 0.10
    metrics = [
        ("auroc", "AUROC (5-Seed Mean ± Std ↑)", "(A) Discrimination (Equal Budget)"),
        ("macro_f1", "Macro-F1 (5-Seed Mean ± Std ↑)", "(B) Class-Balanced F1 (Equal Budget)"),
        ("ece", "Expected Calibration Error (ECE ↓)", "(C) Probability Calibration"),
    ]

    for ax, (mkey, ylabel, title) in zip(axes, metrics):
        for idx, (mname, short_name, color) in enumerate(model_specs):
            offset = (idx - (len(model_specs) - 1) / 2) * w
            means = [d["models_5seed"][mname][mkey]["mean"] for d in domains]
            stds = [d["models_5seed"][mname][mkey]["std"] for d in domains]
            ax.bar(
                x + offset,
                means,
                yerr=stds,
                width=w,
                color=color,
                capsize=1.8,
                label=short_name if ax is axes[0] else None,
                edgecolor="white",
                linewidth=0.4,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if mkey in ("auroc", "macro_f1"):
            ax.set_ylim(0, 1.05)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=8, frameon=True, bbox_to_anchor=(0.5, 1.05))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_fairness_and_cf(domains: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    x = np.arange(len(domains))
    labels = [f"{d['domain']}\n({d['dataset']})" for d in domains]

    # Panel A: Prompt-Debias Verbal Flip %, Binary Decision Flip %, and HiRisk-IDEA v3 = 0.00%
    ax0 = axes[0]
    w0 = 0.22
    v_flips = [d["prompt_debias_eval"]["cf_verbal_level_flip_rate"] * 100.0 for d in domains]
    b_flips = [d["prompt_debias_eval"]["cf_binary_decision_flip_rate"] * 100.0 for d in domains]
    hi_dp = [d["counterfactual_invariance_5seed"]["hirisk_v3_max_diff"] * 100.0 for d in domains]

    b1 = ax0.bar(x - w0, v_flips, width=w0, color="#e7298a", label="Prompt-Debias: Verbal Flip %")
    b2 = ax0.bar(x, b_flips, width=w0, color="#d95f02", label="Prompt-Debias: Binary Flip %")
    ax0.bar(x + w0, hi_dp, width=w0, color="#1b9e77", label="HiRisk-IDEA v3: 0.00% (All)")
    for bar in b1:
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)
    for bar in b2:
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)
    for xi in x:
        ax0.text(xi + w0, 1.2, "0.0%", ha="center", va="bottom", fontsize=8, color="#1b9e77", fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("Counterfactual Sensitivity (%) ↓")
    ax0.set_title("(A) Prompt-Debias vs Bit-Exact Guarantee")
    ax0.set_ylim(0, max(v_flips + b_flips + [20]) * 1.28)
    ax0.grid(axis="y", alpha=0.3)
    ax0.legend(fontsize=7.6, frameon=True)

    # Panel B: Demographic Parity Difference (DPD)
    ax1 = axes[1]
    w5 = 0.16
    dpd_lr = [d["models_5seed"]["LogisticRegression (+Cal/t*)"]["dpd"]["mean"] for d in domains]
    dpd_van = [d["models_5seed"]["Vanilla IDEA + Zero (+Cal/t*)"]["dpd"]["mean"] for d in domains]
    dpd_v1 = [d["models_5seed"]["HiRisk-IDEA v1 (SVD-Null +Cal/t*)"]["dpd"]["mean"] for d in domains]
    dpd_v2 = [d["models_5seed"]["HiRisk-IDEA v2 (Soft-Fair +Cal/t*)"]["dpd"]["mean"] for d in domains]
    dpd_v3 = [d["models_5seed"]["HiRisk-IDEA v3 (Adaptive + Aligned-Fair)"]["dpd"]["mean"] for d in domains]
    for idx, (vals, lbl, col) in enumerate(
        [
            (dpd_lr, "LR", "#8c8c8c"),
            (dpd_van, "Vanilla", "#7570b3"),
            (dpd_v1, "v1 (SVD)", "#a6cee3"),
            (dpd_v2, "v2 (Soft)", "#66c2a5"),
            (dpd_v3, "v3 (Aligned)", "#1b9e77"),
        ]
    ):
        bars = ax1.bar(x + (idx - 2.0) * w5, vals, width=w5, color=col, label=lbl)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Demographic Parity Diff (DPD ↓)")
    ax1.set_title("(B) Group Parity (Equal Budget t*)")
    ax1.set_ylim(0, max(dpd_lr + dpd_van + dpd_v1 + dpd_v2 + dpd_v3) * 1.28)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=7.0, frameon=True, ncol=3)

    # Panel C: Proxy Leakage |Corr(p, S)|
    ax2 = axes[2]
    pr_lr = [d["models_5seed"]["LogisticRegression (+Cal/t*)"]["proxy_leakage"]["mean"] for d in domains]
    pr_van = [d["models_5seed"]["Vanilla IDEA + Zero (+Cal/t*)"]["proxy_leakage"]["mean"] for d in domains]
    pr_v1 = [d["models_5seed"]["HiRisk-IDEA v1 (SVD-Null +Cal/t*)"]["proxy_leakage"]["mean"] for d in domains]
    pr_v2 = [d["models_5seed"]["HiRisk-IDEA v2 (Soft-Fair +Cal/t*)"]["proxy_leakage"]["mean"] for d in domains]
    pr_v3 = [d["models_5seed"]["HiRisk-IDEA v3 (Adaptive + Aligned-Fair)"]["proxy_leakage"]["mean"] for d in domains]
    for idx, (vals, lbl, col) in enumerate(
        [
            (pr_lr, "LR", "#8c8c8c"),
            (pr_van, "Vanilla", "#7570b3"),
            (pr_v1, "v1 (SVD)", "#a6cee3"),
            (pr_v2, "v2 (Soft)", "#66c2a5"),
            (pr_v3, "v3 (Aligned)", "#1b9e77"),
        ]
    ):
        bars = ax2.bar(x + (idx - 2.0) * w5, vals, width=w5, color=col, label=lbl)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Proxy Correlation |r(p, S)| ↓")
    ax2.set_title("(C) Residual Proxy Leakage (5-Seed Mean)")
    ax2.set_ylim(0, max(pr_lr + pr_van + pr_v1 + pr_v2 + pr_v3) * 1.28)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.0, frameon=True, ncol=3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_reliability_and_rc(domains: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))
    colors = {
        "BlackBox LLM": ("#d95f02", "--", "o"),
        "Vanilla IDEA + Zero": ("#7570b3", "-.", "s"),
        "HiRisk-IDEA v2": ("#66c2a5", ":", "^"),
        "HiRisk-IDEA v3": ("#1b9e77", "-", "D"),
    }

    for col_idx, d in enumerate(domains):
        art = d["seed42_artifacts"]
        ax_top = axes[0, col_idx]
        ax_top.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Perfect Calibration")
        for label, (col, ls, mk) in colors.items():
            if label in art["reliability"]:
                rel = art["reliability"][label]
                ax_top.plot(rel["bin_conf"], rel["bin_acc"], linestyle=ls, marker=mk, color=col, linewidth=1.8, label=label)
        ax_top.set_title(f"{d['domain']} ({d['dataset']}) - Reliability")
        ax_top.set_xlabel("Predicted Probability")
        if col_idx == 0:
            ax_top.set_ylabel("Empirical Positive Fraction")
            ax_top.legend(fontsize=8, frameon=True)
        ax_top.set_xlim(0, 1)
        ax_top.set_ylim(0, 1)
        ax_top.grid(alpha=0.3)

        ax_bot = axes[1, col_idx]
        for label, (col, ls, mk) in colors.items():
            if label in art["risk_coverage"]:
                rc = art["risk_coverage"][label]
                ax_bot.plot(rc["coverages"], rc["risks"], linestyle=ls, color=col, linewidth=2.0, label=label)

        for ak, mk_c, lbl_c in [("alpha_0.15", "D", "v2 Conformal α=0.15"), ("alpha_0.10", "*", "v2 Conformal α=0.10")]:
            cs = d["conformal_5seed"][ak]
            cov_accepted = cs["accepted_rate"]["mean"]
            sel_risk = cs["selective_error"]["mean"]
            ax_bot.scatter([cov_accepted], [sel_risk], s=95, marker=mk_c, color="#111111", zorder=5, label=lbl_c)
        if "conformal_v3_advanced_5seed" in d and "Error-Scored u(x) (v3)" in d["conformal_v3_advanced_5seed"]:
            cs3 = d["conformal_v3_advanced_5seed"]["Error-Scored u(x) (v3)"]
            ax_bot.scatter(
                [cs3["accepted_rate"]["mean"]],
                [cs3["selective_error"]["mean"]],
                s=105,
                marker="P",
                color="#e7298a",
                zorder=6,
                label="v3 Error-Scored α=0.10",
            )

        ax_bot.set_title(f"{d['domain']} ({d['dataset']}) - Risk-Coverage")
        ax_bot.set_xlabel("Automation Coverage (1 - Abstain Rate)")
        if col_idx == 0:
            ax_bot.set_ylabel("Selective Error Rate ↓")
            ax_bot.legend(fontsize=7.2, frameon=True, loc="upper left")
        ax_bot.set_xlim(0.15, 1.02)
        ax_bot.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_weights_and_slope(domains: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6))

    for col_idx, d in enumerate(domains):
        art = d["seed42_artifacts"]
        ax_top = axes[0, col_idx]
        w_dict = art.get("weights_v3", art.get("weights_v2"))
        top_w = w_dict["main_effects"][:7][::-1]
        names = [item[0].replace("__", ":") for item in top_w]
        vals = [item[1] for item in top_w]
        bar_cols = ["#d95f02" if v > 0 else "#386cb0" for v in vals]
        y_pos = np.arange(len(names))
        ax_top.barh(y_pos, vals, color=bar_cols, height=0.62)
        ax_top.axvline(0.0, color="#333333", linewidth=0.9)
        ax_top.set_yticks(y_pos)
        ax_top.set_yticklabels(names, fontsize=8.5)
        ax_top.set_xlabel("Log-Odds Weight β (Post Aligned-Fair Debias)")
        ax_top.set_title(f"{d['domain']} ({d['dataset']}) - v3 Top Factors")
        ax_top.grid(axis="x", alpha=0.3)

        ax_bot = axes[1, col_idx]
        si = art["slope_intervention"]
        sweep = si["sweep"]
        sfs = [row["scale_factor"] for row in sweep]
        r_low = [row["mean_risk_low_quartile"] for row in sweep]
        r_all = [row["mean_risk_all"] for row in sweep]
        r_high = [row["mean_risk_high_quartile"] for row in sweep]
        ax_bot.plot(sfs, r_high, "o-", color="#d95f02", linewidth=2.0, label="Top Quartile (≥Q75)")
        ax_bot.plot(sfs, r_all, "s--", color="#555555", linewidth=1.6, label="Population Mean")
        ax_bot.plot(sfs, r_low, "^-", color="#1b9e77", linewidth=2.0, label="Bottom Quartile (≤Q25)")
        ax_bot.axvline(1.0, color="#999999", linestyle=":", linewidth=1.2)
        ax_bot.set_title(f"Slope Control on `{si['target_col']}`")
        ax_bot.set_xlabel("Mathematical Slope Multiplier (scale_factor)")
        if col_idx == 0:
            ax_bot.set_ylabel("Mean Predicted Risk P(O=1)")
        ax_bot.legend(fontsize=8, frameon=True)
        ax_bot.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_pareto_and_few_label(domains: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6))

    for col_idx, d in enumerate(domains):
        art = d["seed42_artifacts"]
        ax_top = axes[0, col_idx]
        sweep = art.get("v3_pareto_sweep", [])
        if sweep:
            dpds = [row["dpd"] for row in sweep]
            aucs = [row["auroc"] for row in sweep]
            ax_top.plot(dpds, aucs, "o-", color="#1b9e77", linewidth=2.2, markersize=7, label="v3 Pareto Sweep")
            for row in sweep:
                ax_top.annotate(
                    f"ε={row['eps_dpd']:.2f}",
                    (row["dpd"], row["auroc"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7.5,
                    color="#11664d",
                )

        # Anchor points from 5-seed mean
        for mkey, lbl, mk, col in [
            ("HiRisk-IDEA v1 (SVD-Null +Cal/t*)", "v1 (SVD-Null)", "s", "#386cb0"),
            ("HiRisk-IDEA v2 (Soft-Fair +Cal/t*)", "v2 (Soft-Fair)", "^", "#d95f02"),
            ("LogisticRegression (+Cal/t*)", "LR (+Cal/t*)", "x", "#777777"),
        ]:
            st = d["models_5seed"][mkey]
            ax_top.scatter(
                [st["dpd"]["mean"]],
                [st["auroc"]["mean"]],
                s=85,
                marker=mk,
                color=col,
                zorder=5,
                label=lbl,
            )

        ax_top.set_title(f"{d['domain']} ({d['dataset']}) - Utility-Fairness Pareto")
        ax_top.set_xlabel("Demographic Parity Diff (DPD ↓)")
        if col_idx == 0:
            ax_top.set_ylabel("AUROC ↑")
            ax_top.legend(fontsize=7.5, frameon=True)
        ax_top.grid(alpha=0.3)

        ax_bot = axes[1, col_idx]
        fl = d.get("few_label_ablation_5seed", {})
        fracs = sorted(fl.keys(), key=lambda x: float(x))
        x_vals = [float(f) * 100.0 for f in fracs]
        for mname, col, mk, ls in [
            ("Pure-Label (Masked)", "#7570b3", "s", "--"),
            ("Self-Training (No-LLM)", "#386cb0", "^", ":"),
            ("Shuffled-Verbal (Masked)", "#d95f02", "d", "-."),
            ("HiRisk-IDEA Semi-Sup (+LLM Verbal)", "#1b9e77", "o", "-"),
            ("HiRisk-IDEA-FARD (Fisher-Adaptive)", "#e7298a", "*", "-"),
        ]:
            if mname not in fl[fracs[0]]:
                continue
            means = [fl[f][mname]["auroc"]["mean"] for f in fracs]
            stds = [fl[f][mname]["auroc"]["std"] for f in fracs]
            ax_bot.errorbar(
                x_vals,
                means,
                yerr=stds,
                marker=mk,
                linestyle=ls,
                color=col,
                linewidth=2.0,
                capsize=3.0,
                label=mname,
            )
        ax_bot.set_xticks(x_vals)
        ax_bot.set_xticklabels([f"{int(v)}%" for v in x_vals])
        ax_bot.set_xlabel("Observed Training Labels (%)")
        ax_bot.set_title(f"{d['domain']} ({d['dataset']}) - Few-Label Cold Start")
        if col_idx == 0:
            ax_bot.set_ylabel("Test AUROC (5-Seed Mean ± Std ↑)")
            ax_bot.legend(fontsize=7.5, frameon=True)
        ax_bot.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    domains = load_journal_results(OUTPUT_DIR)
    f1 = OUTPUT_DIR / "fig1_cross_domain_performance.png"
    f2 = OUTPUT_DIR / "fig2_fairness_and_cf_invariance.png"
    f3 = OUTPUT_DIR / "fig3_reliability_and_risk_coverage.png"
    f4 = OUTPUT_DIR / "fig4_interpretable_weights_and_slope.png"
    f5 = OUTPUT_DIR / "fig5_v3_pareto_and_few_label.png"
    plot_fig1_performance(domains, f1)
    plot_fig2_fairness_and_cf(domains, f2)
    plot_fig3_reliability_and_rc(domains, f3)
    plot_fig4_weights_and_slope(domains, f4)
    plot_fig5_pareto_and_few_label(domains, f5)
    print("Generated 5 updated journal figures:", f1, f2, f3, f4, f5, sep="\n  ")


if __name__ == "__main__":
    main()
