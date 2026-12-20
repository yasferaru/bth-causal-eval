"""Role: draws every paper figure from the summary rows written by `run` (`fig1`-`fig4`, plus `fig1b` / `fig2b`
for the three-policy study). Vector PDFs exactly 3.3 in wide (single column), 7-8 pt fonts, grayscale-safe (marker
shape, fill and line style carry identity, never colour alone), TrueType fonts embedded. Every figure carries the
line "Illustrative simulation, not patient data"."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

W = 3.3
RC = {
    "font.size": 8, "axes.titlesize": 7, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.constrained_layout.use": True, "savefig.bbox": None,
}
NOTE = "Illustrative simulation, not patient data"
YLAB = "effect of assistance on\nnext-block voluntary effort"
STYLE = {   # estimator -> (marker, face, edge, label)
    "WCLS (MRT logs)": ("o", "black", "black", "WCLS on MRT logs"),
    "naive OLS (adaptive logs)": ("s", "white", "black", "naive OLS on adaptive logs"),
    "naive OLS + observed state (adaptive logs)": ("^", "0.65", "0.3", "naive OLS + observed state"),
}


def _sel(summary, estimator, estimand):
    return sorted((r for r in summary if r["estimator"] == estimator and r["estimand"] == estimand),
                  key=lambda r: r["N"])


def _note(ax, extra=""):
    ax.set_title(NOTE + extra, loc="left", fontsize=6, color="0.35")


def _save(fig, out: Path):
    fig.set_size_inches(W, fig.get_size_inches()[1])
    fig.savefig(out)
    plt.close(fig)


def fig1_naive_vs_wcls(summary: list[dict], out: Path) -> None:
    """Figure from the summary rows, written to `out` as PDF."""
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(W, 2.6))
        ests = list(STYLE)
        Ns = sorted({r["N"] for r in _sel(summary, ests[1], "marginal/effect")})   # N with every estimator
        offs = np.linspace(-0.2, 0.2, len(ests))
        for k, e in enumerate(ests):
            rows = [r for r in _sel(summary, e, "marginal/effect") if r["N"] in Ns]
            m, fc, ec, lab = STYLE[e]
            x = np.arange(len(rows)) + offs[k]
            y = np.array([r["mean_est"] for r in rows])
            lo = np.array([r["q025"] for r in rows])
            hi = np.array([r["q975"] for r in rows])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=m, mfc=fc, mec=ec, ecolor=ec, ms=4.5, capsize=2,
                        elinewidth=0.8, label=lab)
        truth = _sel(summary, ests[0], "marginal/effect")[0]["truth"]
        ax.axhline(truth, color="black", ls="--", lw=0.8, label="true proximal effect", zorder=0)
        ax.axhline(0, color="0.8", lw=0.5, zorder=0)
        ax.set_xticks(np.arange(len(Ns)), [str(n) for n in Ns])
        ax.set_xlabel("participants N")
        ax.set_ylabel(YLAB)
        _note(ax, " (bars: 2.5-97.5%)")
        fig.legend(loc="outside lower center", ncol=2, handlelength=1.4, columnspacing=1.0)
        _save(fig, out)


def fig2_power(summary: list[dict], out: Path) -> None:
    """Figure from the summary rows, written to `out` as PDF."""
    lines = [("marginal/effect", "-", "o", "marginal effect (all participants)"),
             ("stratum/effect_FMA>=30", "--", "s", "FMA-UE $\\geq$ 30 stratum"),
             ("stratum/effect_FMA<30", ":", "^", "FMA-UE < 30 stratum")]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(W, 2.4))
        for key, ls, m, lab in lines:
            rows = _sel(summary, "WCLS (MRT logs)", key)
            ax.plot([r["N"] for r in rows], [r["power"] for r in rows], ls=ls, marker=m, color="black",
                    mfc="white", ms=4, label=lab)
        ax.axhline(0.8, color="0.6", lw=0.6, zorder=0)
        ax.text(0.99, 0.805, "0.8", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6,
                color="0.4")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("participants N")
        ax.set_xticks(sorted({r["N"] for r in summary if r["estimand"] == "marginal/effect"
                              and r["estimator"].startswith("WCLS")}))
        ax.set_ylabel("power (WCLS)")
        _note(ax, " (two-sided, $\\alpha$ = 0.05)")
        fig.legend(loc="outside lower center", ncol=1, handlelength=2.4)
        _save(fig, out)


def fig3_moderation(summary: list[dict], out: Path) -> None:
    """Figure from the summary rows, written to `out` as PDF."""
    keys = [("stratum/effect_FMA>=30", "FMA-UE $\\geq$ 30"), ("stratum/effect_FMA<30", "FMA-UE < 30")]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(W, 2.5))
        Ns = [n for n in sorted({r["N"] for r in summary if r["estimand"] == keys[0][0]
                                 and r["estimator"].startswith("WCLS")}) if n <= 40]
        shades = {10: "0.7", 20: "0.4", 40: "0.0"}
        marks = {10: "o", 20: "s", 40: "D"}
        offs = np.linspace(-0.2, 0.2, len(Ns))
        for s_idx, (key, _) in enumerate(keys):
            rows = {r["N"]: r for r in _sel(summary, "WCLS (MRT logs)", key)}
            for k, n in enumerate(Ns):
                r = rows[n]
                ax.errorbar([s_idx + offs[k]], [r["mean_est"]],
                            yerr=[[r["mean_est"] - r["q025"]], [r["q975"] - r["mean_est"]]],
                            fmt=marks.get(n, "o"), color=shades.get(n, "0.2"), ms=4, capsize=2, elinewidth=0.8,
                            label=f"WCLS, N = {n}" if s_idx == 0 else None)
            truth = rows[Ns[0]]["truth"]
            ax.plot([s_idx - 0.32, s_idx + 0.32], [truth, truth], color="black", ls="--", lw=1.0,
                    label="true effect" if s_idx == 0 else None, zorder=0)
        ax.axhline(0, color="0.8", lw=0.5, zorder=0)
        ax.set_xticks([0, 1], [lab for _, lab in keys])
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylabel(YLAB)
        _note(ax, " (bars: 2.5-97.5%)")
        fig.legend(loc="outside lower center", ncol=2, handlelength=1.6, columnspacing=1.2, fontsize=6.5)
        _save(fig, out)


def fig4_trajectories(traj: dict, out: Path) -> None:
    """traj[policy] = {"p0": (S,), "p1": (S,)} = mean expected unassisted / assisted probe performance."""
    titles = {"adaptive": "(a) adaptive policy (state-contingent)",
              "fixed_dose_matched": "(b) fixed policy, dose-matched"}
    ref = traj["fixed"]["p0"]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True, sharey=True)
        for ax, pol in zip(axes, ("adaptive", "fixed_dose_matched"), strict=False):
            d = traj[pol]
            s = np.arange(1, len(d["p0"]) + 1)
            ax.plot(s, d["p1"], color="black", ls="-", label="assisted probe")
            ax.plot(s, d["p0"], color="black", ls="--", label="unassisted probe")
            ax.plot(s, ref, color="0.55", ls=":", lw=1.4, label="unassisted, if never given extra help")
            ax.set_title(titles[pol], loc="left", fontsize=7)
            ax.set_ylabel("probe performance")
        axes[1].set_xlabel("session (3 per week, 6 weeks)")
        axes[1].set_xticks([1, 6, 12, 18])
        fig.suptitle(NOTE, x=0.02, ha="left", fontsize=6, color="0.35")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="outside lower center", ncol=2, handlelength=2.2, fontsize=6.5)
        _save(fig, out)


# ---------------------------------------------------------------- three-policy MRT

THREE_TITLES = {"adaptive_vs_fixed": "(a) adaptive vs fixed", "reversed_vs_fixed": "(b) reversed vs fixed"}
STYLE3 = {
    "WCLS (MRT logs)": ("o", "black", "black", "WCLS on MRT logs"),
    "naive OLS (observational logs)": ("s", "white", "black", "naive OLS on observational logs"),
    "naive OLS + observed state (observational logs)": ("^", "0.65", "0.3", "naive OLS + observed state"),
}


def fig1b_three(summary: list[dict], out: Path) -> None:
    """Figure from the summary rows, written to `out` as PDF."""
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 1, figsize=(W, 4.0))
        Ns = sorted({r["N"] for r in summary if r["estimator"].startswith("WCLS")
                     and r["estimand"] == "adaptive_vs_fixed/marginal/effect"})
        for ax, c in zip(axes, THREE_TITLES, strict=False):
            key = f"{c}/marginal/effect"
            ests = [e for e in STYLE3 if _sel(summary, e, key)]
            offs = np.linspace(-0.2, 0.2, len(ests)) if len(ests) > 1 else [0.0]
            for k, e in enumerate(ests):
                rows = [r for r in _sel(summary, e, key) if r["N"] in Ns]
                m, fc, ec, lab = STYLE3[e]
                x = np.array([Ns.index(r["N"]) for r in rows]) + offs[k]
                y = np.array([r["mean_est"] for r in rows])
                lo = np.array([r["q025"] for r in rows])
                hi = np.array([r["q975"] for r in rows])
                ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=m, mfc=fc, mec=ec, ecolor=ec, ms=4, capsize=2,
                            elinewidth=0.8, label=lab if c == "adaptive_vs_fixed" else None)
            truth = _sel(summary, "WCLS (MRT logs)", key)[0]["truth"]
            ax.axhline(truth, color="black", ls="--", lw=0.8, zorder=0,
                       label="true proximal effect" if c == "adaptive_vs_fixed" else None)
            ax.axhline(0, color="0.8", lw=0.5, zorder=0)
            ax.set_xticks(np.arange(len(Ns)), [str(n) for n in Ns])
            ax.set_title(THREE_TITLES[c], loc="left", fontsize=7)
            ax.set_ylabel("effect on next-block\nvoluntary effort", fontsize=7)
        axes[1].set_xlabel("participants N")
        fig.suptitle(NOTE + " (bars: 2.5-97.5%)", x=0.02, ha="left", fontsize=6, color="0.35")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="outside lower center", ncol=2, handlelength=1.4, columnspacing=1.0, fontsize=6.5)
        _save(fig, out)


def fig2b_three(summary: list[dict], out: Path) -> None:
    """Figure from the summary rows, written to `out` as PDF."""
    lines = [("marginal/effect", "-", "o", "overall"), ("stratum/effect_FMA>=30", "--", "s", "FMA-UE $\\geq$ 30"),
             ("stratum/effect_FMA<30", ":", "^", "FMA-UE < 30")]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 1, figsize=(W, 3.9), sharex=True)
        for ax, c in zip(axes, THREE_TITLES, strict=False):
            for key, ls, m, lab in lines:
                rows = _sel(summary, "WCLS (MRT logs)", f"{c}/{key}")
                ax.plot([r["N"] for r in rows], [r["power"] for r in rows], ls=ls, marker=m, color="black",
                        mfc="white", ms=4, label=lab if c == "adaptive_vs_fixed" else None)
            ax.axhline(0.8, color="0.6", lw=0.6, zorder=0)
            ax.text(0.99, 0.805, "0.8", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=6,
                    color="0.4")
            ax.set_ylim(0, 1.02)
            ax.set_ylabel("power (WCLS)")
            ax.set_title(THREE_TITLES[c], loc="left", fontsize=7)
        Ns = sorted({r["N"] for r in summary if r["estimator"].startswith("WCLS")})
        axes[1].set_xticks(Ns)
        axes[1].set_xlabel("participants N")
        fig.suptitle(NOTE + " (two-sided, $\\alpha$ = 0.05)", x=0.02, ha="left", fontsize=6, color="0.35")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="outside lower center", ncol=3, handlelength=2.2, fontsize=6.5)
        _save(fig, out)
