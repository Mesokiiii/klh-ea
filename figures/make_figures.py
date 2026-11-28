"""Generate paper figures 2-6 from evaluation JSON results."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.titlepad": 6.0,
    "axes.labelsize": 7.9,
    "axes.labelweight": "normal",
    "axes.labelcolor": "#1E252B",
    "axes.edgecolor": "#A0AAB4",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.color": "#5C6670",
    "ytick.color": "#5C6670",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "legend.fontsize": 7.2,
    "legend.frameon": False,
    "axes.grid": False,
    "axes.axisbelow": True,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#456B90"
C_SAGE = "#3D8563"
C_RUST = "#B56A3B"
C_GOLD = "#C29240"
C_PLUM = "#7A5B9E"
C_GRAY = "#8C96A0"
C_DARK = "#1E252B"
C_GRID = "#E2E6EB"
C_SHADE = "#EFEFF2"


def load_json(filename: str) -> dict:
    with (DATA_DIR / filename).open(encoding="utf-8") as f:
        return json.load(f)


r1 = load_json("klh_5090_results.json")
rb = load_json("klh_5090_boundaries.json")
r3 = load_json("klh_5090_round3_iclr.json")
r4 = load_json("klh_5090_round4_stress.json")
r5 = load_json("klh_5090_round5_boss.json")
r6a = load_json("klh_5090_round6_audit.json")
r6b = load_json("klh_5090_round6_audit2_hard.json")


def clean_ax(ax, grid_axis="y"):
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=C_GRID, linestyle="-", linewidth=0.55)
    ax.set_axisbelow(True)


def serif_ticks(ax, which="both"):
    if which in ("x", "both"):
        for t in ax.get_xticklabels():
            t.set_fontfamily("serif")
    if which in ("y", "both"):
        for t in ax.get_yticklabels():
            t.set_fontfamily("serif")


def make_fig2():
    """Figure 2: S3 diagnostics and group scaling."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.35), gridspec_kw={"width_ratios": [1.05, 1.05]})
    clean_ax(ax1, "y")
    clean_ax(ax2, "y")

    t31 = r3["test_3_1_s3_fair_baseline"]
    s0 = r4["stress_0_zhou_baselines_tau"]

    metrics = ["Clean", "R500", "Frz@0", "Aged", "Len 3x"]
    x = np.arange(len(metrics))
    w = 0.18

    m_base = [t31["Baseline_L2_AllPrefix"]["clean_ep"], t31["Baseline_L2_AllPrefix"]["r500_ep"],
              t31["Baseline_L2_AllPrefix"]["freeze_traj"]["0"], t31["Baseline_L2_AllPrefix"]["aged_ep"]["100"],
              t31["Baseline_L2_AllPrefix"]["len48"]]
    m_samp = [s0["Baseline_L2_SampledPrefix"]["r16_ep"], s0["Baseline_L2_SampledPrefix"]["r500_ep"],
              s0["Baseline_L2_SampledPrefix"]["frz0_at_tau_tr"], s0["Baseline_L2_SampledPrefix"]["aged_at_tau_0_4_100"]["100"],
              np.nan]
    m_rand = [s0["Baseline_L2_PonderLM_RandEx"]["r16_ep"], s0["Baseline_L2_PonderLM_RandEx"]["r500_ep"],
              s0["Baseline_L2_PonderLM_RandEx"]["frz0_at_tau_tr"], s0["Baseline_L2_PonderLM_RandEx"]["aged_at_tau_0_4_100"]["100"],
              np.nan]
    m_klh = [t31["KLH_EA_Sharp3_KopsOFF"]["clean_ep"], t31["KLH_EA_Sharp3_KopsOFF"]["r500_ep"],
             t31["KLH_EA_Sharp3_KopsOFF"]["freeze_traj"]["0"], t31["KLH_EA_Sharp3_KopsOFF"]["aged_ep"]["100"],
             t31["KLH_EA_Sharp3_KopsOFF"]["len48"]]

    ax1.bar(x - 1.5*w, m_base, w, label="all-prefix", color=C_RUST)
    ax1.bar(x[:4] - 0.5*w, m_samp[:4], w, label="sampled-prefix", color=C_GOLD)
    ax1.bar(x[:4] + 0.5*w, m_rand[:4], w, label="random exit", color=C_PLUM)
    ax1.bar(x + 1.5*w, m_klh, w, label="KLH-EA", color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=7.3)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 50, 100])
    serif_ticks(ax1, "y")
    ax1.set_ylabel("correct (%)")
    ax1.set_title("a  $S_3$ diagnostics", loc="left", pad=34)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.9,
               handlelength=1.1, columnspacing=1.0, handletextpad=0.45)

    # Panel b: paired R500 (filled) vs OOD-length (open) comparison
    tasks = ["$S_3$", "$S_4$", "$A_5$", "$S_5$", "Dyck-2"]
    xt = np.arange(len(tasks))

    s4 = r4["stress_1_groups_s4_a5"]["S4"]
    a5 = r4["stress_1_groups_s4_a5"]["A5"]
    s5 = r5["boss_2_s5_120states"]
    dy = r4["stress_2_dyck2_stack"]

    base_r500 = [t31["Baseline_L2_AllPrefix"]["r500_ep"], s4["S4_Baseline_L2_TF"]["r500_ep"],
                 a5["A5_Baseline_L2_TF"]["r500_ep"], s5["S5_Baseline_L2_TF_d256"]["r500_ep"],
                 dy["Dyck2_Baseline_L2_TF"]["r500_ep"]]
    klh_r500 = [t31["KLH_EA_Sharp3_KopsOFF"]["r500_ep"], s4["S4_KLH_Full"]["r500_ep"],
                a5["A5_KLH_Full"]["r500_ep"], s5["S5_KLH_Full_H4_m12"]["r500_ep"],
                dy["Dyck2_KLH_Full"]["r500_ep"]]
    base_len = [r4["stress_4_noise_3seeds"]["S3_Baseline_L2_TF"]["len64"][0],
                s4["S4_Baseline_L2_TF"]["len64"], a5["A5_Baseline_L2_TF"]["len64"],
                s5["S5_Baseline_L2_TF_d256"]["len64"], dy["Dyck2_Baseline_L2_TF"]["len48_ep"]]
    klh_len = [rb["exp2_mealy_boundaries"]["KLH_m8_SharpPow3_KopsOFF"]["len_ood"]["64"],
               s4["S4_KLH_Full"]["len64"], a5["A5_KLH_Full"]["len64"],
               s5["S5_KLH_Full_H4_m12"]["len64"], dy["Dyck2_KLH_Full"]["len48_ep"]]

    off = 0.14
    for i in range(len(tasks)):
        ax2.plot([xt[i] - off, xt[i] - off], [base_r500[i], klh_r500[i]], color="#CBD2D9", lw=1.1, zorder=1)
        ax2.plot([xt[i] + off, xt[i] + off], [base_len[i], klh_len[i]], color="#CBD2D9", lw=1.1, zorder=1)

    ax2.scatter(xt - off, klh_r500, s=26, color=C_BLUE, zorder=3, label="KLH-EA (R500)")
    ax2.scatter(xt - off, base_r500, s=26, color=C_RUST, zorder=3, label="Baseline (R500)")
    ax2.scatter(xt + off, klh_len, s=26, facecolors="white", edgecolors=C_BLUE, lw=1.25, zorder=3, label="KLH-EA (OOD len)")
    ax2.scatter(xt + off, base_len, s=26, facecolors="white", edgecolors=C_RUST, lw=1.25, zorder=3, label="Baseline (OOD len)")

    ax2.set_xticks(xt)
    ax2.set_xticklabels(tasks, fontsize=7.6)
    ax2.set_xlim(-0.55, 4.55)
    ax2.set_ylim(-5, 108)
    ax2.set_yticks([0, 50, 100])
    serif_ticks(ax2, "y")
    ax2.set_title("b  Group and stack scaling", loc="left", pad=34)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.7,
               handletextpad=0.35, columnspacing=0.8)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(OUT_DIR / "fig2_s3_and_groups.pdf")
    plt.close(fig)


def make_fig3():
    """Figure 3: Dual-stream control across length horizons."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(6.6, 2.05))
    for ax in (ax1, ax2, ax3):
        clean_ax(ax, "y")

    Hs = [8, 16, 32, 64]
    x_pos = np.arange(len(Hs))

    for ax in (ax1, ax2):
        ax.axvspan(-0.35, 0.35, color=C_SHADE, zorder=0)
        ax.axvline(0.35, color="#8C96A0", ls="--", lw=0.75, zorder=1)

    a1 = r6a["audit_1_dualstream_control_8x_ood"]
    b_ep = [a1["DualStream_Baseline_TF"]["len_ep"][str(h)] for h in Hs]
    b_tr = [a1["DualStream_Baseline_TF"]["len_tr"][str(h)] for h in Hs]
    k_tr = [a1["Hybrid_KLH_Full"]["len_tr"][str(h)] for h in Hs]
    kn_tr = [a1["Hybrid_KLH_NoMcW"]["len_tr"][str(h)] for h in Hs]

    mk_kw = dict(marker="o", ms=3.2, mec="white", mew=0.5)
    ax1.plot(x_pos, k_tr, color=C_BLUE, lw=1.8, **mk_kw, label="Hybrid-KLH (traj)")
    ax1.plot(x_pos, kn_tr, color=C_SAGE, lw=1.35, ls="--", marker="o", ms=2.6, label="Hybrid-KLH NoMcW (traj)")
    ax1.plot(x_pos, b_ep, color=C_GOLD, lw=1.45, ls=":", **mk_kw, label="DualStream TF (ep)")
    ax1.plot(x_pos, b_tr, color=C_RUST, lw=1.75, **mk_kw, label="DualStream TF (traj)")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["8", "16", "32", "64"])
    serif_ticks(ax1, "both")
    ax1.set_xlim(-0.35, 3.25)
    ax1.set_ylim(-5, 108)
    ax1.set_yticks([0, 50, 100])
    ax1.set_ylabel("correct (%)")
    ax1.set_xlabel("horizon $H$")
    ax1.set_title("a  8-row table", loc="left", pad=8)

    a2 = r6b["audit_2b_hard_table_q8_s4_8x_ood"]
    b2_ep = [a2["DualStream_Baseline_TF"]["len_ep"][str(h)] for h in Hs]
    b2_tr = [a2["DualStream_Baseline_TF"]["len_tr"][str(h)] for h in Hs]
    k2_tr = [a2["Hybrid_KLH_Full"]["len_tr"][str(h)] for h in Hs]
    kn2_tr = [a2["Hybrid_KLH_NoMcW"]["len_tr"][str(h)] for h in Hs]

    ax2.plot(x_pos, k2_tr, color=C_BLUE, lw=1.8, **mk_kw)
    ax2.plot(x_pos, kn2_tr, color=C_SAGE, lw=1.35, ls="--", marker="o", ms=2.6)
    ax2.plot(x_pos, b2_ep, color=C_GOLD, lw=1.45, ls=":", **mk_kw)
    ax2.plot(x_pos, b2_tr, color=C_RUST, lw=1.75, **mk_kw)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["8", "16", "32", "64"])
    serif_ticks(ax2, "both")
    ax2.set_xlim(-0.35, 3.25)
    ax2.set_ylim(-5, 108)
    ax2.set_yticks([0, 50, 100])
    ax2.set_yticklabels([])
    ax2.set_xlabel("horizon $H$")
    ax2.set_title("b  32-row table", loc="left", pad=8)

    stages = ["$H\\leq 1$", "$H\\leq 2$", "$H\\leq 4$", "$H\\leq 8$"]
    xs = np.arange(len(stages))
    ax3.axvspan(-0.3, 1.35, color=C_SHADE, zorder=0)
    ax3.axvline(1.35, color="#8C96A0", ls="--", lw=0.75, zorder=1)
    ax3.plot(xs, [0.0, 99.6, 99.2, 100.0], color=C_BLUE, lw=1.8, **mk_kw)
    ax3.plot(xs, [0.0, 100.0, 100.0, 100.0], color=C_SAGE, lw=1.35, ls="--", marker="o", ms=2.6)
    ax3.plot(xs, [0.0, 0.0, 0.0, 0.0], color=C_RUST, lw=1.75, **mk_kw)

    ax3.set_xticks(xs)
    ax3.set_xticklabels(stages, fontsize=7.4)
    ax3.set_xlim(-0.3, 3.25)
    ax3.set_ylim(-5, 108)
    ax3.set_yticks([0, 50, 100])
    ax3.set_yticklabels([])
    ax3.set_xlabel("training stage")
    ax3.set_title("c  Zero-shot $H=8$", loc="left", pad=8)

    h1 = mlines.Line2D([], [], color=C_BLUE, lw=1.8, label="Hybrid-KLH (traj)")
    h2 = mlines.Line2D([], [], color=C_SAGE, lw=1.4, ls="--", label="Hybrid-KLH NoMcW (traj)")
    h3 = mlines.Line2D([], [], color=C_GOLD, lw=1.5, ls=":", label="DualStream TF (ep)")
    h4 = mlines.Line2D([], [], color=C_RUST, lw=1.8, label="DualStream TF (traj)")
    fig.legend(handles=[h1, h2, h3, h4], loc="upper center", bbox_to_anchor=(0.51, 1.07),
               ncol=4, fontsize=6.9, frameon=False, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT_DIR / "fig3_dualstream_8x_ood.pdf")
    plt.close(fig)


def make_fig4():
    """Figure 4: Operator ablations and McWeeny purification regimes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.25), gridspec_kw={"width_ratios": [0.95, 1.18]})
    clean_ax(ax1, "x")
    clean_ax(ax2, "x")
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)

    b1 = r1["bench1_mealy"]
    labels = ["Full KLH", "No McWeeny", "Sigmoid", "No Max-Min", "Baseline NoPE"]
    vals = [b1["KLH-EA (Full)"]["clean16"], b1["KLH-EA (no McWeeny)"]["clean16"],
            b1["KLH-EA (Sigmoid no Resolv)"]["clean16"], b1["KLH-EA (no Max-Min)"]["clean16"],
            b1["Baseline Looped-TF (NoPE)"]["clean16"]]
    colors = [C_BLUE, C_SAGE, C_GOLD, C_RUST, C_GRAY]
    y = np.arange(len(labels))
    ax1.barh(y, vals, height=0.50, color=colors)
    ax1.invert_yaxis()
    for yi, v in zip(y, vals):
        ax1.text(65, yi, f"{v:.1f}", va="center", ha="right", fontsize=7.2, color=C_DARK, fontfamily="serif")
    ax1.set_xlim(0, 67)
    ax1.set_xticks([0, 25, 50])
    serif_ticks(ax1, "x")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.4, color=C_DARK)
    ax1.set_xlabel("correct (%)")
    ax1.set_title("a  Operator ablations ($S_3$)", loc="left", pad=8)

    s4 = r4["stress_1_groups_s4_a5"]["S4"]
    a5 = r4["stress_1_groups_s4_a5"]["A5"]
    dy = r4["stress_2_dyck2_stack"]
    gr = r4["stress_3_cyclic_graphs"]
    mz = rb["exp3_maze_boundaries"]
    h2 = r6b["audit_2b_hard_table_q8_s4_8x_ood"]

    regime_tasks = [
        "$S_4$ (traj)", "$A_5$ (traj)", "Dyck-2 (traj)", "Cyclic graph",
        "Hybrid 32-row", "Maze $15{\\times}15$", "Maze R500"
    ]
    full_v = [s4["S4_KLH_Full"]["r16_tr"], a5["A5_KLH_Full"]["r16_tr"], dy["Dyck2_KLH_Full"]["r24_tr"],
              gr["Graph_KLH_FullMcW"]["r500_graph"], h2["Hybrid_KLH_Full"]["len_tr"]["64"],
              mz["KLH_Maze_FullMcW"]["size15x15_ood"][0], mz["KLH_Maze_FullMcW"]["r500"][0]]
    nomc_v = [s4["S4_KLH_NoMcWeeny"]["r16_tr"], a5["A5_KLH_NoMcWeeny"]["r16_tr"], dy["Dyck2_KLH_NoMcWeeny"]["r24_tr"],
              gr["Graph_KLH_NoMcW_Lowner"]["r500_graph"], h2["Hybrid_KLH_NoMcW"]["len_tr"]["64"],
              mz["KLH_Maze_NoMcW"]["size15x15_ood"][0], mz["KLH_Maze_NoMcW"]["r500"][0]]
    deltas = [f - n for f, n in zip(full_v, nomc_v)]
    yr = np.arange(len(regime_tasks))
    dcols = [C_BLUE if d > 5 else (C_GRAY if abs(d) <= 5 else C_RUST) for d in deltas]
    ax2.barh(yr, deltas, height=0.52, color=dcols)
    ax2.axvline(0, color="#6E7882", lw=0.75)
    ax2.invert_yaxis()
    for yi, d in zip(yr, deltas):
        sign = "+" if d > 0 else ""
        ax2.text(124, yi, f"{sign}{d:.1f}", va="center", ha="right", fontsize=7.0, color=C_DARK, fontfamily="serif")

    ax2.set_xlim(-35, 128)
    ax2.set_xticks([-25, 0, 50, 100])
    serif_ticks(ax2, "x")
    ax2.set_yticks(yr)
    ax2.set_yticklabels(regime_tasks, fontsize=7.2, color=C_DARK)
    ax2.set_xlabel("$\\Delta$ accuracy: McWeeny $-$ none (pp)")
    ax2.set_title("b  McWeeny purification regimes", loc="left", pad=8)

    fig.tight_layout(w_pad=1.3)
    fig.savefig(OUT_DIR / "fig4_mcweeny_regimes_and_ablations.pdf")
    plt.close(fig)


def make_fig5():
    """Figure 5: Warmup/capacity curves and per-seed noise trajectories."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.25))
    clean_ax(ax1, "y")
    clean_ax(ax2, "y")

    steps_orig = [200, 500, 700, 900, 1200]
    orig_h1 = [5.9, 6.6, 4.7, 8.2, 7.4]
    steps_warm = [200, 500, 700, 1000, 1200, 1500, 1700, 2000]
    m8_h2 = [17.2, 12.9, 10.2, 9.8, 86.3, 93.4, 93.4, 93.4]
    m10_h2 = [19.5, 20.3, 19.9, 20.3, 99.6, 100.0, 100.0, 100.0]

    ax1.axvspan(150, 1000, color=C_SHADE, zorder=0)
    ax1.axvline(1000, color="#8C96A0", ls="--", lw=0.75, zorder=1)

    mk = dict(marker="o", ms=2.8, mec="white", mew=0.45)
    ax1.plot(steps_warm, m10_h2, color=C_BLUE, lw=1.8, **mk, label="warmup, $m=10$")
    ax1.plot(steps_warm, m8_h2, color=C_SAGE, lw=1.55, ls="--", marker="o", ms=2.5, label="warmup, $m=8$")
    ax1.plot(steps_orig, orig_h1, color=C_RUST, lw=1.65, **mk, label="no warmup")

    ax1.set_xlim(150, 2060)
    ax1.set_xticks([500, 1000, 1500, 2000])
    ax1.set_ylim(-4, 108)
    ax1.set_yticks([0, 50, 100])
    serif_ticks(ax1, "both")
    ax1.set_xlabel("training step")
    ax1.set_ylabel("correct (%)")
    ax1.set_title("a  Warmup and capacity", loc="left", pad=22)
    lh1 = [
        mlines.Line2D([], [], color=C_BLUE, lw=1.8, label="warmup, $m=10$"),
        mlines.Line2D([], [], color=C_SAGE, lw=1.55, ls="--", label="warmup, $m=8$"),
        mlines.Line2D([], [], color=C_RUST, lw=1.65, label="no warmup"),
    ]
    ax1.legend(handles=lh1, loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=3, fontsize=6.7,
               handlelength=1.3, columnspacing=0.8, handletextpad=0.4)

    # Faint per-seed trajectories and bold mean curve
    s4n = r4["stress_4_noise_3seeds"]
    sigmas = np.array([0.0, 0.05, 0.1, 0.2, 0.35, 0.5])
    s_keys = ["0.0", "0.05", "0.1", "0.2", "0.35", "0.5"]

    for key, label, col in [
        ("S3_Baseline_L2_TF", "Baseline TF", C_RUST),
        ("S3_KLH_FullMcW", "KLH-EA Full", C_BLUE),
        ("S3_KLH_NoMcW", "KLH-EA NoMcW", C_SAGE),
    ]:
        for s_rec in s4n[key]["seeds"]:
            ys = [s_rec["noise"][k] for k in s_keys]
            ax2.plot(sigmas, ys, color=col, lw=0.65, alpha=0.32, zorder=2)
        means = np.array([s4n[key]["noise_mean"][k][0] for k in s_keys])
        ax2.plot(sigmas, means, color=col, lw=1.85, zorder=3, label=label)

    ax2.set_xlim(-0.015, 0.515)
    ax2.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax2.set_ylim(-4, 108)
    ax2.set_yticks([0, 50, 100])
    serif_ticks(ax2, "both")
    ax2.set_xlabel("additive noise $\\sigma$")
    ax2.set_ylabel("correct (%)")
    ax2.set_title("b  State noise ($S_3$, 3 seeds)", loc="left", pad=22)
    ax2.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=3, fontsize=6.7,
               handlelength=1.3, columnspacing=0.8, handletextpad=0.4)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(OUT_DIR / "fig5_warmup_capacity_noise.pdf")
    plt.close(fig)


def make_fig6():
    """Figure 6: Dense vs chunked memory and forward latency."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 2.05))
    clean_ax(ax1, "y")
    clean_ax(ax2, "y")

    p = rb["exp4_chunked_profiling"]
    Ns = [32, 64, 128, 256, 512]
    x = np.arange(len(Ns))
    w = 0.32

    dense_mb = [p[str(n)]["dense_mb"] if p[str(n)]["dense_mb"] > 0 else np.nan for n in Ns]
    chunk_mb = [p[str(n)]["chunk32_mb"] for n in Ns]
    dense_ms = [p[str(n)]["dense_ms"] if p[str(n)]["dense_ms"] > 0 else np.nan for n in Ns]
    chunk_ms = [p[str(n)]["chunk32_ms"] for n in Ns]

    ax1.bar(x[:4] - w/2, dense_mb[:4], w, label="Dense", color=C_RUST)
    ax1.bar(x + w/2, chunk_mb, w, label="Chunk-32", color=C_BLUE)
    ax1.text(4 - w/2 - 0.04, 28, "OOM", ha="center", va="bottom", fontsize=6.0, color="#7B8794")

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in Ns])
    ax1.set_ylim(0, 1220)
    ax1.set_yticks([0, 500, 1000])
    serif_ticks(ax1, "both")
    ax1.set_xlabel("sequence length $N$")
    ax1.set_ylabel("peak VRAM (MB)")
    ax1.set_title("a  Peak memory", loc="left", pad=20)
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=2, fontsize=7.0,
               handlelength=1.1, columnspacing=1.0)

    mk = dict(marker="o", ms=3.4, mec="white", mew=0.5)
    ax2.plot(x[:4], dense_ms[:4], color=C_RUST, lw=1.75, **mk)
    ax2.plot(x, chunk_ms, color=C_BLUE, lw=1.8, **mk)

    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in Ns])
    ax2.set_ylim(-0.4, 12.0)
    ax2.set_yticks([0, 5, 10])
    serif_ticks(ax2, "both")
    ax2.set_xlabel("sequence length $N$")
    ax2.set_ylabel("latency (ms)")
    ax2.set_title("b  Forward latency", loc="left", pad=20)
    lh2 = [
        mlines.Line2D([], [], color=C_RUST, lw=1.75, label="Dense"),
        mlines.Line2D([], [], color=C_BLUE, lw=1.8, label="Chunk-32"),
    ]
    ax2.legend(handles=lh2, loc="lower left", bbox_to_anchor=(-0.02, 1.02), ncol=2, fontsize=7.0,
               handlelength=1.4, columnspacing=1.0)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(OUT_DIR / "fig6_chunked_profiling.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    for p in sorted(OUT_DIR.iterdir(), key=lambda path: path.name):
        if p.is_file():
            print(f"Figure {p.name:42s} ({p.stat().st_size:7d} B)")
