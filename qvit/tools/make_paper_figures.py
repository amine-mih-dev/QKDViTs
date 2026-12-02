"""Result figures of the QViT manuscript (PDF, for paper_results/figs/).

    python tools/make_paper_figures.py --colab data/colab_summary.json --runs ../qvit_work_day ../qvit_work_pt --out paper_results

Figures
  fig_kd_effect     per-seed accuracy change of KD vs CE for each student and teacher (GPU run)
  fig_int8_effect   per-seed accuracy change of INT8 vs FP32 for every compact model (GPU run)
  fig_acc_latency   INT8 accuracy vs single-thread INT8 CPU latency (GPU run, host CPU)
  fig_curves        learning curves of the from-scratch S2_Small vs pretrained DeiT-Ti (CPU run, Taiwan)
"""
import os, json, argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SEEDS = ["42", "123", "2024"]
DS = [("tw", "Taiwan"), ("zp", "ZPDD"), ("pv", "PlantVillage")]
B = "baseline_"
# categorical slots (fixed order) of the validated reference palette
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#d9d8d2"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6); ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------- KD effect
def fig_kd(J, out):
    teachers = [("resnet101", "ResNet-101", C1, "o"), ("vgg19", "VGG-19", C2, "s"), ("alexnet", "AlexNet", C3, "D")]
    students = [("deit_tiny_distilled", "DeiT-Ti†"), ("deit_small_distilled", "DeiT-S†")]
    rows = [(st, sl, t, tl, c, m) for st, sl in students for t, tl, c, m in teachers]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, (ds, dname) in zip(axes, DS):
        for i, (st, sl, t, tl, c, m) in enumerate(rows):
            y = len(rows) - 1 - i
            r = J["C"][ds][f"{B}{st}/kd_scratch_{t} vs {B}{st}/ce"]
            d = [r[s][0] for s in SEEDS]; p = [r[s][4] for s in SEEDS]
            jit = np.array([-0.17, 0, 0.17])
            for dd, pp, jj in zip(d, p, jit):
                ax.scatter(dd, y + jj, s=22, marker=m, facecolor=c if pp < 0.05 else "white", edgecolor=c,
                           linewidth=1.1, zorder=3)
            ax.plot([np.mean(d)] * 2, [y - 0.32, y + 0.32], color=INK, linewidth=1.6, zorder=4)
        ax.axvline(0, color=INK2, linewidth=0.8, zorder=1)
        ax.axhline(2.5, color=GRID, linewidth=0.8)
        ax.set_title(dname); ax.set_xlabel("$\\Delta$Acc, KD $-$ CE (points)")
        grid(ax)
        lim = max(abs(v) for v in ax.get_xlim()); ax.set_xlim(-lim, lim)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{sl} ← {tl}" for st, sl, t, tl, c, m in rows][::-1])
    h = [Line2D([], [], marker="o", linestyle="", markerfacecolor=INK2, markeredgecolor=INK2, label="seed, $p<0.05$"),
         Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK2, label="seed, n.s."),
         Line2D([], [], color=INK, linewidth=1.6, label="mean of 3 seeds")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "fig_kd_effect.pdf")); plt.close(fig)


# ------------------------------------------------------------------------------------------- INT8 effect
MODELS = [("deit_tiny_distilled/ce", "DeiT-Ti† CE", "vit"), ("deit_tiny_distilled/kd_scratch_resnet101", "DeiT-Ti† KD", "vit"),
          ("deit_small_distilled/ce", "DeiT-S† CE", "vit"), ("deit_small_distilled/kd_scratch_resnet101", "DeiT-S† KD", "vit"),
          ("deit_tiny/ce", "DeiT-Ti", "vit"), ("deit_small/ce", "DeiT-S", "vit"), ("mobilevit_xs/ce", "MobileViT-XS", "vit"),
          ("tinyvit_5m/ce", "TinyViT-5M", "vit"), ("mobilenetv3_large/ce", "MobileNetV3-L", "cnn"),
          ("efficientnet_lite0/ce", "EfficientNet-Lite0", "cnn"), ("shufflenetv2/ce", "ShuffleNetV2", "cnn")]


def fig_int8(J, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
    XL = (-3.2, 3.2)
    for ax, (ds, dname) in zip(axes, DS):
        for i, (cfg, lab, kind) in enumerate(MODELS):
            y = len(MODELS) - 1 - i
            q = J["Q"][ds][B + cfg]
            d = [q[s][0] for s in SEEDS]; p = [q[s][4] for s in SEEDS]
            c = C1 if kind == "vit" else C2
            off = [v for v in d if v < XL[0]]
            for dd, pp, jj in zip(d, p, (-0.17, 0, 0.17)):
                x = max(dd, XL[0] + 0.15)
                ax.scatter(x, y + jj, s=18, marker="o" if kind == "vit" else "s", facecolor=c if pp < 0.05 else "white",
                           edgecolor=c, linewidth=1.0, zorder=3, clip_on=False)
            if off:
                ax.annotate(f"{max(off):.0f} to {min(off):.0f} ←", xy=(XL[0] + 0.45, y), va="center", ha="left",
                            fontsize=6.8, color=INK)
        ax.axvline(0, color=INK2, linewidth=0.8, zorder=1)
        ax.axhline(2.5, color=GRID, linewidth=0.8)
        ax.set_xlim(*XL); ax.set_title(dname); ax.set_xlabel("$\\Delta$Acc, INT8 $-$ FP32 (points)"); grid(ax)
    axes[0].set_yticks(range(len(MODELS))); axes[0].set_yticklabels([m[1] for m in MODELS][::-1])
    h = [Line2D([], [], marker="o", linestyle="", markerfacecolor=C1, markeredgecolor=C1, label="transformer"),
         Line2D([], [], marker="s", linestyle="", markerfacecolor=C2, markeredgecolor=C2, label="CNN"),
         Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=INK2, label="seed, n.s. (filled: $p<0.05$)")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "fig_int8_effect.pdf")); plt.close(fig)


# ------------------------------------------------------------------------------------------- accuracy vs latency
PTS = [("deit_tiny_distilled", B + "deit_tiny_distilled/ce", "DeiT-Ti†", "vit"),
       ("deit_small_distilled", B + "deit_small_distilled/ce", "DeiT-S†", "vit"),
       ("deit_tiny", B + "deit_tiny/ce", "DeiT-Ti", "vit"), ("deit_small", B + "deit_small/ce", "DeiT-S", "vit"),
       ("tinyvit_5m", B + "tinyvit_5m/ce", "TinyViT-5M", "vit"), ("mobilevit_xs", B + "mobilevit_xs/ce", "MobileViT-XS", "vit"),
       ("mobilenetv3_large", B + "mobilenetv3_large/ce", "MobileNetV3-L", "cnn"),
       ("efficientnet_lite0", B + "efficientnet_lite0/ce", "EffNet-Lite0", "cnn"),
       ("shufflenetv2", B + "shufflenetv2/ce", "ShuffleNetV2", "cnn"),
       ("resnet101", "teacher_resnet101/ce", "ResNet-101", "teacher"), ("vgg19", "teacher_vgg19/ce", "VGG-19", "teacher"),
       ("alexnet", "teacher_alexnet/ce", "AlexNet", "teacher")]
T_ = "†"
OFFS = {("tw", "MobileNetV3-L"): (-6, 9, "right"), ("tw", "DeiT-Ti" + T_): (6, 6, "left"), ("tw", "DeiT-Ti"): (6, -7, "left"),
        ("tw", "DeiT-S"): (-6, 8, "right"), ("tw", "DeiT-S" + T_): (6, -7, "left"), ("tw", "AlexNet"): (-6, -7, "right"),
        ("tw", "EffNet-Lite0"): (5, 7, "left"), ("tw", "ShuffleNetV2"): (5, -8, "left"), ("tw", "ResNet-101"): (6, 6, "left"),
        ("tw", "VGG-19"): (-6, 8, "right"),
        ("zp", "DeiT-Ti"): (6, 6, "left"), ("zp", "DeiT-Ti" + T_): (6, -7, "left"), ("zp", "DeiT-S" + T_): (6, 6, "left"),
        ("zp", "DeiT-S"): (6, -7, "left"), ("zp", "ShuffleNetV2"): (5, 7, "left"), ("zp", "MobileNetV3-L"): (6, 3, "left"),
        ("zp", "AlexNet"): (-6, -6, "right"), ("zp", "EffNet-Lite0"): (6, -6, "left"), ("zp", "ResNet-101"): (6, 6, "left"),
        ("zp", "VGG-19"): (-6, 8, "right")}
STY = {"vit": (C1, "o", "pretrained compact transformer"), "cnn": (C2, "s", "pretrained compact CNN"),
       "teacher": ("#8a8984", "^", "CNN teacher (1 seed)")}


def fig_acc_lat(J, out):
    lat = {(x["name"], x["fmt"]): x["lat_ms_per_img_median"] for x in J["bench_cpu"] if x["bs"] == 1 and x["threads"] == 1}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, (ds, dname) in zip(axes, DS[:2]):
        for name, cfg, lab, kind in PTS:
            q = J["S"][ds][cfg]["int8"]
            a = [q[s]["acc"] for s in SEEDS if s in q]
            if not a or (name, "int8") not in lat:
                continue
            c, m, _ = STY[kind]
            x = lat[(name, "int8")]
            ax.errorbar(x, np.mean(a), yerr=np.std(a, ddof=1) if len(a) > 1 else None, fmt=m, color=c, markersize=5,
                        markeredgecolor="white", markeredgewidth=0.6, elinewidth=0.9, capsize=0, zorder=3)
            dx, dy, ha = OFFS.get((ds, lab), (6, 0, "left"))
            ax.annotate(lab, (x, np.mean(a)), xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.6, color=INK, va="center", ha=ha)
        ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100, 200, 400]); ax.set_xticklabels(["10", "20", "50", "100", "200", "400"])
        ax.set_xlabel("INT8 latency, 1 thread, batch 1 (ms, log scale)"); ax.set_ylabel("INT8 accuracy (%)")
        ax.set_title(dname); grid(ax, "both")
    h = [Line2D([], [], marker=m, linestyle="", color=c, label=l) for c, m, l in STY.values()]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out, "fig_acc_latency.pdf")); plt.close(fig)


# ------------------------------------------------------------------------------------------- learning curves
def read_log(roots, proto, ka, mode):
    hit = None
    for r in roots:
        p = os.path.join(r, "runs", proto, ka, mode, "s42", "log.csv")
        if os.path.exists(p):
            hit = p
    if hit is None:
        return None
    rows = list(csv.DictReader(open(hit)))
    return {k: np.array([float(x[k]) for x in rows]) for k in ("epoch", "train_acc", "val_acc", "val_loss")}


def fig_curves(R, out):
    series = [("student_S2_Small", "ce", "S2_Small, scratch, CE", C1, "-"),
              ("student_S2_Small", "kd_scratch_resnet101", "S2_Small, scratch, KD", C1, "--"),
              ("baseline_deit_tiny", "ce", "DeiT-Ti, pretrained, CE", C2, "-"),
              ("baseline_deit_tiny_distilled", "ce", "DeiT-Ti†, pretrained, CE", C3, "-"),
              ("baseline_deit_tiny_distilled", "kd_scratch_resnet101", "DeiT-Ti†, pretrained, KD", C3, "--")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ka, mode, lab, c, ls in series:
        L = read_log(R, "tw", ka, mode)
        if L is None:
            continue
        axes[0].plot(L["epoch"], 100 * L["train_acc"], color=c, linestyle=ls, linewidth=1.6, label=lab)
        axes[1].plot(L["epoch"], 100 * L["val_acc"], color=c, linestyle=ls, linewidth=1.6, label=lab)
    for ax, t in zip(axes, ("Training accuracy (augmented images)", "Validation accuracy (70 images)")):
        ax.set_title(t); ax.set_xlabel("epoch"); grid(ax, "both"); ax.set_ylim(0, 100)
    axes[0].set_ylabel("accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(os.path.join(out, "fig_curves.pdf")); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab", required=True); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    J = json.load(open(a.colab)); out = os.path.join(a.out, "figs"); os.makedirs(out, exist_ok=True)
    fig_kd(J, out); fig_int8(J, out); fig_acc_lat(J, out); fig_curves(a.runs, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
