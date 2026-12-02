"""Builds every table, figure and LaTeX macro of the manuscript from the saved results
(qvit_results.zip or the qvit_work folder).  Needs numpy, scipy, scikit-learn, pandas, matplotlib only.

    python analysis.py --results qvit_work  --out paper_results
"""
import os, sys, json, glob, zipfile, argparse, math, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qvit.metrics import (classification_metrics, bootstrap_ci, paired_bootstrap_delta, mcnemar_exact, softmax,
                          risk_coverage)

DS_NAME = {"pv": "PlantVillage", "tw": "Taiwan", "zp": "ZPDD"}
TEACH = {"resnet101": "ResNet-101", "alexnet": "AlexNet", "vgg19": "VGG-19"}
TSHORT = {"resnet101": "T1", "alexnet": "T2", "vgg19": "T3"}
STUD = {"S1_Green": "S1\\_Green", "S2_Small": "S2\\_Small", "S3_Base": "S3\\_Base"}
BASE = {"mobilenetv3_large": "MobileNetV3-L", "efficientnet_lite0": "EfficientNet-Lite0", "shufflenetv2": "ShuffleNetV2",
        "mobilevit_xs": "MobileViT-XS", "tinyvit_5m": "TinyViT-5M", "deit_tiny": "DeiT-Ti", "deit_small": "DeiT-S",
        "deit_small_distilled": "DeiT-S (dist. token)"}
MODE = {"ce": "CE", "ce_long": "CE (2E)", "ce_cont": "CE $\\rightarrow$ CE", "kd_cont": "CE $\\rightarrow$ KD",
        "kd_scratch": "KD (2E)", "kd_hard": "Hard KD", "kd_logit": "Logit KD", "kd_feat": "Feature KD", "qakd": "QAKD"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 200, "savefig.bbox": "tight"})
PAL = ["#1f3864", "#c0504d", "#4f81bd", "#9bbb59", "#8064a2", "#f79646", "#4bacc6", "#7f7f7f", "#2c7a4b", "#b8860b"]


# ============================================================================ loading

def _pool_seeds(ds, Y, A, B):
    """ZPDD folds are disjoint -> concatenate. PV / Taiwan seeds share the SAME test images -> one prediction per
    image (majority vote over seeds; ties -> first seed) so that the image, not the image x seed, is the unit of
    resampling in the bootstrap / McNemar tests."""
    if ds == "zp" or len(Y) == 1:
        return np.concatenate(Y), np.concatenate(A), np.concatenate(B)
    def vote(P):
        P = np.stack(P); K = int(P.max()) + 1
        cnt = np.stack([(P == k).sum(0) for k in range(K)])
        best = cnt.max(0); out = P[0].copy()
        unique = (cnt == best).sum(0) == 1
        out[unique] = cnt.argmax(0)[unique]
        return out
    return Y[0], vote(A), vote(B)

def open_results(path):
    if path.endswith(".zip"):
        d = os.path.splitext(path)[0] + "_unzipped"
        if not os.path.isdir(d):
            zipfile.ZipFile(path).extractall(d)
        return d
    return path


def jl(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_runs(root):
    rows = []
    for mp in glob.glob(os.path.join(root, "runs", "*", "*", "*", "s*", "metrics.json")):
        parts = mp.replace("\\", "/").split("/")
        proto, karch, mdir, sdir = parts[-5], parts[-4], parts[-3], parts[-2]
        m = jl(mp)
        cfg = m["cfg"]
        ds_ = "zporig" if proto == "zp_orig" else "zpsess" if proto.startswith("zp_sess") else proto.split("_")[0]
        rec = dict(path=os.path.dirname(mp), proto=proto, ds=ds_, fold=proto, kind=cfg["kind"],
                   arch=cfg["arch"], mode=cfg["mode"], teacher=cfg.get("teacher", ""), run=mdir, seed=int(sdir[1:]),
                   T=cfg.get("T"), alpha=cfg.get("alpha"), epochs=cfg.get("epochs"), best_epoch=m.get("best_epoch"),
                   epochs_run=m.get("epochs_run"), n_updates=m.get("n_updates"), train_time_s=m.get("train_time_s"),
                   params=m.get("params_deploy"), size_fp32_MiB=(m.get("size_fp32_bytes") or np.nan) / 2**20,
                   size_int8_MiB=(m.get("size_int8_bytes") or np.nan) / 2**20, suffix=mdir[len(cfg["mode"]) + (len(cfg.get("teacher", "")) + 1 if cfg.get("teacher") else 0):])
        for key in ("val_fp32", "test_fp32", "test_int8"):
            if key not in m:
                continue
            for head, mm in m[key].items():
                for k in ("n", "n_correct", "acc", "macro_f1", "auc_ovr_macro", "ece", "nll", "brier", "macro_recall"):
                    rec[f"{key}_{head}_{k}"] = mm.get(k, np.nan)
        rows.append(rec)
    df = pd.DataFrame(rows)
    return df


def preds(path, part="test", fmt="fp32"):
    p = os.path.join(path, f"preds_{part}_{fmt}.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return {k: d[k] for k in d.files}


# ============================================================================ helpers
def pm(x, digits=1, scale=100):
    x = np.asarray([v for v in x if v == v], dtype=float) * scale
    if len(x) == 0:
        return "--"
    if len(x) == 1:
        return f"{x[0]:.{digits}f}"
    return f"{x.mean():.{digits}f} $\\pm$ {x.std(ddof=1):.{digits}f}"


def mean(x, scale=100):
    x = np.asarray([v for v in x if v == v], dtype=float)
    return float(x.mean() * scale) if len(x) else float("nan")


class Macros:
    def __init__(self):
        self.d = {}

    def __setitem__(self, k, v):
        self.d[k] = v

    def write(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("% generated by analysis.py -- do not edit\n")
            for k, v in sorted(self.d.items()):
                f.write("\\expandafter\\def\\csname r@%s\\endcsname{%s}\n" % (k, v))


def tex_table(path, header, rows, colspec, caption=None, label=None, note=None, size="\\small"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{size}\n\\begin{{adjustbox}}{{max width=\\linewidth}}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n")
        f.write(" & ".join(header) + " \\\\\n\\midrule\n")
        for r in rows:
            if r == "MID":
                f.write("\\midrule\n")
            else:
                f.write(" & ".join(str(c) for c in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n")
        if note:
            f.write(f"\\par\\smallskip\\footnotesize {note}\n")


def sel(df, **kw):
    m = np.ones(len(df), bool)
    for k, v in kw.items():
        if isinstance(v, (list, tuple, set)):
            m &= df[k].isin(v).values
        else:
            m &= (df[k] == v).values
    return df[m]


def ds_rows(df, ds):
    return df[df.ds == ds]


def pooled(df_runs, part="test", fmt="fp32", head="cls"):
    """Concatenate predictions of all runs (e.g. 5 ZPDD folds of one seed) -> y, logits."""
    ys, ls = [], []
    for p in df_runs.path:
        d = preds(p, part, fmt)
        if d is None or head not in d:
            continue
        ys.append(d["y"]); ls.append(d[head])
    if not ys:
        return None, None
    return np.concatenate(ys), np.concatenate(ls)


# ============================================================================ main analysis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="paper_results")
    a = ap.parse_args()
    root = open_results(a.results)
    out = a.out
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    R = os.path.join(root, "results")
    M = Macros()
    df = load_runs(root)
    df.to_csv(os.path.join(out, "all_runs.csv"), index=False)
    print(f"{len(df)} runs loaded")
    best_t = jl(os.path.join(R, "best_teacher.json")) if os.path.exists(os.path.join(R, "best_teacher.json")) else {}
    dss = [d for d in ("pv", "tw", "zp") if d in set(df.ds)]
    jl_or = lambda n: jl(os.path.join(R, n)) if os.path.exists(os.path.join(R, n)) else None

    # ------------------------------------------------------------------ data table
    audit = jl_or("dataset_audit.json")
    if audit:
        rows = []
        for ds in ("pv", "tw", "zp"):
            if ds not in audit:
                continue
            A = audit[ds]
            protos = [p for p in A["protocols"] if p != "zp_orig"]
            p0 = A["protocols"][protos[0]]["counts"]
            ncls = len(A["classes"])
            tot = {s: sum(p0[s].values()) for s in ("train", "val", "test")}
            proto_desc = {"pv": "group 80/10/10", "tw": "official test; group val", "zp": "burst-group 3-fold CV (fold 0 shown)"}[ds]
            rows.append([DS_NAME[ds], ncls, A["n_images"], A["n_groups"], A["near_dup_pairs"], proto_desc,
                         tot["train"], tot["val"], tot["test"],
                         sum(A["protocols"][p]["leakage"]["test"]["sharing_group_with_train"] for p in protos),
                         sum(A["protocols"][p]["leakage_independent_check"]["test"]["sharing_group_with_train"] for p in protos)
                         if all("leakage_independent_check" in A["protocols"][p] for p in protos) else "--"])
            M[f"{ds}-nimg"] = A["n_images"]; M[f"{ds}-ngroups"] = A["n_groups"]; M[f"{ds}-ndup"] = A["near_dup_pairs"]
            if all("leakage_independent_check" in A["protocols"][p] for p in protos):   # looser pHash<=12 / 30 s check
                M[f"{ds}-test-leak-indep"] = sum(A["protocols"][p]["leakage_independent_check"]["test"]["sharing_group_with_train"] for p in protos)
            if "original_partition" in A:
                lk = A["original_partition"]["leakage"]
                M[f"{ds}-orig-test-leak"] = lk["test"]["sharing_group_with_train"]
                M[f"{ds}-orig-test-n"] = lk["test"]["n"]
        tex_table(os.path.join(out, "tables", "tab_data.tex"),
                  ["Dataset", "Cl.", "Images", "Groups", "Near-dup.\\ pairs", "Protocol", "Train", "Val", "Test", "Leaky test", "Leaky (indep.)"],
                  rows, "lrrrrlrrrrr",
                  note="Leaky test: test images sharing a group with a training image under the grouping rule (0 by construction). Leaky (indep.): the same count under an independent, looser rule (pHash distance $\\le 12$ or same class within 30\\,s); ZPDD summed over the 5 folds.")
        # per-class counts table
        rows = []
        for ds in ("pv", "tw", "zp"):
            if ds not in audit:
                continue
            A = audit[ds]
            p = [k for k in A["protocols"] if k != "zp_orig"][0]
            c = A["protocols"][p]["counts"]
            for cl in A["classes"]:
                rows.append([DS_NAME[ds], cl.replace("_", " "), c["train"][cl], c["val"][cl], c["test"][cl],
                             c["train"][cl] + c["val"][cl] + c["test"][cl]])
            rows.append("MID")
        tex_table(os.path.join(out, "tables", "tab_data_classes.tex"), ["Dataset", "Class", "Train", "Val", "Test", "Total"],
                  rows[:-1], "llrrrr", size="\\scriptsize")

    # ------------------------------------------------------------------ architecture / size
    arch = jl_or("arch_audit.json")
    if arch:
        rows = []
        for r in arch:
            if r["num_classes"] != 10 or r["kind"] != "student" or r["distill_token"]:
                continue
            d = r["dims"]; b = r["breakdown"]
            rows.append([STUD[r["model"]], d["dim"], d["depth"], d["heads"], d["heads"] * d["dim_head"], d["mlp_dim"], d["patch"],
                         f"{b.get('attention_qkv',0)/1e6:.2f}", f"{(b.get('attention_out',0))/1e6:.2f}", f"{b.get('ffn',0)/1e6:.2f}",
                         f"{r['params']/1e6:.2f}"])
            M[f"arch-{r['model']}-params"] = f"{r['params']/1e6:.2f}"
        tex_table(os.path.join(out, "tables", "tab_arch.tex"),
                  ["Model", "$D$", "Depth", "Heads", "$H d_h$", "MLP", "Patch", "QKV (M)", "Out (M)", "FFN (M)", "Total (M)"],
                  rows, "lrrrrrrrrrr")
        rows = []
        for r in arch:
            if r["num_classes"] != 10 or (r["kind"] == "student" and r["distill_token"]):
                continue
            nm = STUD.get(r["model"], TEACH.get(r["model"], r["model"]))
            red = 100 * (1 - r["size_int8_MiB"] / r["size_fp32_MiB"])
            rows.append([nm, f"{r['params']/1e6:.2f}", f"{100*r['int8_fraction']:.1f}", f"{r['size_fp32_MiB']:.1f}",
                         f"{r['size_int8_MiB']:.1f}", f"{red:.1f}"])
            M[f"size-{r['model']}-fp32"] = f"{r['size_fp32_MiB']:.1f}"
            M[f"size-{r['model']}-int8"] = f"{r['size_int8_MiB']:.1f}"
            M[f"size-{r['model']}-red"] = f"{red:.1f}"
            M[f"size-{r['model']}-int8frac"] = f"{100*r['int8_fraction']:.1f}"
        tex_table(os.path.join(out, "tables", "tab_size.tex"),
                  ["Model", "Params (M)", "Params in INT8 layers (\\%)", "FP32 (MiB)", "INT8 (MiB)", "Reduction (\\%)"],
                  rows, "lrrrrr")

    # ------------------------------------------------------------------ helpers for run groups
    def grp(ds, kind, arch, run, fmt="fp32", head="cls", part="test"):
        d = df[(df.ds == ds) & (df.kind == kind) & (df.arch == arch) & (df.run == run) & (~df.proto.str.endswith("orig"))]
        col = f"{part}_{fmt}_{head}"
        return d, col

    def stat(ds, kind, arch, run, metric="acc", fmt="fp32", head="cls"):
        d, col = grp(ds, kind, arch, run, fmt, head)
        c = f"{col}_{metric}"
        if c not in d or d.empty:
            return []
        return list(d[c].values)

    # ------------------------------------------------------------------ teacher table
    rows = []
    soft = (jl_or("extras.json") or {}).get("teacher_soft_labels", {})
    for ds in dss:
        for t in TEACH:
            acc = stat(ds, "teacher", t, "ce"); f1 = stat(ds, "teacher", t, "ce", "macro_f1")
            if not acc:
                continue
            auc = stat(ds, "teacher", t, "ce", "auc_ovr_macro"); ece = stat(ds, "teacher", t, "ce", "ece")
            s1 = soft.get(f"{ds}:{t}", {}).get("1", {}).get("mean_entropy", float("nan"))
            s4 = soft.get(f"{ds}:{t}", {}).get("4", {}).get("mean_entropy", float("nan"))
            rows.append([DS_NAME[ds], TEACH[t] + (" $\\star$" if best_t.get(ds) == t else ""), pm(acc), pm(f1), pm(auc, 3, 1), pm(ece, 3, 1),
                         f"{s1:.3f}" if s1 == s1 else "--", f"{s4:.3f}" if s4 == s4 else "--"])
            M[f"{ds}-teacher-{t}-acc"] = pm(acc)
        rows.append("MID")
    if rows:
        tex_table(os.path.join(out, "tables", "tab_teachers.tex"),
                  ["Dataset", "Teacher", "Acc. (\\%)", "Macro-F1 (\\%)", "AUC", "ECE", "$H(\\mathbf q_{T=1})$", "$H(\\mathbf q_{T=4})$"],
                  rows[:-1], "llrrrrrr", note="$\\star$ teacher selected on validation macro-F1. $H$: mean entropy (nats) of the teacher's softened test predictions.")

    # ------------------------------------------------------------------ main table
    def best_run(ds, mode):
        t = best_t.get(ds, "resnet101")
        return f"{mode}_{t}"

    main_rows = []
    n_zp_folds = len({p for p in df.proto if str(p).startswith("zp_f")})
    n_zp_img = int(audit["zp"]["n_images"]) if audit and "zp" in audit else 0
    for ds in dss:
        t = best_t.get(ds, "resnet101")
        M[f"{ds}-bestteacher"] = TEACH.get(t, t)
        entries = []
        for s in STUD:
            entries += [(STUD[s], "student", s, "ce", "CE"),
                        (STUD[s], "student", s, f"kd_scratch_{t}", "DeiT-KD")]
            if s in ("S2_Small", "S1_Green"):
                entries.append((STUD[s], "student", s, f"qakd_{t}", "QAKD (ours)"))
        for b in BASE:
            if b == "deit_small_distilled":
                entries += [(BASE[b], "baseline", b, "ce", "CE (ImageNet init.)"), (BASE[b], "baseline", b, f"kd_scratch_{t}", "KD (ImageNet init.)")]
            else:
                entries.append((BASE[b], "baseline", b, "ce", "CE (ImageNet init.)"))
        first = True
        for (nm, kind, arch_, run, desc) in entries:
            acc = stat(ds, kind, arch_, run); f1 = stat(ds, kind, arch_, run, "macro_f1")
            if not acc:
                continue
            acc8 = stat(ds, kind, arch_, run, "acc", "int8"); f18 = stat(ds, kind, arch_, run, "macro_f1", "int8")
            auc = stat(ds, kind, arch_, run, "auc_ovr_macro")
            n = stat(ds, kind, arch_, run, "n")
            main_rows.append([DS_NAME[ds] if first else "", nm, desc, pm(acc), pm(f1), pm(auc, 3, 1), pm(acc8), pm(f18),
                              int(round(np.sum(n) / max(1, len(n) / max(1, n_zp_folds)))) if ds == "zp" else int(n[0])])
            first = False
            keys = [f"{ds}-{arch_}-{run}"]
            if run.endswith(f"_{t}"):          # teacher-independent alias, e.g. pv-S2_Small-kd_scratch-acc
                keys.append(f"{ds}-{arch_}-{run[:-len(t) - 1]}")
            for key in keys:
                M[key + "-acc"] = pm(acc); M[key + "-f1"] = pm(f1); M[key + "-acc8"] = pm(acc8); M[key + "-f18"] = pm(f18)
                M[key + "-accm"] = f"{mean(acc):.1f}"; M[key + "-f1m"] = f"{mean(f1):.1f}"
                M[key + "-acc8m"] = f"{mean(acc8):.1f}" if acc8 else "--"
        main_rows.append("MID")
    if main_rows:
        tex_table(os.path.join(out, "tables", "tab_main.tex"),
                  ["Dataset", "Model", "Training", "Acc. (\\%)", "Macro-F1 (\\%)", "AUC", "INT8 Acc. (\\%)", "INT8 F1 (\\%)", "$n_\\text{test}$"],
                  main_rows[:-1], "lllrrrrrr", size="\\scriptsize",
                  note="Mean $\\pm$ s.d.\\ over 3 seeds (PlantVillage, Taiwan) or 3 burst-group-disjoint folds $\\times$ 3 seeds (ZPDD; $n_\\text{test}$ = all " + str(n_zp_img) + " images, each tested once per seed). INT8 = PyTorch dynamic quantisation of all linear layers, CPU, batch size 1. Class head; selection of teacher and checkpoints on validation data only.")

    # ------------------------------------------------------------------ pooled ZPDD with bootstrap CI + stats
    stat_rows = []
    comps = []
    for ds in dss:
        t = best_t.get(ds, "resnet101")
        for s in STUD:
            comps += [(ds, s, "ce", f"kd_scratch_{t}", "CE vs DeiT-KD ($E$)")]
        comps += [(ds, "S2_Small", "ce_long", f"kd_scratch_{t}_2E", "CE vs DeiT-KD ($2E$)"),
                  (ds, "S2_Small", "ce_cont", f"kd_cont_{t}", "CE$\\rightarrow$CE vs CE$\\rightarrow$KD"),
                  (ds, "S2_Small", f"kd_scratch_{t}", f"qakd_{t}", "DeiT-KD vs QAKD (FP32)")]
    for (ds, s, ra, rb, desc) in comps:
        for fmt in ("fp32",):
            da = sel(df, ds=ds, arch=s, run=ra, kind="student"); db = sel(df, ds=ds, arch=s, run=rb, kind="student")
            da = da[~da.proto.str.endswith("orig")]; db = db[~db.proto.str.endswith("orig")]
            if da.empty or db.empty:
                continue
            # pair runs by (proto, seed)
            pa = {(r.proto, r.seed): r.path for r in da.itertuples()}
            pb = {(r.proto, r.seed): r.path for r in db.itertuples()}
            keys = sorted(set(pa) & set(pb))
            if not keys:
                continue
            Y, A, B = [], [], []
            for k in keys:
                x = preds(pa[k], "test", fmt); z = preds(pb[k], "test", fmt)
                if x is None or z is None:
                    continue
                Y.append(x["y"]); A.append(x["cls"].argmax(1)); B.append(z["cls"].argmax(1))
            if not Y:
                continue
            y, pa_, pb_ = _pool_seeds(ds, Y, A, B)
            K = int(max(y.max(), pa_.max(), pb_.max()) + 1)
            d_f1, lo, hi, _ = paired_bootstrap_delta(y, pa_, pb_, K, metric="macro_f1")
            d_acc = float((pb_ == y).mean() - (pa_ == y).mean())
            mc = mcnemar_exact(y, pa_, pb_)
            stat_rows.append([DS_NAME[ds], STUD[s], desc, len(keys), len(y), f"{100*d_acc:+.2f}", f"{100*d_f1:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]",
                              f"{mc['n10']}/{mc['n01']}", f"{mc['p']:.3g}"])
            key = f"{ds}-{s}-{ra}-vs-{rb}"
            M[key + "-dacc"] = f"{100*d_acc:+.2f}"; M[key + "-df1"] = f"{100*d_f1:+.2f}"; M[key + "-p"] = f"{mc['p']:.3g}"
            M[key + "-ci"] = f"[{100*lo:+.2f}, {100*hi:+.2f}]"
    if stat_rows:
        tex_table(os.path.join(out, "tables", "tab_stats.tex"),
                  ["Dataset", "Student", "Comparison (A vs B)", "Runs", "$n$", "$\\Delta$Acc", "$\\Delta$F1 [95\\% CI]", "B-only/A-only correct", "McNemar $p$"],
                  stat_rows, "lllrrrlrr", size="\\scriptsize",
                  note="Predictions of all paired runs (same split and seed) are pooled; $\\Delta$ = B $-$ A in percentage points; CI = paired bootstrap (2,000 resamples); exact McNemar test.")

    # ------------------------------------------------------------------ teacher x student table and controls
    rows = []
    for ds in dss:
        for s_ in STUD:
            r = [DS_NAME[ds] if s_ == "S1_Green" else "", STUD[s_]]
            for run in ("ce", "kd_scratch_resnet101", "kd_scratch_alexnet", "kd_scratch_vgg19"):
                r.append(pm(stat(ds, "student", s_, run, "macro_f1")))
            rows.append(r)
        rows.append("MID")
    if rows:
        tex_table(os.path.join(out, "tables", "tab_teacher_student.tex"),
                  ["Dataset", "Student", "CE", "KD from T1", "KD from T2", "KD from T3"], rows[:-1], "llrrrr", size="\\scriptsize",
                  note="Test macro-F1 (\\%), mean $\\pm$ s.d.; all models trained from random initialisation for the same number of epochs $E$.")
    rows = []
    for ds in dss:
        t = best_t.get(ds, "resnet101")
        for s_ in STUD:
            # (0) = dedicated CE phase-1 run of exactly E epochs (run_all.py: mode "ce", suffix "_ctrlE"), i.e. the
            # checkpoint that (2) ce_cont and (3) kd_cont are initialised from -- not the early-stopped core "ce" run
            ctrl_runs = ("ce_ctrlE", f"kd_scratch_{t}", "ce_long", "ce_cont", f"kd_cont_{t}", f"kd_scratch_{t}_2E")
            vals = [pm(stat(ds, "student", s_, run, "macro_f1")) for run in ctrl_runs]
            if all(v == "--" for v in vals[2:]):
                continue
            rows.append([DS_NAME[ds], STUD[s_]] + vals)
            for arm, run in zip(("0", "0p", "1", "2", "3", "4"), ctrl_runs):
                f1 = stat(ds, "student", s_, run, "macro_f1"); acc = stat(ds, "student", s_, run)
                M[f"{ds}-{s_}-ctrl{arm}-f1"] = pm(f1); M[f"{ds}-{s_}-ctrl{arm}-f1m"] = f"{mean(f1):.1f}" if f1 else "--"
                M[f"{ds}-{s_}-ctrl{arm}-acc"] = pm(acc)
    if rows:
        tex_table(os.path.join(out, "tables", "tab_controls.tex"),
                  ["Dataset", "Student", "(0) CE $E$", "(0') KD $E$", "(1) CE $2E$", "(2) CE$\\rightarrow$CE", "(3) CE$\\rightarrow$KD", "(4) KD $2E$"],
                  rows, "llrrrrrr", size="\\scriptsize",
                  note="Test macro-F1 (\\%). (0): CE for exactly $E$ epochs (no early stopping); (2) and (3) start from the (0) checkpoint and train $E$ more epochs; (1)--(4) have the same total budget $2E$ and no early stopping. (0'): DeiT-KD, $E$ epochs (core run). Selected teacher.")

    # ------------------------------------------------------------------ KD variants
    rows = []
    for ds in dss:
        t = best_t.get(ds, "resnet101")
        for run, desc in (("ce", "No KD (CE)"), (f"kd_logit_{t}", "Logit KD (class head, no token)"),
                          (f"kd_hard_{t}", "DeiT hard-label"), (f"kd_scratch_{t}", "DeiT soft, $T=1$"),
                          (f"kd_scratch_{t}_T4", "DeiT soft, $T=4$"), (f"kd_feat_{t}", "DeiT soft + feature KD"),
                          (f"qakd_{t}", "QAKD (DeiT soft + quantised branch)")):
            acc = stat(ds, "student", "S2_Small", run); f1 = stat(ds, "student", "S2_Small", run, "macro_f1")
            if not acc:
                continue
            f1d = stat(ds, "student", "S2_Small", run, "macro_f1", head="dist"); f1a = stat(ds, "student", "S2_Small", run, "macro_f1", head="avg")
            rows.append([DS_NAME[ds], desc, pm(acc), pm(f1), pm(f1d) if f1d else "--", pm(f1a) if f1a else "--",
                         pm(stat(ds, "student", "S2_Small", run, "acc", "int8"))])
        rows.append("MID")
    if rows and rows != ["MID"]:
        tex_table(os.path.join(out, "tables", "tab_kdvar.tex"),
                  ["Dataset", "Training (S2\\_Small, selected teacher)", "Acc.", "F1 (cls)", "F1 (dist)", "F1 (avg)", "INT8 Acc."],
                  rows[:-1], "llrrrrr", size="\\scriptsize")

    # ------------------------------------------------------------------ 2x2 ablation
    rows = []
    for ds in dss:
        t = best_t.get(ds, "resnet101")
        for s in ("S2_Small",):
            for run, desc in (("ce", "CE"), (f"kd_scratch_{t}", "DeiT-KD"), (f"qakd_{t}", "QAKD")):
                a32 = stat(ds, "student", s, run); a8 = stat(ds, "student", s, run, "acc", "int8")
                f32 = stat(ds, "student", s, run, "macro_f1"); f8 = stat(ds, "student", s, run, "macro_f1", "int8")
                if not a32:
                    continue
                rows.append([DS_NAME[ds], desc, pm(a32), pm(a8), pm(f32), pm(f8), f"{mean(a8)-mean(a32):+.2f}"])
            ce32, ce8 = mean(stat(ds, "student", s, "ce")), mean(stat(ds, "student", s, "ce", "acc", "int8"))
            kd32, kd8 = mean(stat(ds, "student", s, f"kd_scratch_{t}")), mean(stat(ds, "student", s, f"kd_scratch_{t}", "acc", "int8"))
            if ce32 == ce32 and kd8 == kd8:
                M[f"{ds}-interaction"] = f"{(kd8-ce8)-(kd32-ce32):+.2f}"
        rows.append("MID")
    if rows and rows != ["MID"]:
        tex_table(os.path.join(out, "tables", "tab_ablation.tex"),
                  ["Dataset", "Training (S2\\_Small)", "Acc. FP32", "Acc. INT8", "F1 FP32", "F1 INT8", "$\\Delta$Acc INT8$-$FP32"],
                  rows[:-1], "llrrrrr", size="\\scriptsize")

    # ------------------------------------------------------------------ ZPDD original vs group protocol
    rows = []
    for s in ("S2_Small", "S3_Base"):
        for run in ("ce", "kd_scratch_resnet101"):
            o = sel(df, proto="zp_orig", arch=s, run=run)
            g = sel(df, ds="zp", arch=s, run=run); g = g[g.proto != "zp_orig"]
            if o.empty or g.empty:
                continue
            ao, ag = list(o["test_fp32_cls_acc"]), list(g["test_fp32_cls_acc"])
            fo, fg = list(o["test_fp32_cls_macro_f1"]), list(g["test_fp32_cls_macro_f1"])
            rows.append([STUD[s], "CE" if run == "ce" else "DeiT-KD (T1)", pm(ao), pm(fo), pm(ag), pm(fg), f"{mean(ao)-mean(ag):+.1f}"])
            M[f"zporig-{s}-{run}-acc"] = pm(ao); M[f"zpgroup-{s}-{run}-acc"] = pm(ag); M[f"zporig-{s}-{run}-gap"] = f"{mean(ao)-mean(ag):+.1f}"
    o = sel(df, proto="zp_orig", arch="deit_small", run="ce"); g = sel(df, ds="zp", arch="deit_small", run="ce"); g = g[g.proto != "zp_orig"]
    if not o.empty and not g.empty:
        ao, ag = list(o["test_fp32_cls_acc"]), list(g["test_fp32_cls_acc"])
        rows.append(["DeiT-S", "CE (ImageNet)", pm(ao), pm(list(o["test_fp32_cls_macro_f1"])), pm(ag), pm(list(g["test_fp32_cls_macro_f1"])), f"{mean(ao)-mean(ag):+.1f}"])
    if rows:
        tex_table(os.path.join(out, "tables", "tab_zporig.tex"),
                  ["Model", "Training", "Acc. orig.", "F1 orig.", "Acc. group CV", "F1 group CV", "Gap (pts)"], rows, "llrrrrr",
                  note="``orig.'': authors' original ZPDD folders (53 test images, all with burst neighbours in training), 3 seeds. ``group CV'': burst-grouped 3-fold cross-validation.")

    # ------------------------------------------------------------------ efficiency table + Pareto
    st = jl_or("bench_static.json") or []
    cpu = jl_or("bench_cpu.json") or []
    gpu = jl_or("bench_gpu.json") or []
    B = pd.DataFrame(cpu) if cpu else pd.DataFrame()
    G = pd.DataFrame(gpu) if gpu else pd.DataFrame()
    rows = []
    eff = {}
    for s in st:
        if "error" in s:
            continue
        nm = s["name"]
        def lat(fmt, bs=1, th=1, key="lat_ms_per_img_median"):
            if B.empty or "lat_ms_per_img_median" not in B:
                return float("nan")
            r = B[(B["name"] == nm) & (B["fmt"] == fmt) & (B["bs"] == bs) & (B["threads"] == th)]
            return float(r[key].iloc[0]) if len(r) and key in r and r[key].iloc[0] == r[key].iloc[0] else float("nan")
        th_hi = max(B["threads"]) if not B.empty else 1
        l32, l8 = lat("fp32"), lat("int8"); l32m, l8m = lat("fp32", 1, th_hi), lat("int8", 1, th_hi)
        p95 = lat("int8", 1, 1, "lat_ms_per_img_p95")
        mem32, mem8 = lat("fp32", 1, 1, "peak_rss_minus_baseline_MiB"), lat("int8", 1, 1, "peak_rss_minus_baseline_MiB")
        g16 = e16 = float("nan")
        if not G.empty and "lat_ms_per_img_median" in G:
            r = G[(G["name"] == nm) & (G.get("prec") == "fp16") & (G["bs"] == 1)] if "prec" in G else []
            if len(r):
                g16 = float(r["lat_ms_per_img_median"].iloc[0])
                if "energy_J_per_img" in r and r["energy_J_per_img"].iloc[0] == r["energy_J_per_img"].iloc[0]:
                    e16 = 1000 * float(r["energy_J_per_img"].iloc[0])
        disp = STUD.get(nm, TEACH.get(nm, BASE.get(nm, nm)))
        fx = lambda v, f: format(v, f) if v == v else "--"   # failed / timed-out benchmark worker -> NaN -> "--"
        rows.append([disp, f"{s['params']/1e6:.2f}", f"{s['macs']/1e9:.2f}", f"{s['size_fp32_MiB']:.1f}", f"{s['size_int8_MiB']:.1f}",
                     fx(l32, ".1f"), fx(l8, ".1f"), fx(p95, ".1f"), fx(l32 / l8, ".2f"), fx(l32m, ".1f"), fx(l8m, ".1f"),
                     fx(mem32, ".0f"), fx(mem8, ".0f"), fx(g16, ".2f"), fx(e16, ".0f")])
        eff[nm] = dict(l32=l32, l8=l8, mem32=mem32, mem8=mem8, macs=s["macs"], size32=s["size_fp32_MiB"], size8=s["size_int8_MiB"])
        M[f"bench-{nm}-l32"] = fx(l32, ".1f"); M[f"bench-{nm}-l8"] = fx(l8, ".1f"); M[f"bench-{nm}-speedup"] = fx(l32 / l8, ".2f")
        M[f"bench-{nm}-mem32"] = fx(mem32, ".0f"); M[f"bench-{nm}-mem8"] = fx(mem8, ".0f"); M[f"bench-{nm}-gmacs"] = f"{s['macs']/1e9:.2f}"
    if rows:
        th_hi = max(B["threads"]) if not B.empty else 1
        tex_table(os.path.join(out, "tables", "tab_eff.tex"),
                  ["Model", "Params (M)", "GMACs", "FP32 MiB", "INT8 MiB", "FP32 ms", "INT8 ms", "INT8 p95", "Speed-up",
                   f"FP32 ms ({th_hi}t)", f"INT8 ms ({th_hi}t)", "RAM FP32", "RAM INT8", "GPU FP16 ms", "GPU mJ"],
                  rows, "lrrrrrrrrrrrrrr", size="\\scriptsize",
                  note="CPU latency: median ms per image, batch size 1, 1 thread unless stated; p95 = 95th percentile; RAM = peak resident memory of the inference process minus the empty-process baseline (MiB). INT8 = PyTorch dynamic quantisation of linear layers. GPU: FP16, batch size 1; mJ = energy per image from NVML board power.")
    onx = jl_or("onnx_bench.json") or []
    if onx:
        FMT = {"onnx_fp32": "FP32", "onnx_int8_dynamic": "INT8 dynamic", "onnx_int8_static": "INT8 static (QDQ)"}
        rows = []
        for r in sorted([r for r in onx if "error" not in r], key=lambda r: (r.get("proto", ""), r["name"], r["fmt"])):
            nm = r["name"]; pr = r.get("proto", "")
            nm_disp = nm[len(pr) + 1:] if pr and nm.startswith(pr + "_") else nm
            nm_disp = BASE.get(nm_disp, nm_disp).replace("_", "\\_")
            rows.append([DS_NAME.get(pr.split("_")[0], pr), nm_disp, FMT.get(r["fmt"], r["fmt"].replace("_", " ")),
                         f"{r['size_MiB']:.1f}", f"{100 * r['acc']:.1f}", f"{r['n_correct']}/{r['n']}",
                         f"{r['lat_ms_median']:.1f}", f"{r['lat_ms_p95']:.1f}"])
            M[f"onnx-{nm}-{r['fmt']}-acc"] = f"{100 * r['acc']:.1f}"; M[f"onnx-{nm}-{r['fmt']}-lat"] = f"{r['lat_ms_median']:.1f}"
        tex_table(os.path.join(out, "tables", "tab_onnx.tex"),
                  ["Dataset", "Model", "ONNX Runtime format", "Size (MiB)", "Acc. (\\%)", "Correct/$n$", "ms (median)", "ms (p95)"],
                  rows, "lllrrrrr", size="\\scriptsize",
                  note="ONNX Runtime, CPU, 1 thread, batch size 1. Static INT8: QDQ format, calibrated on 100 training images. Seed 42 (ZPDD: fold 0).")
    jdump_local(eff, os.path.join(out, "eff_summary.json"))
    # Pareto figure: accuracy (best dataset available, PV preferred) vs CPU latency
    for ds in dss:
        t = best_t.get(ds, "resnet101")
        pts = []
        for s in STUD:
            for run, lab in (("ce", "CE"), (f"kd_scratch_{t}", "KD"), (f"qakd_{t}", "QAKD")):
                acc32 = stat(ds, "student", s, run); acc8 = stat(ds, "student", s, run, "acc", "int8")
                if acc32 and s in eff:
                    pts.append((f"{s.split('_')[0]} {lab}", eff[s]["l32"], mean(acc32), "FP32", "student"))
                    if acc8:
                        pts.append((f"{s.split('_')[0]} {lab}", eff[s]["l8"], mean(acc8), "INT8", "student"))
        for b in BASE:
            acc32 = stat(ds, "baseline", b, "ce")
            if acc32 and b in eff:
                pts.append((BASE[b], eff[b]["l32"], mean(acc32), "FP32", "baseline"))
                acc8 = stat(ds, "baseline", b, "ce", "acc", "int8")
                if acc8:
                    pts.append((BASE[b], eff[b]["l8"], mean(acc8), "INT8", "baseline"))
        for tt in TEACH:
            acc32 = stat(ds, "teacher", tt, "ce")
            if acc32 and tt in eff:
                pts.append((TEACH[tt], eff[tt]["l32"], mean(acc32), "FP32", "teacher"))
        pts = [p for p in pts if p[1] == p[1] and p[2] == p[2]]
        if not pts:
            continue
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        mk = {"student": "o", "baseline": "s", "teacher": "^"}
        for p in pts:
            ax.scatter(p[1], p[2], marker=mk[p[4]], s=18, c=PAL[0] if p[3] == "INT8" else PAL[1], alpha=0.85, edgecolors="none")
            ax.annotate(p[0], (p[1], p[2]), fontsize=4.5, xytext=(2, 1), textcoords="offset points")
        # frontier
        srt = sorted(pts, key=lambda p: p[1]); front = []; best = -1
        for p in srt:
            if p[2] > best:
                front.append(p); best = p[2]
        ax.plot([p[1] for p in front], [p[2] for p in front], "--", lw=0.7, c="gray")
        ax.set_xscale("log"); ax.set_xlabel("CPU latency, batch 1, 1 thread (ms/image, log)"); ax.set_ylabel("Test accuracy (%)")
        ax.set_title(f"{DS_NAME[ds]}: accuracy vs latency (red FP32, blue INT8)")
        fig.savefig(os.path.join(out, "figs", f"pareto_{ds}.pdf")); plt.close(fig)
        M[f"{ds}-pareto-front"] = ", ".join(f"{p[0]} ({p[3]})" for p in front)

    # ------------------------------------------------------------------ ROC (FP32 vs INT8, final models)
    for ds in dss:
        t = best_t.get(ds, "resnet101")
        fig, ax = plt.subplots(figsize=(3.2, 2.8))
        k = 0
        for s in ("S1_Green", "S2_Small", "S3_Base"):
            for run, lab in (("ce", "CE"), (f"kd_scratch_{t}", "KD"), (f"qakd_{t}", "QAKD")):
                d = sel(df, ds=ds, arch=s, run=run, kind="student"); d = d[~d.proto.str.endswith("orig")]
                if d.empty:
                    continue
                for fmt, ls in (("fp32", "-"), ("int8", "--")):
                    y, lg = pooled(d, "test", fmt)
                    if y is None:
                        continue
                    fpr, tpr, auc = macro_roc(y, lg)
                    ax.plot(fpr, tpr, ls, lw=0.9, c=PAL[k % len(PAL)], label=f"{s.split('_')[0]} {lab} {fmt.upper()} ({auc:.3f})")
                k += 1
        ax.plot([0, 1], [0, 1], ":", c="gray", lw=0.6)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title(f"{DS_NAME[ds]} (macro OvR ROC, pooled runs)")
        ax.legend(fontsize=4.8, loc="lower right")
        fig.savefig(os.path.join(out, "figs", f"roc_{ds}.pdf")); plt.close(fig)

    # ------------------------------------------------------------------ learning curves
    fig, axes = plt.subplots(1, len(dss), figsize=(2.4 * len(dss), 2.1), squeeze=False)
    for i, ds in enumerate(dss):
        ax = axes[0, i]
        for j, s in enumerate(STUD):
            d = sel(df, ds=ds, arch=s, run="ce", kind="student")   # same recipe (E epochs, early stopping) for every student
            d = d[~d.proto.str.endswith("orig")].sort_values(["proto", "seed"])   # never the leaky zp_orig split; deterministic pick
            if d.empty:
                continue
            p = os.path.join(d.path.iloc[0], "log.csv")
            if not os.path.exists(p):
                continue
            L = pd.read_csv(p)
            ax.plot(L.epoch, L.train_acc * 100, c=PAL[j], lw=0.8, label=f"{s.split('_')[0]} train")
            ax.plot(L.epoch, L.val_acc * 100, "--", c=PAL[j], lw=0.8, label=f"{s.split('_')[0]} val")
        ax.set_title(DS_NAME[ds]); ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)")
        if i == 0:
            ax.legend(fontsize=5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figs", "learning_curves.pdf")); plt.close(fig)

    # ------------------------------------------------------------------ grid heat maps
    grid_ds = [ds for ds in ("tw", "zp") if ds in dss]
    if grid_ds:
        fig, axes = plt.subplots(1, len(grid_ds), figsize=(3.0 * len(grid_ds), 2.3), squeeze=False)
        for i, ds in enumerate(grid_ds):
            d = df[(df.ds == ds) & df.run.str.contains("_grid_")]
            if d.empty:
                continue
            piv = d.pivot_table(index="T", columns="alpha", values="val_fp32_cls_macro_f1", aggfunc="mean") * 100
            ax = axes[0, i]
            im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
            ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
            for (r, c), v in np.ndenumerate(piv.values):
                ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=4.5, color="w" if v < np.nanmean(piv.values) else "k")
            ax.set_xlabel("$\\alpha$"); ax.set_ylabel("$T$"); ax.set_title(f"{DS_NAME[ds]} validation macro-F1 (%)")
            bi = np.unravel_index(np.nanargmax(piv.values), piv.shape)
            M[f"{ds}-grid-best"] = f"$T={piv.index[bi[0]]}$, $\\alpha={piv.columns[bi[1]]}$"
            M[f"{ds}-grid-range"] = f"{np.nanmin(piv.values):.1f}--{np.nanmax(piv.values):.1f}"
            if (1.0 in piv.index) and (0.4 in piv.columns):
                M[f"{ds}-grid-default"] = f"{piv.loc[1.0, 0.4]:.1f}"
        fig.tight_layout(); fig.savefig(os.path.join(out, "figs", "grid.pdf")); plt.close(fig)

    # ------------------------------------------------------------------ extras
    ex = jl_or("extras.json") or {}
    if "cross_dataset" in ex:
        rows = []
        for k, v in sorted(ex["cross_dataset"].items()):
            src_tgt, name, fmt = k.split(":")
            rows.append([src_tgt.replace("->", "$\\rightarrow$").replace("pv", "PlantVillage").replace("tw", "Taiwan"),
                         name.replace("_", " "), fmt.upper(), v["n"], f"{100*v['acc']:.1f}", f"{100*v['macro_f1']:.1f}"])
            M[f"cross-{src_tgt.replace('->','2')}-{name}-{fmt}-acc"] = f"{100*v['acc']:.1f}"
        tex_table(os.path.join(out, "tables", "tab_cross.tex"), ["Train $\\rightarrow$ test", "Model", "Format", "$n$", "Acc.", "Macro-F1"],
                  rows, "lllrrr", size="\\scriptsize",
                  note="Three harmonised classes (bacterial spot, late blight, healthy); predictions restricted to these classes. Seed 42.")
    if "robustness" in ex:
        corr = [k for k in next(iter(ex["robustness"].values())) if k != "clean"]
        kinds = sorted({c.split("@")[0] for c in corr}, key=lambda x: corr.index(x + "@1"))
        protos = sorted({k.split(":")[0] for k in ex["robustness"]})
        fig, axes = plt.subplots(1, len(protos), figsize=(3.0 * len(protos), 2.4), squeeze=False)
        rows = []
        for i, pr in enumerate(protos):
            ax = axes[0, i]
            j = 0
            for k, v in ex["robustness"].items():
                if not k.startswith(pr + ":"):
                    continue
                _, name, fmt = k.split(":")
                drops = [100 * (v["clean"]["acc"] - np.mean([v[f"{c}@{s}"]["acc"] for s in (1, 2, 3)])) for c in kinds]
                ax.plot(range(len(kinds)), drops, "-o" if fmt == "fp32" else "--s", ms=2.5, lw=0.8, c=PAL[j // 2], label=f"{name.replace('_',' ')} {fmt.upper()}")
                j += 1
                rows.append([DS_NAME[pr.split('_')[0]], name.replace("_", " "), fmt.upper(), f"{100*v['clean']['acc']:.1f}",
                             f"{np.mean([100*(v['clean']['acc']-v[c]['acc']) for c in corr]):.1f}",
                             f"{max([100*(v['clean']['acc']-v[c]['acc']) for c in corr]):.1f}",
                             f"{100*np.mean([v[c]['agreement_with_clean'] for c in corr]):.1f}"])
                M[f"robust-{pr}-{name}-{fmt}-meandrop"] = rows[-1][4]
            ax.set_xticks(range(len(kinds))); ax.set_xticklabels([c.replace("_", " ") for c in kinds], rotation=60, ha="right", fontsize=5)
            ax.set_ylabel("accuracy drop (pts, mean of 3 severities)"); ax.set_title(DS_NAME[pr.split('_')[0]]); ax.legend(fontsize=4.5)
        fig.tight_layout(); fig.savefig(os.path.join(out, "figs", "robustness.pdf")); plt.close(fig)
        tex_table(os.path.join(out, "tables", "tab_robust.tex"),
                  ["Dataset", "Model", "Format", "Clean acc.", "Mean drop", "Max drop", "Agreement w/ clean (\\%)"], rows, "lllrrrr", size="\\scriptsize",
                  note="Drop in accuracy (points) averaged over 10 corruptions $\\times$ 3 severities; seed 42.")
    if "background" in ex:
        rows = []
        for name, v in ex["background"].items():
            rows.append([name.replace("_", " "), f"{100*v['original']['acc']:.1f}", f"{100*v['segmented_black']['acc']:.1f}",
                         f"{100*v['segmented_black']['agreement_with_original']:.1f}", f"{100*v['field_background']['acc']:.1f}",
                         f"{100*v['field_background']['agreement_with_original']:.1f}",
                         f"{100*ex.get('attention_on_leaf', {}).get(name, {}).get('mean', float('nan')):.1f}"])
            M[f"bg-{name}-field-acc"] = rows[-1][4]; M[f"bg-{name}-orig-acc"] = rows[-1][1]
        al = ex.get("attention_on_leaf", {})
        for k, v in al.items():
            if k.startswith("teacher"):
                M["attn-teacher-leaf"] = f"{100*v['mean']:.1f}"
        if "uniform_map_reference" in al:
            M["attn-uniform-leaf"] = f"{100*al['uniform_map_reference']:.1f}"
        tex_table(os.path.join(out, "tables", "tab_background.tex"),
                  ["Model (PlantVillage)", "Orig. acc.", "Black bg acc.", "Agree.", "Field bg acc.", "Agree.", "Attention on leaf (\\%)"],
                  rows, "lrrrrrr", size="\\scriptsize")
    if "ood" in ex or "cka" in ex:
        rows = []
        for k, v in sorted(ex.get("ood", {}).items()):
            pr, name, vs = k.split(":")
            rows.append([DS_NAME[pr.split('_')[0]], name.replace("_", " "), vs.replace("vs_", "").replace("pv", "PlantVillage").replace("tw", "Taiwan").replace("zp", "ZPDD"),
                         v["n_out"], f"{v['auroc']:.3f}", f"{100*v['fpr_at_95tpr']:.1f}", f"{v['mean_msp_out']:.2f}"])
            M[f"ood-{pr}-{name}-{vs}-auroc"] = f"{v['auroc']:.3f}"; M[f"ood-{pr}-{name}-{vs}-msp"] = f"{v['mean_msp_out']:.2f}"
        if rows:
            tex_table(os.path.join(out, "tables", "tab_ood.tex"), ["In-dist.", "Model", "Unknown set", "$n_\\text{out}$", "AUROC", "FPR@95 (\\%)", "Mean MSP (unknown)"],
                      rows, "lllrrrr", size="\\scriptsize")
        rows = []
        for pr, d in ex.get("cka", {}).items():
            for k, v in sorted(d.items()):
                rows.append([DS_NAME[pr.split('_')[0]], k.split(":")[0].replace("_", " "), k.split(":")[1].replace("feat_", "").replace("_", " "), f"{v:.3f}"])
                M[f"cka-{pr}-{k.replace(':','-')}"] = f"{v:.3f}"
        if rows:
            tex_table(os.path.join(out, "tables", "tab_cka.tex"), ["Dataset", "Student", "Feature", "CKA with teacher"], rows, "lllr", size="\\scriptsize")

    # ------------------------------------------------------------------ calibration table
    rows = []
    for ds in dss:
        t = best_t.get(ds, "resnet101")
        for (kind, arch_, run, nm) in (("student", "S2_Small", "ce", "S2 CE"),
                                       ("student", "S2_Small", f"kd_scratch_{t}", "S2 DeiT-KD"), ("student", "S2_Small", f"qakd_{t}", "S2 QAKD"),
                                       ("teacher", t, "ce", TEACH[t]), ("baseline", "deit_small", "ce", "DeiT-S")):
            e32 = stat(ds, kind, arch_, run, "ece"); e8 = stat(ds, kind, arch_, run, "ece", "int8")
            if not e32:
                continue
            nll = stat(ds, kind, arch_, run, "nll"); br = stat(ds, kind, arch_, run, "brier")
            # risk coverage pooled
            d, _ = grp(ds, kind, arch_, run)
            y, lg = pooled(d)
            rc = risk_coverage(lg, y) if y is not None else {}
            rows.append([DS_NAME[ds], nm, pm(e32, 3, 1), pm(e8, 3, 1), pm(nll, 3, 1), pm(br, 3, 1),
                         f"{100*rc.get('acc@100', float('nan')):.1f}", f"{100*rc.get('acc@90', float('nan')):.1f}", f"{100*rc.get('acc@80', float('nan')):.1f}"])
        rows.append("MID")
    if rows and rows != ["MID"]:
        tex_table(os.path.join(out, "tables", "tab_calib.tex"),
                  ["Dataset", "Model", "ECE FP32", "ECE INT8", "NLL", "Brier", "Acc@100\\%", "Acc@90\\%", "Acc@80\\%"],
                  rows[:-1], "llrrrrrrr", size="\\scriptsize", note="Acc@$c$: accuracy on the $c$\\% most confident test predictions (pooled runs).")

    # ------------------------------------------------------------------ imbalance (ZPDD)
    rows = []
    if "zp" in dss:
        t = best_t.get("zp", "resnet101")
        for run, nm in (("ce", "CE"), ("ce_cw", "CE + class weights"), ("ce_bal", "CE + balanced sampling"),
                        (f"kd_scratch_{t}", "KD"), (f"kd_scratch_{t}_cw", "KD + class weights"), (f"kd_scratch_{t}_bal", "KD + balanced sampling")):
            d, _ = grp("zp", "student", "S2_Small", run)
            if d.empty:
                continue
            y, lg = pooled(d)
            if y is None:
                continue
            m = classification_metrics(lg, y, int(y.max()) + 1)
            rec = m["per_class"]["recall"]
            rows.append([nm, pm(stat("zp", "student", "S2_Small", run, "macro_f1"))] + [f"{100*r:.1f}" for r in rec])
        if rows:
            classes = (audit or {}).get("zp", {}).get("classes", ["c0", "c1", "c2", "c3"])
            tex_table(os.path.join(out, "tables", "tab_imb.tex"), ["ZPDD, S2\\_Small", "Macro-F1"] + [f"Recall {c.replace('_',' ')}" for c in classes],
                      rows, "l" + "r" * (1 + len(classes)), size="\\scriptsize", note="Recall computed on the pooled out-of-fold predictions (all " + str(n_zp_img) + " images).")

    # ------------------------------------------------------------------ quantisation analysis
    qa = jl_or("quant_analysis.json") or {}
    rows = []
    for k, v in qa.items():
        bc = v.get("batch_consistency_int8", {})
        for bs, r in bc.items():
            rows.append([k.replace("_", " "), bs, f"{r['max_abs_logit_diff']:.2e}", f"{r['max_prob_diff']:.2e}", r["pred_flips"], r["n"]])
        sc = v.get("schemes", {})
        for name, r in sc.items():
            if "metrics" in r:
                M[f"scheme-{k.replace(':','-')}-{name}-acc"] = f"{100*r['metrics']['acc']:.1f}"
        b64 = bc.get("bs64")
        if b64:
            M[f"bc-{k.replace(':','-')}-flips64"] = b64["pred_flips"]; M[f"bc-{k.replace(':','-')}-maxdiff64"] = f"{b64['max_abs_logit_diff']:.1e}"
    if rows:
        tex_table(os.path.join(out, "tables", "tab_batch.tex"), ["Model", "Batch", "Max $|\\Delta\\,\\mathrm{logit}|$", "Max $|\\Delta p|$", "Flips", "$n$"],
                  rows, "llrrrr", size="\\scriptsize", note="Same images processed at batch size 1 versus the given batch size, INT8 dynamic quantisation.")
    rows = []
    for k, v in qa.items():
        sc = v.get("schemes", {})
        if not sc:
            continue
        r = [k.replace("_", " ")]
        for name in ("fp32", "dynamic_default", "dynamic_per_channel", "dynamic_fp16", "sim_W8A8", "sim_W6A8", "sim_W4A8"):
            r.append(f"{100*sc[name]['metrics']['acc']:.1f}" if name in sc and "metrics" in sc[name] else "--")
        rows.append(r)
    if rows:
        tex_table(os.path.join(out, "tables", "tab_schemes.tex"),
                  ["Model", "FP32", "INT8 per-tensor", "INT8 per-channel", "FP16 dyn.", "sim. W8A8", "sim. W6A8", "sim. W4A8"], rows, "lrrrrrrr",
                  size="\\scriptsize", note="Test accuracy (\\%), seed 42. sim.: fake-quantised linear layers (per-tensor symmetric weights, dynamic 7-bit activations).")
    # layer sensitivity figure
    for k, v in qa.items():
        if "layer_sensitivity" not in v:
            continue
        ls = pd.DataFrame(v["layer_sensitivity"]["rows"])
        acts = pd.DataFrame(v.get("activation_stats", []))
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.2))
        axes[0].bar(range(len(ls)), ls.kl_fp32_to_q, color=[PAL[["to_qkv", "to_out", "net.1", "net.4"].index(next((t for t in ["to_qkv", "to_out", "net.1", "net.4"] if t in n), "to_qkv"))] if any(t in n for t in ["to_qkv", "to_out", "net.1", "net.4"]) else PAL[7] for n in ls.layer])
        axes[0].set_yscale("log"); axes[0].set_xlabel("linear layer (input $\\rightarrow$ output)"); axes[0].set_ylabel("KL(FP32 $\\|$ one-layer INT8)")
        if not acts.empty:
            axes[1].bar(range(len(acts)), acts.outlier_ratio, color=PAL[2]); axes[1].set_ylabel("abs-max / p99.9 of input")
            axes[1].set_xlabel("linear layer")
        fig.suptitle(k.replace("_", " "), fontsize=7); fig.tight_layout()
        fig.savefig(os.path.join(out, "figs", f"quant_sensitivity_{k.replace(':','_')}.pdf")); plt.close(fig)

    # ------------------------------------------------------------------ win/draw/loss
    rows = []
    for ds in dss:
        w = d_ = l = 0
        for s in STUD:
            for t in TEACH:
                da = sel(df, ds=ds, arch=s, run="ce", kind="student"); db = sel(df, ds=ds, arch=s, run=f"kd_scratch_{t}", kind="student")
                da = da[~da.proto.str.endswith("orig")]; db = db[~db.proto.str.endswith("orig")]
                pa = {(r.proto, r.seed): r.path for r in da.itertuples()}; pb = {(r.proto, r.seed): r.path for r in db.itertuples()}
                keys = sorted(set(pa) & set(pb))
                if not keys:
                    continue
                Y, A, Bp = [], [], []
                for k in keys:
                    x = preds(pa[k]); z = preds(pb[k])
                    if x is None or z is None:
                        continue
                    Y.append(x["y"]); A.append(x["cls"].argmax(1)); Bp.append(z["cls"].argmax(1))
                if not Y:
                    continue
                y, a_, b_ = _pool_seeds(ds, Y, A, Bp); K = int(y.max() + 1)
                dm, lo, hi, _ = paired_bootstrap_delta(y, a_, b_, K)
                if lo > 0:
                    w += 1
                elif hi < 0:
                    l += 1
                else:
                    d_ += 1
        rows.append([DS_NAME[ds], w, d_, l])
        M[f"{ds}-wdl"] = f"{w}/{d_}/{l}"
    tex_table(os.path.join(out, "tables", "tab_wdl.tex"), ["Dataset", "Wins", "Ties", "Losses"], rows, "lrrr",
              note="DeiT-KD vs CE with the same budget, 3 students $\\times$ 3 teachers per dataset; win/loss = paired-bootstrap 95\\% CI of $\\Delta$macro-F1 excludes 0.")

    # ------------------------------------------------------------------ attention example figure
    for ds in dss:
        p = glob.glob(os.path.join(R, f"attn_examples_{ds}*.npz"))
        if not p:
            continue
        d = np.load(p[0])
        keys = [k for k in ("teacher_gradcam", "S2_ce", "S2_kd", "S2_qakd") if k in d.files]
        n = min(4, len(d["imgs"]))
        fig, axes = plt.subplots(n, 1 + len(keys), figsize=(1.2 * (1 + len(keys)), 1.2 * n), squeeze=False)
        for i in range(n):
            axes[i, 0].imshow(d["imgs"][i]); axes[i, 0].axis("off")
            # maps cover the eval centre crop: Resize(256->240) + CenterCrop(224) = pixels [8, 232) of 240,
            # i.e. [8.53, 247.47] in the 256-px cached image (np.kron upsampling drew a 252-px map from pixel 0)
            lo, hi = 8 * 256 / 240 - 0.5, 232 * 256 / 240 - 0.5
            for j, k in enumerate(keys):
                axes[i, j + 1].imshow(d["imgs"][i]); axes[i, j + 1].imshow(d[k][i], alpha=0.55, cmap="jet", interpolation="nearest", extent=(lo, hi, hi, lo))
                axes[i, j + 1].set_xlim(-0.5, d["imgs"].shape[2] - 0.5); axes[i, j + 1].set_ylim(d["imgs"].shape[1] - 0.5, -0.5)
                axes[i, j + 1].axis("off")
                if i == 0:
                    axes[i, j + 1].set_title(k.replace("_", " ").replace("teacher gradcam", "Teacher Grad-CAM"), fontsize=5)
        fig.tight_layout(); fig.savefig(os.path.join(out, "figs", f"attention_{ds}.pdf")); plt.close(fig)

    M["nruns"] = len(df)
    try:
        error_gallery(root, out, best_t, M)
    except Exception as e:
        print("error gallery failed:", repr(e))
    M.write(os.path.join(out, "results_macros.tex"))
    print("analysis complete ->", out)



def error_gallery(root, out, best_t, M, n_show=12):
    """ pooled out-of-fold confusion matrix and misclassified ZPDD images of the INT8 S2_Small
    (QAKD, falling back to DeiT-KD) model. Needs the image cache (qvit_work/cache), i.e. the work folder, not the zip."""
    meta_p = os.path.join(root, "cache", "zp_meta.json"); arr_p = os.path.join(root, "cache", "zp_256.u8")
    if not (os.path.exists(meta_p) and os.path.exists(arr_p)):
        print("error gallery skipped: no ZPDD image cache in", root); return
    meta = jl(meta_p); arr = np.lib.format.open_memmap(arr_p, mode="r")
    classes = meta["classes"]; t = best_t.get("zp", "resnet101")
    for run in (f"qakd_{t}", f"kd_scratch_{t}"):
        files = sorted(glob.glob(os.path.join(root, "runs", "zp_f*", "student_S2_Small", run, "s42", "preds_test_int8.npz")))
        if len(files) == 5:
            break
    else:
        print("error gallery skipped: ZPDD INT8 predictions not found"); return
    ids, ys, ps = [], [], []
    for f in files:
        d = np.load(f); ids.append(d["ids"]); ys.append(d["y"]); ps.append(softmax(d["cls"]))
    ids, y, P = np.concatenate(ids), np.concatenate(ys), np.concatenate(ps)
    pred = P.argmax(1); conf = P.max(1); K = len(classes)
    cm = np.zeros((K, K), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    wrong = np.where(pred != y)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:n_show]
    run_lab = "QAKD" if run.startswith("qakd") else "DeiT-KD"; n_err = int((pred != y).sum())
    M["zp-err-n"] = n_err; M["zp-err-total"] = int(len(y)); M["zp-err-run"] = run_lab
    ncol = 6; nrow = int(np.ceil(len(wrong) / ncol)) if len(wrong) else 0
    fig = plt.figure(figsize=(7.2, 2.4 + 1.25 * nrow))
    gs = fig.add_gridspec(1 + nrow, ncol, height_ratios=[2.2] + [1.25] * nrow)
    ax = fig.add_subplot(gs[0, 1:5])
    ax.imshow(cm, cmap="Blues")
    short = [c.replace("Incident_climatique", "Climatic").replace("_", " ") for c in classes]
    ax.set_xticks(range(K)); ax.set_xticklabels(short, fontsize=6, rotation=20); ax.set_yticks(range(K)); ax.set_yticklabels(short, fontsize=6)
    ax.set_xlabel("Predicted", fontsize=7); ax.set_ylabel("True", fontsize=7)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=6, color="w" if cm[i, j] > cm.max() / 2 else "k")
    ax.set_title(f"ZPDD out-of-fold, S2_Small INT8 ({run_lab}): {n_err} errors / {len(y)}", fontsize=7)
    for k, w in enumerate(wrong):
        a = fig.add_subplot(gs[1 + k // ncol, k % ncol])
        a.imshow(arr[ids[w]]); a.axis("off")
        a.set_title(f"T: {short[y[w]]}\nP: {short[pred[w]]} ({conf[w]:.2f})", fontsize=5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figs", "errors_zp.pdf")); plt.close(fig)

def macro_roc(y, logits):
    from sklearn.metrics import roc_curve, roc_auc_score
    p = softmax(logits); K = p.shape[1]
    grid = np.linspace(0, 1, 201); tprs = []; aucs = []
    for k in range(K):
        yk = (y == k).astype(int)
        if yk.sum() == 0 or yk.sum() == len(yk):
            continue
        f, t, _ = roc_curve(yk, p[:, k]); tprs.append(np.interp(grid, f, t)); aucs.append(roc_auc_score(yk, p[:, k]))
    return grid, np.mean(tprs, 0), float(np.mean(aucs))


def jdump_local(o, p):
    with open(p, "w") as f:
        json.dump(o, f, indent=1, default=float)


if __name__ == "__main__":
    main()
