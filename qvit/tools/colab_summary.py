"""Compact summary of a run_all.py work directory (all seeds, all datasets), for building the paper tables.

    python colab_summary.py <work_dir> <out.json>
"""
import os, sys, json, glob, math
import numpy as np

W, OUT = sys.argv[1], sys.argv[2]
ZP = ["zp_f0", "zp_f1", "zp_f2"]
SEEDS = [42, 123, 2024]
R = lambda v, n=2: None if v is None else round(float(v), n)


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def rd(proto, ka, mode, seed):
    return os.path.join(W, "runs", proto, ka, mode, f"s{seed}")


def load(d, prec):
    p = os.path.join(d, f"preds_test_{prec}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    if "cls" not in z.files:
        return None
    return np.asarray(z["ids"]).astype(str), np.asarray(z["y"]), np.asarray(z["cls"], dtype=np.float64)


CACHE = {}


def get(ds, ka, mode, seed, prec="fp32"):
    key = (ds, ka, mode, seed, prec)
    if key in CACHE:
        return CACHE[key]
    protos = ZP if ds == "zp" else [ds]
    ids, y, lg, fa = [], [], [], []
    for pr in protos:
        r = load(rd(pr, ka, mode, seed), prec)
        if r is None:
            CACHE[key] = None; return None
        i, yy, l = r
        ids += [f"{pr}:{x}" for x in i]; y.append(yy); lg.append(l); fa.append(100 * float((l.argmax(1) == yy).mean()))
    ids = np.array(ids); y = np.concatenate(y); lg = np.concatenate(lg); o = np.argsort(ids, kind="stable")
    out = dict(ids=ids[o], y=y[o], pred=lg[o].argmax(1), prob=softmax(lg[o]), fa=fa)
    CACHE[key] = out
    return out


def macro_f1(y, pred, labels):
    f = []
    for c in labels:
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def ece(prob, y, bins=15):
    conf = prob.max(1); pred = prob.argmax(1); corr = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(e)


def mcnemar(cb, ca):
    """n10: B right & A wrong; n01: the reverse; two-sided exact p."""
    n10 = int(np.sum(cb & ~ca)); n01 = int(np.sum(~cb & ca)); n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    return n10, n01, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_f1(y, pa, pb, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(y); labels = np.unique(y)
    idx = rng.integers(0, n, (B, n)); Y = y[idx]; A = pa[idx]; Bp = pb[idx]
    def mf(P):
        f = []
        for c in labels:
            yc = Y == c; pc = P == c
            tp = (yc & pc).sum(1); fp = (~yc & pc).sum(1); fn = (yc & ~pc).sum(1)
            f.append(np.where(tp == 0, 0.0, 2 * tp / np.maximum(2 * tp + fp + fn, 1)))
        return np.mean(f, 0)
    d = mf(Bp) - mf(A)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def summ(p):
    labels = np.unique(p["y"])
    return dict(n=len(p["y"]), k=int((p["pred"] == p["y"]).sum()), acc=R(100 * (p["pred"] == p["y"]).mean()),
                f1=R(100 * macro_f1(p["y"], p["pred"], labels)), ece=R(100 * ece(p["prob"], p["y"])),
                fa=[R(a) for a in p["fa"]])


# ---------------------------------------------------------------- configurations present
cfgs = {}
for ds, proto in (("tw", "tw"), ("zp", "zp_f0"), ("pv", "pv"), ("zp_orig", "zp_orig")):
    out = []
    for d in sorted(glob.glob(os.path.join(W, "runs", proto, "*", "*"))):
        ka, mode = d.split(os.sep)[-2:]
        out.append(f"{ka}/{mode}")
    cfgs[ds] = out

S = {}          # ds -> "ka/mode" -> {"fp32": {seed: summ}, "int8": {...}}
Q = {}          # ds -> "ka/mode" -> {seed: [dacc, flips, n10, n01, p]}
CONF = {}
for ds, lst in cfgs.items():
    S[ds] = {}; Q[ds] = {}
    for c in lst:
        ka, mode = c.split("/")
        S[ds][c] = {}; Q[ds][c] = {}
        for prec in ("fp32", "int8"):
            S[ds][c][prec] = {}
            for s in SEEDS:
                p = get(ds, ka, mode, s, prec)
                if p is not None:
                    S[ds][c][prec][s] = summ(p)
        for s in SEEDS:
            a, b = get(ds, ka, mode, s, "fp32"), get(ds, ka, mode, s, "int8")
            if a is None or b is None:
                continue
            assert np.array_equal(a["ids"], b["ids"])
            ca, cb = a["pred"] == a["y"], b["pred"] == b["y"]
            n10, n01, pv = mcnemar(cb, ca)
            Q[ds][c][s] = [R(100 * (cb.mean() - ca.mean())), int(np.sum(a["pred"] != b["pred"])), n10, n01, R(pv, 4)]
        # metrics.json fallback (zp_orig etc. may lack preds)
        if not S[ds][c]["fp32"]:
            for s in SEEDS:
                mj = os.path.join(rd(ds if ds != "zp" else "zp_f0", ka, mode, s), "metrics.json")
                if os.path.exists(mj):
                    m = json.load(open(mj)).get("test_fp32", {}).get("cls")
                    if m:
                        S[ds][c]["fp32"][s] = dict(n=m["n"], k=m["n_correct"], acc=R(100 * m["acc"]))
        cj = os.path.join(rd(ds if ds != "zp" else "zp_f0", ka, mode, 42), "config.json")
        if os.path.exists(cj):
            j = json.load(open(cj))
            CONF[f"{ds}|{c}"] = {k: j.get(k) for k in ("epochs", "lr", "wd", "warmup", "bs", "batch_size", "patience",
                                                        "alpha", "tau", "pretrained", "label_smoothing") if k in j}

# ---------------------------------------------------------------- paired comparisons (FP32, per seed)
B_ = "baseline_"
pairs = []
for st in ("deit_tiny_distilled", "deit_small_distilled"):
    for t in ("resnet101", "alexnet", "vgg19"):
        pairs.append((f"{B_}{st}/ce", f"{B_}{st}/kd_scratch_{t}"))
    for t in ("resnet101", "alexnet", "vgg19"):                       # student (CE) vs teacher
        pairs.append((f"teacher_{t}/ce", f"{B_}{st}/ce"))
pairs += [(f"{B_}deit_tiny/ce", f"{B_}deit_tiny_distilled/ce"), (f"{B_}deit_small/ce", f"{B_}deit_small_distilled/ce")]
for b in ("mobilenetv3_large", "efficientnet_lite0", "shufflenetv2", "mobilevit_xs", "tinyvit_5m", "deit_tiny", "deit_small"):
    pairs.append((f"{B_}{b}/ce", f"{B_}deit_tiny_distilled/ce"))
pairs.append((f"{B_}deit_tiny_distilled/ce", f"{B_}deit_small_distilled/ce"))
C = {}
for ds in ("tw", "zp", "pv"):
    C[ds] = {}
    for a, b in pairs:
        res = {}
        for s in SEEDS:
            sa = 42 if a.startswith("teacher_") else s
            pa = get(ds, *a.split("/"), sa); pb = get(ds, *b.split("/"), s)
            if pa is None or pb is None:
                continue
            assert np.array_equal(pa["ids"], pb["ids"]) and np.array_equal(pa["y"], pb["y"])
            ca, cb = pa["pred"] == pa["y"], pb["pred"] == pb["y"]
            n10, n01, p = mcnemar(cb, ca)
            labels = np.unique(pa["y"])
            lo, hi = boot_f1(pa["y"], pa["pred"], pb["pred"])
            res[s] = [R(100 * (cb.mean() - ca.mean())),
                      R(100 * (macro_f1(pa["y"], pb["pred"], labels) - macro_f1(pa["y"], pa["pred"], labels))),
                      n10, n01, R(p, 4), R(100 * lo), R(100 * hi)]
        if res:
            C[ds][f"{b} vs {a}"] = res

# ---------------------------------------------------------------- bench, env, audit
def jl(name):
    p = os.path.join(W, "results", name)
    return json.load(open(p)) if os.path.exists(p) else None

bench_static = [{k: x.get(k) for k in ("name", "params", "macs", "size_fp32_MiB", "size_int8_MiB", "error")} for x in (jl("bench_static.json") or [])]
bench_cpu = [{k: (R(x[k], 2) if isinstance(x.get(k), float) else x.get(k)) for k in ("name", "fmt", "bs", "threads", "lat_ms_per_img_median", "peak_rss_minus_baseline_MiB")}
             for x in (jl("bench_cpu.json") or []) if "lat_ms_per_img_median" in x]
bench_gpu = [{k: (R(x[k], 3) if isinstance(x.get(k), float) else x.get(k)) for k in x if not isinstance(x.get(k), (list, dict))} for x in (jl("bench_gpu.json") or [])]
env = jl("env.json") or {}
env = {k: v for k, v in env.items() if not isinstance(v, (list, dict)) or k in ("gpu",)}
audit = jl("dataset_audit.json") or {}
A = {}
for ds, A0 in audit.items():
    if not isinstance(A0, dict):
        continue
    a = {k: A0.get(k) for k in ("n_images", "n_groups", "near_dup_pairs", "n_sessions")}
    a["n_classes"] = len(A0.get("classes", []))
    a["protocols"] = {}
    for pr, P in (A0.get("protocols") or {}).items():
        try:
            a["protocols"][pr] = dict(counts={s: sum(P["counts"][s].values()) for s in ("train", "val", "test")},
                                      leak=[P["leakage"]["test"]["sharing_group_with_train"], P["leakage"]["test"]["n"]],
                                      leak_indep=P.get("leakage_independent_check", {}).get("test", {}).get("sharing_group_with_train"))
        except Exception as e:
            a["protocols"][pr] = repr(e)
    A[ds] = a

json.dump(dict(cfgs=cfgs, S=S, Q=Q, C=C, conf=CONF, bench_static=bench_static, bench_cpu=bench_cpu, bench_gpu=bench_gpu,
               env=env, audit=A), open(OUT, "w"), separators=(",", ":"))
print("written", OUT, os.path.getsize(OUT), "bytes")
