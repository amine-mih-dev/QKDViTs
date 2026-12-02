"""One-command experiment suite for the QViT.

    python run_all.py --data_root "<path>\\tomato" --smoke     (5-15 min check)
    python run_all.py --data_root "<path>\\tomato" --tier 1    (essential)
    python run_all.py --data_root ... --tier 2                                                    (additional)

Every job is resumable: finished jobs (metrics.json present) are skipped, so the command can be re-run
after an interruption.  Results (no checkpoints) are packed into <work>/qvit_results.zip at the end.
"""
import os, sys, json, argparse, time, traceback, glob, zipfile, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qvit.common import setup_logging, jdump, jload, env_report, LOG

STUDENTS = ["S1_Green", "S2_Small", "S3_Base"]
TEACHERS = ["resnet101", "alexnet", "vgg19"]
BASELINES = ["mobilenetv3_large", "efficientnet_lite0", "shufflenetv2", "mobilevit_xs", "tinyvit_5m",
             "deit_tiny", "deit_small"]
SEEDS = [42, 123, 2024]

TIER1 = ["env", "prepare", "arch", "weights", "lrprobe", "teachers", "pstudents", "core", "select", "controls", "qakd", "baselines", "zp_orig",
         "zp_session",
         "quant", "bench", "pack"]
TIER2 = ["kdvariants", "imbalance", "grid", "onnx", "extras", "pack"]
TIER3 = ["controls_all", "pack"]
# one-day preset for a laptop without an NVIDIA GPU: Taiwan + ZPDD only, 1 seed, essential items only
DAY = ["env", "prepare", "arch", "weights", "lrprobe", "teachers", "core", "select", "baselines", "zp_orig", "quant",
       "bench", "pack"]
DAY_STUDENTS = ["S2_Small"]            # S1_Green has the same compute as S2_Small; it and S3_Base go to the GPU run
DAY_TEACHERS = ["resnet101", "alexnet"]  # both trained (teacher table); day KD uses ResNet-101 only
DAY_KD_TEACHERS = ["resnet101"]
# pretrained compact ViT students (ImageNet DeiT with distillation token)
PT_STUDENTS = ["deit_tiny_distilled", "deit_small_distilled"]
PT_LR = 1e-4
# laptop run for the pretrained students: Taiwan + ZPDD, 1 seed, KD from ResNet-101 (trained longer)
PTDAY = ["env", "prepare", "arch", "weights", "teachers", "pstudents", "zp_orig", "bench", "pack"]
PROBE_LRS = [1e-4, 3e-4, 1e-3]         # student learning-rate probe (S2_Small, CE, short run, chosen on validation)
PROBE_EPOCHS = 10

PRESETS = dict(
    full=dict(pv_epochs=50, small_epochs=100, teacher_epochs=40, ft_epochs_pv=15, ft_epochs_small=50),
    lite=dict(pv_epochs=20, small_epochs=60, teacher_epochs=15, ft_epochs_pv=8, ft_epochs_small=25),
    # day: batch 16 instead of 64 -> same compute per epoch but 4x more optimiser updates on the small datasets
    day=dict(pv_epochs=10, small_epochs=40, teacher_epochs=10, ft_epochs_pv=5, ft_epochs_small=15, bs=16),
    ptday=dict(pv_epochs=10, small_epochs=40, teacher_epochs=20, ft_epochs_pv=5, ft_epochs_small=25, bs=16),
)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--work", default=None, help="output folder (default <data_root>/qvit_work)")
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--stages", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=["tw", "zp", "pv"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pv_epochs", type=int, default=50)
    ap.add_argument("--small_epochs", type=int, default=100)
    ap.add_argument("--teacher_epochs", type=int, default=40)
    ap.add_argument("--ft_epochs_pv", type=int, default=15)
    ap.add_argument("--ft_epochs_small", type=int, default=50)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--cpu_threads", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--no_gpu_cache", action="store_true")
    ap.add_argument("--preset", default="full", choices=["full", "lite", "day", "ptday"],
                    help="lite = reduced budget for machines without an NVIDIA GPU (1 seed, fewer epochs/arms); "
                         "day = essential items only, Taiwan + ZPDD, about one day on a laptop CPU")
    ap.add_argument("--estimate_only", action="store_true", help="only time the models and project the run time")
    # training recipe.  The authors' recipe (students lr 1e-5 from scratch, no warm-up; ResNet-101 lr 1e-3) left the
    # students at ~38 % training accuracy after 20 epochs on Taiwan (run of 27 Oct 2026), so by default the student lr
    # is chosen on validation by the 'lrprobe' stage, with a linear warm-up, and teachers are fine-tuned at 1e-4.
    ap.add_argument("--orig_recipe", action="store_true", help="authors' original learning rates (for comparison)")
    ap.add_argument("--student_lr", type=float, default=None, help="fix the student lr (skips the probe result)")
    ap.add_argument("--student_warmup", type=int, default=5, help="warm-up epochs for the students")
    ap.add_argument("--teacher_lr", type=float, default=1e-4)
    ap.add_argument("--cache_dir", default=None, help="image cache folder (default <work>/cache); e.g. a local disk on Colab")
    ap.add_argument("--prune_ckpt", action="store_true",
                    help="delete best.pt of runs that no later stage reloads (saves ~90 %% of the disk space)")
    a = ap.parse_args()
    # only change values the user did not set explicitly on the command line
    given = {x.split("=")[0] for x in sys.argv[1:] if x.startswith("--")}
    if a.preset != "full":
        for k, v in PRESETS[a.preset].items():
            if "--" + k not in given:
                setattr(a, k, v)
    if a.preset in ("day", "ptday") and "--datasets" not in given:
        a.datasets = ["tw", "zp"]
    return a


LITE_BASELINES = ["mobilenetv3_large", "efficientnet_lite0", "deit_tiny", "deit_small"]
DAY_BASELINES = ["mobilenetv3_large", "efficientnet_lite0", "deit_tiny"]


def _timm_ok(arch):
    from qvit.models import BASELINES as SPECS
    if SPECS.get(arch, "").startswith("tv:"):
        return True
    try:
        import timm  # noqa: F401
        return True
    except Exception:
        return False


class Ctx:
    def __init__(self, a, dry=False):
        self.a = a
        self.work = a.work or os.path.join(a.data_root, "qvit_work" + ("_smoke" if a.smoke else ""))
        self.paths = dict(cache=getattr(a, "cache_dir", None) or os.path.join(self.work, "cache"), splits=os.path.join(self.work, "splits"),
                          runs=os.path.join(self.work, "runs"), results=os.path.join(self.work, "results"),
                          logs=os.path.join(self.work, "logs"))
        self.dry = dry                 # dry run: jobs are only recorded (used by the time estimate)
        self.planned = []
        if not dry:
            for p in self.paths.values():
                os.makedirs(p, exist_ok=True)
        from qvit.common import pick_device
        self.device = pick_device()
        self.errors = []
        self.skipped = []
        self.smoke = a.smoke
        self.preset = getattr(a, "preset", "full")
        self.lite = self.preset == "lite"
        self.day = self.preset == "day"
        self.ptday = self.preset == "ptday"
        self.unavailable = set()
        wp = os.path.join(self.paths["results"], "weights.json")
        if os.path.exists(wp):
            self.unavailable = {k for k, v in jload(wp).items() if not v.get("ok")}

    @property
    def baselines(self):
        if self.ptday:
            return []
        return DAY_BASELINES if self.day else LITE_BASELINES if self.lite else BASELINES

    @property
    def students(self):
        return [] if self.ptday else DAY_STUDENTS if self.day else STUDENTS

    @property
    def teachers(self):
        return ["resnet101"] if self.ptday else DAY_TEACHERS if self.day else TEACHERS

    @property
    def kd_teachers(self):
        return DAY_KD_TEACHERS if self.day else TEACHERS

    def student_lr(self, ds):
        """lr for the from-scratch students: --student_lr > lrprobe result (per dataset, else Taiwan) > 3e-4."""
        if self.a.orig_recipe:
            return 1e-5
        if self.a.student_lr:
            return self.a.student_lr
        p = os.path.join(self.paths["results"], "student_lr.json")
        if os.path.exists(p):
            j = jload(p)
            for k in (ds, "tw"):
                if k in j:
                    return float(j[k])
        return 3e-4

    # ---- protocol helpers
    def protos(self, ds):
        if ds == "zp":
            from qvit.data import ZP_FOLDS
            return [f"zp_f{k}" for k in range(1 if self.smoke else ZP_FOLDS)]
        return [ds]

    def seeds(self, proto):
        if self.smoke or self.lite or self.day or self.ptday:
            return [42]
        return SEEDS                     # 3 seeds everywhere (ZPDD: 3 folds x 3 seeds)

    def ds_of(self, proto):
        return proto.split("_")[0]

    def split_csv(self, proto):
        return os.path.join(self.paths["splits"], f"{proto}.csv")

    def epochs(self, proto, kind="student"):
        if self.smoke:
            return 1
        ds = self.ds_of(proto)
        if kind == "teacher":
            return self.a.teacher_epochs
        if kind == "baseline":
            return self.a.ft_epochs_pv if ds == "pv" else self.a.ft_epochs_small
        return self.a.pv_epochs if ds == "pv" else self.a.small_epochs

    def run_dir(self, proto, kind, arch, mode, seed, teacher=None, suffix=""):
        name = mode + (f"_{teacher}" if teacher else "") + suffix
        return os.path.join(self.paths["runs"], proto, f"{kind}_{arch}", name, f"s{seed}")

    def teacher_ckpt(self, proto, t):
        return os.path.join(self.run_dir(proto, "teacher", t, "ce", 42), "best.pt")

    def cfg(self, proto, kind, arch, mode, seed, teacher=None, suffix="", **kw):
        ds = self.ds_of(proto)
        base = dict(ds=ds, proto=proto, kind=kind, arch=arch, mode=mode, seed=seed, bs=self.a.bs,
                    split_csv=self.split_csv(proto), smoke=self.smoke, gpu_cache=not self.a.no_gpu_cache,
                    out=self.run_dir(proto, kind, arch, mode, seed, teacher, suffix), T=1.0, alpha=0.4, lam=1.0)
        if kind == "teacher":   # original code: ResNet-101 lr 1e-3 wd 1e-3; AlexNet / VGG-19 lr 3e-4 wd 1e-2
            lr, wd = (1e-3, 1e-3) if arch == "resnet101" else (3e-4, 1e-2)
            if not self.a.orig_recipe:
                lr = self.a.teacher_lr
            base.update(lr=lr, wd=wd, warmup=0, epochs=self.epochs(proto, "teacher"), patience=10, pretrained=True)
            # INT8 test of the CNN teachers on PlantVillage only measured the (FP32) convolutions on a slow CPU
            # (about 1 h per teacher on Colab); teachers are FP32 references, so it is skipped there.
            if ds == "pv":
                base["eval_int8"] = False
        elif kind == "baseline":
            base.update(lr=2e-4, wd=1e-2, warmup=0, epochs=self.epochs(proto, "baseline"), patience=10, pretrained=True)
        else:                   # original code: AdamW lr 1e-5, wd 1e-2, cosine over the epochs, no warm-up
            base.update(lr=self.student_lr(ds), wd=1e-2, warmup=0 if self.a.orig_recipe else self.a.student_warmup,
                        epochs=self.epochs(proto), patience=15, pretrained=False)
        base["select"] = "val_loss"
        if teacher:
            base.update(teacher=teacher, teacher_ckpt=self.teacher_ckpt(proto, teacher))
        if self.smoke:      # code check only: no ImageNet downloads (those happen in the 'weights' stage of the real run)
            base.update(warmup=0, patience=99, pretrained=False)
        base.update(kw)
        return base

    def job(self, cfg):
        if self.dry:
            self.planned.append(cfg)
            return {}
        from qvit.train import run
        if os.path.exists(os.path.join(cfg["out"], "metrics.json")):
            return jload(os.path.join(cfg["out"], "metrics.json"))
        rel = os.path.relpath(cfg['out'], self.paths['runs'])
        need = {cfg["arch"]} if cfg.get("pretrained") else set()
        if need & self.unavailable:
            LOG.info(f"SKIP {rel}: ImageNet weights for {sorted(need & self.unavailable)} could not be downloaded")
            self.skipped.append(dict(job=cfg["out"], reason="weights unavailable"))
            jdump(self.skipped, os.path.join(self.paths["logs"], "skipped.json"))
            return None
        if cfg["kind"] == "baseline" and not _timm_ok(cfg["arch"]):
            LOG.info(f"SKIP {rel}: the 'timm' package is not installed")
            self.skipped.append(dict(job=cfg["out"], reason="timm not installed"))
            jdump(self.skipped, os.path.join(self.paths["logs"], "skipped.json"))
            return None
        if cfg.get("teacher_ckpt") and not os.path.exists(cfg["teacher_ckpt"]):
            LOG.info(f"SKIP {rel}: teacher checkpoint missing ({cfg['teacher']} not trained)")
            self.skipped.append(dict(job=cfg["out"], reason="teacher missing"))
            jdump(self.skipped, os.path.join(self.paths["logs"], "skipped.json"))
            return None
        if cfg.get("init_ckpt") and not os.path.exists(cfg["init_ckpt"]):
            LOG.info(f"SKIP {rel}: phase-1 checkpoint missing")
            self.skipped.append(dict(job=cfg["out"], reason="init checkpoint missing"))
            jdump(self.skipped, os.path.join(self.paths["logs"], "skipped.json"))
            return None
        LOG.info(f"RUN {rel}")
        try:
            r = run(cfg, self.paths, self.device)
            if self.a.prune_ckpt and not self.ckpt_needed(cfg):
                try:
                    os.remove(os.path.join(cfg["out"], "best.pt"))
                except OSError:
                    pass
            t = r["test_fp32"]["cls"]
            LOG.info(f"  -> test acc {t['acc']:.4f} ({t['n_correct']}/{t['n']}), macro-F1 {t['macro_f1']:.4f}")
            return r
        except Exception as e:
            LOG.info("  !! FAILED: " + repr(e))
            self.errors.append(dict(job=cfg["out"], error=repr(e), tb=traceback.format_exc()))
            jdump(self.errors, os.path.join(self.paths["logs"], "errors.json"))
            return None

    def ckpt_needed(self, cfg):
        """Checkpoints reloaded later: teachers (KD), phase-1 control runs (initialisation), and seed-42 runs of the
        first protocol of each dataset (quant / onnx / extras use only those)."""
        if cfg["kind"] == "teacher" or os.path.basename(os.path.dirname(cfg["out"])).endswith("_ctrlE"):
            return True
        return cfg["seed"] == 42 and cfg["proto"] in [self.protos(d)[0] for d in self.a.datasets]

    def best_teacher(self, proto):
        p = os.path.join(self.paths["results"], "best_teacher.json")
        if os.path.exists(p):
            return jload(p).get(self.ds_of(proto), "resnet101")
        return "resnet101"


# =============================================================================== stages
def st_env(c):
    jdump(env_report(), os.path.join(c.paths["results"], "env.json"))
    LOG.info(json.dumps(env_report()))


def st_prepare(c):
    from qvit.data import (build_cache, open_cache, compute_hashes, make_groups, make_protocols,
                           write_split_csv, leakage_report, class_counts)
    audit = {}
    for ds in c.a.datasets:
        build_cache(ds, c.a.data_root, c.paths["cache"], limit_per_class=12 if c.smoke else None)
        meta, arr = open_cache(ds, c.paths["cache"])
        H = compute_hashes(arr, c.paths["cache"], ds)
        from qvit.data import ZP_BURST_SEC, ZP_SESSION_SEC
        groups, pairs, n_time = make_groups(meta, H, burst_sec=ZP_BURST_SEC if ds == "zp" else 3)
        sess = make_groups(meta, H, burst_sec=ZP_SESSION_SEC)[0] if ds == "zp" else None
        P = make_protocols(ds, meta, groups, session_groups=sess)
        rep = dict(n_images=meta["n"], classes=meta["classes"], n_groups=len(set(groups)),
                   n_sessions=len(set(sess)) if sess is not None else None,
                   capture_days=sorted({it["time"][:10] for it in meta["items"] if it.get("time")}),
                   near_dup_pairs=len(pairs), time_links=n_time, protocols={})
        # leakage of the ORIGINAL partition (authors' folders), if any
        if any(it["orig_split"] for it in meta["items"]):
            orig = [(i, it["orig_split"]) for i, it in enumerate(meta["items"])]
            rep["original_partition"] = dict(counts=class_counts(meta, orig), leakage=leakage_report(meta, groups, pairs, orig))
        # independent, looser criterion (pHash <= 12 OR same class within 30 s) so that the leakage check is not
        # computed with the same rule that built the groups (otherwise it is 0 by construction)
        # (ZPDD: capture-session criterion, gaps > 5 min; others: pHash <= 12 or same class within 30 s)
        g_chk, p_chk, _ = make_groups(meta, H, phash_thr=12, burst_sec=ZP_SESSION_SEC if ds == "zp" else 30)
        for name, assign in P.items():
            write_split_csv(c.split_csv(name), meta, sess if name.startswith("zp_sess") else groups, assign)
            gg = sess if name.startswith("zp_sess") else groups
            rep["protocols"][name] = dict(counts=class_counts(meta, assign), leakage=leakage_report(meta, gg, pairs, assign),
                                          leakage_independent_check=leakage_report(meta, g_chk, p_chk, assign))
        sizes = [it["orig_size"] for it in meta["items"]]
        rep["image_sizes"] = {str(k): int(v) for k, v in zip(*np.unique([f"{a}x{b}" for a, b in sizes], return_counts=True))}
        rep["near_dup_examples"] = [(meta["items"][i]["path"], meta["items"][j]["path"], d) for i, j, d in pairs[:50]]
        audit[ds] = rep
        LOG.info(f"[prepare] {ds}: {meta['n']} imgs, {len(set(groups))} groups, {len(pairs)} near-dup pairs")
    old = os.path.join(c.paths["results"], "dataset_audit.json")
    if os.path.exists(old):
        prev = jload(old); prev.update(audit); audit = prev
    jdump(audit, old)


def st_arch(c):
    from qvit.quant import arch_audit
    rows, layers = arch_audit()
    jdump(rows, os.path.join(c.paths["results"], "arch_audit.json"))
    jdump(layers, os.path.join(c.paths["results"], "quant_layer_tables.json"))
    for r in rows:
        if r["num_classes"] == 10:
            LOG.info(f"[arch] {r['model']} distill={r.get('distill_token')} params={r['params']/1e6:.2f}M "
                     f"fp32={r['size_fp32_MiB']:.1f}MiB int8={r['size_int8_MiB']:.1f}MiB int8frac={r['int8_fraction']:.3f}")


def st_weights(c):
    """Download all ImageNet checkpoints once (resumable); unavailable ones are skipped later, not fatal."""
    from qvit.weights import fetch_all
    from qvit.models import BASELINES as SPECS
    p = os.path.join(c.paths["results"], "weights.json")
    prev = jload(p) if os.path.exists(p) else {}
    todo_t = [t for t in c.teachers if not prev.get(t, {}).get("ok")]
    extra = PT_STUDENTS if c.ptday else ["deit_small"] if c.day else list(dict.fromkeys(["deit_small_distilled"] + PT_STUDENTS))
    todo_b = [b for b in dict.fromkeys(c.baselines + extra) if not prev.get(b, {}).get("ok")]
    prev.update(fetch_all(todo_t, todo_b, SPECS))
    jdump(prev, p)
    c.unavailable = {k for k, v in prev.items() if not v.get("ok")}
    if c.unavailable:
        LOG.info(f"[weights] WARNING - not available (jobs needing them will be skipped): {sorted(c.unavailable)}")


ESTIMATE_JOB_STAGES = ["lrprobe", "teachers", "pstudents", "core", "controls", "qakd", "baselines", "zp_orig", "zp_session",
                       "kdvariants", "imbalance", "grid", "controls_all"]


def _full_counts(c):
    """Image counts of the FULL datasets (file listing only) -> train-split size per protocol."""
    from qvit.data import SCANNERS
    n = {}
    for ds in c.a.datasets:
        try:
            items = SCANNERS[ds](c.a.data_root)
        except Exception as e:
            LOG.info(f"[estimate] cannot scan {ds}: {e!r}"); continue
        n[ds] = dict(all=len(items), orig_train=sum(it["orig_split"] == "train" for it in items))

    def n_train(proto):
        ds = proto.split("_")[0]
        if ds not in n:
            return 0
        if ds == "pv":
            return 0.8 * n[ds]["all"]
        if ds == "tw":
            return n[ds]["orig_train"] * 6 / 7
        if proto == "zp_orig":
            return n[ds]["orig_train"]
        if proto.startswith("zp_sess"):
            return n[ds]["all"] * 0.5 * 5 / 6
        from qvit.data import ZP_FOLDS
        return n[ds]["all"] * (1 - 1 / ZP_FOLDS) * 5 / 6
    return n, n_train


def st_estimate(c):
    """Times every model on this machine and projects the wall-clock time of each tier / preset."""
    import copy as _copy
    from qvit.estimate import measure_all, lookup
    dev = c.device
    bs = c.a.bs if dev.type != "cpu" else 16
    all_b = sorted(set(BASELINES) | set(LITE_BASELINES))
    table = measure_all(dev, STUDENTS, TEACHERS, all_b, bs)
    counts, n_train = _full_counts(c)
    out = dict(device=str(dev), timing_batch=bs, counts=counts,
               sec_per_img={"|".join(str(x) for x in k): v for k, v in table.items()}, plans={})
    lines = [f"Projected wall-clock time on this machine (device = {dev}); upper bounds (no early stopping).", ""]
    # fixed-cost stages (quantisation analysis, CPU benchmarks, ONNX, robustness/explainability), rough
    fixed = dict(quant=0.5, bench=2.0, onnx=1.0, extras=2.0 if dev.type == "cpu" else 0.7)
    for preset in ("full", "lite", "day"):
        a2 = _copy.copy(c.a); a2.smoke = False; a2.preset = preset
        for k, v in PRESETS[preset].items():
            setattr(a2, k, v)
        if preset == "day":
            a2.datasets = [d for d in c.a.datasets if d != "pv"]
        a2.work = os.path.join(c.a.data_root, "qvit_work")
        d = Ctx(a2, dry=True)
        per_stage = {}
        for st in ESTIMATE_JOB_STAGES:
            d.planned = []
            STAGES[st](d)
            h = 0.0
            for cfg in d.planned:
                h += cfg["epochs"] * n_train(cfg["proto"]) * lookup(table, cfg) * 1.08 / 3600
            per_stage[st] = dict(jobs=len(d.planned), hours=round(h, 1))
        if preset == "day":
            per_stage = {s: v for s, v in per_stage.items() if s in DAY}
            tiers = {"day": [s for s in DAY if s in per_stage]}
        else:
            tiers = {"tier1": [s for s in TIER1 if s in per_stage], "tier2": [s for s in TIER2 if s in per_stage],
                     "tier3": [s for s in TIER3 if s in per_stage]}
        tot = {}
        for tn, sts in tiers.items():
            fx = DAY if tn == "day" else TIER1 if tn == "tier1" else TIER2 if tn == "tier2" else []
            tot[tn] = round(sum(per_stage[s]["hours"] for s in sts) + sum(fixed.get(s, 0) for s in fx), 1)
        out["plans"][preset] = dict(stages=per_stage, totals_hours=tot)
        lines.append(f"[{preset.upper()} preset]")
        for st, v in per_stage.items():
            lines.append(f"   {st:13s} {v['jobs']:4d} runs  {v['hours']:9.1f} h")
        for tn, h in tot.items():
            lines.append(f"   => {tn}: {h:8.1f} h  (= {h/24:5.1f} days)")
        lines.append("")
    lines.append("Per-image training cost measured here (ms/img):")
    for k, v in table.items():
        lines.append(f"   {k[0]:8s} {k[1]:22s} {k[2]:5s} {k[3] or '':10s} {v*1000:8.1f}")
    jdump(out, os.path.join(c.paths["results"], "time_estimate.json"))
    txt = "\n".join(lines)
    for p in (os.path.join(c.paths["logs"], "TIME_ESTIMATE.txt"), os.path.join(c.a.data_root, "TIME_ESTIMATE.txt")):
        try:
            with open(p, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        except Exception:
            pass
    LOG.info("\n" + txt)


def st_lrprobe(c):
    """Student learning rate chosen on VALIDATION macro-F1: S2_Small, CE, PROBE_EPOCHS epochs per candidate lr.
    Day preset: Taiwan only (the chosen lr is used for ZPDD too); full/lite: first protocol of every dataset."""
    if c.a.orig_recipe or c.a.student_lr:
        return
    protos = ["tw"] if c.day else [c.protos(ds)[0] for ds in c.a.datasets]
    lrs = [3e-4] if c.smoke else PROBE_LRS
    p = os.path.join(c.paths["results"], "student_lr.json")
    out = jload(p) if os.path.exists(p) else {}
    for proto in protos:
        if not c.dry and not os.path.exists(c.split_csv(proto)):
            continue
        scores = {}
        for lr in lrs:
            r = c.job(c.cfg(proto, "student", "S2_Small", "ce", 42, suffix=f"_probe_lr{lr:g}", lr=lr,
                            epochs=1 if c.smoke else PROBE_EPOCHS, warmup=0 if c.smoke else 2, eval_int8=False))
            if r:
                scores[f"{lr:g}"] = r["val_fp32"]["cls"]["macro_f1"]
        if c.dry or not scores:
            continue
        best = max(scores, key=scores.get)
        out[c.ds_of(proto)] = float(best)
        out.setdefault("_probe_val_macro_f1", {})[proto] = scores
        LOG.info(f"[lrprobe] {proto}: val macro-F1 by lr {scores} -> student lr {best}")
    if not c.dry:
        jdump(out, p)


def st_pstudents(c):
    """ImageNet-pretrained compact ViT students with a distillation token (DeiT-Ti / DeiT-S),
    fine-tuned with CE (both heads) or with DeiT soft distillation from the CNN teacher; INT8 evaluated for all.
    Full/lite: KD from every teacher (teacher comparison); ptday: ResNet-101 only."""
    for ds in c.a.datasets:
        for proto in c.protos(ds):
            for seed in c.seeds(proto):
                for b in PT_STUDENTS:
                    c.job(c.cfg(proto, "baseline", b, "ce", seed, lr=PT_LR))
                    for t in c.teachers:
                        c.job(c.cfg(proto, "baseline", b, "kd_scratch", seed, teacher=t, lr=PT_LR))


def st_teachers(c):
    for ds in c.a.datasets:
        protos = c.protos(ds) + (["zp_orig"] if ds == "zp" and not (c.day or c.ptday) else [])
        for proto in protos:
            ts = c.teachers if proto != "zp_orig" else ["resnet101"]
            for t in ts:
                c.job(c.cfg(proto, "teacher", t, "ce", 42))


def st_core(c):
    """Original protocol re-run on leakage-free splits: CE from scratch and DeiT-KD from scratch from each
    teacher, same number of epochs (this is what the original code did)."""
    for ds in c.a.datasets:
        for proto in c.protos(ds):
            for seed in c.seeds(proto):
                for s in c.students:
                    c.job(c.cfg(proto, "student", s, "ce", seed))
                    # lite/day: the teacher comparison is run on S2_Small only; S1/S3 are distilled from ResNet-101
                    for t in (c.kd_teachers if (s == "S2_Small" or not (c.lite or c.day)) else ["resnet101"]):
                        c.job(c.cfg(proto, "student", s, "kd_scratch", seed, teacher=t))


def st_select(c):
    """Teacher selection on VALIDATION macro-F1 only."""
    out = {}
    table = {}
    for ds in c.a.datasets:
        scores = {t: [] for t in TEACHERS}
        for proto in c.protos(ds):
            for seed in c.seeds(proto):
                for s in STUDENTS:
                    for t in TEACHERS:
                        p = os.path.join(c.run_dir(proto, "student", s, "kd_scratch", seed, t), "metrics.json")
                        if os.path.exists(p):
                            scores[t].append(jload(p)["val_fp32"]["cls"]["macro_f1"])
        mean = {t: float(np.mean(v)) if v else -1 for t, v in scores.items()}
        out[ds] = max(mean, key=mean.get)
        table[ds] = mean
        LOG.info(f"[select] {ds}: val macro-F1 by teacher {mean} -> {out[ds]}")
    prev = os.path.join(c.paths["results"], "best_teacher.json")
    if os.path.exists(prev):
        d = jload(prev); d.update(out); out = d
    jdump(out, prev)
    jdump(table, os.path.join(c.paths["results"], "teacher_selection_val.json"))


def _controls(c, students):
    """Four arms with the same total budget 2E: (1) CE 2E; (2) CE E -> CE E (same distillation-token
    architecture); (3) CE E -> KD E (Algorithm 1 as written); (4) KD 2E from scratch."""
    for ds in c.a.datasets:
        for proto in c.protos(ds):
            E = c.epochs(proto); t = c.best_teacher(proto)
            pat = 10 ** 9          # no early stopping: every arm consumes exactly its epoch budget (2E in total)
            for seed in c.seeds(proto):
                for s in students:
                    p1 = c.cfg(proto, "student", s, "ce", seed, suffix="_ctrlE", patience=pat)
                    c.job(p1)                                  # phase 1: CE for exactly E epochs
                    init = os.path.join(p1["out"], "best.pt")  # best-validation checkpoint of phase 1
                    c.job(c.cfg(proto, "student", s, "ce_long", seed, epochs=2 * E, patience=pat))
                    c.job(c.cfg(proto, "student", s, "ce_cont", seed, init_ckpt=init, epochs=E, patience=pat))
                    c.job(c.cfg(proto, "student", s, "kd_cont", seed, teacher=t, init_ckpt=init, epochs=E, patience=pat))
                    c.job(c.cfg(proto, "student", s, "kd_scratch", seed, teacher=t, epochs=2 * E, suffix="_2E", patience=pat))


def st_controls(c):
    _controls(c, ["S2_Small"])


def st_controls_all(c):
    _controls(c, ["S1_Green", "S3_Base"])


def st_qakd(c):
    """Proposed quantisation-aware KD (QAKD) for S2_Small and S1_Green, same budget as kd_scratch."""
    for ds in c.a.datasets:
        for proto in c.protos(ds):
            t = c.best_teacher(proto)
            for seed in c.seeds(proto):
                for s in ["S2_Small", "S1_Green"]:
                    c.job(c.cfg(proto, "student", s, "qakd", seed, teacher=t))


def st_baselines(c):
    for ds in c.a.datasets:
        for proto in c.protos(ds):
            t = c.best_teacher(proto)
            for seed in c.seeds(proto):
                for b in c.baselines:
                    c.job(c.cfg(proto, "baseline", b, "ce", seed, lr=1e-4 if "deit" in b or "vit" in b else 3e-4))
                # pretrained DeiT-S with distillation token: CE vs KD from the selected CNN teacher
                if not c.day:
                    c.job(c.cfg(proto, "baseline", "deit_small_distilled", "ce", seed, lr=1e-4))
                    c.job(c.cfg(proto, "baseline", "deit_small_distilled", "kd_scratch", seed, teacher=t, lr=1e-4))


def st_zp_orig(c):
    """Authors' original ZPDD folders (burst images shared across partitions) -> quantify optimism."""
    if "zp" not in c.a.datasets:
        return
    if c.ptday:      # leaky original folders vs leakage-free folds
        c.job(c.cfg("zp_orig", "baseline", "deit_tiny_distilled", "ce", 42, lr=PT_LR))
        return
    for seed in c.seeds("zp_orig") if not c.smoke else [42]:
        for s in (["S2_Small"] if c.day else ["S2_Small", "S3_Base"]):
            base = c.job(c.cfg("zp_orig", "student", s, "ce", seed))
            if base is None or c.day:      # day: CE only (leaky vs leakage-free split, same model and recipe)
                continue
            c.job(c.cfg("zp_orig", "student", s, "kd_scratch", seed, teacher="resnet101"))
        c.job(c.cfg("zp_orig", "baseline", "deit_small", "ce", seed, lr=1e-4))


def st_zp_session(c):
    """ZPDD strict sensitivity analysis: complete capture sessions held out"""
    if "zp" not in c.a.datasets:
        return
    for proto in ["zp_sess_f0"] if c.smoke else ["zp_sess_f0", "zp_sess_f1"]:
        if not c.dry and not os.path.exists(c.split_csv(proto)):
            continue
        c.job(c.cfg(proto, "teacher", "resnet101", "ce", 42))
        for seed in c.seeds(proto):
            c.job(c.cfg(proto, "student", "S2_Small", "ce", seed))
            c.job(c.cfg(proto, "student", "S2_Small", "kd_scratch", seed, teacher="resnet101"))
            c.job(c.cfg(proto, "student", "S2_Small", "qakd", seed, teacher="resnet101"))
        c.job(c.cfg(proto, "baseline", "deit_small", "ce", 42, lr=1e-4))


def st_kdvariants(c):
    for ds in c.a.datasets:
        for proto in c.protos(ds):
            t = c.best_teacher(proto)
            for seed in c.seeds(proto):
                for mode in ("kd_logit", "kd_hard", "kd_feat"):
                    c.job(c.cfg(proto, "student", "S2_Small", mode, seed, teacher=t))
                # softened targets: T=4 with the same alpha
                c.job(c.cfg(proto, "student", "S2_Small", "kd_scratch", seed, teacher=t, T=4.0, suffix="_T4"))


def st_imbalance(c):
    """ZPDD class imbalance: class-weighted loss and balanced sampling, with and without KD."""
    if "zp" not in c.a.datasets:
        return
    for proto in c.protos("zp"):
        E = c.epochs(proto); t = c.best_teacher(proto)
        for seed in c.seeds(proto):
            for tag, kw in (("_cw", dict(loss_weight="class")), ("_bal", dict(sampler="balanced"))):
                c.job(c.cfg(proto, "student", "S2_Small", "ce", seed, suffix=tag, **kw))
                c.job(c.cfg(proto, "student", "S2_Small", "kd_scratch", seed, teacher=t, suffix=tag, **kw))


def st_grid(c):
    """T x alpha grid, selection on validation macro-F1.  Taiwan and ZPDD fold 0, S2_Small."""
    Ts = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    As = [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
    if c.smoke:
        Ts, As = [1.0, 4.0], [0.4]
    elif c.lite:
        Ts, As = [1.0, 2.0, 4.0], [0.2, 0.4, 0.7]
    for proto in [p for p in ("tw", "zp_f0") if c.ds_of(p) in c.a.datasets]:
        E = c.epochs(proto); t = c.best_teacher(proto)
        for T in Ts:
            for a in As:
                c.job(c.cfg(proto, "student", "S2_Small", "kd_scratch", 42, teacher=t, epochs=E, T=T, alpha=a,
                            suffix=f"_grid_T{T}_a{a}", eval_int8=False))


def _rep_runs(c, proto, seed=42):
    t = c.best_teacher(proto)
    runs = {"S2_ce": ("student", "S2_Small", c.run_dir(proto, "student", "S2_Small", "ce", seed)),
            "S2_kd": ("student", "S2_Small", c.run_dir(proto, "student", "S2_Small", "kd_scratch", seed, t)),
            "S2_qakd": ("student", "S2_Small", c.run_dir(proto, "student", "S2_Small", "qakd", seed, t)),
            "S3_ce": ("student", "S3_Base", c.run_dir(proto, "student", "S3_Base", "ce", seed)),
            "S3_kd": ("student", "S3_Base", c.run_dir(proto, "student", "S3_Base", "kd_scratch", seed, t))}
    return {k: v for k, v in runs.items() if os.path.exists(os.path.join(v[2], "best.pt"))}


def st_quant(c):
    import torch
    from qvit.train import Bundle
    from qvit.extras import load_model
    from qvit.quant import batch_consistency, activation_stats, layer_sensitivity, scheme_comparison
    res = {}
    for ds in c.a.datasets:
        proto = c.protos(ds)[0]
        b = Bundle(ds, c.paths["cache"], c.split_csv(proto), c.device, gpu_cache=False)
        for name, (kind, arch, rd) in _rep_runs(c, proto).items():
            key = f"{proto}:{name}"
            try:
                m = load_model(rd, kind, arch, b.K, c.device)
                r = dict(batch_consistency_int8=batch_consistency(m, b, b.split["test"], n=32 if c.smoke else 128),
                         batch_consistency_fp32=batch_consistency(m, b, b.split["test"], n=32 if c.smoke else 128, quantized=False),
                         schemes=scheme_comparison(m, b, b.split["test"], c.device, b.K))
                if name in ("S2_kd", "S2_qakd", "S2_ce"):
                    r["activation_stats"] = activation_stats(m, b, b.split["val"], c.device, n=64 if c.smoke else 256)
                    r["layer_sensitivity"] = layer_sensitivity(m, b, b.split["val"], n=32 if c.smoke else 256)
                res[key] = r
                LOG.info(f"[quant] {key}: batch-consistency {r['batch_consistency_int8']}")
            except Exception as e:
                c.errors.append(dict(job="quant " + key, error=repr(e), tb=traceback.format_exc()))
            jdump(res, os.path.join(c.paths["results"], "quant_analysis.json"))


def st_bench(c):
    from qvit.bench import cpu_benchmark, static_info, gpu_benchmark
    if os.path.exists(os.path.join(c.paths["results"], "bench_cpu.json")) and not c.smoke:
        LOG.info("[bench] results already present - skipped"); return
    specs = [dict(name=s, kind="student", arch=s, K=10) for s in (c.students if c.ptday else STUDENTS)] + \
            [dict(name=t, kind="teacher", arch=t, K=10) for t in (c.teachers if c.ptday else TEACHERS)] + \
            [dict(name=b, kind="baseline", arch=b, K=10) for b in list(dict.fromkeys(c.baselines + PT_STUDENTS))]
    info = []
    for s in specs:
        try:
            info.append(static_info(s))
        except Exception as e:
            info.append(dict(name=s["name"], error=repr(e)))
    jdump(info, os.path.join(c.paths["results"], "bench_static.json"))
    reps = 5 if c.smoke else 100
    rows = cpu_benchmark(specs, c.a.cpu_threads if not c.smoke else [1], batch_sizes=(1, 8) if not c.smoke else (1,),
                         warmup=3 if c.smoke else 20, reps=reps)
    jdump(rows, os.path.join(c.paths["results"], "bench_cpu.json"))
    g = []
    for s in specs:
        try:
            g += gpu_benchmark(s, warmup=3 if c.smoke else 20, reps=reps)
        except Exception as e:
            g.append(dict(name=s["name"], error=repr(e)))
    jdump(g, os.path.join(c.paths["results"], "bench_gpu.json"))


def st_onnx(c):
    from qvit.train import Bundle
    from qvit.bench import onnx_benchmark
    rows = []
    for ds in [d for d in ("tw", "zp", "pv") if d in c.a.datasets]:
        proto = c.protos(ds)[0]
        b = Bundle(ds, c.paths["cache"], c.split_csv(proto), c.device, gpu_cache=False)
        calib = b.split["train"][:16 if c.smoke else 100]
        test = b.split["test"][:16] if c.smoke else b.split["test"]
        t = c.best_teacher(proto)
        cand = [("S2_Small_kd", "student", "S2_Small", c.run_dir(proto, "student", "S2_Small", "kd_scratch", 42, t)),
                ("S2_Small_qakd", "student", "S2_Small", c.run_dir(proto, "student", "S2_Small", "qakd", 42, t))] + \
               [(bb, "baseline", bb, c.run_dir(proto, "baseline", bb, "ce", 42)) for bb in c.baselines]
        for name, kind, arch, rd in cand:
            ck = os.path.join(rd, "best.pt")
            if not os.path.exists(ck):
                continue
            try:
                r = onnx_benchmark(dict(name=f"{proto}_{name}", kind=kind, arch=arch, K=b.K, ckpt=ck), b, calib, test,
                                   os.path.join(c.work, "onnx"), threads=1, reps=10 if c.smoke else 100)
                for x in r:
                    x["proto"] = proto
                rows += r
            except Exception as e:
                c.errors.append(dict(job=f"onnx {proto} {name}", error=repr(e), tb=traceback.format_exc()))
            jdump(rows, os.path.join(c.paths["results"], "onnx_bench.json"))


def st_extras(c):
    import torch
    from qvit.train import Bundle, predict
    from qvit.extras import (load_model, cross_dataset, robustness, background_sets, background_test,
                             attention_rollout, gradcam, foreground_ratio, cka_teacher_student,
                             teacher_soft_label_stats, predict_array)
    from qvit.data import open_cache
    from qvit.augment import eval_transform
    out = {}
    P = lambda k: jdump(out, os.path.join(c.paths["results"], "extras.json"))
    B = {}
    for ds in c.a.datasets:
        proto = c.protos(ds)[0]
        B[ds] = Bundle(ds, c.paths["cache"], c.split_csv(proto), c.device, gpu_cache=False)
    # --- teacher soft-label statistics
    for ds in c.a.datasets:
        for t in TEACHERS:
            p = os.path.join(c.run_dir(c.protos(ds)[0], "teacher", t, "ce", 42), "preds_test_fp32.npz")
            if os.path.exists(p):
                out.setdefault("teacher_soft_labels", {})[f"{ds}:{t}"] = teacher_soft_label_stats(np.load(p)["cls"])
    P(0)
    # --- cross-dataset PV <-> Taiwan
    if "pv" in B and "tw" in B:
        for src, tgt in (("pv", "tw"), ("tw", "pv")):
            for name, (kind, arch, rd) in _rep_runs(c, src).items():
                try:
                    m = load_model(rd, kind, arch, B[src].K, c.device)
                    tid = np.concatenate([B[tgt].split["test"], B[tgt].split["val"], B[tgt].split["train"]]) if tgt == "tw" else B[tgt].split["test"]
                    for int8 in (False, True):
                        r = cross_dataset(m, B[src].classes, B[tgt], tid, src == "pv", c.device, int8=int8)
                        out.setdefault("cross_dataset", {})[f"{src}->{tgt}:{name}:{'int8' if int8 else 'fp32'}"] = \
                            {k: r[k] for k in ("n", "n_correct", "acc", "macro_f1", "per_class", "confusion")}
                except Exception as e:
                    c.errors.append(dict(job=f"cross {src}->{tgt} {name}", error=repr(e), tb=traceback.format_exc()))
                P(0)
    # --- robustness
    for ds in c.a.datasets:
        proto = c.protos(ds)[0]
        ids = B[ds].split["test"][:32] if c.smoke else B[ds].split["test"]
        for name, (kind, arch, rd) in _rep_runs(c, proto).items():
            if name not in ("S2_ce", "S2_kd", "S2_qakd"):
                continue
            try:
                m = load_model(rd, kind, arch, B[ds].K, c.device)
                for int8 in (False, True):
                    out.setdefault("robustness", {})[f"{proto}:{name}:{'int8' if int8 else 'fp32'}"] = \
                        robustness(m, B[ds], ids, c.device, B[ds].K, int8=int8)
            except Exception as e:
                c.errors.append(dict(job=f"robust {proto} {name}", error=repr(e), tb=traceback.format_exc()))
            P(0)
    # --- background substitution + attention on leaf (PlantVillage)
    if "pv" in B:
        try:
            zp_arr = open_cache("zp", c.paths["cache"])[1] if "zp" in c.a.datasets else None
            sets = background_sets(B["pv"], B["pv"].split["test"], zp_arr, max_n=64 if c.smoke else 600)
            np.savez_compressed(os.path.join(c.paths["results"], "bg_examples.npz"), ids=sets[0][:8], orig=sets[1][:8],
                                seg=sets[2][:8], comp=sets[3][:8])
            for name, (kind, arch, rd) in _rep_runs(c, "pv").items():
                m = load_model(rd, kind, arch, B["pv"].K, c.device)
                out.setdefault("background", {})[name] = background_test(m, sets, B["pv"].labels, c.device, B["pv"].K)
                # attention mass on the leaf
                fr = []
                for s0 in range(0, len(sets[0]), 32):
                    x = eval_transform(torch.from_numpy(sets[1][s0:s0 + 32]).to(c.device))
                    fr.append(foreground_ratio(attention_rollout(m, x), sets[4][s0:s0 + 32]))
                out.setdefault("attention_on_leaf", {})[name] = dict(mean=float(np.mean(np.concatenate(fr))),
                                                                     std=float(np.std(np.concatenate(fr))))
            t = c.best_teacher("pv")
            tm = load_model(os.path.dirname(c.teacher_ckpt("pv", t)), "teacher", t, B["pv"].K, c.device)
            fr = []
            for s0 in range(0, len(sets[0]), 16):
                x = eval_transform(torch.from_numpy(sets[1][s0:s0 + 16]).to(c.device))
                yy = torch.from_numpy(B["pv"].labels[sets[0][s0:s0 + 16]]).to(c.device)
                fr.append(foreground_ratio(gradcam(tm, t, x, yy), sets[4][s0:s0 + 16]))
            out.setdefault("attention_on_leaf", {})[f"teacher_{t}_gradcam"] = dict(mean=float(np.mean(np.concatenate(fr))),
                                                                                   std=float(np.std(np.concatenate(fr))))
            out["attention_on_leaf"]["uniform_map_reference"] = float(sets[4][:, 9:247, 9:247].mean())  # 256-px mask region seen by Resize(240)+CenterCrop(224)
        except Exception as e:
            c.errors.append(dict(job="background/attention", error=repr(e), tb=traceback.format_exc()))
        P(0)
    # --- attention example maps for figures + CKA teacher/student
    for ds in c.a.datasets:
        proto = c.protos(ds)[0]
        try:
            t = c.best_teacher(proto)
            tm = load_model(os.path.dirname(c.teacher_ckpt(proto, t)), "teacher", t, B[ds].K, c.device)
            runs = _rep_runs(c, proto)
            studs = {k: load_model(v[2], v[0], v[1], B[ds].K, c.device) for k, v in runs.items() if k.startswith("S2")}
            out.setdefault("cka", {})[proto] = cka_teacher_student(tm, t, studs, B[ds], B[ds].split["test"], c.device,
                                                                   n=64 if c.smoke else 512)
            ids = B[ds].split["test"][:8]
            x8, y8 = B[ds].batch(ids, c.device)
            x = eval_transform(x8)
            maps = {k: attention_rollout(m, x).cpu().numpy() for k, m in studs.items()}
            maps["teacher_gradcam"] = gradcam(tm, t, x, y8).cpu().numpy()
            np.savez_compressed(os.path.join(c.paths["results"], f"attn_examples_{proto}.npz"), ids=ids,
                                imgs=x8.cpu().numpy(), labels=y8.cpu().numpy(), **maps)
        except Exception as e:
            c.errors.append(dict(job=f"cka/attn {proto}", error=repr(e), tb=traceback.format_exc()))
        P(0)
    # --- OOD / unknown condition
    try:
        pairs = []
        if "zp" in B:
            healthy = []
            if "pv" in B:
                healthy.append(("pv", np.array([i for i in B["pv"].split["test"] if B["pv"].classes[B["pv"].labels[i]] == "healthy"])))
            if "tw" in B:
                healthy.append(("tw", np.array([i for i in B["tw"].split["test"] if B["tw"].classes[B["tw"].labels[i]] == "health"])))
            pairs.append(("zp", healthy))
        if "tw" in B and "pv" in B:
            unk = {"Early_blight", "Septoria_leaf_spot", "Target_Spot", "Tomato_mosaic_virus",
                   "Tomato_Yellow_Leaf_Curl_Virus", "Spider_mites Two-spotted_spider_mite"}
            pairs.append(("tw", [("pv", np.array([i for i in B["pv"].split["test"] if B["pv"].classes[B["pv"].labels[i]] in unk]))]))
        if "pv" in B and "zp" in B:
            pairs.append(("pv", [("zp", B["zp"].split["test"])]))
        from qvit.metrics import ood_scores
        for ds, outsets in pairs:
            proto = c.protos(ds)[0]
            for name, (kind, arch, rd) in _rep_runs(c, proto).items():
                if not name.startswith("S2"):
                    continue
                m = load_model(rd, kind, arch, B[ds].K, c.device)
                lin = predict(m, B[ds], B[ds].split["test"], c.device, heads=False)["cls"]
                for ods, oids in outsets:
                    if len(oids) == 0:
                        continue
                    oids = oids[:64] if c.smoke else oids
                    lout = predict(m, B[ods], oids, c.device, heads=False)["cls"]
                    r = ood_scores(lin, lout)
                    r["n_in"], r["n_out"] = int(len(lin)), int(len(lout))
                    r["predicted_class_distribution_of_ood"] = np.bincount(lout.argmax(1), minlength=B[ds].K).tolist()
                    out.setdefault("ood", {})[f"{proto}:{name}:vs_{ods}"] = r
        P(0)
    except Exception as e:
        c.errors.append(dict(job="ood", error=repr(e), tb=traceback.format_exc()))


def st_pack(c):
    z = os.path.join(c.work, "qvit_results.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(c.work):
            if os.sep + "cache" in root or os.sep + "onnx" in root:
                continue
            for f in files:
                if f.endswith((".pt", ".zip", ".u8", ".onnx")):
                    continue
                p = os.path.join(root, f)
                zf.write(p, os.path.relpath(p, c.work))
    LOG.info(f"[pack] results written to {z} ({os.path.getsize(z)/2**20:.1f} MiB)")


STAGES = {k[3:]: v for k, v in globals().items() if k.startswith("st_")}


def main():
    a = get_args()
    c = Ctx(a)
    setup_logging(os.path.join(c.paths["logs"], f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"))
    LOG.info(f"work dir: {c.work}  device: {c.device}  smoke: {a.smoke}  preset: {a.preset}")
    stages = a.stages or (PTDAY if a.preset == "ptday" else DAY if a.preset == "day" else TIER1 if a.tier == 1 else TIER2 if a.tier == 2 else TIER3)
    if a.smoke and not a.stages:
        stages = [s for s in TIER1 + TIER2 + TIER3 if s not in ("pack", "weights")] + ["pack"]
        stages = list(dict.fromkeys(stages))
        stages.insert(stages.index("arch") + 1, "estimate")
    if a.estimate_only:
        stages = ["env", "estimate"]
    t0 = time.time()
    for s in stages:
        LOG.info(f"========== stage {s} ==========")
        ts = time.time()
        try:
            STAGES[s](c)
        except Exception as e:
            LOG.info(f"stage {s} FAILED: {e!r}")
            c.errors.append(dict(job="stage " + s, error=repr(e), tb=traceback.format_exc()))
            jdump(c.errors, os.path.join(c.paths["logs"], "errors.json"))
            if s in ("env", "prepare"):          # nothing downstream can work without the splits
                LOG.info("ABORTING: later stages need this one. Fix the error above and re-run.")
                break
        jdump(c.errors, os.path.join(c.paths["logs"], "errors.json"))
        LOG.info(f"stage {s} done in {(time.time()-ts)/60:.1f} min")
    LOG.info(f"ALL DONE in {(time.time()-t0)/3600:.2f} h, {len(c.errors)} errors (see logs/errors.json)")


if __name__ == "__main__":
    main()
