"""Training / evaluation of teachers, students and baselines.

Training modes:
  ce          : cross-entropy from scratch (students) or fine-tuning (teachers/baselines)
  ce_long     : same as ce but with the total budget of ce + continuation (equal-compute control)
  ce_cont     : start from the ce checkpoint, add the distillation token/head, continue with CE only
  kd_cont     : start from the ce checkpoint, add the distillation token/head, continue with DeiT soft KD
                (= Algorithm 1 as written in the manuscript; the original code actually trained from scratch)
  kd_scratch  : DeiT soft KD from random initialisation (= what the original code did, vit_pytorch DistillWrapper)
  kd_hard     : DeiT hard-label distillation
  kd_logit    : classic logit KD on the class head (no distillation token)
  kd_feat     : kd_scratch + feature-level KD (student patch tokens -> teacher last conv map)
  qakd        : kd_scratch + quantisation-aware KD term computed on a W8A8 fake-quantised forward pass
DeiT soft loss: L = (1-a) CE(cls, y) + a * T^2 * KL(softmax(t/T) || softmax(dist/T))   (single T^2)
"""
import os, math, time, copy, io, csv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import LOG, jdump, jload, seed_all
from .data import open_cache, read_split_csv
from .augment import train_transform, eval_transform
from .models import (build_model, forward_heads, count_params, to_fq_linear, to_plain_linear,
                     set_fake_quant, teacher_feature_module, LucidViT, TimmDistilledWrapper)
from .metrics import classification_metrics

DISTILL_MODES = {"ce_cont", "kd_cont", "kd_scratch", "kd_hard", "kd_feat", "qakd"}
TEACHER_MODES = {"kd_cont", "kd_scratch", "kd_hard", "kd_logit", "kd_feat", "qakd"}


# ----------------------------------------------------------------------------- data access
class Bundle:
    def __init__(self, ds, cache_dir, split_csv, device, gpu_cache=True):
        self.meta, self.arr = open_cache(ds, cache_dir)
        self.classes = self.meta["classes"]; self.K = len(self.classes)
        self.labels = np.array([it["label"] for it in self.meta["items"]], dtype=np.int64)
        self.split = read_split_csv(split_csv)
        self.device = device
        self.gpu = None
        if gpu_cache and device.type == "cuda":
            need = self.arr.nbytes
            free, total = torch.cuda.mem_get_info()
            if need < 0.35 * free:
                self.gpu = torch.from_numpy(np.ascontiguousarray(self.arr)).to(device)
                LOG.info(f"  dataset cached on GPU ({need/2**30:.2f} GiB)")

    def batch(self, ids, device=None):
        device = device or self.device
        ids = np.asarray(ids)
        if self.gpu is not None and device.type == "cuda":
            x = self.gpu[torch.from_numpy(ids).to(self.gpu.device)]
        else:
            order = np.argsort(ids)
            xs = self.arr[ids[order]]
            inv = np.empty_like(order); inv[order] = np.arange(len(order))
            x = torch.from_numpy(np.ascontiguousarray(xs[inv]))
            if device.type == "cuda":
                x = x.pin_memory().to(device, non_blocking=True)
            elif device.type != "cpu":          # Intel XPU and other accelerators
                x = x.to(device)
        y = torch.from_numpy(self.labels[ids]).to(device)
        return x, y


# ----------------------------------------------------------------------------- helpers
def kd_soft(s, t, T):
    return F.kl_div(F.log_softmax(s / T, dim=-1), F.softmax(t / T, dim=-1), reduction="batchmean") * (T * T)


def lr_lambda_factory(total, warmup):
    def f(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return f


def state_size_bytes(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf); return buf.tell()


def deploy_copy(model):
    """Model as deployed: class head only (distillation token/head dropped, as in DistillWrapper)."""
    m = copy.deepcopy(model).cpu().eval()
    if isinstance(m, LucidViT):
        m.remove_distillation()
    return m


def quantize_dynamic_int8(model, qconfig="default"):
    import torch.ao.quantization as tq
    m = copy.deepcopy(model).cpu().eval()
    if qconfig == "per_channel":
        spec = {nn.Linear: tq.per_channel_dynamic_qconfig}
        return tq.quantize_dynamic(m, spec, dtype=torch.qint8)
    if qconfig == "fp16":
        if not ({"fbgemm", "x86"} & set(torch.backends.quantized.supported_engines)):
            raise RuntimeError("FP16 dynamic quantisation needs the fbgemm/x86 engine (not available in this build)")
        return tq.quantize_dynamic(m, {nn.Linear: tq.float16_dynamic_qconfig}, dtype=torch.float16)
    return tq.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def predict(model, bundle, ids, device, bs=64, heads=True, transform=None):
    model.eval()
    outs = {"cls": [], "dist": []}
    for s in range(0, len(ids), bs):
        x, _ = bundle.batch(ids[s:s + bs], device)
        x = (transform or eval_transform)(x)
        o = forward_heads(model, x) if heads else {"cls": model(x), "dist": None}
        outs["cls"].append(o["cls"].float().cpu())
        if o.get("dist") is not None:
            outs["dist"].append(o["dist"].float().cpu())
    if not outs["cls"]:
        K = getattr(bundle, "K", 0)
        return {"cls": np.zeros((0, K), dtype=np.float32)}
    res = {"cls": torch.cat(outs["cls"]).numpy()}
    if outs["dist"]:
        res["dist"] = torch.cat(outs["dist"]).numpy()
        res["avg"] = (res["cls"] + res["dist"]) / 2
    return res


def metrics_all_heads(logits, y, K):
    return {h: classification_metrics(v, y, K) for h, v in logits.items()}


def save_preds(path, ids, y, logits):
    np.savez_compressed(path, ids=ids, y=y, **logits)


# ----------------------------------------------------------------------------- main
def run(cfg, paths, device):
    out = cfg["out"]
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "metrics.json")):
        return jload(os.path.join(out, "metrics.json"))
    jdump(cfg, os.path.join(out, "config.json"))
    seed_all(cfg["seed"])
    torch.backends.cudnn.benchmark = True
    bundle = Bundle(cfg["ds"], paths["cache"], cfg["split_csv"], device, gpu_cache=cfg.get("gpu_cache", True))
    K = bundle.K
    tr, va, te = bundle.split["train"], bundle.split["val"], bundle.split["test"]
    if cfg.get("smoke"):
        tr, va, te = tr[:48], va[:24], te[:24]
    mode, kind = cfg["mode"], cfg["kind"]

    # ---------------- model
    distill_now = kind == "student" and mode in DISTILL_MODES and mode not in ("ce_cont", "kd_cont")
    model = build_model(kind, cfg["arch"], K, distill=distill_now, pretrained=cfg.get("pretrained", True))
    if cfg.get("init_ckpt"):
        sd = torch.load(cfg["init_ckpt"], map_location="cpu")["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        LOG.info(f"  init from {cfg['init_ckpt']} (missing {len(missing)}, unexpected {len(unexpected)})")
    if kind == "student" and mode in ("ce_cont", "kd_cont"):
        model.add_distillation()
    if mode == "qakd":
        to_fq_linear(model)
    model.to(device)

    # ---------------- teacher
    teacher, feat_store, proj = None, {}, None
    if mode in TEACHER_MODES:
        teacher = build_model("teacher", cfg["teacher"], K, pretrained=False)
        teacher.load_state_dict(torch.load(cfg["teacher_ckpt"], map_location="cpu")["model"])
        teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if mode == "kd_feat":
            tfm = teacher_feature_module(teacher, cfg["teacher"])
            tfm.register_forward_hook(lambda m, i, o: feat_store.__setitem__("t", o))
            with torch.no_grad():
                x0, _ = bundle.batch(tr[:2]); fm = teacher(eval_transform(x0)); ct = feat_store["t"].shape[1]
            proj = nn.Linear(model.dim, ct).to(device)

    params = [p for p in model.parameters() if p.requires_grad] + (list(proj.parameters()) if proj is not None else [])
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    bs = cfg["bs"]
    spe = max(1, len(tr) // bs) if len(tr) > bs else 1
    total = cfg["epochs"] * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total, cfg.get("warmup", 0) * spe))
    gen = torch.Generator(device=device); gen.manual_seed(cfg["seed"])
    cpu_gen = torch.Generator(); cpu_gen.manual_seed(cfg["seed"])
    counts = np.bincount(bundle.labels[tr], minlength=K).astype(float)
    cw = None
    if cfg.get("loss_weight") == "class":
        cw = torch.tensor(len(tr) / (K * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    samp_w = torch.tensor(1.0 / np.maximum(counts, 1), dtype=torch.float64)[torch.from_numpy(bundle.labels[tr])]
    amp = device.type in ("cuda", "xpu")       # mixed precision on NVIDIA and Intel GPUs
    from .common import amp_dtype
    adt = amp_dtype(device)                     # bf16 (Ampere+, XPU) or fp16 (T4 / P100) -> loss scaling
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda" and adt == torch.float16)
    T, a = cfg.get("T", 1.0), cfg.get("alpha", 0.4)
    best, best_ep, bad, log_rows, n_updates = -float("inf"), -1, 0, [], 0
    t0 = time.time()
    ckpt = os.path.join(out, "best.pt")

    for ep in range(cfg["epochs"]):
        model.train()
        if proj is not None: proj.train()
        if cfg.get("sampler") == "balanced":
            order = torch.multinomial(samp_w, len(tr), replacement=True, generator=cpu_gen).numpy()
        else:
            order = torch.randperm(len(tr), generator=cpu_gen).numpy()
        tl, tc, tn = 0.0, 0, 0
        for s in range(spe):
            bidx = tr[order[s * bs:(s + 1) * bs]]
            if len(bidx) < 2:
                continue
            xb, yb = bundle.batch(bidx)
            x = train_transform(xb, gen)
            with torch.autocast(device_type=device.type, dtype=adt, enabled=amp):
                tlog = None
                if teacher is not None:
                    with torch.no_grad():
                        tlog = teacher(x).float()
                o = forward_heads(model, x)
                cls = o["cls"].float(); dist = o["dist"].float() if o.get("dist") is not None else None
                if mode in ("ce", "ce_long"):
                    loss = F.cross_entropy(cls, yb, weight=cw)
                    if dist is not None:  # timm distilled baseline trained with CE on both heads
                        loss = 0.5 * (loss + F.cross_entropy(dist, yb, weight=cw))
                elif mode == "ce_cont":
                    loss = 0.5 * (F.cross_entropy(cls, yb, weight=cw) + F.cross_entropy(dist, yb, weight=cw))
                elif mode in ("kd_cont", "kd_scratch", "kd_feat", "qakd"):
                    loss = (1 - a) * F.cross_entropy(cls, yb, weight=cw) + a * kd_soft(dist, tlog, T)
                elif mode == "kd_hard":
                    loss = 0.5 * F.cross_entropy(cls, yb, weight=cw) + 0.5 * F.cross_entropy(dist, tlog.argmax(1))
                elif mode == "kd_logit":
                    loss = (1 - a) * F.cross_entropy(cls, yb, weight=cw) + a * kd_soft(cls, tlog, T)
                else:
                    raise ValueError(mode)
                if mode == "kd_feat":
                    tf = feat_store["t"].float()
                    g = int(round(math.sqrt(o["patch"].shape[1])))
                    tf = F.adaptive_avg_pool2d(tf, (g, g)).flatten(2).transpose(1, 2)  # B, g*g, Ct
                    sf = proj(o["patch"].float())
                    loss = loss + cfg.get("beta", 1.0) * F.mse_loss(F.normalize(sf, dim=-1), F.normalize(tf, dim=-1)) * tf.shape[-1] ** 0.5
                if mode == "qakd":
                    set_fake_quant(True)
                    oq = forward_heads(model, x)
                    set_fake_quant(False)
                    lq = (1 - a) * F.cross_entropy(oq["cls"].float(), yb, weight=cw) + a * kd_soft(oq["dist"].float(), tlog, T)
                    loss = loss + cfg.get("lam", 1.0) * lq
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); sched.step(); n_updates += 1
            tl += loss.item() * len(bidx); tc += (cls.argmax(1) == yb).sum().item(); tn += len(bidx)
        # validation (class head; FP32)
        vl = predict(model, bundle, va, device)
        yv = bundle.labels[va]
        vm = classification_metrics(vl["cls"], yv, K, with_auc=False)
        row = dict(epoch=ep + 1, lr=sched.get_last_lr()[0], train_loss=tl / max(1, tn), train_acc=tc / max(1, tn),
                   val_loss=vm["nll"], val_acc=vm["acc"], val_f1=vm["macro_f1"], time=time.time() - t0)
        if "dist" in vl:
            vd = classification_metrics(vl["dist"], yv, K, with_auc=False)
            row.update(val_f1_dist=vd["macro_f1"], val_acc_dist=vd["acc"])
        log_rows.append(row)
        if cfg.get("select", "val_loss") == "val_loss":   # as in the original code (ModelCheckpoint on val loss)
            score = -vm["nll"] + 1e-6 * vm["macro_f1"]
        else:
            score = vm["macro_f1"] + 1e-3 * vm["acc"] - 1e-6 * vm["nll"]
        if score > best or not os.path.exists(ckpt):     # (also if every score so far was NaN)
            best, best_ep, bad = (score if score == score else best), ep + 1, 0
            m_save = model
            if mode == "qakd":
                m_save = to_plain_linear(copy.deepcopy(model))
            torch.save({"model": m_save.state_dict(), "arch": cfg["arch"], "kind": kind,
                        "distill": bool(getattr(model, "distill", False))}, ckpt)
        else:
            bad += 1
        if ep % 5 == 0 or ep == cfg["epochs"] - 1:
            LOG.info(f"  ep {ep+1}/{cfg['epochs']} loss {row['train_loss']:.3f} tr_acc {row['train_acc']:.3f} "
                     f"val_acc {vm['acc']:.4f} val_f1 {vm['macro_f1']:.4f} ({time.time()-t0:.0f}s)")
        if bad >= cfg.get("patience", 15):
            LOG.info(f"  early stop at epoch {ep+1} (best {best_ep})")
            break
    _write_log(os.path.join(out, "log.csv"), log_rows)
    train_time = time.time() - t0

    # ---------------- final evaluation with the selected checkpoint
    if mode == "qakd":
        model = to_plain_linear(model)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["model"])
    model.to(device).eval()
    res = dict(cfg=cfg, best_epoch=best_ep, epochs_run=len(log_rows), n_updates=n_updates, train_time_s=train_time,
               params_total=count_params(model), classes=bundle.classes)
    for part, ids in (("val", va), ("test", te)):
        lg = predict(model, bundle, ids, device)
        y = bundle.labels[ids]
        save_preds(os.path.join(out, f"preds_{part}_fp32.npz"), ids, y, lg)
        res[f"{part}_fp32"] = metrics_all_heads(lg, y, K)
    dep = deploy_copy(model)
    res["params_deploy"] = count_params(dep)
    res["size_fp32_bytes"] = state_size_bytes(dep)
    if cfg.get("eval_int8", True):
        _int8_eval(model, bundle, te, K, out, res, cfg)
    jdump(res, os.path.join(out, "metrics.json"))
    del model, teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu":
        torch.xpu.empty_cache()
    return res


def _int8_eval(model, bundle, te, K, out, res, cfg):
    cpu = torch.device("cpu")
    m_cpu = copy.deepcopy(model).cpu().eval()
    qm = quantize_dynamic_int8(m_cpu)
    lg = predict(qm, bundle, te, cpu, bs=1)  # batch 1: per-image activation scales
    y = bundle.labels[te]
    save_preds(os.path.join(out, "preds_test_int8.npz"), te, y, lg)
    res["test_int8"] = metrics_all_heads(lg, y, K)
    dq = quantize_dynamic_int8(deploy_copy(model))
    res["size_int8_bytes"] = state_size_bytes(dq)
    n_lin = sum(1 for mm in m_cpu.modules() if type(mm) is nn.Linear)
    res["n_linear_layers"] = n_lin


def _write_log(path, rows):
    if not rows:
        return
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "epoch", k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
