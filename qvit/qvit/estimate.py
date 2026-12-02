"""Wall-clock projection of the experiment plan on THIS machine.

1. Times a few real training steps (forward + backward + AdamW step, same autocast as the real run) for
   every architecture, plus the teacher forward needed by distillation, on random 224x224 tensors.
2. Counts the full-size datasets (file listing only) and the train-split size of every protocol.
3. Enumerates every job each tier would launch (dry run of run_all.py) and multiplies
   epochs x train images x seconds/image (+ ~8 % for validation / test evaluation).
Early stopping can only make the real run shorter, so the figures are upper bounds.
"""
import time, math
import numpy as np
import torch
import torch.nn.functional as F

from .common import LOG
from .models import build_model, forward_heads, to_fq_linear, set_fake_quant


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "xpu":
        torch.xpu.synchronize()


def sec_per_img(kind, arch, K, device, bs, mode="ce", teacher=None, warm=2, iters=5):
    """Seconds per training image for one optimisation step of (kind, arch) in `mode`."""
    distill = kind == "student" and mode != "ce"
    m = build_model(kind, arch, K, distill=distill, pretrained=False)
    if mode == "qakd":
        to_fq_linear(m)
    m.to(device).train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-5)
    t_model = None
    if teacher is not None:
        t_model = build_model("teacher", teacher, K, pretrained=False).to(device).eval()
    amp = device.type in ("cuda", "xpu")
    from .common import amp_dtype
    adt = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda" and adt == torch.float16)
    x = torch.rand(bs, 3, 224, 224, device=device)
    y = torch.randint(0, K, (bs,), device=device)
    t0 = None
    for i in range(warm + iters):
        if i == warm:
            _sync(device); t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=adt, enabled=amp):
            if t_model is not None:
                with torch.no_grad():
                    tl = t_model(x).float()
            o = forward_heads(m, x)
            loss = F.cross_entropy(o["cls"].float(), y)
            if o.get("dist") is not None:
                loss = loss + F.cross_entropy(o["dist"].float(), y)
            if mode == "qakd":
                set_fake_quant(True)
                oq = forward_heads(m, x)
                set_fake_quant(False)
                loss = loss + F.cross_entropy(oq["cls"].float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
    _sync(device)
    dt = (time.perf_counter() - t0) / (iters * bs)
    del m, opt, t_model
    return dt


def measure_all(device, students, teachers, baselines, bs, K=10):
    """Returns {(kind, arch, mode_class, teacher): sec/img}.  mode_class in {ce, kd, qakd}."""
    table = {}
    combos = [("teacher", t, "ce", None) for t in teachers]
    for s in students:
        combos += [("student", s, "ce", None)] + [("student", s, "kd", t) for t in teachers]
    combos += [("student", "S2_Small", "qakd", teachers[0]), ("student", "S1_Green", "qakd", teachers[0])]
    combos += [("baseline", b, "ce", None) for b in baselines]
    combos += [("baseline", "deit_small_distilled", "kd", teachers[0])]
    for kind, arch, mc, t in combos:
        try:
            v = sec_per_img(kind, arch, K, device, bs, mode=mc, teacher=t)
            LOG.info(f"[estimate] {kind:8s} {arch:22s} {mc:5s} {t or '':10s} {v*1000:8.1f} ms/img")
        except Exception as e:                 # e.g. timm missing -> fall back to a similar-size model later
            v = float("nan")
            LOG.info(f"[estimate] {kind} {arch} {mc} {t}: timing failed {e!r}")
        table[(kind, arch, mc, t)] = v
    return table


def lookup(table, cfg):
    kind, arch, mode = cfg["kind"], cfg["arch"], cfg["mode"]
    mc = "qakd" if mode == "qakd" else "ce" if mode in ("ce", "ce_long", "ce_cont") else "kd"
    t = cfg.get("teacher") if mc != "ce" else None
    v = table.get((kind, arch, mc, t))
    if v is None or not np.isfinite(v):      # teacher not timed for this arch -> use any teacher of the same arch
        cands = [w for (k, a, m, _), w in table.items() if k == kind and a == arch and m == mc and np.isfinite(w)]
        v = max(cands) if cands else None
    if v is None or not np.isfinite(v):
        fin = [w for w in table.values() if np.isfinite(w)]
        v = float(np.median(fin)) if fin else 0.1
    return v
