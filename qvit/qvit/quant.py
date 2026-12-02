"""Quantisation audit and analyses.

* Exact API: torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
  -> weights: per-tensor symmetric qint8 (MinMax observer), activations: per-tensor affine quint8 computed
  at run time from the whole input tensor of each Linear call (x86/fbgemm uses reduce_range -> 7 bits).
  Dynamic quantised Linear kernels exist only for CPU (fbgemm/qnnpack); there is no CUDA kernel.
"""
import copy, io, math
import numpy as np
import torch
import torch.nn as nn
import torch.ao.quantization as tq

from .common import LOG
from .models import build_model, STUDENTS, TEACHERS, count_params, param_breakdown, set_fake_quant, to_fq_linear, forward_heads, LucidViT
from .train import quantize_dynamic_int8, deploy_copy, state_size_bytes, predict
from .augment import eval_transform
from .metrics import classification_metrics, softmax


def layer_report(model_fp32, model_q):
    """Which modules are INT8 and which remain FP32, with parameter counts."""
    rows = []
    qnames = {}
    for n, m in model_q.named_modules():
        t = type(m).__module__ + "." + type(m).__name__
        if "quantized" in t and callable(getattr(m, "weight", None)):
            w = m.weight()
            qnames[n] = (t, int(w.numel()) if w is not None else 0, str(w.dtype) if w is not None else "")
    int8_params = sum(v[1] for v in qnames.values())
    total = count_params(model_fp32)
    for n, m in model_fp32.named_modules():
        own = sum(p.numel() for p in m.parameters(recurse=False))
        if own == 0:
            continue
        if n in qnames:
            rows.append(dict(module=n, type=type(m).__name__, params=own, precision="INT8 (" + qnames[n][2] + ")"))
        else:
            rows.append(dict(module=n, type=type(m).__name__, params=own, precision="FP32"))
    summary = dict(total_params=total, int8_params=int8_params, fp32_params=total - int8_params,
                   int8_fraction=int8_params / max(1, total), n_int8_modules=len(qnames))
    return summary, rows


def arch_audit(num_classes_list=(10, 6, 4)):
    """Parameter counts, breakdown, FP32/INT8 sizes for students and teachers (Table 1 and Table 3)."""
    out = []
    layer_tables = {}
    for K in num_classes_list:
        for name in STUDENTS:
            for distill in (False, True):
                m = build_model("student", name, K, distill=distill).eval()
                q = quantize_dynamic_int8(m)
                summ, rows = layer_report(m, q)
                rec = dict(model=name, kind="student", num_classes=K, distill_token=distill,
                           dims=dict(zip(["dim", "depth", "heads", "mlp_dim", "dim_head", "patch"], STUDENTS[name])),
                           params=count_params(m), breakdown=param_breakdown(m),
                           size_fp32_MiB=state_size_bytes(m) / 2**20, size_int8_MiB=state_size_bytes(q) / 2**20, **summ)
                out.append(rec)
                if K == 10 and not distill:
                    layer_tables[name] = rows
        for name in TEACHERS:
            m = build_model("teacher", name, K, pretrained=False).eval()
            q = quantize_dynamic_int8(m)
            summ, rows = layer_report(m, q)
            out.append(dict(model=name, kind="teacher", num_classes=K, params=count_params(m),
                            size_fp32_MiB=state_size_bytes(m) / 2**20, size_int8_MiB=state_size_bytes(q) / 2**20, **summ))
            if K == 10:
                layer_tables[name] = rows
    return out, layer_tables


@torch.no_grad()
def batch_consistency(model, bundle, ids, sizes=(1, 8, 16, 64), n=128, quantized=True):
    """Do predictions of the same image change with the batch it is processed in?"""
    cpu = torch.device("cpu")
    m = quantize_dynamic_int8(deploy_copy(model)) if quantized else deploy_copy(model)
    ids = np.asarray(ids)[:n]
    ref = predict(m, bundle, ids, cpu, bs=1, heads=False)["cls"]
    res = {}
    for s in sizes[1:]:
        lg = predict(m, bundle, ids, cpu, bs=s, heads=False)["cls"]
        d = np.abs(lg - ref)
        res[f"bs{s}"] = dict(max_abs_logit_diff=float(d.max()), mean_abs_logit_diff=float(d.mean()),
                            pred_flips=int((lg.argmax(1) != ref.argmax(1)).sum()), n=int(len(ids)),
                            max_prob_diff=float(np.abs(softmax(lg) - softmax(ref)).max()))
    return res


@torch.no_grad()
def activation_stats(model, bundle, ids, device, n=256):
    """Per-Linear input statistics: abs-max, 99.9th percentile, kurtosis (outliers)."""
    m = deploy_copy(model).to(device).eval()
    stats = {}
    hooks = []
    for name, mod in m.named_modules():
        if type(mod) is nn.Linear:
            def hk(mod_, inp, out_, name=name):
                x = inp[0].detach().float().flatten()
                if x.numel() > 2_000_000:
                    x = x[torch.randperm(x.numel(), device=x.device)[:2_000_000]]
                s = stats.setdefault(name, dict(absmax=0.0, p999=[], kurt=[]))
                s["absmax"] = max(s["absmax"], float(x.abs().max()))
                s["p999"].append(float(torch.quantile(x.abs(), 0.999)))
                mu, sd = x.mean(), x.std() + 1e-8
                s["kurt"].append(float((((x - mu) / sd) ** 4).mean()))
            hooks.append(mod.register_forward_hook(hk))
    ids = np.asarray(ids)[:n]
    for s0 in range(0, len(ids), 32):
        x, _ = bundle.batch(ids[s0:s0 + 32], device)
        m(eval_transform(x))
    for h in hooks:
        h.remove()
    rows = []
    for k, v in stats.items():
        p = float(np.mean(v["p999"]))
        rows.append(dict(layer=k, absmax=v["absmax"], p99_9=p, outlier_ratio=v["absmax"] / max(p, 1e-8),
                         kurtosis=float(np.mean(v["kurt"]))))
    return rows


@torch.no_grad()
def layer_sensitivity(model, bundle, ids, n=256):
    """Quantise one Linear layer at a time (others FP32): KL divergence to FP32 output and accuracy change."""
    cpu = torch.device("cpu")
    base = deploy_copy(model)
    ids = np.asarray(ids)[:n]
    y = bundle.labels[ids]
    ref = predict(base, bundle, ids, cpu, bs=32, heads=False)["cls"]
    pr = softmax(ref)
    acc_ref = float((ref.argmax(1) == y).mean())
    rows = []
    names = [n for n, mm in base.named_modules() if type(mm) is nn.Linear]
    for name in names:
        q = tq.quantize_dynamic(copy.deepcopy(base), {name: tq.default_dynamic_qconfig}, dtype=torch.qint8)
        lg = predict(q, bundle, ids, cpu, bs=32, heads=False)["cls"]
        pq = softmax(lg)
        kl = float(np.mean(np.sum(pr * (np.log(pr + 1e-12) - np.log(pq + 1e-12)), 1)))
        rows.append(dict(layer=name, kl_fp32_to_q=kl, acc_delta=float((lg.argmax(1) == y).mean()) - acc_ref,
                         flips=int((lg.argmax(1) != ref.argmax(1)).sum())))
    return dict(acc_fp32=acc_ref, n=int(len(ids)), rows=rows)


@torch.no_grad()
def scheme_comparison(model, bundle, ids, device, K):
    """Dynamic per-tensor (default), dynamic per-channel, FP16-dynamic, and simulated W8A8 / W4A8."""
    cpu = torch.device("cpu")
    y = bundle.labels[ids]
    dep = deploy_copy(model)
    res = {}
    for name in ("default", "per_channel", "fp16"):
        try:
            q = quantize_dynamic_int8(dep, name)
            lg = predict(q, bundle, ids, cpu, bs=32, heads=False)["cls"]
            res["dynamic_" + name] = dict(metrics=_short(classification_metrics(lg, y, K)), size_MiB=state_size_bytes(q) / 2**20)
        except Exception as e:
            res["dynamic_" + name] = dict(error=repr(e))
    if isinstance(dep, LucidViT):
        for wb in (8, 6, 4):
            m = to_fq_linear(copy.deepcopy(dep)).to(device).eval()
            set_fake_quant(True, wbits=wb, abits=8)
            try:
                lg = predict(m, bundle, ids, device, bs=64, heads=False)["cls"]
            finally:
                set_fake_quant(False)
            res[f"sim_W{wb}A8"] = dict(metrics=_short(classification_metrics(lg, y, K)))
    lg = predict(dep.to(device), bundle, ids, device, bs=64, heads=False)["cls"]
    res["fp32"] = dict(metrics=_short(classification_metrics(lg, y, K)), size_MiB=state_size_bytes(dep) / 2**20)
    return res


def _short(m):
    return {k: m[k] for k in ("n", "n_correct", "acc", "macro_f1", "auc_ovr_macro", "ece", "nll") if k in m}
