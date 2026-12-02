"""Additional analyses: cross-dataset transfer, robustness to field corruptions, background
substitution, out-of-distribution / unknown-condition detection, attention rollout,
teacher-student representation similarity and teacher soft-label statistics."""
import os, copy, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .common import LOG, jdump
from .augment import normalize, to_float, eval_transform, aa_resize
from .models import build_model, forward_heads, LucidViT
from .train import Bundle, predict, quantize_dynamic_int8, deploy_copy
from .metrics import classification_metrics, ood_scores, linear_cka, softmax
from .data import load_resized

SHARED = {  # harmonised label set PlantVillage <-> Taiwan
    "Bacterial spot": ("Bacterial_spot", "Bacterial spot"),
    "Late blight": ("Late_blight", "Late blight"),
    "Healthy": ("healthy", "health"),
}


def load_model(run_dir, kind, arch, K, device):
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu")
    m = build_model(kind, arch, K, pretrained=False, distill=ck.get("distill", False))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


# ----------------------------------------------------------------------------- cross-dataset
@torch.no_grad()
def cross_dataset(model, src_classes, tgt_bundle, tgt_ids, src_is_pv, device, int8=False):
    si = [src_classes.index(v[0 if src_is_pv else 1]) for v in SHARED.values()]
    tc = tgt_bundle.classes
    ti = [tc.index(v[1 if src_is_pv else 0]) for v in SHARED.values()]
    keep = np.array([i for i in tgt_ids if tgt_bundle.labels[i] in ti])
    ymap = {t: k for k, t in enumerate(ti)}
    y = np.array([ymap[tgt_bundle.labels[i]] for i in keep])
    m = quantize_dynamic_int8(deploy_copy(model)) if int8 else model
    dev = torch.device("cpu") if int8 else device
    lg = predict(m, tgt_bundle, keep, dev, bs=32 if int8 else 64, heads=False)["cls"][:, si]
    return classification_metrics(lg, y, len(si))


# ----------------------------------------------------------------------------- corruptions
CORRUPTIONS = ["brightness_low", "brightness_high", "contrast", "uneven_illumination", "gaussian_noise",
               "gaussian_blur", "motion_blur", "jpeg", "low_resolution", "occlusion"]


def corrupt(x, kind, sev, gen):
    """x: float BCHW in [0,1] at 224x224; sev in {1,2,3}."""
    B, C, H, W = x.shape
    dev = x.device
    s = sev - 1
    if kind == "brightness_low":
        return x * [0.6, 0.4, 0.25][s]
    if kind == "brightness_high":
        return (x + [0.2, 0.35, 0.5][s]).clamp(0, 1)
    if kind == "contrast":
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        return ((x - m) * [0.6, 0.4, 0.25][s] + m).clamp(0, 1)
    if kind == "uneven_illumination":
        ang = torch.rand(B, generator=gen, device=dev) * 2 * math.pi
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")
        g = (torch.cos(ang).view(B, 1, 1) * xx + torch.sin(ang).view(B, 1, 1) * yy + 1) / 2  # 0..1
        lo = [0.4, 0.25, 0.1][s]
        return x * (lo + (1 - lo) * g).unsqueeze(1)
    if kind == "gaussian_noise":
        return (x + torch.randn(x.shape, generator=gen, device=dev) * [0.04, 0.08, 0.12][s]).clamp(0, 1)
    if kind == "gaussian_blur":
        import torchvision.transforms.functional as TF
        k = [5, 9, 15][s]
        return TF.gaussian_blur(x, [k, k], [k / 4.0, k / 4.0])
    if kind == "motion_blur":
        L = [7, 13, 21][s]
        ker = torch.zeros(C, 1, 1, L, device=dev); ker[..., :] = 1.0 / L
        return F.conv2d(F.pad(x, (L // 2, L // 2, 0, 0), mode="replicate"), ker, groups=C)
    if kind == "jpeg":
        from torchvision.io import encode_jpeg, decode_jpeg
        q = [30, 15, 8][s]
        u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
        out = torch.stack([decode_jpeg(encode_jpeg(im, quality=q)) for im in u8]).float() / 255
        return out.to(dev)
    if kind == "low_resolution":
        r = [112, 64, 40][s]
        return F.interpolate(aa_resize(x, r),
                             size=(H, W), mode="bilinear", align_corners=False)
    if kind == "occlusion":
        frac = [0.1, 0.2, 0.35][s]
        side = int(round(math.sqrt(frac) * H))
        out = x.clone()
        for b in range(B):
            i = int(torch.randint(0, H - side + 1, (1,), generator=gen, device=dev))
            j = int(torch.randint(0, W - side + 1, (1,), generator=gen, device=dev))
            out[b, :, i:i + side, j:j + side] = x[b].mean(dim=(1, 2), keepdim=True)
        return out
    raise ValueError(kind)


@torch.no_grad()
def robustness(model, bundle, ids, device, K, int8=False, seed=0):
    m = quantize_dynamic_int8(deploy_copy(model)) if int8 else model.eval()
    dev = torch.device("cpu") if int8 else device
    y = bundle.labels[ids]
    res = {}
    clean = predict(m, bundle, ids, dev, bs=32, heads=False)["cls"]
    res["clean"] = _s(classification_metrics(clean, y, K))
    for kind in CORRUPTIONS:
        for sev in (1, 2, 3):
            gen = torch.Generator(device=dev); gen.manual_seed(seed)
            def tf(xu8):
                x = aa_resize(to_float(xu8), 240)[:, :, 8:232, 8:232]
                return normalize(corrupt(x, kind, sev, gen))
            lg = predict(m, bundle, ids, dev, bs=32, heads=False, transform=tf)["cls"]
            met = _s(classification_metrics(lg, y, K))
            met["agreement_with_clean"] = float((lg.argmax(1) == clean.argmax(1)).mean())
            res[f"{kind}@{sev}"] = met
    return res


def _s(m):
    return {k: m[k] for k in ("n", "n_correct", "acc", "macro_f1", "ece") if k in m}


# ----------------------------------------------------------------------------- background substitution (PlantVillage)
def background_sets(pv_bundle, ids, zp_arr=None, seed=0, max_n=600):
    """Return uint8 arrays (n,256,256,3): original, segmented (black background), leaf pasted on field
    backgrounds (random crops of ZPDD field images), and leaf masks."""
    rng = np.random.default_rng(seed)
    items = pv_bundle.meta["items"]
    sel = [i for i in ids if items[i].get("seg")][:max_n]
    orig, seg, comp, masks = [], [], [], []
    for i in sel:
        o = np.asarray(pv_bundle.arr[i])
        s = load_resized(items[i]["seg"])
        msk = (s.astype(int).sum(-1) > 45)
        if zp_arr is not None and len(zp_arr):
            bg = np.asarray(zp_arr[rng.integers(len(zp_arr))])
            if rng.random() < 0.5:
                bg = bg[:, ::-1]
        else:
            bg = (rng.random((256, 256, 3)) * 255).astype(np.uint8)
        c = np.where(msk[..., None], o, bg)
        orig.append(o); seg.append(s); comp.append(c); masks.append(msk)
    if not sel:
        raise RuntimeError("no PlantVillage test image has a segmented ('_final_masked') counterpart")
    return np.array(sel), np.stack(orig), np.stack(seg), np.stack(comp), np.stack(masks)


@torch.no_grad()
def predict_array(model, arr_u8, device, bs=64):
    model.eval(); out = []
    for s in range(0, len(arr_u8), bs):
        x = torch.from_numpy(np.ascontiguousarray(arr_u8[s:s + bs])).to(device)
        out.append(model(eval_transform(x)).float().cpu())
    return torch.cat(out).numpy()


def background_test(model, sets, labels, device, K):
    sel, orig, seg, comp, masks = sets
    y = labels[sel]
    res = {}
    lo = predict_array(model, orig, device)
    for name, arr in (("original", orig), ("segmented_black", seg), ("field_background", comp)):
        lg = lo if name == "original" else predict_array(model, arr, device)
        met = _s(classification_metrics(lg, y, K))
        met["agreement_with_original"] = float((lg.argmax(1) == lo.argmax(1)).mean())
        res[name] = met
    return res


# ----------------------------------------------------------------------------- attention rollout / foreground ratio
@torch.no_grad()
def attention_rollout(model, x):
    """Abnar & Zuidema rollout for LucidViT; returns (B, g, g) maps for the class token."""
    model.set_keep_attn(True)
    model(x)
    atts = model.attention_maps()
    model.set_keep_attn(False)
    B, _, N, _ = atts[0].shape
    R = torch.eye(N, device=x.device).unsqueeze(0).repeat(B, 1, 1)
    for A in atts:
        A = A.float().mean(1)
        A = A + torch.eye(N, device=x.device)
        A = A / A.sum(-1, keepdim=True)
        R = A @ R
    g = int(round(math.sqrt((x.shape[-1] // model.patch) ** 2)))
    m = R[:, 0, 1:1 + g * g].reshape(B, g, g)
    return m / m.sum(dim=(1, 2), keepdim=True)


def gradcam(teacher, tname, x, target):
    from .models import teacher_feature_module
    store = {}
    mod = teacher_feature_module(teacher, tname)
    def fh(m, i, o):
        store["a"] = o
        o.register_hook(lambda g: store.__setitem__("g", g))
    h1 = mod.register_forward_hook(fh)
    teacher.zero_grad()
    x = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        out = teacher(x)
        out.gather(1, target.view(-1, 1)).sum().backward()
    h1.remove()
    w = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["a"]).sum(1))
    cam = F.interpolate(cam.unsqueeze(1), size=(14, 14), mode="bilinear", align_corners=False).squeeze(1)
    return (cam / cam.sum(dim=(1, 2), keepdim=True).clamp(min=1e-8)).detach()


def foreground_ratio(maps, masks):
    """Fraction of attention mass inside the leaf mask (masks: n,256,256 bool)."""
    mk = torch.from_numpy(masks.astype(np.float32)).unsqueeze(1)
    mk = F.interpolate(mk, size=(240, 240), mode="area")[..., 8:232, 8:232]
    mk = F.adaptive_avg_pool2d(mk, maps.shape[-1]).squeeze(1)
    return (maps.cpu() * mk).sum(dim=(1, 2)).numpy()


# ----------------------------------------------------------------------------- features for CKA
@torch.no_grad()
def teacher_penultimate(teacher, tname, x):
    if tname == "resnet101":
        mods = list(teacher.children())[:-1]
        f = x
        for m in mods:
            f = m(f)
        return f.flatten(1)
    f = teacher.features(x); f = teacher.avgpool(f).flatten(1)
    return teacher.classifier[:-1](f)


@torch.no_grad()
def cka_teacher_student(teacher, tname, students, bundle, ids, device, n=512):
    ids = np.asarray(ids)[:n]
    tf, sf = [], {k: {} for k in students}
    for s in range(0, len(ids), 32):
        x, _ = bundle.batch(ids[s:s + 32], device)
        x = eval_transform(x)
        tf.append(teacher_penultimate(teacher, tname, x).float().cpu())
        for k, m in students.items():
            o = forward_heads(m, x)
            for key in ("feat_cls", "feat_dist"):
                if o.get(key) is not None:
                    sf[k].setdefault(key, []).append(o[key].float().cpu())
            if o.get("patch") is not None:
                sf[k].setdefault("feat_patchmean", []).append(o["patch"].float().mean(1).cpu())
    T = torch.cat(tf).numpy()
    out = {}
    for k, d in sf.items():
        for key, v in d.items():
            out[f"{k}:{key}"] = linear_cka(T, torch.cat(v).numpy())
    return out


def teacher_soft_label_stats(test_logits, temps=(0.5, 1, 2, 3, 4, 5)):
    out = {}
    for T in temps:
        p = softmax(test_logits, T)
        ent = -np.sum(p * np.log(p + 1e-12), 1)
        srt = np.sort(p, 1)
        out[str(T)] = dict(mean_entropy=float(ent.mean()), mean_max_prob=float(srt[:, -1].mean()),
                           mean_second_prob=float(srt[:, -2].mean()),
                           frac_max_prob_gt_0_99=float((srt[:, -1] > 0.99).mean()))
    return out
