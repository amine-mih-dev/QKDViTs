"""Dataset scanning, caching, near-duplicate grouping and leakage-free splitting.

Every image is decoded once, EXIF-corrected, resized to 256x256 and stored in a
uint8 memmap (cache/<ds>_256.u8).  Splits are written as CSV files that list the
exact sample identifiers of every partition.
"""
import os, re, csv, glob, json, datetime
import numpy as np
from PIL import Image, ImageOps
from .common import LOG, jdump, jload

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
CACHE_SIDE = 256


def _imgs(d):
    return sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(IMG_EXT))


def _find_dir(root, must_have):
    """Return first directory under root that contains all sub-folder names in must_have (case-insensitive)."""
    for cur, dirs, _ in os.walk(root):
        low = {d.lower(): d for d in dirs}
        if all(m.lower() in low for m in must_have):
            return cur, [low[m.lower()] for m in must_have]
    return None, None


# ----------------------------------------------------------------------------- scanning
def scan_plantvillage(root):
    base, _ = _find_dir(os.path.join(root, "PlantVillage"), ["color"])
    if base is None:
        raise FileNotFoundError("PlantVillage 'color' folder not found under " + root)
    color = os.path.join(base, "color")
    seg = os.path.join(base, "segmented")
    items = []
    for cdir in sorted(glob.glob(os.path.join(color, "Tomato___*"))):
        cname = os.path.basename(cdir).split("___", 1)[1]
        segdir = os.path.join(seg, os.path.basename(cdir))
        segmap = {}
        if os.path.isdir(segdir):
            for s in _imgs(segdir):
                stem = os.path.splitext(os.path.basename(s))[0].replace("_final_masked", "")
                segmap[stem] = s
        for f in _imgs(cdir):
            stem = os.path.splitext(os.path.basename(f))[0]
            items.append(dict(path=f, cls=cname, orig_split="", time="", seg=segmap.get(stem, "")))
    return items


def scan_taiwan(root):
    base, names = _find_dir(os.path.join(root, "Taiwan tomato"), ["Train", "Test"])
    if base is None:
        raise FileNotFoundError("Taiwan Train/Test folders not found")
    tr, te = names
    items = []
    for sp, d in (("train", tr), ("test", te)):
        for cdir in sorted(glob.glob(os.path.join(base, d, "*"))):
            if not os.path.isdir(cdir):
                continue
            for f in _imgs(cdir):
                items.append(dict(path=f, cls=os.path.basename(cdir), orig_split=sp, time="", seg=""))
    return items


_TS = re.compile(r"(\d{8})_(\d{6})")


def scan_zpdd(root):
    base, names = _find_dir(os.path.join(root, "ZPDD"), ["train", "val", "test"])
    if base is None:
        raise FileNotFoundError("ZPDD train/val/test folders not found")
    items = []
    for sp, d in zip(("train", "val", "test"), names):
        for cdir in sorted(glob.glob(os.path.join(base, d, "*"))):
            if not os.path.isdir(cdir):
                continue
            for f in _imgs(cdir):
                m = _TS.search(os.path.basename(f))
                t = ""
                if m:
                    t = datetime.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").isoformat()
                items.append(dict(path=f, cls=os.path.basename(cdir), orig_split=sp, time=t, seg=""))
    return items


SCANNERS = dict(pv=scan_plantvillage, tw=scan_taiwan, zp=scan_zpdd)


# ----------------------------------------------------------------------------- caching
def load_resized(path, side=CACHE_SIDE):
    im = Image.open(path)
    try:
        im.draft("RGB", (side * 2, side * 2))
    except Exception:
        pass
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    sc = side / min(w, h)
    nw, nh = max(side, round(w * sc)), max(side, round(h * sc))
    im = im.resize((nw, nh), Image.BICUBIC)
    l, t = (nw - side) // 2, (nh - side) // 2
    return np.asarray(im.crop((l, t, l + side, t + side)), dtype=np.uint8)


def build_cache(ds, root, cache_dir, limit_per_class=None):
    os.makedirs(cache_dir, exist_ok=True)
    meta_p = os.path.join(cache_dir, f"{ds}_meta.json")
    arr_p = os.path.join(cache_dir, f"{ds}_256.u8")
    if os.path.exists(meta_p) and os.path.exists(arr_p):
        meta = jload(meta_p)
        if meta.get("limit_per_class") == limit_per_class:
            return meta
    items = SCANNERS[ds](root)
    if limit_per_class:
        keep, cnt = [], {}
        for it in items:
            k = (it["cls"], it["orig_split"])
            if cnt.get(k, 0) < limit_per_class:
                keep.append(it); cnt[k] = cnt.get(k, 0) + 1
        items = keep
    classes = sorted({it["cls"] for it in items})
    n = len(items)
    LOG.info(f"[cache] {ds}: {n} images, {len(classes)} classes -> {arr_p}")
    mm = np.lib.format.open_memmap(arr_p + ".npy", mode="w+", dtype=np.uint8, shape=(n, CACHE_SIDE, CACHE_SIDE, 3))
    sizes = []
    for i, it in enumerate(items):
        with Image.open(it["path"]) as im0:
            sizes.append(list(im0.size))
        mm[i] = load_resized(it["path"])
        if (i + 1) % 1000 == 0:
            LOG.info(f"  cached {i+1}/{n}")
    mm.flush(); del mm
    os.replace(arr_p + ".npy", arr_p)
    for i, it in enumerate(items):
        it["id"] = i
        it["label"] = classes.index(it["cls"])
        it["orig_size"] = sizes[i]
        it["bytes"] = os.path.getsize(it["path"])
    meta = dict(ds=ds, classes=classes, items=items, n=n, limit_per_class=limit_per_class)
    jdump(meta, meta_p)
    return meta


def open_cache(ds, cache_dir):
    meta = jload(os.path.join(cache_dir, f"{ds}_meta.json"))
    arr = np.lib.format.open_memmap(os.path.join(cache_dir, f"{ds}_256.u8"), mode="r")
    return meta, arr


# ----------------------------------------------------------------------------- perceptual hashing
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _dct_matrix(n):
    """Orthonormal DCT-II matrix (identical to scipy.fftpack.dct(..., norm='ortho')); numpy only."""
    k = np.arange(n)[:, None]; i = np.arange(n)[None, :]
    C = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    C[0] /= np.sqrt(2.0)
    return C


_DCT32 = _dct_matrix(32)


def _phash_bits(gray32):
    d = (_DCT32 @ gray32 @ _DCT32.T)[:8, :8]
    bits = (d > np.median(d)).flatten()
    return np.packbits(bits).view(">u8")[0]


def dihedral_phashes(img_u8):
    g = np.asarray(Image.fromarray(img_u8).convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    outs = []
    for k in range(4):
        r = np.rot90(g, k)
        outs.append(_phash_bits(r)); outs.append(_phash_bits(r[:, ::-1]))
    return np.array(outs, dtype=np.uint64)


def compute_hashes(arr, cache_dir, ds):
    p = os.path.join(cache_dir, f"{ds}_phash.npy")
    if os.path.exists(p):
        return np.load(p)
    H = np.stack([dihedral_phashes(arr[i]) for i in range(arr.shape[0])])  # (n,8); [:,0] = identity
    np.save(p, H)
    return H


def hamming_min(HT_rows, H0):
    """min over dihedral transforms of hamming(HT_rows[i,t], H0[j]) -> (len(rows), n)."""
    x = HT_rows[:, :, None] ^ H0[None, None, :]
    pc = _POP[x.view(np.uint8)].reshape(x.shape + (8,)).sum(-1)
    return pc.min(1)


def near_duplicate_pairs(H, thr, block=None, chunk=256):
    """Pairs (i<j) whose dihedral-invariant pHash distance <= thr. block: optional array of block ids
    restricting comparisons to the same block (e.g. same class) to keep cost manageable."""
    n = H.shape[0]
    pairs = []
    blocks = np.zeros(n, int) if block is None else np.asarray(block)
    for b in np.unique(blocks):
        idx = np.where(blocks == b)[0]
        H0 = H[idx, 0]
        for s in range(0, len(idx), chunk):
            rows = idx[s:s + chunk]
            D = hamming_min(H[rows], H0)
            ii, jj = np.where(D <= thr)
            for a, c in zip(ii, jj):
                i, j = rows[a], idx[c]
                if i < j:
                    pairs.append((int(i), int(j), int(D[a, c])))
    return pairs


class UF:
    def __init__(self, n): self.p = list(range(n))
    def f(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]; a = self.p[a]
        return a
    def u(self, a, b):
        a, b = self.f(a), self.f(b)
        if a != b: self.p[b] = a


def make_groups(meta, H, phash_thr=8, burst_sec=3, cross_class=False):
    """Group = connected component of near-duplicates (pHash) and, when capture times are available,
    of images taken within `burst_sec` seconds of each other (same class)."""
    items = meta["items"]; n = len(items)
    uf = UF(n)
    labels = [it["label"] for it in items]
    pairs = near_duplicate_pairs(H, phash_thr, block=None if cross_class else labels)
    for i, j, _ in pairs:
        uf.u(i, j)
    times = [it.get("time") for it in items]
    n_time_links = 0
    if any(times):
        order = sorted([i for i in range(n) if times[i]], key=lambda i: times[i])
        for a, b in zip(order, order[1:]):
            ta = datetime.datetime.fromisoformat(times[a]); tb = datetime.datetime.fromisoformat(times[b])
            if (tb - ta).total_seconds() <= burst_sec and labels[a] == labels[b]:
                uf.u(a, b); n_time_links += 1
    roots = [uf.f(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(sorted(set(roots)))}
    groups = [remap[r] for r in roots]
    return groups, pairs, n_time_links


# ----------------------------------------------------------------------------- splitting
def _sgkf(y, g, n_splits, seed):
    """StratifiedGroupKFold(shuffle=True, random_state=seed); NumPy replica, identical folds to scikit-learn."""
    from .npml import stratified_group_kfold
    return stratified_group_kfold(y, g, n_splits, seed)


ZP_BURST_SEC = 30        # ZPDD capture bursts: same class, consecutive shots <= 30 s apart (primary grouping)
ZP_SESSION_SEC = 300     # ZPDD capture sessions: gaps > 5 min (strict sensitivity analysis)
ZP_FOLDS = 3             # every ZPDD class has >= 3 burst groups, so each fold can test every class


def _strat_val(rest, y, frac, seed):
    """Stratified random validation subset of `rest` (NOT grouped).  Used for ZPDD only, where the few large
    capture groups make a grouped inner split leave some classes without training images.  The validation set
    only selects the checkpoint; the TEST fold stays group-disjoint from train and val."""
    rng = np.random.RandomState(seed)
    va = []
    for k in np.unique(y[rest]):
        idx = rest[y[rest] == k]
        idx = idx[rng.permutation(len(idx))]
        nv = int(round(frac * len(idx)))
        if len(idx) >= 3:
            nv = min(max(1, nv), len(idx) - 2)
        else:
            nv = 0
        va += list(idx[:nv])
    return set(int(i) for i in va)


def make_protocols(ds, meta, groups, split_seed=0, zp_folds=ZP_FOLDS, session_groups=None):
    """Return dict protocol_name -> list of (id, split)."""
    items = meta["items"]
    ids = np.arange(len(items))
    y = np.array([it["label"] for it in items]); g = np.array(groups)
    P = {}
    if ds == "pv":
        folds = _sgkf(y, g, 10, split_seed)
        te = set(folds[0][1]); va = set(folds[1][1])
        P["pv"] = [(i, "test" if i in te else "val" if i in va else "train") for i in ids]
    elif ds == "tw":
        tr_ids = np.array([i for i in ids if items[i]["orig_split"] == "train"])
        folds = _sgkf(y[tr_ids], g[tr_ids], 7, split_seed)
        va = set(tr_ids[folds[0][1]])
        P["tw"] = [(i, "test" if items[i]["orig_split"] == "test" else "val" if i in va else "train") for i in ids]
    elif ds == "zp":
        outer = _sgkf(y, g, zp_folds, split_seed)
        for k, (rest, te) in enumerate(outer):
            va = _strat_val(rest, y, 1 / 6, split_seed + 1 + k); te = set(te)
            P[f"zp_f{k}"] = [(i, "test" if i in te else "val" if i in va else "train") for i in ids]
        # strict sensitivity analysis: whole capture SESSIONS held out (2 folds: two classes have 2 sessions only)
        if session_groups is not None:
            sg = np.array(session_groups)
            for k, (rest, te) in enumerate(_sgkf(y, sg, 2, split_seed)):
                va = _strat_val(rest, y, 1 / 6, split_seed + 11 + k); te = set(te)
                P[f"zp_sess_f{k}"] = [(i, "test" if i in te else "val" if i in va else "train") for i in ids]
        # authors' original folder split (kept only to quantify the optimism caused by leakage)
        P["zp_orig"] = [(i, items[i]["orig_split"]) for i in ids]
    return P


def write_split_csv(path, meta, groups, assign):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "label", "class", "group", "relpath"])
        for i, sp in assign:
            it = meta["items"][i]
            w.writerow([i, sp, it["label"], it["cls"], groups[i], it["path"]])


def read_split_csv(path):
    out = {"train": [], "val": [], "test": []}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["split"]].append(int(r["id"]))
    return {k: np.array(v, dtype=np.int64) for k, v in out.items()}


def leakage_report(meta, groups, pairs, assign):
    """How many evaluation images share a near-duplicate group with a training image."""
    sp = {i: s for i, s in assign}
    gtrain = {groups[i] for i, s in assign if s == "train"}
    rep = {}
    for part in ("val", "test"):
        ids = [i for i, s in assign if s == part]
        rep[part] = dict(n=len(ids), sharing_group_with_train=int(sum(groups[i] in gtrain for i in ids)))
    cross = [(i, j, d) for i, j, d in pairs if sp.get(i) != sp.get(j)]
    rep["near_dup_pairs_total"] = len(pairs)
    rep["near_dup_pairs_crossing_partitions"] = len(cross)
    return rep


def class_counts(meta, assign):
    cl = meta["classes"]; out = {s: {c: 0 for c in cl} for s in ("train", "val", "test")}
    for i, s in assign:
        out[s][meta["items"][i]["cls"]] += 1
    return out
