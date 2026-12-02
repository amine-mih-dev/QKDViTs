"""Pre-download every ImageNet checkpoint the suite needs, robust to slow / unstable connections.

torchvision weights are fetched with a resumable HTTP downloader (Range requests, unlimited restarts within a
time budget) straight into the torch-hub cache, under the exact file name torchvision expects, so later
`weights=...` calls load them from disk.  timm weights go through huggingface_hub (which resumes partial
files itself) with several retries.  The outcome is written to results/weights.json; jobs whose weights could
not be obtained are skipped (logged in logs/skipped.json) instead of failing the whole run.
"""
import os, time, hashlib, urllib.request
from .common import LOG

TV_WEIGHTS = {  # name -> (torchvision weights enum path)
    "resnet101": ("ResNet101_Weights", "DEFAULT"),
    "alexnet": ("AlexNet_Weights", "IMAGENET1K_V1"),
    "vgg19": ("VGG19_Weights", "IMAGENET1K_V1"),
    "shufflenetv2": ("ShuffleNet_V2_X1_0_Weights", "IMAGENET1K_V1"),
}


def _resumable(url, dest, budget_s=6 * 3600, chunk=1 << 20):
    part = dest + ".part"
    t_end = time.time() + budget_s
    total = None
    attempt = 0
    while time.time() < t_end:
        attempt += 1
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "qvit"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status == 200 and have:          # server ignored Range -> restart
                    have = 0; open(part, "wb").close()
                cr = r.headers.get("Content-Range")
                if cr and "/" in cr:
                    total = int(cr.split("/")[-1])
                elif r.headers.get("Content-Length"):
                    total = have + int(r.headers["Content-Length"])
                with open(part, "ab") as f:
                    last = time.time()
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
                        if time.time() - last > 60:
                            last = time.time()
                            LOG.info(f"    {os.path.basename(dest)}: {os.path.getsize(part)/2**20:.0f}"
                                     f"/{(total or 0)/2**20:.0f} MiB")
            if total is None or os.path.getsize(part) >= total:
                os.replace(part, dest)
                return True
        except Exception as e:
            if getattr(e, "code", None) == 416:        # range not satisfiable -> already complete
                os.replace(part, dest); return True
            if getattr(e, "code", None) in (401, 403, 404, 410, 451):   # permanent: blocked / not found
                LOG.info(f"    {url}: HTTP {e.code} - giving up (the network blocks this address)")
                return False
            LOG.info(f"    download interrupted ({e!r}); retry {attempt} in 10 s")
            time.sleep(10)
    return False


def _sha_prefix_ok(path):
    """torchvision file names end with the first 8+ hex digits of the SHA-256 of the file."""
    stem = os.path.splitext(os.path.basename(path))[0]
    pref = stem.rsplit("-", 1)[-1]
    if not all(c in "0123456789abcdef" for c in pref) or len(pref) < 6:
        return True
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().startswith(pref)


def fetch_torchvision(name):
    import torch, torchvision.models as tvm
    enum, member = TV_WEIGHTS[name]
    w = getattr(getattr(tvm, enum), member)
    d = os.path.join(torch.hub.get_dir(), "checkpoints"); os.makedirs(d, exist_ok=True)
    dest = os.path.join(d, os.path.basename(w.url))
    if os.path.exists(dest) and _sha_prefix_ok(dest):
        return True, dest
    LOG.info(f"  [weights] downloading {w.url}")
    ok = _resumable(w.url, dest)
    if ok and not _sha_prefix_ok(dest):
        os.remove(dest); ok = False
        LOG.info(f"  [weights] {name}: checksum mismatch, file removed")
    return ok, dest


def fetch_timm(timm_name, tries=8):
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    import timm
    last = None
    for k in range(tries):
        try:
            timm.create_model(timm_name, pretrained=True, num_classes=10)
            return True, ""
        except Exception as e:
            last = e
            LOG.info(f"  [weights] {timm_name}: attempt {k+1}/{tries} failed ({e!r})")
            time.sleep(15)
    return False, repr(last)


def fetch_all(teachers, baselines, baseline_specs):
    out = {}
    for t in teachers:
        ok, info = fetch_torchvision(t)
        out[t] = dict(ok=ok, info=info)
        LOG.info(f"[weights] {t}: {'ok' if ok else 'UNAVAILABLE'}")
    for b in baselines:
        spec = baseline_specs[b]
        try:
            ok, info = fetch_torchvision(b) if spec.startswith("tv:") else fetch_timm(spec)
        except ImportError as e:
            ok, info = False, f"timm not installed ({e!r})"
        out[b] = dict(ok=ok, info=info)
        LOG.info(f"[weights] {b}: {'ok' if ok else 'UNAVAILABLE'}")
    return out
