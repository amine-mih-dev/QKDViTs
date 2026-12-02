import os, sys, json, time, random, platform, hashlib, logging
import numpy as np

LOG = logging.getLogger("qvit")

def setup_logging(path=None):
    LOG.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    if not LOG.handlers:
        h = logging.StreamHandler(sys.stdout); h.setFormatter(fmt); LOG.addHandler(h)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8"); fh.setFormatter(fmt); LOG.addHandler(fh)
    return LOG

def jdump(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_default)
    os.replace(tmp, path)

def _default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)

def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def xpu_available():
    """Intel GPU (Arc / Core Ultra iGPU) through the PyTorch XPU backend."""
    try:
        import torch
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    except Exception:
        return False


def pick_device():
    """CUDA (NVIDIA) > XPU (Intel Arc) > CPU.  Override with the environment variable QVIT_DEVICE=cpu|cuda|xpu."""
    import torch
    want = os.environ.get("QVIT_DEVICE", "").strip().lower()
    if want:
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if xpu_available():
        return torch.device("xpu")
    return torch.device("cpu")


def amp_dtype(device):
    """Autocast dtype: bf16 where the GPU supports it natively (NVIDIA Ampere or newer, Intel XPU); fp16 on older
    NVIDIA GPUs such as the T4 / P100 offered by Colab and Kaggle (used together with a GradScaler)."""
    import torch
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.bfloat16


def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if xpu_available(): torch.xpu.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def env_report():
    import torch
    rep = dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
               cpu_count=os.cpu_count(), torch=torch.__version__,
               cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
               quant_engines=list(torch.backends.quantized.supported_engines),
               quant_engine=torch.backends.quantized.engine)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        rep.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1))
    rep["xpu_available"] = xpu_available()
    if rep["xpu_available"]:
        try:
            p = torch.xpu.get_device_properties(0)
            rep.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1))
        except Exception:
            pass
    rep["device"] = str(pick_device())
    for mod in ["torchvision", "timm", "sklearn", "onnx", "onnxruntime", "psutil", "pandas", "matplotlib"]:
        try:
            m = __import__(mod); rep[mod] = getattr(m, "__version__", "?")
        except Exception as e:
            rep[mod] = "missing"
    try:
        import psutil; rep["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception: pass
    return rep

class Timer:
    def __enter__(self): self.t = time.perf_counter(); return self
    def __exit__(self, *a): self.dt = time.perf_counter() - self.t
