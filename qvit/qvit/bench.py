"""Efficiency measurements.

For every model and numeric format we report: MACs (torch FlopCounterMode, MAC = FLOP/2), parameters,
serialized size, CPU latency (mean / median / p95, ms per image) at batch 1 and batch 8, throughput,
peak resident memory of a fresh process (minus the empty-process baseline), and optional GPU latency /
energy (NVML).  Every measurement is taken in a separate Python process so that memory figures are not
contaminated.  Warm-up: 20 iterations; timed: 100 iterations (configurable).
"""
import os, sys, json, time, subprocess, copy, platform
import numpy as np
import torch
import torch.nn as nn

from .common import LOG, jdump
from .models import build_model
from .train import quantize_dynamic_int8, deploy_copy, state_size_bytes


def count_macs(model, size=224):
    from torch.utils.flop_counter import FlopCounterMode
    m = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, 3, size, size)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            m(x)
    return fc.get_total_flops() / 2


def _peak_rss_mb():
    try:
        mi = _Proc().memory_info()
        if hasattr(mi, "peak_wset"):           # Windows
            return mi.peak_wset / 2**20
    except Exception:
        pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 if sys.platform != "darwin" else r / 2**20
    except Exception:
        return float("nan")


class _Proc:
    """psutil.Process() if available, otherwise a minimal stand-in (Windows: GetProcessMemoryInfo; POSIX: /proc)."""
    def __init__(self):
        try:
            import psutil
            self._p = psutil.Process()
        except Exception:
            self._p = None

    def memory_info(self):
        if self._p is not None:
            return self._p.memory_info()
        from types import SimpleNamespace
        rss = float("nan")
        try:
            if sys.platform == "win32":
                import ctypes
                from ctypes import wintypes

                class PMC(ctypes.Structure):
                    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
                c = PMC(); c.cb = ctypes.sizeof(PMC)
                h = ctypes.windll.kernel32.GetCurrentProcess()
                ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
                return SimpleNamespace(rss=c.WorkingSetSize, peak_wset=c.PeakWorkingSetSize)
            with open("/proc/self/statm") as f:
                rss = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            pass
        return SimpleNamespace(rss=rss)


def _load(spec):
    m = build_model(spec["kind"], spec["arch"], spec["K"], pretrained=False,
                    distill=spec.get("distill", False))
    if spec.get("ckpt"):
        sd = torch.load(spec["ckpt"], map_location="cpu")["model"]
        m.load_state_dict(sd, strict=False)
    m = deploy_copy(m)
    if spec["fmt"] == "int8":
        m = quantize_dynamic_int8(m)
    return m.eval()


def worker(spec):
    """Runs inside a fresh process."""
    import gc, threading, importlib
    torch.set_num_threads(spec["threads"])
    proc = _Proc()
    if spec.get("fmt") == "none":
        importlib.import_module("torch.ao.quantization")  # same imports as the real run (no local 'torch' rebinding)
        rss = proc.memory_info().rss / 2**20
        return dict(peak_rss_MiB=rss, rss_after_load_MiB=rss)
    m = _load(spec)
    gc.collect()                          # drop the FP32 copies made while building / quantising
    rss_load = proc.memory_info().rss / 2**20
    peak = [proc.memory_info().rss]; stop = threading.Event()

    def _mon():                           # peak resident memory DURING inference only
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss); time.sleep(0.002)
    th = threading.Thread(target=_mon, daemon=True); th.start()
    bs = spec["bs"]
    x = torch.randn(bs, 3, 224, 224)
    with torch.inference_mode():
        for _ in range(spec["warmup"]):
            m(x)
        ts = []
        for _ in range(spec["reps"]):
            t = time.perf_counter(); m(x); ts.append((time.perf_counter() - t) * 1000)
    stop.set(); th.join()
    ts = np.array(ts)
    return dict(lat_ms_batch_mean=float(ts.mean()), lat_ms_batch_median=float(np.median(ts)),
                lat_ms_batch_p95=float(np.percentile(ts, 95)), lat_ms_per_img_mean=float(ts.mean() / bs),
                lat_ms_per_img_median=float(np.median(ts) / bs), lat_ms_per_img_p95=float(np.percentile(ts, 95) / bs),
                throughput_img_s=float(bs * 1000 / ts.mean()), peak_rss_MiB=peak[0] / 2**20,
                rss_after_load_MiB=rss_load, process_lifetime_peak_MiB=_peak_rss_mb())


def run_in_subprocess(spec, timeout=3600):
    cmd = [sys.executable, "-m", "qvit.bench", json.dumps(spec)]
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=here)
    except subprocess.TimeoutExpired:
        return dict(error=f"timeout after {timeout}s")
    for line in r.stdout.splitlines()[::-1]:
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return dict(error=(r.stderr or r.stdout)[-2000:])


def cpu_benchmark(specs, threads_list, batch_sizes=(1, 8), warmup=20, reps=100):
    rows = []
    for threads in threads_list:
        base = run_in_subprocess(dict(fmt="none", threads=threads))
        for spec in specs:
            for bs in batch_sizes:
                for fmt in ("fp32", "int8"):
                    s = dict(spec, fmt=fmt, bs=bs, threads=threads, warmup=warmup if bs == 1 else max(3, warmup // 2),
                             reps=reps if bs == 1 else max(5, reps // 3))
                    r = run_in_subprocess(s)
                    if "peak_rss_MiB" in r and "peak_rss_MiB" in base:
                        r["peak_rss_minus_baseline_MiB"] = r["peak_rss_MiB"] - base["peak_rss_MiB"]
                    r.update(name=spec["name"], fmt=fmt, bs=bs, threads=threads)
                    LOG.info(f"  bench {spec['name']} {fmt} bs{bs} t{threads}: "
                             f"{r.get('lat_ms_per_img_median', float('nan')):.2f} ms/img")
                    rows.append(r)
    return rows


def static_info(spec):
    m = build_model(spec["kind"], spec["arch"], spec["K"], pretrained=False)
    m = deploy_copy(m)
    q = quantize_dynamic_int8(m)
    return dict(name=spec["name"], params=sum(p.numel() for p in m.parameters()), macs=count_macs(m),
                size_fp32_MiB=state_size_bytes(m) / 2**20, size_int8_MiB=state_size_bytes(q) / 2**20)


@torch.no_grad()
def gpu_benchmark(spec, bs_list=(1, 64), warmup=20, reps=100):
    if not torch.cuda.is_available():
        return []
    dev = torch.device("cuda")
    m = build_model(spec["kind"], spec["arch"], spec["K"], pretrained=False)
    m = deploy_copy(m).to(dev).eval()
    rows = []
    nv = None
    try:
        import pynvml
        pynvml.nvmlInit(); nv = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        nv = None
    for prec in ("fp32", "fp16"):
        for bs in bs_list:
            x = torch.randn(bs, 3, 224, 224, device=dev)
            ctx = torch.autocast("cuda", dtype=torch.float16, enabled=prec == "fp16")
            with ctx:
                for _ in range(warmup):
                    m(x)
                torch.cuda.synchronize()
                st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                powers = []
                t_all = time.perf_counter()
                ts = []
                for _ in range(reps):
                    st.record(); m(x); en.record(); torch.cuda.synchronize(); ts.append(st.elapsed_time(en))
                    if nv is not None:
                        powers.append(pynvml.nvmlDeviceGetPowerUsage(nv) / 1000.0)
                wall = time.perf_counter() - t_all
            ts = np.array(ts)
            r = dict(name=spec["name"], prec=prec, bs=bs, lat_ms_batch_median=float(np.median(ts)),
                     lat_ms_per_img_median=float(np.median(ts) / bs), lat_ms_per_img_p95=float(np.percentile(ts, 95) / bs),
                     throughput_img_s=float(bs * 1000 / ts.mean()),
                     peak_gpu_mem_MiB=float(torch.cuda.max_memory_allocated() / 2**20))
            if powers:
                r["avg_power_W"] = float(np.mean(powers))
                r["energy_J_per_img"] = float(np.mean(powers) * (ts.mean() / 1000) / bs)
            rows.append(r)
            torch.cuda.reset_peak_memory_stats()
    return rows


def onnx_benchmark(spec, bundle, calib_ids, test_ids, outdir, threads=1, reps=100):
    """ONNX Runtime FP32, dynamic INT8 and static INT8 (QDQ, 100 calibration images): accuracy + latency.
    Gives a deployable static-INT8 path for CNN baselines (whose convolutions torch dynamic PTQ leaves in FP32)."""
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, quantize_static, QuantType, CalibrationDataReader, QuantFormat
    from .augment import eval_transform
    os.makedirs(outdir, exist_ok=True)
    m = build_model(spec["kind"], spec["arch"], spec["K"], pretrained=False)
    if spec.get("ckpt"):
        m.load_state_dict(torch.load(spec["ckpt"], map_location="cpu")["model"], strict=False)
    m = deploy_copy(m)
    fp = os.path.join(outdir, spec["name"] + "_fp32.onnx")
    kw = dict(input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "b"}, "y": {0: "b"}}, opset_version=17)
    x0 = torch.randn(1, 3, 224, 224)
    try:                                   # classic TorchScript exporter
        torch.onnx.export(m, x0, fp, dynamo=False, **kw)
    except Exception as e1:                # newer torch: dynamo exporter (needs onnxscript, opset >= 18)
        LOG.info(f"  ONNX TorchScript export failed ({e1!r}); trying the dynamo exporter")
        kw2 = dict(kw, opset_version=18)
        try:
            torch.onnx.export(m, x0, fp, dynamo=True, **kw2)
        except TypeError:
            torch.onnx.export(m, x0, fp, **kw2)
    cpu = torch.device("cpu")

    def batches(ids, bs=16):
        for s in range(0, len(ids), bs):
            x, _ = bundle.batch(ids[s:s + bs], cpu)
            yield eval_transform(x).numpy()

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(batches(calib_ids, 1))
        def get_next(self):
            b = next(self.it, None)
            return None if b is None else {"x": b}

    paths = {"fp32": fp}
    try:
        paths["int8_dynamic"] = os.path.join(outdir, spec["name"] + "_dyn.onnx")
        quantize_dynamic(fp, paths["int8_dynamic"], weight_type=QuantType.QInt8)
    except Exception as e:
        LOG.info(f"  ORT dynamic failed: {e!r}"); paths.pop("int8_dynamic", None)
    try:
        paths["int8_static"] = os.path.join(outdir, spec["name"] + "_static.onnx")
        quantize_static(fp, paths["int8_static"], Reader(), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    except Exception as e:
        LOG.info(f"  ORT static failed: {e!r}"); paths.pop("int8_static", None)
    rows = []
    y = bundle.labels[test_ids]
    for fmt, p in paths.items():
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        logits = np.concatenate([sess.run(None, {"x": b})[0] for b in batches(test_ids)])
        x1 = next(batches(test_ids[:1], 1))
        for _ in range(20):
            sess.run(None, {"x": x1})
        ts = []
        for _ in range(reps):
            t = time.perf_counter(); sess.run(None, {"x": x1}); ts.append((time.perf_counter() - t) * 1000)
        rows.append(dict(name=spec["name"], fmt="onnx_" + fmt, threads=threads, size_MiB=os.path.getsize(p) / 2**20,
                         acc=float((logits.argmax(1) == y).mean()), n=int(len(y)), n_correct=int((logits.argmax(1) == y).sum()),
                         lat_ms_median=float(np.median(ts)), lat_ms_p95=float(np.percentile(ts, 95))))
        np.save(os.path.join(outdir, f"{spec['name']}_{fmt}_test_logits.npy"), logits)
    return rows


if __name__ == "__main__":
    spec = json.loads(sys.argv[1])
    try:
        print("RESULT " + json.dumps(worker(spec)))
    except Exception as e:
        import traceback; tb = traceback.format_exc(); print(tb, file=sys.stderr)
        print("RESULT " + json.dumps(dict(error=repr(e), tb=tb[-1500:])))
