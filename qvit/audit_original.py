"""Audit of the ORIGINAL manuscript artefacts.

Point it to the folder that contains the original code / checkpoints / prediction files:

    python audit_original.py --root "D:\\path\\to\\original_qvit_project" --out original_audit.json

For every checkpoint (*.pt, *.pth, *.ckpt) it reports: parameter count, tensor shapes that reveal the
architecture (embedding dim, MLP width, attention inner dim, depth, number of classes), the file size,
and the size after torch dynamic INT8 quantisation of every nn.Linear (when the checkpoint is a full
pickled model).  For every prediction file (*.npy, *.npz, *.csv with 'pred'/'label' columns) it reports
the number of samples, number of correct predictions and accuracy, so that the values of Tables 4-8 can be
traced back to the exact test sets.
"""
import os, sys, json, argparse, glob, io, re
import numpy as np


def describe_state_dict(sd):
    shapes = {k: list(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
    n = int(sum(np.prod(s) for s in shapes.values()))
    info = dict(n_params=n, n_tensors=len(shapes))
    qkv = [s for k, s in shapes.items() if "to_qkv" in k or "qkv.weight" in k]
    if qkv:
        info["qkv_weight_shapes"] = qkv[:2]
        info["depth_guess"] = len(qkv)
    ff = [s for k, s in shapes.items() if re.search(r"(net\.1|fc1|mlp\.0)\.weight$", k)]
    if ff:
        info["mlp_first_linear_shapes"] = ff[:2]
    heads = [(k, s) for k, s in shapes.items() if k.endswith("weight") and len(s) == 2 and ("head" in k or k.startswith("fc") or "classifier" in k)]
    if heads:
        info["head_shapes"] = heads[-3:]
    pos = [s for k, s in shapes.items() if "pos_embed" in k]
    if pos:
        info["pos_embedding_shape"] = pos[0]
    info["first_keys"] = list(shapes)[:12]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="original_audit.json")
    a = ap.parse_args()
    import torch
    rep = dict(checkpoints=[], predictions=[])
    for f in glob.glob(os.path.join(a.root, "**", "*"), recursive=True):
        fl = f.lower()
        if fl.endswith((".pt", ".pth", ".ckpt", ".bin")):
            r = dict(file=f, size_MiB=os.path.getsize(f) / 2**20)
            try:
                obj = torch.load(f, map_location="cpu", weights_only=False)
                if isinstance(obj, torch.nn.Module):
                    r["type"] = "full model: " + type(obj).__name__
                    r.update(describe_state_dict(obj.state_dict()))
                    try:
                        import torch.ao.quantization as tq
                        q = tq.quantize_dynamic(obj.eval(), {torch.nn.Linear}, dtype=torch.qint8)
                        b = io.BytesIO(); torch.save(q.state_dict(), b)
                        r["int8_dynamic_size_MiB"] = b.tell() / 2**20
                        r["n_linear"] = sum(1 for m in obj.modules() if type(m) is torch.nn.Linear)
                        r["linear_types_seen"] = sorted({type(m).__module__ + "." + type(m).__name__ for m in obj.modules() if "Linear" in type(m).__name__})
                    except Exception as e:
                        r["int8_error"] = repr(e)
                else:
                    sd = obj
                    if isinstance(obj, dict):
                        for k in ("model", "state_dict", "model_state_dict", "net"):
                            if k in obj and isinstance(obj[k], dict):
                                sd = obj[k]; break
                        r["dict_keys"] = [k for k in obj.keys()][:20] if isinstance(obj, dict) else None
                    r["type"] = "state_dict"
                    qkeys = [k for k in sd if "_packed_params" in k or "scale" in k]
                    r["looks_quantized"] = bool(qkeys)
                    r.update(describe_state_dict({k: v for k, v in sd.items() if hasattr(v, "shape")}))
            except Exception as e:
                r["error"] = repr(e)
            rep["checkpoints"].append(r)
        elif fl.endswith((".npy", ".npz", ".csv")):
            r = dict(file=f)
            try:
                if fl.endswith(".csv"):
                    import csv
                    rows = list(csv.DictReader(open(f, encoding="utf-8", errors="ignore")))
                    cols = rows[0].keys() if rows else []
                    pc = next((c for c in cols if "pred" in c.lower()), None)
                    lc = next((c for c in cols if c.lower() in ("label", "true", "target", "y", "y_true", "gt")), None)
                    r["n_rows"] = len(rows); r["columns"] = list(cols)
                    if pc and lc:
                        ok = sum(str(x[pc]) == str(x[lc]) for x in rows)
                        r.update(n_correct=ok, accuracy=ok / max(1, len(rows)))
                else:
                    d = np.load(f, allow_pickle=True)
                    keys = d.files if hasattr(d, "files") else ["array"]
                    r["keys"] = keys
                    r["shapes"] = {k: list((d[k] if hasattr(d, "files") else d).shape) for k in keys}
            except Exception as e:
                r["error"] = repr(e)
            rep["predictions"].append(r)
    with open(a.out, "w") as fo:
        json.dump(rep, fo, indent=1, default=str)
    print(f"{len(rep['checkpoints'])} checkpoints, {len(rep['predictions'])} prediction files -> {a.out}")


if __name__ == "__main__":
    main()
