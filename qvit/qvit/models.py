"""Model zoo.

Students S1_Green / S2_Small / S3_Base re-implement 
the `vit-pytorch` (lucidrains) ViT used in the
manuscript.  With patch 16, dim_head 64 and the
MLP widths below, the automatically counted parameters
are 19.67M / 19.28M / 85.78M for 10 classes, i.e. the
values of Table 1 (19.6 / 19.2 / 85.7M) and of the
FP32 file sizes of Table 3 (75.0 / 73.6 / 327.3 MiB).
This resolves the attention inner dimension  
heads x dim_head (not the embedding dimension), 
so S1_Green (dim 768, 4 heads) has a256-d attention
projection and a 1024-d MLP, and S2_Small 
(dim 384, 12 heads) a 768-d attention projection.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

STUDENTS = {
    # name: (dim, depth, heads, mlp_dim, dim_head, patch)
    "S1_Green": (768, 8, 4, 1024, 64, 16),
    "S2_Small": (384, 8, 12, 1536, 64, 16),
    "S3_Base": (768, 12, 12, 3072, 64, 16),
}

TEACHERS = ["resnet101", "alexnet", "vgg19"]

# pretrained compact / efficient baselines (timm names unless prefixed tv:)
BASELINES = {
    "mobilenetv3_large": "mobilenetv3_large_100",
    "efficientnet_lite0": "tf_efficientnet_lite0",
    "shufflenetv2": "tv:shufflenet_v2_x1_0",
    "mobilevit_xs": "mobilevit_xs",
    "tinyvit_5m": "tiny_vit_5m_224",
    "deit_tiny": "deit_tiny_patch16_224",
    "deit_small": "deit_small_patch16_224",
    "deit_small_distilled": "deit_small_distilled_patch16_224",
    "deit_tiny_distilled": "deit_tiny_distilled_patch16_224",
}


# ----------------------------------------------------------------------------- fake quantisation (QAKD)
class _RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


def fq_weight_sym(w, bits=8):
    """Per-tensor symmetric weight quantisation (= torch default_dynamic_qconfig weight observer)."""
    qmax = 2 ** (bits - 1) - 1
    s = w.detach().abs().max().clamp(min=1e-8) / qmax
    return torch.clamp(_RoundSTE.apply(w / s), -qmax - 1, qmax) * s


def fq_act_dynamic(x, bits=8, reduce_range=True):
    """Per-tensor affine dynamic activation quantisation computed on the current tensor
    (fbgemm uses quint8 with reduce_range=True, i.e. 7 effective bits)."""
    levels = 2 ** (bits - 1 if reduce_range else bits) - 1
    xmin = torch.minimum(x.detach().min(), torch.zeros((), device=x.device, dtype=x.dtype))
    xmax = torch.maximum(x.detach().max(), torch.zeros((), device=x.device, dtype=x.dtype))
    s = ((xmax - xmin) / levels).clamp(min=1e-8)
    zp = torch.round(-xmin / s)
    q = torch.clamp(_RoundSTE.apply(x / s) + zp, 0, levels)
    return (q - zp) * s


class FQLinear(nn.Linear):
    """nn.Linear that can simulate W8A8 dynamic quantisation in the forward pass."""
    fq = False
    wbits = 8
    abits = 8

    def forward(self, x):
        if FQLinear.fq:
            w = fq_weight_sym(self.weight, FQLinear.wbits)
            xq = fq_act_dynamic(x, FQLinear.abits)
            return F.linear(xq, w, self.bias)
        return F.linear(x, self.weight, self.bias)


def set_fake_quant(on, wbits=8, abits=8):
    FQLinear.fq = bool(on); FQLinear.wbits = wbits; FQLinear.abits = abits


def to_fq_linear(model):
    for name, m in list(model.named_children()):
        if type(m) is nn.Linear:
            q = FQLinear(m.in_features, m.out_features, bias=m.bias is not None).to(m.weight.device)
            q.load_state_dict(m.state_dict())
            setattr(model, name, q)
        else:
            to_fq_linear(m)
    return model


def to_plain_linear(model):
    for name, m in list(model.named_children()):
        if type(m) is FQLinear:
            q = nn.Linear(m.in_features, m.out_features, bias=m.bias is not None).to(m.weight.device)
            q.load_state_dict(m.state_dict())
            setattr(model, name, q)
        else:
            to_plain_linear(m)
    return model


# ----------------------------------------------------------------------------- vit-pytorch replica
class FeedForward(nn.Module):
    def __init__(self, dim, hidden, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout)) if project_out else nn.Identity()
        self.keep_attn = False
        self.last_attn = None

    def forward(self, x):
        x = self.norm(x)
        B, N, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [t.reshape(B, N, self.heads, -1).transpose(1, 2) for t in qkv]
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        if self.keep_attn:
            self.last_attn = attn.detach()
        attn = self.dropout(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, -1)
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([nn.ModuleList([Attention(dim, heads, dim_head, dropout),
                                                    FeedForward(dim, mlp_dim, dropout)]) for _ in range(depth)])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class LucidViT(nn.Module):
    """ViT as in vit-pytorch, with an optional DeiT-style distillation token/head
    (as in vit_pytorch.distill.DistillWrapper: token appended after the positional embedding,
    distillation head = LayerNorm + Linear)."""

    def __init__(self, num_classes, dim, depth, heads, mlp_dim, dim_head=64, patch=16, image_size=224,
                 channels=3, dropout=0.0, emb_dropout=0.0, distill=False):
        super().__init__()
        self.patch = patch
        npatch = (image_size // patch) ** 2
        pdim = channels * patch * patch
        self.patch_norm1 = nn.LayerNorm(pdim)
        self.patch_proj = nn.Linear(pdim, dim)
        self.patch_norm2 = nn.LayerNorm(dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, npatch + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.mlp_head = nn.Linear(dim, num_classes)
        self.dim = dim
        self.num_classes = num_classes
        self.distill = False
        if distill:
            self.add_distillation()

    def add_distillation(self):
        if self.distill:
            return
        dev = self.cls_token.device
        self.distill_token = nn.Parameter(torch.randn(1, 1, self.dim, device=dev))
        self.distill_head = nn.Sequential(nn.LayerNorm(self.dim), nn.Linear(self.dim, self.num_classes)).to(dev)
        self.distill = True

    def remove_distillation(self):
        if self.distill:
            del self.distill_token
            del self.distill_head
            self.distill = False

    def patchify(self, img):
        B, C, H, W = img.shape
        p = self.patch
        x = img.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 3, 5, 1).reshape(B, (H // p) * (W // p), p * p * C)
        return x

    def forward_tokens(self, img):
        x = self.patch_norm2(self.patch_proj(self.patch_norm1(self.patchify(img))))
        B, n, _ = x.shape
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        x = x + self.pos_embedding[:, :n + 1]
        if self.distill:
            x = torch.cat([x, self.distill_token.expand(B, -1, -1)], dim=1)
        x = self.dropout(x)
        return self.transformer(x)

    def forward(self, img, all_heads=False):
        t = self.forward_tokens(img)
        cls = self.mlp_head(t[:, 0])
        if not all_heads:
            return cls
        out = {"cls": cls, "dist": None, "patch": t[:, 1:1 + (img.shape[-1] // self.patch) ** 2]}
        if self.distill:
            out["dist"] = self.distill_head(t[:, -1])
        out["feat_cls"] = t[:, 0]
        if self.distill:
            out["feat_dist"] = t[:, -1]
        return out

    def set_keep_attn(self, on):
        for layer in self.transformer.layers:
            layer[0].keep_attn = on

    def attention_maps(self):
        return [layer[0].last_attn for layer in self.transformer.layers]


def build_student(name, num_classes, distill=False):
    dim, depth, heads, mlp, dh, p = STUDENTS[name]
    return LucidViT(num_classes, dim, depth, heads, mlp, dim_head=dh, patch=p, distill=distill)


# ----------------------------------------------------------------------------- teachers
def build_teacher(name, num_classes, pretrained=True):
    import torchvision.models as tvm
    if name == "resnet101":
        m = tvm.resnet101(weights=tvm.ResNet101_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "alexnet":
        m = tvm.alexnet(weights=tvm.AlexNet_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
    elif name == "vgg19":
        m = tvm.vgg19(weights=tvm.VGG19_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[6] = nn.Linear(m.classifier[6].in_features, num_classes)
    else:
        raise ValueError(name)
    return m


def teacher_feature_module(m, name):
    """Module whose output is the last spatial feature map (for feature-level KD / CAM)."""
    if name == "resnet101":
        return m.layer4
    return m.features


# ----------------------------------------------------------------------------- pretrained baselines
class TimmDistilledWrapper(nn.Module):
    """timm DeiT-S distilled: exposes class and distillation heads separately."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, all_heads=False):
        f = self.m.forward_features(x)
        cls = self.m.head(f[:, 0])
        dist = self.m.head_dist(f[:, 1])
        if not all_heads:
            return cls
        return {"cls": cls, "dist": dist, "feat_cls": f[:, 0], "feat_dist": f[:, 1], "patch": f[:, 2:]}


def build_baseline(name, num_classes, pretrained=True):
    spec = BASELINES[name]
    if spec.startswith("tv:"):
        import torchvision.models as tvm
        m = tvm.shufflenet_v2_x1_0(weights=tvm.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    import timm
    m = timm.create_model(spec, pretrained=pretrained, num_classes=num_classes)
    if name in ("deit_small_distilled", "deit_tiny_distilled"):
        return TimmDistilledWrapper(m)
    return m


def build_model(kind, name, num_classes, distill=False, pretrained=True):
    if kind == "student":
        return build_student(name, num_classes, distill=distill)
    if kind == "teacher":
        return build_teacher(name, num_classes, pretrained)
    if kind == "baseline":
        return build_baseline(name, num_classes, pretrained)
    raise ValueError(kind)


def forward_heads(model, x):
    """Uniform interface -> dict(cls=..., dist=... or None)."""
    if isinstance(model, (LucidViT, TimmDistilledWrapper)):
        return model(x, all_heads=True)
    return {"cls": model(x), "dist": None}


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def param_breakdown(model):
    out = {}
    for n, p in model.named_parameters():
        if "patch" in n:
            k = "patch_embedding"
        elif "pos_embedding" in n or "cls_token" in n:
            k = "pos+cls"
        elif "distill" in n:
            k = "distillation token/head"
        elif "to_qkv" in n:
            k = "attention_qkv"
        elif "to_out" in n:
            k = "attention_out"
        elif ".net." in n:
            k = "ffn"
        elif "norm" in n:
            k = "layernorm"
        elif "mlp_head" in n:
            k = "classifier"
        else:
            k = "other"
        out[k] = out.get(k, 0) + p.numel()
    return out
