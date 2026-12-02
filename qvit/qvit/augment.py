"""GPU batch augmentation (training only) and evaluation preprocessing, reproducing the torchvision
pipeline of the original code (src/train/data_module.py):

train: RandomRotation(180) -> RandomHorizontalFlip -> RandomVerticalFlip ->
       RandomAffine(translate=(0.2, 0.2), shear=10) -> RandomResizedCrop(224) (scale 0.08-1, ratio 3/4-4/3)
eval : Resize(240) -> CenterCrop(224)            (no augmentation for validation / test)
All geometric operations are composed into one affine sampling grid; uncovered areas are filled with 0.
"""
import math
import torch
import torch.nn.functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
OUT = 224


def to_float(xb_u8):
    """uint8 BHWC -> float BCHW in [0,1]."""
    return xb_u8.permute(0, 3, 1, 2).float().div_(255.0)


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def aa_resize(x, r):
    """Antialiased bilinear resize to r x r.  Done on the CPU for Intel XPU (no antialias kernel there), so the
    preprocessing is numerically the same on every device."""
    if x.device.type in ("cpu", "cuda"):
        return F.interpolate(x, size=(r, r), mode="bilinear", align_corners=False, antialias=True)
    return F.interpolate(x.cpu(), size=(r, r), mode="bilinear", align_corners=False, antialias=True).to(x.device)


def eval_transform(xb_u8, size=OUT):
    """Resize(240) + CenterCrop(224) applied to the cached 256x256 (aspect-preserving centre crop) image."""
    x = to_float(xb_u8)
    r = int(round(size * 240 / 224))
    x = aa_resize(x, r)
    o = (r - size) // 2
    return normalize(x[:, :, o:o + size, o:o + size])


def _u(gen, n, lo, hi, device):
    return torch.rand(n, generator=gen, device=device) * (hi - lo) + lo


def train_transform(xb_u8, gen, size=OUT):
    x = to_float(xb_u8)
    B, dev = x.shape[0], x.device
    one = torch.ones(B, device=dev); zero = torch.zeros(B, device=dev)

    def mat(a, b, c, d, e, f):
        M = torch.zeros(B, 3, 3, device=dev)
        M[:, 0, 0], M[:, 0, 1], M[:, 0, 2] = a, b, c
        M[:, 1, 0], M[:, 1, 1], M[:, 1, 2] = d, e, f
        M[:, 2, 2] = 1
        return M
    # (1) rotation in [-180, 180]
    ang = _u(gen, B, -math.pi, math.pi, dev)
    Rinv = mat(torch.cos(ang), -torch.sin(ang), zero, torch.sin(ang), torch.cos(ang), zero)
    # (2) flips
    fx = torch.where(torch.rand(B, generator=gen, device=dev) < 0.5, -1.0, 1.0)
    fy = torch.where(torch.rand(B, generator=gen, device=dev) < 0.5, -1.0, 1.0)
    Fl = mat(fx, zero, zero, zero, fy, zero)
    # (3) affine: translation up to 20% of the side (=0.4 in normalised units), x-shear in [-10, 10] deg
    tx = _u(gen, B, -0.4, 0.4, dev); ty = _u(gen, B, -0.4, 0.4, dev)
    sh = torch.tan(_u(gen, B, -10.0, 10.0, dev) * math.pi / 180)
    Ainv = mat(one, -sh, -(tx - sh * ty), zero, one, -ty)   # inverse of [[1, sh, tx], [0, 1, ty]]
    # (4) random resized crop: area 8-100%, aspect 3/4-4/3
    area = _u(gen, B, 0.08, 1.0, dev)
    r = torch.exp(_u(gen, B, math.log(3 / 4), math.log(4 / 3), dev))
    w = torch.sqrt(area * r).clamp(max=1.0); h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(B, generator=gen, device=dev) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, generator=gen, device=dev) * 2 - 1) * (1 - h)
    C = mat(w, zero, cx, zero, h, cy)
    # output coords -> crop -> undo affine -> undo flip -> undo rotation -> source
    M = Rinv @ Fl @ Ainv @ C
    grid = F.affine_grid(M[:, :2, :], (B, 3, size, size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return normalize(x)


def hue_rotate(x, ang):
    """Rotate hue in YIQ space by angle (radians), per image."""
    B = x.shape[0]
    T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=x.device)
    Ti = torch.linalg.inv(T)
    cos, sin = torch.cos(ang), torch.sin(ang)
    R = torch.zeros(B, 3, 3, device=x.device)
    R[:, 0, 0] = 1
    R[:, 1, 1] = cos; R[:, 1, 2] = -sin
    R[:, 2, 1] = sin; R[:, 2, 2] = cos
    M = Ti.unsqueeze(0) @ R @ T.unsqueeze(0)  # B,3,3
    y = torch.einsum("bij,bjhw->bihw", M, x)
    return y
