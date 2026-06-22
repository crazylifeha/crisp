"""Utilities vendored for CRISP's VSSD backbone (mamba2)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from typing import Tuple


# -------------------------
# Phase-Alignment (Smart Alignment) logic
# -------------------------
def _vssd_phase_align_bchw(x: torch.Tensor, stride: int = 2) -> torch.Tensor:
    """Phase Alignment (Smart Alignment) to improve shift equivariance without lifting.

    Logic:
    1. Compute P^2 phases (where P = stride).
    2. Compute energy (L2 norm) for each phase.
    3. Select the phase with max energy.
    4. Roll the input tensor to align the 'best' phase to (0,0).
    """
    B, C, H, W = x.shape
    if H % stride != 0 or W % stride != 0:
        return x

    # 1. Compute multi-phase energy scores.
    # (B, C, H, W) -> (B, C, H//S, S, W//S, S) -> (S*S, B)
    # This vectorizes the energy calculation for any stride S.
    x_view = x.view(B, C, H // stride, stride, W // stride, stride)
    # Energy per phase: sum over (C, H//S, W//S)
    # Result: (B, stride, stride)
    energies = (x_view**2).sum(dim=(1, 2, 4))

    # Flat index of max energy phase: (B,)
    best_phase = energies.view(B, -1).argmax(dim=1)

    # 2. Map index to (dy, dx)
    dys = (best_phase // stride)
    dxs = (best_phase % stride)

    # 3. Apply non-circular shift (pad+slice) per sample (no wrap-around).
    out = torch.empty_like(x)
    for i in range(B):
        dy, dx = int(dys[i].item()), int(dxs[i].item())
        if dy == 0 and dx == 0:
            out[i] = x[i]
        else:
            out[i] = _vssd_shift_pad_bchw(x[i : i + 1], shift_y=-dy, shift_x=-dx, pad_mode="constant", pad_value=0.0)[0]
    return out


def _vssd_blurpool_sep_bchw(x: torch.Tensor) -> torch.Tensor:
    """Fixed separable blurpool with kernel [1,2,1]/4 (depthwise), stride=1, padding=1.

    Used as AntiAliasDownsample pre-filter before strided conv/pooling.
    """
    if (not torch.is_tensor(x)) or x.ndim != 4:
        return x
    B, C, H, W = x.shape
    if C <= 0:
        return x
    # [1,2,1]/4
    k1 = torch.tensor([1.0, 2.0, 1.0], device=x.device, dtype=x.dtype) * 0.25
    wh = k1.view(1, 1, 1, 3).expand(C, 1, 1, 3).contiguous()
    wv = k1.view(1, 1, 3, 1).expand(C, 1, 3, 1).contiguous()
    x = F.conv2d(x, wh, bias=None, stride=1, padding=(0, 1), groups=C)
    x = F.conv2d(x, wv, bias=None, stride=1, padding=(1, 0), groups=C)
    return x


def _vssd_shift_pad_bchw(
    x: torch.Tensor,
    shift_y: int,
    shift_x: int,
    pad_mode: str = "constant",
    pad_value: float = 0.0,
) -> torch.Tensor:
    """Non-circular spatial shift using pad+slice (no wrap-around).

    Positive shift moves content down/right; negative shift moves up/left.
    Padding is introduced at the entering side (matches segmentation padding better than torch.roll).
    """
    if (not torch.is_tensor(x)) or x.ndim != 4:
        return x
    B, C, H, W = x.shape
    sy = int(shift_y)
    sx = int(shift_x)
    if sy == 0 and sx == 0:
        return x

    mode = str(pad_mode or "constant").lower()
    if mode not in ("constant", "replicate"):
        mode = "constant"

    out = x

    # vertical
    if sy > 0:
        out = F.pad(out, (0, 0, sy, 0), mode=mode, value=float(pad_value) if mode == "constant" else 0.0)
        out = out[:, :, :H, :]
    elif sy < 0:
        k = -sy
        out = out[:, :, k:, :]
        out = F.pad(out, (0, 0, 0, k), mode=mode, value=float(pad_value) if mode == "constant" else 0.0)

    # horizontal
    if sx > 0:
        out = F.pad(out, (sx, 0, 0, 0), mode=mode, value=float(pad_value) if mode == "constant" else 0.0)
        out = out[:, :, :, :W]
    elif sx < 0:
        k = -sx
        out = out[:, :, :, k:]
        out = F.pad(out, (0, k, 0, 0), mode=mode, value=float(pad_value) if mode == "constant" else 0.0)

    return out


def _vssd_phase_align_apsd_bchw(
    x: torch.Tensor,
    soft: bool = False,
    temp: float = 1.0,
    score_mode: str = "l2",
    edge_lambda: float = 1.0,
    gate_eps: float = 0.0,
    shift_pad_mode: str = "constant",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """APS-D style phase-align for stride=2 downsample.

    Returns:
      x_aligned: (B,C,H,W) rolled to canonical (0,0) phase (or soft mixture of aligned phases)
      offset: (B,2) int64 dy,dx in {0,1}^2 (hard mode); in soft mode we return zeros.
    """
    if (not torch.is_tensor(x)) or x.ndim != 4:
        off = torch.zeros((1, 2), device=x.device if torch.is_tensor(x) else "cpu", dtype=torch.long)
        return x, off
    B, C, H, W = x.shape
    if (H % 2 != 0) or (W % 2 != 0):
        off = torch.zeros((B, 2), device=x.device, dtype=torch.long)
        return x, off

    def _scores_from(src: torch.Tensor) -> torch.Tensor:
        a00 = src[:, :, 0::2, 0::2]
        a01 = src[:, :, 0::2, 1::2]
        a10 = src[:, :, 1::2, 0::2]
        a11 = src[:, :, 1::2, 1::2]
        s00 = (a00 * a00).sum(dim=(1, 2, 3))
        s01 = (a01 * a01).sum(dim=(1, 2, 3))
        s10 = (a10 * a10).sum(dim=(1, 2, 3))
        s11 = (a11 * a11).sum(dim=(1, 2, 3))
        return torch.stack([s00, s01, s10, s11], dim=1)  # (B,4)

    mode = str(score_mode or "l2").lower().strip()
    if mode not in ("l2", "grad", "mix"):
        mode = "l2"
    scores_l2 = _scores_from(x) if mode in ("l2", "mix") else None
    if mode in ("grad", "mix"):
        dx = x[..., :, 1:] - x[..., :, :-1]
        dy = x[..., 1:, :] - x[..., :-1, :]
        dx = F.pad(dx, (0, 1, 0, 0))
        dy = F.pad(dy, (0, 0, 0, 1))
        g = dx.abs() + dy.abs()
        scores_g = _scores_from(g)
    else:
        scores_g = None

    if mode == "l2":
        scores = scores_l2
    elif mode == "grad":
        scores = scores_g
    else:
        lam = float(edge_lambda)
        lam = max(0.0, min(1.0, lam))
        scores = (1.0 - lam) * scores_l2 + lam * scores_g
    scores = scores.to(dtype=torch.float32)

    # confidence gating: if top1-top2 too small, do not align (choose 00)
    if float(gate_eps) > 0.0:
        flat = scores
        top2 = torch.topk(flat, k=2, dim=1).values  # (B,2)
        gap = (top2[:, 0] - top2[:, 1]).clamp_min(0.0)
        denom = top2[:, 0].abs().clamp_min(1e-12)
        confident = gap > float(gate_eps) * denom
    else:
        confident = None

    if bool(soft):
        T = float(temp)
        T = max(T, 1e-6)
        w = (scores.float() / T).softmax(dim=1).to(dtype=x.dtype)  # (B,4)
        if confident is not None:
            # if not confident, fall back to identity (no shift): use one-hot on 00
            w = torch.where(
                confident.view(B, 1),
                w,
                torch.tensor([1.0, 0.0, 0.0, 0.0], device=x.device, dtype=x.dtype).view(1, 4).expand(B, 4),
            )
        # align each phase to (0,0) then mix; output is canonical => offset=0
        offsets = [(0, 0), (0, 1), (1, 0), (1, 1)]
        out = torch.zeros_like(x)
        for k, (dy, dx) in enumerate(offsets):
            if dy == 0 and dx == 0:
                xr = x
            else:
                xr = _vssd_shift_pad_bchw(
                    x,
                    shift_y=-dy,
                    shift_x=-dx,
                    pad_mode=str(shift_pad_mode),
                    pad_value=0.0,
                )
            out = out + xr * w[:, k].view(B, 1, 1, 1)
        off = torch.zeros((B, 2), device=x.device, dtype=torch.long)
        return out, off

    idx = scores.argmax(dim=1)  # (B,)
    if confident is not None:
        idx = torch.where(confident, idx, torch.zeros_like(idx))
    dys = (idx // 2).to(dtype=torch.long)
    dxs = (idx % 2).to(dtype=torch.long)
    off = torch.stack([dys, dxs], dim=1)  # (B,2)

    out = torch.empty_like(x)
    for i in range(B):
        dy = int(dys[i].item())
        dx = int(dxs[i].item())
        if dy == 0 and dx == 0:
            out[i] = x[i]
        else:
            out[i] = _vssd_shift_pad_bchw(
                x[i : i + 1],
                shift_y=-dy,
                shift_x=-dx,
                pad_mode=str(shift_pad_mode),
                pad_value=0.0,
            )[0]
    return out, off


def _vssd_aps_downsample_bchw(x: torch.Tensor, stride: int = 2) -> torch.Tensor:
    """Adaptive Polyphase Sampling (APS) downsample (paper-style) without rolling.

    For downsampling factor P=stride, compute the L2 energy of each polyphase component
    and *select* the best phase. Return the corresponding sub-sampled grid:
      out[i] = x[i, :, dy::P, dx::P], where (dy,dx) is argmax energy for sample i.

    This matches the APS operator used in A-PMerge: replacing fixed striding indices
    with data-dependent polyphase selection.
    """
    B, C, H, W = x.shape
    if H % stride != 0 or W % stride != 0:
        return x[:, :, 0::stride, 0::stride]

    x_view = x.view(B, C, H // stride, stride, W // stride, stride)
    energies = (x_view ** 2).sum(dim=(1, 2, 4))  # (B, stride, stride)
    best_phase = energies.view(B, -1).argmax(dim=1)  # (B,)
    dys = (best_phase // stride)
    dxs = (best_phase % stride)

    out = torch.empty((B, C, H // stride, W // stride), device=x.device, dtype=x.dtype)
    for i in range(B):
        dy, dx = int(dys[i].item()), int(dxs[i].item())
        out[i] = x[i, :, dy::stride, dx::stride]
    return out


# -------------------------
# C4-equivariant helper
# -------------------------
class C4InvariantConv2d(nn.Conv2d):
    """General Conv2d with strict C4 (rot90) equivariance by kernel projection."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @staticmethod
    def _c4_project(w: torch.Tensor) -> torch.Tensor:
        # Reynolds projection onto C4 invariant subspace: avg over 0, 90, 180, 270 rotations
        return 0.25 * (
            w +
            torch.rot90(w, k=1, dims=(-2, -1)) +
            torch.rot90(w, k=2, dims=(-2, -1)) +
            torch.rot90(w, k=3, dims=(-2, -1))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_sym = self._c4_project(self.weight)
        return F.conv2d(
            x,
            w_sym,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1, groups=1,
                 bias=True, dropout=0, norm=nn.BatchNorm2d, act_func=nn.ReLU, c4_equiv: bool = False):
        super(ConvLayer, self).__init__()
        self.dropout = nn.Dropout2d(dropout, inplace=False) if dropout > 0 else None
        ConvImpl = C4InvariantConv2d if bool(c4_equiv) else nn.Conv2d
        self.conv = ConvImpl(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, kernel_size),
            stride=(stride, stride),
            padding=(padding, padding),
            dilation=(dilation, dilation),
            groups=groups,
            bias=bias,
        )
        self.norm = norm(num_features=out_channels) if norm else None
        self.act = act_func() if act_func else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ConvFFN(nn.Module):
    def __init__(self, dim, hidden_dim=None, out_dim=None,
                 act_layer=nn.GELU, drop=0., kernel_size=3, c4_equiv_dwconv: bool = False):
        super().__init__()
        out_dim = out_dim or dim
        hidden_dim = hidden_dim or dim
        self.norm = nn.LayerNorm(dim)
        self.conv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1, stride=1, padding=0)
        self.act = act_layer()
        ConvDW = C4InvariantConv2d if bool(c4_equiv_dwconv) else nn.Conv2d
        self.dwconv = ConvDW(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=hidden_dim
        )
        self.conv2 = nn.Conv2d(hidden_dim, out_dim, kernel_size=1, stride=1, padding=0)
        self.drop = nn.Dropout(drop)

    def forward(self, x, H=None, W=None):
        B, L, C = x.shape
        if H is None or W is None:
            H = W = int(L ** 0.5)
        x = self.norm(x)
        x = x.view(B, H, W, C).permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = self.drop(x)
        x_after_gelu = self.act(x)
        x_dwconv = self.dwconv(x_after_gelu)
        x_dwconv = self.drop(x_dwconv)
        x = x_dwconv + x_after_gelu
        x = self.conv2(x)
        x = self.drop(x)
        x = x.permute(0, 2, 3, 1).view(B, L, -1)
        return x


class Stem(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        c4_equiv: bool = False,
        phase_align: bool = False,
        use_blurpool: bool = False,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]

        self._vssd_phase_align = bool(phase_align)
        self._vssd_use_blurpool = bool(use_blurpool)

        self.conv1 = ConvLayer(in_chans, embed_dim // 2, kernel_size=3, stride=2, padding=1, bias=False, c4_equiv=bool(c4_equiv))
        self.conv2 = nn.Sequential(
            ConvLayer(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False, c4_equiv=bool(c4_equiv)),
            ConvLayer(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False, act_func=None, c4_equiv=bool(c4_equiv))
        )
        self.conv3 = nn.Sequential(
            ConvLayer(embed_dim // 2, embed_dim * 4, kernel_size=3, stride=2, padding=1, bias=False, c4_equiv=bool(c4_equiv)),
            ConvLayer(embed_dim * 4, embed_dim, kernel_size=1, bias=False, act_func=None, c4_equiv=False)
        )

    def forward(self, x):
        if getattr(self, "_vssd_phase_align", False):
            if int(self.patch_size[0]) == 4:
                x = _vssd_phase_align_bchw(x, stride=2)
                x = _vssd_phase_align_bchw(x, stride=2)
            else:
                x = _vssd_phase_align_bchw(x, stride=self.patch_size[0])
        if getattr(self, "_vssd_use_blurpool", False):
            x = _vssd_blurpool_sep_bchw(x)
        x = self.conv1(x)
        x = self.conv2(x) + x
        if getattr(self, "_vssd_use_blurpool", False):
            x = _vssd_blurpool_sep_bchw(x)
        x = self.conv3(x)
        return x.flatten(2).transpose(1, 2)


class SimpleStem(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        c4_equiv: bool = False,
        phase_align: bool = False,
        use_blurpool: bool = False,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]

        self._vssd_phase_align = bool(phase_align)
        self._vssd_use_blurpool = bool(use_blurpool)
        self.conv1 = ConvLayer(in_chans, embed_dim, kernel_size=patch_size[0], stride=patch_size[0], padding=0, bias=False, c4_equiv=bool(c4_equiv))
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        if getattr(self, "_vssd_phase_align", False):
            if int(self.patch_size[0]) == 4:
                x = _vssd_phase_align_bchw(x, stride=2)
                x = _vssd_phase_align_bchw(x, stride=2)
            else:
                x = _vssd_phase_align_bchw(x, stride=self.patch_size[0])
        if getattr(self, "_vssd_use_blurpool", False):
            x = _vssd_blurpool_sep_bchw(x)
        x = self.norm(self.conv1(x).flatten(2).transpose(1, 2))
        return x


class PatchMerging(nn.Module):
    def __init__(
        self,
        input_resolution,
        dim,
        ratio=4.0,
        c4_equiv: bool = False,
        phase_align: bool = False,
        aps_merge: bool = False,
        use_blurpool: bool = False,
        phase_align_mode: str = "legacy",
        soft_aps: bool = False,
        soft_aps_temp: float = 1.0,
        phase_score_mode: str = "grad",
        phase_edge_lambda: float = 1.0,
        phase_gate_eps: float = 0.05,
        shift_pad_mode: str = "constant",
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self._vssd_phase_align = bool(phase_align)
        self._vssd_aps_merge = bool(aps_merge)
        self._vssd_use_blurpool = bool(use_blurpool)
        self._vssd_phase_align_mode = str(phase_align_mode or "legacy").lower()
        self._vssd_soft_aps = bool(soft_aps)
        self._vssd_soft_aps_temp = float(soft_aps_temp)
        self._vssd_phase_score_mode = str(phase_score_mode or "grad")
        self._vssd_phase_edge_lambda = float(phase_edge_lambda)
        self._vssd_phase_gate_eps = float(phase_gate_eps)
        self._vssd_shift_pad_mode = str(shift_pad_mode or "constant").lower()
        out_channels = 2 * dim
        mid = int(out_channels * ratio)
        self.pre = ConvLayer(dim, mid, kernel_size=1, norm=None, c4_equiv=False)
        dw_stride = 1 if self._vssd_aps_merge else 2
        self.dw = ConvLayer(
            mid,
            mid,
            kernel_size=3,
            stride=dw_stride,
            padding=1,
            groups=mid,
            norm=None,
            c4_equiv=bool(c4_equiv),
        )
        self.post = ConvLayer(mid, out_channels, kernel_size=1, act_func=None, c4_equiv=False)

    def forward(self, x, H=None, W=None):
        B, L, C = x.shape
        H = H or self.input_resolution[0]
        W = W or self.input_resolution[1]
        x2d = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        if bool(getattr(self, "_vssd_phase_align", False)) and bool(getattr(self, "_vssd_aps_merge", False)):
            raise ValueError("PatchMerging: _vssd_phase_align and _vssd_aps_merge cannot both be True")
        if bool(getattr(self, "_vssd_use_blurpool", False)):
            x2d = _vssd_blurpool_sep_bchw(x2d)
        if getattr(self, "_vssd_phase_align", False):
            if str(getattr(self, "_vssd_phase_align_mode", "legacy")).lower() == "apsd":
                use_soft = bool(getattr(self, "_vssd_soft_aps", False)) and bool(self.training)
                x2d, off = _vssd_phase_align_apsd_bchw(
                    x2d,
                    soft=use_soft,
                    temp=float(getattr(self, "_vssd_soft_aps_temp", 1.0)),
                    score_mode=str(getattr(self, "_vssd_phase_score_mode", "grad")),
                    edge_lambda=float(getattr(self, "_vssd_phase_edge_lambda", 1.0)),
                    gate_eps=float(getattr(self, "_vssd_phase_gate_eps", 0.0)),
                    shift_pad_mode=str(getattr(self, "_vssd_shift_pad_mode", "constant")),
                )
            else:
                x2d = _vssd_phase_align_bchw(x2d, stride=2)
        else:
            pass
        x2d = self.pre(x2d)
        x2d = self.dw(x2d)
        if getattr(self, "_vssd_aps_merge", False):
            x2d = _vssd_aps_downsample_bchw(x2d, stride=2)
        x2d = self.post(x2d)
        return x2d.flatten(2).transpose(1, 2)


class SimplePatchMerging(nn.Module):
    def __init__(
        self,
        input_resolution,
        dim,
        ratio=4.0,
        c4_equiv: bool = False,
        phase_align: bool = False,
        aps_merge: bool = False,
        use_blurpool: bool = False,
        phase_align_mode: str = "legacy",
        soft_aps: bool = False,
        soft_aps_temp: float = 1.0,
        phase_score_mode: str = "grad",
        phase_edge_lambda: float = 1.0,
        phase_gate_eps: float = 0.05,
        shift_pad_mode: str = "constant",
    ):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self._vssd_phase_align = bool(phase_align)
        self._vssd_aps_merge = bool(aps_merge)
        self._vssd_use_blurpool = bool(use_blurpool)
        self._vssd_phase_align_mode = str(phase_align_mode or "legacy").lower()
        self._vssd_soft_aps = bool(soft_aps)
        self._vssd_soft_aps_temp = float(soft_aps_temp)
        self._vssd_phase_score_mode = str(phase_score_mode or "grad")
        self._vssd_phase_edge_lambda = float(phase_edge_lambda)
        self._vssd_phase_gate_eps = float(phase_gate_eps)
        self._vssd_shift_pad_mode = str(shift_pad_mode or "constant").lower()
        out_channels = 2 * dim
        s = 1 if self._vssd_aps_merge else 2
        self.conv = ConvLayer(dim, out_channels, kernel_size=3, stride=s, padding=1, norm=None, c4_equiv=bool(c4_equiv))
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x, H=None, W=None):
        B, L, C = x.shape
        H = H or self.input_resolution[0]
        W = W or self.input_resolution[1]
        x2d = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        if bool(getattr(self, "_vssd_phase_align", False)) and bool(getattr(self, "_vssd_aps_merge", False)):
            raise ValueError("SimplePatchMerging: _vssd_phase_align and _vssd_aps_merge cannot both be True")
        if bool(getattr(self, "_vssd_use_blurpool", False)):
            x2d = _vssd_blurpool_sep_bchw(x2d)
        if getattr(self, "_vssd_phase_align", False):
            if str(getattr(self, "_vssd_phase_align_mode", "legacy")).lower() == "apsd":
                use_soft = bool(getattr(self, "_vssd_soft_aps", False)) and bool(self.training)
                x2d, off = _vssd_phase_align_apsd_bchw(
                    x2d,
                    soft=use_soft,
                    temp=float(getattr(self, "_vssd_soft_aps_temp", 1.0)),
                    score_mode=str(getattr(self, "_vssd_phase_score_mode", "grad")),
                    edge_lambda=float(getattr(self, "_vssd_phase_edge_lambda", 1.0)),
                    gate_eps=float(getattr(self, "_vssd_phase_gate_eps", 0.0)),
                    shift_pad_mode=str(getattr(self, "_vssd_shift_pad_mode", "constant")),
                )
            else:
                x2d = _vssd_phase_align_bchw(x2d, stride=2)
        else:
            pass
        x2d = self.conv(x2d)
        if getattr(self, "_vssd_aps_merge", False):
            x2d = _vssd_aps_downsample_bchw(x2d, stride=2)
        x = self.norm(x2d.flatten(2).transpose(1, 2))
        return x


class WaveletPatchMerging(nn.Module):
    def __init__(self, input_resolution, dim, ratio=4.0, c4_equiv: bool = False):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H=None, W=None):
        B, L, C = x.shape
        H = H or self.input_resolution[0]
        W = W or self.input_resolution[1]
        x = x.view(B, H, W, C)
        x00, x01, x10, x11 = x[:, 0::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 0::2, :], x[:, 1::2, 1::2, :]
        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (x00 - x01 + x10 - x11) * 0.5
        hl = (x00 + x01 - x10 - x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        x = torch.cat([ll, lh, hl, hh], dim=-1).view(B, -1, 4 * C)
        return self.reduction(self.norm(x))
