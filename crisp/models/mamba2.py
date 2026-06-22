"""Vendored VSSD backbone + DCO implementation used by CRISP.

Kept inside `crisp` so CRISP does not depend on external VSSD repos.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined
from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as RMSNormGated
from mamba_ssm.ops.triton.selective_state_update import selective_state_update
from einops import rearrange, repeat

import math
import copy
import os
from typing import Optional, Tuple

try:
    from .mamba_util import (
        PatchMerging,
        SimplePatchMerging,
        WaveletPatchMerging,
        Stem,
        SimpleStem,
        Mlp,
        ConvFFN,
    )
except Exception:
    from crisp.models.mamba_util import (
        PatchMerging,
        SimplePatchMerging,
        WaveletPatchMerging,
        Stem,
        SimpleStem,
        Mlp,
        ConvFFN,
    )
from fvcore.nn import FlopCountAnalysis, flop_count_str, flop_count, parameter_count

class DualityCalibrationOperator(nn.Module):
    """
    Duality Calibration Operator (DCO)

    Implements two-level calibration under Mamba2 linear attention duality:
      1) Head-level: duality error injection x += λ * Q(K^T ΔV) and frequency response adjustment
         x += ω * (x - mean(x))
      2) Token-level: DC/HC rescaling y = (1+s)*y_dc + (1+t)*y_hc

    Initialization: head_gate/token_scale_* use dco_init=0.01 (non-zero) so gradients flow; zeros would deadlock learning.
    """

    def __init__(
        self,
        nheads: int,
        d_inner: int,
        lambda_max: float = 1.0,
        omega_max: float = 2.0,
        feat_scalar_only: bool = True,
        feat_lowrank_dim: int = 0,
        dco_init: float = 0.01,  # non-zero init so gradients flow (zero init = dead params)
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}

        self.nheads = int(nheads)
        self.d_inner = int(d_inner)
        self.lambda_max = float(lambda_max)
        self.omega_max = float(omega_max)
        self.feat_scalar_only = bool(feat_scalar_only)
        self.feat_lowrank_dim = int(feat_lowrank_dim)
        init_val = float(dco_init)

        # Head-level gate: g -> (lambda_h, omega_h). Non-zero init so calibrate_heads branches execute.
        self.head_gate = nn.Parameter(torch.full((self.nheads,), init_val, **factory_kwargs))

        # Token-level scaling. Non-zero init so calibrate_tokens branch executes and gradients flow.
        if self.feat_scalar_only:
            self.token_scale_s = nn.Parameter(torch.full((1,), init_val, **factory_kwargs))
            self.token_scale_t = nn.Parameter(torch.full((1,), init_val, **factory_kwargs))
        elif self.feat_lowrank_dim > 0:
            self.token_scale_U = nn.Parameter(torch.full((self.d_inner, self.feat_lowrank_dim), init_val, **factory_kwargs))
            self.token_scale_V = nn.Parameter(torch.full((self.d_inner, self.feat_lowrank_dim), init_val, **factory_kwargs))
        else:
            self.token_scale_s = nn.Parameter(torch.full((self.d_inner,), init_val, **factory_kwargs))
            self.token_scale_t = nn.Parameter(torch.full((self.d_inner,), init_val, **factory_kwargs))

        # Eval-time cache for head params and their activity flags (avoids repeated GPU-CPU sync)
        self._cached_lambda_h: Optional[torch.Tensor] = None
        self._cached_omega_h: Optional[torch.Tensor] = None
        self._cached_lambda_nonzero: Optional[bool] = None
        self._cached_omega_nonzero: Optional[bool] = None
        self._cached_token_nonzero: Optional[bool] = None

    def train(self, mode: bool = True):
        """Clear eval-time caches when switching back to training mode."""
        super().train(mode)
        if mode:
            self._cached_lambda_h = None
            self._cached_omega_h = None
            self._cached_lambda_nonzero = None
            self._cached_omega_nonzero = None
            self._cached_token_nonzero = None
        return self

    def _compute_head_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        # At eval time, head_gate is frozen → cache once to avoid repeated computation
        if not self.training and self._cached_lambda_h is not None:
            return self._cached_lambda_h, self._cached_omega_h
        g = self.head_gate
        g2 = g * g
        # lambda in [0, lambda_max)
        lambda_h = self.lambda_max * (g2 / (1.0 + g2))
        # omega in (-omega_max, omega_max)
        omega_h = self.omega_max * torch.tanh(g)
        if not self.training:
            # Detach caches so torch.jit/flop tracing won't treat them as grad-requiring constants.
            self._cached_lambda_h = lambda_h.detach()
            self._cached_omega_h = omega_h.detach()
        return lambda_h, omega_h

    def calibrate_heads(
        self,
        x_norm: torch.Tensor,
        delta_V: Optional[torch.Tensor],
        K: torch.Tensor,
        Q: torch.Tensor,
        token_dim: int,
        ngroups: int = 1,
    ) -> torch.Tensor:
        lambda_h, omega_h = self._compute_head_params()

        # Resolve activity flags: at eval, cache them as Python bools to avoid repeated GPU-CPU sync
        if not self.training:
            if self._cached_lambda_nonzero is None:
                self._cached_lambda_nonzero = bool(torch.any(torch.abs(lambda_h) > 1e-8).item())
                self._cached_omega_nonzero = bool(torch.any(torch.abs(omega_h) > 1e-8).item())
            lambda_nonzero = self._cached_lambda_nonzero
            omega_nonzero = self._cached_omega_nonzero
        else:
            lambda_nonzero = torch.any(torch.abs(lambda_h) > 1e-8)
            omega_nonzero = torch.any(torch.abs(omega_h) > 1e-8)

        x = x_norm
        # 1) duality error injection: x += λ * Q(K^T ΔV)
        if delta_V is not None and lambda_nonzero:
            if ngroups == 1:
                dKV = K.transpose(-2, -1) @ delta_V  # [B, H, dstate, D]
                corr = Q @ dKV                        # [B, H, L, D]
                lam = lambda_h.view(1, -1, 1, 1).to(x.dtype)
            else:
                dKV = K.transpose(-2, -1) @ delta_V  # [B, H//g, g, dstate, D]
                corr = Q @ dKV                        # [B, H//g, g, L, D]
                lam = lambda_h.view(1, self.nheads // ngroups, ngroups, 1, 1).to(x.dtype)
            x = x + lam * corr

        # 2) frequency response adjustment: x += ω*(x - mean(x))
        if omega_nonzero:
            if ngroups == 1:
                omega = omega_h.view(1, -1, 1, 1).to(x.dtype)
            else:
                omega = omega_h.view(1, self.nheads // ngroups, ngroups, 1, 1).to(x.dtype)
            x_lp = x.mean(dim=token_dim, keepdim=True)
            x = x + omega * (x - x_lp)
        return x

    def calibrate_tokens(self, y_norm: torch.Tensor) -> torch.Tensor:
        # y_norm: [B, L, d_inner]
        if self.feat_scalar_only:
            s = self.token_scale_s
            t = self.token_scale_t
            # At eval, cache the nonzero flag as Python bool to avoid GPU-CPU sync
            if not self.training:
                if self._cached_token_nonzero is None:
                    self._cached_token_nonzero = bool(
                        (torch.abs(s) > 1e-8).item() or (torch.abs(t) > 1e-8).item()
                    )
                token_nonzero = self._cached_token_nonzero
            else:
                token_nonzero = torch.abs(s) > 1e-8 or torch.abs(t) > 1e-8
            if token_nonzero:
                y_dc = y_norm.mean(dim=1, keepdim=True)
                y_hc = y_norm - y_dc
                return (1.0 + s) * y_dc + (1.0 + t) * y_hc
            return y_norm

        if self.feat_lowrank_dim > 0:
            s_lr = self.token_scale_U @ self.token_scale_V.transpose(-2, -1)  # [d_inner, d_inner]
            y_dc = y_norm.mean(dim=1, keepdim=True)
            y_hc = y_norm - y_dc
            return y_dc + (y_dc @ s_lr.unsqueeze(0)) + y_hc

        s = self.token_scale_s
        t = self.token_scale_t
        # At eval, cache the nonzero flag as Python bool to avoid GPU-CPU sync
        if not self.training:
            if self._cached_token_nonzero is None:
                self._cached_token_nonzero = bool(
                    torch.any(torch.abs(s) > 1e-8).item() or torch.any(torch.abs(t) > 1e-8).item()
                )
            token_nonzero = self._cached_token_nonzero
        else:
            token_nonzero = torch.any(torch.abs(s) > 1e-8) or torch.any(torch.abs(t) > 1e-8)
        if token_nonzero:
            y_dc = y_norm.mean(dim=1, keepdim=True)
            y_hc = y_norm - y_dc
            s = s.view(1, 1, -1)
            t = t.view(1, 1, -1)
            return (1.0 + s) * y_dc + (1.0 + t) * y_hc
        return y_norm

class tTensor(torch.Tensor):
    @property
    def shape(self):
        shape = super().shape
        return tuple([int(s) for s in shape])


to_ttensor = lambda *args: tuple([tTensor(x) for x in args]) if len(args) > 1 else tTensor(args[0])

def rope(x, shape, base=10000):
    channel_dims, feature_dim = shape[:-1], shape[-1]
    k_max = feature_dim // (2 * len(channel_dims))
    assert feature_dim % k_max == 0
    theta_ks = 1 / (base ** (torch.arange(k_max, device=x.device) / k_max))
    angles = torch.cat([t.unsqueeze(-1) * theta_ks for t in torch.meshgrid([torch.arange(d, device=x.device) for d in channel_dims], indexing='ij')], dim=-1)
    rotations_re = torch.cos(angles).unsqueeze(dim=-1)
    rotations_im = torch.sin(angles).unsqueeze(dim=-1)
    x = x.reshape(*x.shape[:-1], -1, 2)
    x_re = x[..., :1]
    x_im = x[..., 1:]
    pe_x = torch.cat([x_re * rotations_re - x_im * rotations_im, x_im * rotations_re + x_re * rotations_im], dim=-1)
    return pe_x.flatten(-2)

class RoPE(nn.Module):
    def __init__(self, shape, base=10000):
        super().__init__()
        channel_dims, feature_dim = shape[:-1], shape[-1]
        k_max = feature_dim // (2 * len(channel_dims))
        assert feature_dim % k_max == 0
        theta_ks = 1 / (base ** (torch.arange(k_max, device=torch.device("cpu")) / k_max))
        angles = torch.cat([t.unsqueeze(-1) * theta_ks for t in torch.meshgrid([torch.arange(d) for d in channel_dims], indexing='ij')], dim=-1)
        self.register_buffer("rotations_re", torch.cos(angles).unsqueeze(dim=-1))
        self.register_buffer("rotations_im", torch.sin(angles).unsqueeze(dim=-1))

    def forward(self, x):
        if x.shape[1:-1] != self.rotations_re.shape[:-2]:
            return rope(x, (*x.shape[1:-1], x.shape[-1]))
        x = x.reshape(*x.shape[:-1], -1, 2)
        x_re = x[..., :1]
        x_im = x[..., 1:]
        pe_x = torch.cat([x_re * self.rotations_re - x_im * self.rotations_im, x_im * self.rotations_re + x_re * self.rotations_im], dim=-1)
        return pe_x.flatten(-2)

class StandardAttention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., **kwargs):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.inner_dim = inner_dim


    def forward(self, x, H, W):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.einsum('bhid,bhjd->bhij', q, k) * self.scale
        attn = dots.softmax(dim=-1)
        attn = self.dropout(attn)
        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Mamba2(nn.Module):
    def __init__(
        self,
        d_model,
        d_conv=3, #default to 3 for 2D
        conv_init=None,
        expand=2,
        headdim=64, #default to 64
        ngroups=1,
        A_init_range=(1, 16),
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        dt_limit=(0.0, float("inf")),
        learnable_init_states=False,
        activation="silu", #default to silu
        bias=False,
        conv_bias=True,
        # Fused kernel and sharding options
        chunk_size=256,
        use_mem_eff_path=False, #default to False, for custom implementation
        layer_idx=None,  # Absorb kwarg for general module
        device=None,
        dtype=None,
        linear_attn_duality=False,
        d_state = 64,
        **kwargs
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_conv = d_conv
        self.conv_init = conv_init
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.headdim = headdim
        self.d_state = d_state
        if ngroups == -1:
            ngroups = self.d_inner // self.headdim #equivalent to multi-head attention
        self.ngroups = ngroups
        assert self.d_inner % self.headdim == 0
        self.nheads = self.d_inner // self.headdim
        self.dt_limit = dt_limit
        self.learnable_init_states = learnable_init_states
        self.activation = activation
        #convert chunk_size to triton.language.int32
        self.chunk_size = chunk_size#torch.tensor(chunk_size,dtype=torch.int32)
        self.use_mem_eff_path = use_mem_eff_path
        self.layer_idx = layer_idx
        self.ssd_positive_dA = kwargs.get('ssd_positive_dA', True) #default to False, ablation for linear attn duality
        self.v_dt_discretize = kwargs.get('v_dt_discretize', True) # Enable/disable V discretization with dt
        # Order: [z, x, B, C, dt]
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, int(d_in_proj), bias=bias, **factory_kwargs) #

        conv_dim = self.d_inner + 2 * self.ngroups * self.d_state


        # Local depthwise 2D conv (fixed; alignment/equiv experimental branches removed).
        self.conv2d = nn.Conv2d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            groups=conv_dim,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        if self.conv_init is not None:
            # conv1d is legacy; current VSSD mixer uses 2D depthwise conv.
            nn.init.uniform_(self.conv2d.weight, -self.conv_init, self.conv_init)
        # self.conv2d.weight._no_weight_decay = True

        if self.learnable_init_states:
            self.init_states = nn.Parameter(torch.zeros(self.nheads, self.headdim, self.d_state, **factory_kwargs))
            self.init_states._no_weight_decay = True

        self.act = nn.SiLU()

        # Initialize log dt bias
        dt = torch.exp(
            torch.rand(self.nheads, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        dt = torch.clamp(dt, min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)
        # Just to be explicit. Without this we already don't put wd on dt_bias because of the check
        # name.endswith("bias") in param_grouping.py
        self.dt_bias._no_weight_decay = True

        # A parameter
        assert A_init_range[0] > 0 and A_init_range[1] >= A_init_range[0]
        A = torch.empty(self.nheads, dtype=torch.float32, device=device).uniform_(*A_init_range)
        A_log = torch.log(A).to(dtype=dtype)
        self.A_log = nn.Parameter(A_log)
        # self.register_buffer("A_log", torch.zeros(self.nheads, dtype=torch.float32, device=device), persistent=True)
        self.A_log._no_weight_decay = True

        # D "skip" parameter
        self.D = nn.Parameter(torch.ones(self.nheads, device=device))
        self.D._no_weight_decay = True

        # modified from RMSNormGated to layer norm
        #assert RMSNormGated is not None
        #self.norm = RMSNormGated(self.d_inner, eps=1e-5, norm_before_gate=False, **factory_kwargs)
        self.norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

        #linear attention duality
        self.linear_attn_duality = linear_attn_duality
 
        if kwargs.get('rope', False):
            HW = kwargs.get('input_resolution', (512, 512))
            self.ropes = RoPE(shape=(HW[0], HW[1], self.d_state), base=10000)
        else:
            self.ropes = None

        # === DCO (forced) ===
        # DCO is always constructed and applied (unless DEBUG_DISABLE_DCO=1).
        # Non-zero init (dco_init=0.01) ensures calibrate_heads/calibrate_tokens execute and gradients flow.
        self.use_dco = True
        if "use_dco" in kwargs and (not bool(kwargs.get("use_dco", True))):
            # Keep backward-compat: ignore requested disabling.
            print("[DCO] Warning: use_dco=False is ignored (DCO is forced on). Use DEBUG_DISABLE_DCO=1 to disable.")
        self.dco: DualityCalibrationOperator = DualityCalibrationOperator(
            nheads=self.nheads,
            d_inner=self.d_inner,
            lambda_max=float(kwargs.get("dco_lambda_max", 1.0)),
            omega_max=float(kwargs.get("dco_omega_max", 2.0)),
            feat_scalar_only=bool(kwargs.get("dco_feat_scalar_only", True)),
            feat_lowrank_dim=int(kwargs.get("dco_feat_lowrank_dim", 0)),
            dco_init=float(kwargs.get("dco_init", 0.01)),
            device=device,
            dtype=dtype,
        )

        self.attnscale_linear = bool(kwargs.get("attnscale_linear", False))
        self.attnscale_linear_init = float(kwargs.get("attnscale_linear_init", 0.0))
        # Optional smooth bounding for stability (0 disables). We use tanh-based soft bound to keep gradients.
        self.attnscale_omega_max = float(kwargs.get("attnscale_omega_max", 0.0))
        if self.attnscale_linear:
            # Per-head omega (same semantics as paper's ω_{l,h}; initialized to 0 => identity).
            self.attnscale_omega = nn.Parameter(
                torch.full((self.nheads,), self.attnscale_linear_init, **factory_kwargs)
            )

       
        self.featscale_linear = bool(kwargs.get("featscale_linear", False))
        self.featscale_linear_init = float(kwargs.get("featscale_linear_init", 0.0))
        # Optional smooth bounding for stability (0 disables). We use tanh-based soft bound to keep gradients.
        self.featscale_s_max = float(kwargs.get("featscale_s_max", 0.0))
        self.featscale_t_max = float(kwargs.get("featscale_t_max", 0.0))
        # Allow separate init for DC vs HC scaling (for intervention sweeps).
        self.featscale_s_init = float(kwargs.get("featscale_s_init", self.featscale_linear_init))
        self.featscale_t_init = float(kwargs.get("featscale_t_init", self.featscale_linear_init))
        if self.featscale_linear:
            # Per-channel (d_inner) learnable offsets; scaling is (1 + s) and (1 + t).
            self.featscale_s = nn.Parameter(
                torch.full((self.d_inner,), self.featscale_s_init, **factory_kwargs)
            )
            self.featscale_t = nn.Parameter(
                torch.full((self.d_inner,), self.featscale_t_init, **factory_kwargs)
            )

        self.neutreno_linear = bool(kwargs.get("neutreno_linear", False))
        self.neutreno_lambda = float(kwargs.get("neutreno_lambda", 0.0))

        self.neutreno_lambda_max = float(kwargs.get("neutreno_lambda_max", 0.0))

        self.neutreno_lambda_headwise = bool(kwargs.get("neutreno_lambda_headwise", False))

        self.neutreno_lambda_learnable = bool(kwargs.get("neutreno_lambda_learnable", False))
        self.neutreno_lambda_init = float(kwargs.get("neutreno_lambda_init", self.neutreno_lambda))

        self.neutreno_corr_mode = str(kwargs.get("neutreno_corr_mode", "value")).lower()
        if self.neutreno_corr_mode not in ("value", "mixed"):
            self.neutreno_corr_mode = "value"
        if self.neutreno_linear and self.neutreno_lambda_learnable:
            init = max(self.neutreno_lambda_init, 0.0)
            # inverse softplus so softplus(log_lambda) ~= init
            inv_sp = torch.log(torch.expm1(torch.tensor(init, **factory_kwargs)) + 1e-12)
            if self.neutreno_lambda_headwise:
                # per-head parameter
                self.neutreno_log_lambda = nn.Parameter(inv_sp.repeat(self.nheads))
            else:
                self.neutreno_log_lambda = nn.Parameter(inv_sp)

        self.contextual_scale_pred = None
        self.proxy_clf = None

        self.kwargs = kwargs
        
        # DSA removed
        self.dsa_layer = None

        # Cache the env-var check once at init to avoid per-forward os.getenv calls
        self._dco_enabled = (os.getenv("DEBUG_DISABLE_DCO", "0") != "1")

        # Pre-compute dt_limit_kwargs once (never changes at runtime)
        self._dt_limit_kwargs: dict = (
            {} if self.dt_limit == (0.0, float("inf")) else {"dt_limit": self.dt_limit}
        )
        # Eval-time cache for A = -exp(A_log)  (A_log is frozen at eval)
        self._cached_A: Optional[torch.Tensor] = None

    def train(self, mode: bool = True):
        """Clear eval-time A cache when switching back to training."""
        super().train(mode)
        if mode:
            self._cached_A = None
        return self

    def _compute_neutreno_lambda(self, V):
        """Compute NeuTRENO lambda parameter with clamping and scaling."""
        if not self.neutreno_linear:
            return torch.tensor(0.0, device=V.device, dtype=V.dtype)
        
        # Get base lambda
        if getattr(self, "neutreno_lambda_learnable", False) and hasattr(self, "neutreno_log_lambda"):
            _lambda = F.softplus(self.neutreno_log_lambda).to(device=V.device, dtype=V.dtype)
        else:
            _lambda = torch.tensor(float(self.neutreno_lambda), device=V.device, dtype=V.dtype)
        
        # Apply max clamping
        if float(getattr(self, "neutreno_lambda_max", 0.0)) > 0.0:
            cap = torch.tensor(float(self.neutreno_lambda_max), device=V.device, dtype=V.dtype)
            _lambda = cap - F.softplus(cap - _lambda)
        
        # Apply optional scaling
        if hasattr(self, "_neutreno_lambda_scale"):
            try:
                scale = float(getattr(self, "_neutreno_lambda_scale"))
                _lambda = _lambda * scale
            except Exception:
                pass
        
        return _lambda
    
    def _compute_kv_attention(self, K, Q, V_scaled):
        """Compute KV attention with mixed precision support."""
        if K.is_cuda and (K.dtype == torch.float16 or K.dtype == torch.float32 or V_scaled.dtype == torch.float16):
            with torch.autocast(device_type="cuda", enabled=False):
                KV = K.float().transpose(-2, -1) @ V_scaled.float()
                x = Q.float() @ KV
                x = x.to(dtype=V_scaled.dtype)
        else:
            KV = K.transpose(-2, -1) @ V_scaled
            x = Q @ KV
        return x, KV
    
    def _apply_neutreno_correction(self, x, K, Q, _neutreno_delta_v, _lambda, head, mode="mixed"):
        """Apply NeuTRENO correction in mixed or value mode."""
        if _neutreno_delta_v is None or getattr(self, "neutreno_corr_mode", "mixed") != mode:
            return x
        
        if mode == "mixed":
            dKV = K.transpose(-2, -1) @ _neutreno_delta_v
            corr = Q @ dKV
        else:  # value mode
            corr = _neutreno_delta_v
        
        if getattr(self, "neutreno_lambda_headwise", False) and _lambda.numel() == head:
            # Reshape lambda based on tensor dimensions
            if x.ndim == 4:  # ngroups == 1: (B, H, L, D)
                lam = _lambda.view(1, head, 1, 1)
            else:  # ngroups > 1: (B, H//g, g, L, D)
                lam = _lambda.view(1, head // x.shape[2], x.shape[2], 1, 1)
        else:
            lam = _lambda
        
        return x + lam * corr
    
    def _apply_attnscale(self, x, V_scaled, seqlen, head):
        """Apply AttnScale linear transformation."""
        if not (self.attnscale_linear and self.linear_attn_duality):
            return x
        
        # Compute mean pooling based on tensor dimensions
        if x.ndim == 4:  # ngroups == 1
            x_lp = V_scaled.mean(dim=2, keepdim=True)
            omega = self.attnscale_omega.view(1, -1, 1, 1).to(x.dtype)
            expand_dims = (-1, -1, seqlen, -1)
        else:  # ngroups > 1
            x_lp = V_scaled.mean(dim=3, keepdim=True)
            omega = self.attnscale_omega.view(1, head // x.shape[2], x.shape[2], 1, 1).to(x.dtype)
            expand_dims = (-1, -1, -1, seqlen, -1)
        
        # Apply soft clamping if configured
        if self.attnscale_omega_max > 0.0:
            m = float(self.attnscale_omega_max)
            omega = m * torch.tanh(omega / m)
        
        return (1.0 + omega) * x - omega * x_lp.expand(*expand_dims)

    def non_casual_linear_attn(self, x, dt, A, B, C, D, H=None, W=None, return_kv_buffer=False):
        batch, seqlen, head, dim = x.shape
        dstate = B.shape[2]
        V = x.permute(0, 2, 1, 3) # (B, H, L, D)
        dt = dt.permute(0, 2, 1) # (B, H, L)
        
        # V dt discretization: V_scaled = V * dA where dA = dt * A
        if self.v_dt_discretize:
            dA = dt.unsqueeze(-1) * A.view(1, -1, 1, 1)
            if self.ssd_positive_dA: dA = -dA
            V_scaled = V * dA  # (B, nheads, L, dim)
        else:
            V_scaled = V  # Skip dt discretization

        # DCO duality error term: only non-zero when v_dt_discretize=True.
        # Pass None when disabled to skip the matmuls inside calibrate_heads entirely.
        delta_V = (V - V_scaled) if self.v_dt_discretize else None

        # NeuTRENO lambda + delta_V: only needed when DCO is disabled
        # (when DCO is enabled, _lambda / _neutreno_delta_v are never consumed)
        _lambda = None
        _neutreno_delta_v = None
        if not self._dco_enabled and self.neutreno_linear:
            _lambda = self._compute_neutreno_lambda(V)
            if torch.any(_lambda != 0.0):
                _neutreno_delta_v = V - V_scaled
        
        K = B.view(batch, 1, seqlen, dstate)# (B, 1, L, D)
        
        # Debug mode: store data for analysis (WARNING: can cause memory buildup)
        # To enable: model.attn._enable_debug = True; Access via: model.attn._debug_data
        if getattr(self, "_enable_debug", False):
            A_mat = dA.cpu().detach().numpy()
            A_mat = A_mat.reshape(batch, -1, H, W)
            self._debug_data = dict(dA=A_mat, H=H, W=W, V=V.cpu().detach())

        # Branch based on ngroups
        if self.ngroups == 1:
            # ========== Single Group Path ==========
            K = F.elu(K) + 1.0
            Q = C.view(batch, 1, seqlen, dstate)
            Q = F.elu(Q) + 1.0

            # Apply RoPE if configured
            if self.ropes is not None:
                Q = self.ropes(Q.view(batch, H, W, dstate)).view(batch, 1, -1, dstate)
                K = self.ropes(K.view(batch, H, W, dstate)).view(batch, 1, -1, dstate)

            # Compute KV attention
            x, KV = self._compute_kv_attention(K, Q, V_scaled)
            
            if return_kv_buffer:
                return x, KV
            
            # Row normalization
            k_sum = K.sum(dim=2).float()
            denom_fp32 = (Q.float() * k_sum.unsqueeze(2)).sum(dim=-1)
            eps = 1e-6 if V_scaled.dtype == torch.float32 else 1e-4
            denom_fp32 = denom_fp32.clamp_min(eps)
            x = (x.float() / denom_fp32.view(batch, 1, seqlen, 1)).to(dtype=x.dtype)

            # === DCO Head-level Calibration (optional) ===
            if self._dco_enabled:
                x = self.dco.calibrate_heads(
                    x_norm=x,
                    delta_V=delta_V,
                    K=K,
                    Q=Q,
                    token_dim=2,  # L dim
                    ngroups=1,
                )
                self._last_dco_head_out = x
            else:
                # Apply NeuTRENO / AttnScale only when DCO is disabled (to avoid double calibration).
                x = self._apply_neutreno_correction(x, K, Q, _neutreno_delta_v, _lambda, head, mode="mixed")
                x = self._apply_attnscale(x, V_scaled, seqlen, head)
                x = self._apply_neutreno_correction(x, K, Q, _neutreno_delta_v, _lambda, head, mode="value")
            
            # Add skip connection
            V_skip = V * D.view(1, -1, 1, 1)
            x = x + V_skip
            x = x.permute(0, 2, 1, 3).contiguous()
            
            if hasattr(self, '_return_kv_buffer') and self._return_kv_buffer:
                return x, KV
        else:
            # ========== Multi-Group Path ==========
            assert head % self.ngroups == 0
            dstate = dstate // self.ngroups
            
            # Reshape for grouped processing
            K = K.view(batch, 1, seqlen, self.ngroups, dstate).permute(0, 1, 3, 2, 4)
            K = F.elu(K) + 1.0
            V_scaled = V_scaled.view(batch, head//self.ngroups, self.ngroups, seqlen, dim)
            Q = C.view(batch, 1, seqlen, self.ngroups, dstate).permute(0, 1, 3, 2, 4)
            Q = F.elu(Q) + 1.0

            # Apply RoPE if configured
            if self.ropes is not None:
                Q = self.ropes(Q.view(batch * self.ngroups, H, W, dstate)).view(batch, 1, self.ngroups, -1, dstate)
                K = self.ropes(K.view(batch * self.ngroups, H, W, dstate)).view(batch, 1, self.ngroups, -1, dstate)
            
            # Compute KV attention
            x, KV = self._compute_kv_attention(K, Q, V_scaled)
            
            if return_kv_buffer:
                return x, KV

            # Row normalization
            k_sum = K.sum(dim=3).float()
            denom_fp32 = (Q.float() * k_sum.unsqueeze(3)).sum(dim=-1)
            eps = 1e-6 if V_scaled.dtype == torch.float32 else 1e-4
            denom_fp32 = denom_fp32.clamp_min(eps)
            x = (x.float() / denom_fp32.view(batch, 1, self.ngroups, seqlen, 1)).to(dtype=x.dtype)

            # Reshape delta_v for grouped processing
            if _neutreno_delta_v is not None:
                _neutreno_delta_v = _neutreno_delta_v.contiguous().view(
                    batch, head // self.ngroups, self.ngroups, seqlen, dim
                )
            
            # === DCO Head-level Calibration (grouped, optional) ===
            if self._dco_enabled:
                if delta_V is not None:
                    delta_V_g = delta_V.contiguous().view(batch, head // self.ngroups, self.ngroups, seqlen, dim)
                else:
                    delta_V_g = None
                x = self.dco.calibrate_heads(
                    x_norm=x,
                    delta_V=delta_V_g,
                    K=K,
                    Q=Q,
                    token_dim=3,  # L dim (grouped)
                    ngroups=self.ngroups,
                )
                self._last_dco_head_out = x
            else:
                x = self._apply_neutreno_correction(x, K, Q, _neutreno_delta_v, _lambda, head, mode="mixed")
                x = self._apply_attnscale(x, V_scaled, seqlen, head)
                x = self._apply_neutreno_correction(x, K, Q, _neutreno_delta_v, _lambda, head, mode="value")
            
            # Add skip connection
            V_skip = (V * D.view(1, -1, 1, 1)).view(
                batch, head // self.ngroups, self.ngroups, seqlen, dim
            )
            x = x + V_skip
            x = x.permute(0, 3, 1, 2, 4).flatten(2, 3).reshape(batch, seqlen, head, dim)
            x = x.contiguous()
            
            if hasattr(self, '_return_kv_buffer') and self._return_kv_buffer:
                KV_reshaped = KV.flatten(1, 2)
                return x, KV_reshaped

        return x


    def forward(self, u, H, W, seq_idx=None):
        """
        u: (B,C,H,W)
        Returns: same shape as u
        """
        batch, seqlen, dim = u.shape

        zxbcdt = self.in_proj(u)  # (B, L, d_in_proj)
        # A_log is frozen at eval → cache computed A to avoid repeated exp()
        if not self.training and self._cached_A is not None:
            A = self._cached_A
        else:
            A = -torch.exp(self.A_log)  # (nheads) or (d_inner, d_state)
            if not self.training:
                # Detach caches so torch.jit/flop tracing won't treat them as grad-requiring constants.
                self._cached_A = A.detach()
        initial_states=repeat(self.init_states, "... -> b ...", b=batch) if self.learnable_init_states else None
        dt_limit_kwargs = self._dt_limit_kwargs  # pre-computed at init; avoids dict creation every forward


        z, xBC, dt = torch.split(
            zxbcdt, [self.d_inner, self.d_inner + 2 * self.ngroups * self.d_state, self.nheads], dim=-1
        )
        dt = F.softplus(dt + self.dt_bias)  # (B, L, nheads)
        assert self.activation in ["silu", "swish"]
        # 2D Convolution (local mixing) - fixed path (ablation/override switches removed)
        xBC = xBC.view(batch, H, W, -1).permute(0, 3, 1, 2).contiguous()
        xBC = self.act(self.conv2d(xBC))
        xBC = xBC.permute(0, 2, 3, 1).view(batch, H * W, -1).contiguous()

        # Split into 3 main branches: X, B, C
        # These correspond to V, K, Q respectively in the SSM/attention duality
        x, B, C = torch.split(xBC, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)
        x, dt, A, B, C = to_ttensor(x, dt, A, B, C)

        D_use = self.D
        if self.linear_attn_duality:
            # Check if we need to return KV buffer for analysis
            return_kv = hasattr(self, '_return_kv_buffer') and self._return_kv_buffer
            result = self.non_casual_linear_attn(
                rearrange(x, "b l (h p) -> b l h p", p=self.headdim),
                dt,
                A,
                B,
                C,
                D_use,
                H,
                W,
            )
            if return_kv and isinstance(result, tuple):
                y, kv_buffer = result
                # Store KV buffer for later retrieval
                self._cached_kv_buffer = kv_buffer.detach()
            else:
                y = result
        else:

                if self.kwargs.get("bidirection", False):
                    # NOTE: bidirectional path is legacy; keep behavior.
                    x2 = to_ttensor(rearrange(x, "b l (h p) -> b l h p", p=self.headdim)).chunk(2, dim=-2)
                    B2 = to_ttensor(rearrange(B, "b l (g n) -> b l g n", g=self.ngroups)).chunk(2, dim=-2)
                    C2 = to_ttensor(rearrange(C, "b l (g n) -> b l g n", g=self.ngroups)).chunk(2, dim=-2)
                    dt2 = dt.chunk(2, dim=-1)  # (B, L, nheads) -> (B, L, nheads//2)*2
                    A2 = A.chunk(2, dim=-1)
                    D2 = D_use.chunk(2, dim=-1)
                    y_forward = mamba_chunk_scan_combined(
                        x2[0],
                        dt2[0],
                        A2[0],
                        B2[0],
                        C2[0],
                        chunk_size=self.chunk_size,
                        D=to_ttensor(D2[0]),
                        z=None,
                        seq_idx=seq_idx,
                        initial_states=initial_states,
                        **dt_limit_kwargs,
                    )
                    y_backward = mamba_chunk_scan_combined(
                        x2[1].flip(1),
                        dt2[1].flip(1),
                        A2[1],
                        B2[1].flip(1),
                        C2[1].flip(1),
                        chunk_size=self.chunk_size,
                        D=to_ttensor(D2[1]),
                        z=None,
                        seq_idx=seq_idx,
                        initial_states=initial_states,
                        **dt_limit_kwargs,
                    )
                    y = torch.cat([y_forward, y_backward.flip(1)], dim=-2)
                else:
                    y = mamba_chunk_scan_combined(
                        to_ttensor(rearrange(x, "b l (h p) -> b l h p", p=self.headdim)),
                        to_ttensor(dt),
                        to_ttensor(A),
                        to_ttensor(rearrange(B, "b l (g n) -> b l g n", g=self.ngroups)),
                        to_ttensor(rearrange(C, "b l (g n) -> b l g n", g=self.ngroups)),
                        chunk_size=self.chunk_size,
                        D=to_ttensor(D_use),
                        z=None,
                        seq_idx=seq_idx,
                        initial_states=initial_states,
                        **dt_limit_kwargs,
                    )

        y = rearrange(y, "b l h p -> b l (h p)")

        y = self.norm(y)

        # === DCO Token-level Calibration (optional) ===
        if self.linear_attn_duality and self._dco_enabled:
            y = self.dco.calibrate_tokens(y_norm=y)
            self._last_dco_token_out = y
        elif self.linear_attn_duality and self.featscale_linear:
            # y: (B, L, d_inner)
            y_pre_fs = y
            y_dc = y.mean(dim=1, keepdim=True)  # (B, 1, d_inner)
            y_hc = y - y_dc
            s = self.featscale_s.to(dtype=y.dtype, device=y.device).view(1, 1, -1)
            t = self.featscale_t.to(dtype=y.dtype, device=y.device).view(1, 1, -1)
            if getattr(self, "featscale_s_max", 0.0) and float(self.featscale_s_max) > 0.0:
                m = float(self.featscale_s_max)
                s = m * torch.tanh(s / m)
            if getattr(self, "featscale_t_max", 0.0) and float(self.featscale_t_max) > 0.0:
                m = float(self.featscale_t_max)
                t = m * torch.tanh(t / m)

            y = y_dc * (1.0 + s) + y_hc * (1.0 + t)

        y_pre_gate = y
        y = y*z

        return self.out_proj(y)


class VSSDBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, mlp_ratio=4., qkv_bias=True, drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, ssd_expansion=2, ssd_ngroups=1, ssd_chunk_size=256,
                 linear_attn_duality=False, d_state = 64, **kwargs):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio

        cpe_k = 3
        cpe_p = 1

        # NOTE: B1 (ccmix) removed per request.

        self.cpe1 = nn.Conv2d(dim, dim, cpe_k, padding=cpe_p, dilation=1, groups=dim)
        self.norm1 = norm_layer(dim)
        if kwargs.get('attn_type', 'mamba2') == 'standard':
            self.attn = StandardAttention(dim=dim, heads=num_heads, dim_head=dim // num_heads, dropout=drop)
        elif kwargs.get('attn_type', 'mamba2') == 'mamba2':
            self.attn = Mamba2(d_model=dim, expand=ssd_expansion, headdim= dim*ssd_expansion // num_heads,
                                ngroups=ssd_ngroups, chunk_size=ssd_chunk_size,
                                linear_attn_duality=linear_attn_duality, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.cpe2 = nn.Conv2d(dim, dim, cpe_k, padding=cpe_p, dilation=1, groups=dim)
        
        use_conv_ffn = kwargs.get('use_conv_ffn', False)
        if use_conv_ffn:
            self.mlp = ConvFFN(
                dim=dim,
                hidden_dim=int(dim * mlp_ratio),
                act_layer=act_layer,
                drop=drop,
                c4_equiv_dwconv=False,
            )
            self.norm2 = None  # ConvFFN has its own LayerNorm internally
        else:
            self.norm2 = norm_layer(dim)
            self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x, H=None, W=None):
        B, L, C = x.shape
        if (H is None) or (W is None):
            H, W = self.input_resolution
            assert L == H * W, "input feature has wrong size"
        # CPE1
        cpe1_out = self.cpe1(x.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        x = x + cpe1_out
        shortcut = x

        x = self.norm1(x)

        # SSD or Standard Attention
        x = self.attn(x, H, W)
        
        x = shortcut + self.drop_path(x)
        # CPE2
        cpe2_out = self.cpe2(x.reshape(B, H, W, C).permute(0, 3, 1, 2)).flatten(2).permute(0, 2, 1)
        x = x + cpe2_out

        # FFN
        if self.norm2 is not None:
            ffn_out = self.mlp(self.norm2(x))
            x = x + self.drop_path(ffn_out)
        else:
            # ConvFFN handles its own norm and needs spatial dims
            ffn_out = self.mlp(x, H, W)
            x = x + self.drop_path(ffn_out)
        
        return x


class BasicLayer(nn.Module):
    """ A basic MLLA layer for one stage.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resolution.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self, dim, input_resolution, depth, num_heads, mlp_ratio=4., qkv_bias=True, drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 ssd_expansion=2, ssd_ngroups=1, ssd_chunk_size=256, linear_attn_duality=False, d_state=64, **kwargs):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        # Alignment/equiv/downsample experimental flags have been removed.

        # build blocks
        # Support per-block neutreno lambda initialization via `neutreno_lambda_inits` (length == depth).
        neutreno_lambda_inits = kwargs.pop("neutreno_lambda_inits", None)
        if neutreno_lambda_inits is not None:
            if len(neutreno_lambda_inits) != int(depth):
                raise ValueError(
                    f"neutreno_lambda_inits length ({len(neutreno_lambda_inits)}) must equal depth ({depth})"
                )
        
        self.blocks = nn.ModuleList()
        for i in range(depth):
            kw_i = dict(kwargs)
            if neutreno_lambda_inits is not None:
                init_i = float(neutreno_lambda_inits[i])
                # For fixed lambda, `neutreno_lambda` is used in forward; for learnable lambda, we also feed init.
                kw_i["neutreno_lambda"] = init_i
                kw_i["neutreno_lambda_init"] = init_i
            
            blk = VSSDBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    norm_layer=norm_layer,
                    ssd_expansion=ssd_expansion,
                    ssd_ngroups=ssd_ngroups,
                    ssd_chunk_size=ssd_chunk_size,
                    linear_attn_duality=linear_attn_duality,
                    d_state=d_state,
                    **kw_i,
                )
            self.blocks.append(blk)

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim)
        else:
            self.downsample = None

    def forward(self, x, H=None, W=None):
        # infer H/W if absent
        if (H is None) or (W is None):
            H, W = self.input_resolution

        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, H, W)
            else:
                x = blk(x, H, W)
        if self.downsample is not None:
            x = self.downsample(x, H, W)
        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, depth={self.depth}"


class VSSD(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=64, depths=[2, 4, 12, 4], num_heads=[2, 4, 8, 16],
                 mlp_ratio=4., qkv_bias=True, drop_rate=0., drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm, use_checkpoint=False,
                 ssd_expansion=2, ssd_ngroups=1, ssd_chunk_size=256,
                 linear_attn_duality= True, d_state=64, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        # Fixed stem/downsample path (alignment/equiv/downsample experimental switches removed).
        # Drop legacy keys silently to keep old configs from crashing.
        for _k in (
            "simple_downsample",
            "wavelet_downsample",
            "simple_patch_embed",
            "shift_equiv_align",
            "shift_equiv_align_stem",
            "shift_equiv_align_merge",
            "shift_equiv_apmerge",
            "use_blurpool",
            "use_phase_align",
            "use_soft_aps",
            "align_in_decoder",
            "soft_aps_temp",
            "phase_score_mode",
            "phase_edge_lambda",
            "phase_gate_eps",
            "shift_pad_mode",
            "c4_equiv_local",
            "c4_equiv_cpe",
            "c4_equiv_stem",
            "c4_equiv_merge",
            "c4_equiv_ffn",
        ):
            kwargs.pop(_k, None)
        self.attn_types = kwargs.get('attn_types', ['mamba2', 'mamba2', 'mamba2', 'standard'])
        # NOTE: legacy p4_symmetrize/p4_fiber experimental paths have been removed.
        
        # DSA removed: aggregation_patterns
        # Fixed stem + patch merging.
        self.patch_embed = Stem(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
        )
        PatchMergingBlock = PatchMerging
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution


        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # NOTE: B2/B1 stage-wise knobs have been removed per request.

        # build layers
        self.layers = nn.ModuleList()
        # Stage-wise / block-wise neutreno lambda initialization expansion.
        # Accept:
        #   - float: global
        #   - tuple/list length == num_layers: stage-wise
        #   - tuple/list length == sum(depths): block-wise
        _nl_raw = kwargs.get("neutreno_lambda", None)
        _nl_stage_lists = None
        if _nl_raw is not None:
            total_blocks = int(sum(depths))
            if isinstance(_nl_raw, (list, tuple)):
                if len(_nl_raw) == int(self.num_layers):
                    _nl_stage_lists = []
                    for si in range(self.num_layers):
                        _nl_stage_lists.append([float(_nl_raw[si])] * int(depths[si]))
                elif len(_nl_raw) == total_blocks:
                    _nl_stage_lists = []
                    idx = 0
                    for si in range(self.num_layers):
                        d = int(depths[si])
                        _nl_stage_lists.append([float(x) for x in _nl_raw[idx:idx + d]])
                        idx += d
                else:
                    raise ValueError(
                        f"neutreno_lambda sequence length must be num_layers({self.num_layers}) or sum(depths)({total_blocks}); got {len(_nl_raw)}"
                    )
            else:
                # scalar
                _nl_stage_lists = [[float(_nl_raw)] * int(depths[si]) for si in range(self.num_layers)]
        
        for i_layer in range(self.num_layers):
            kwargs['attn_type'] = self.attn_types[i_layer]
            # DSA removed: aggregation_pattern
            if _nl_stage_lists is not None:
                kwargs['neutreno_lambda_inits'] = _nl_stage_lists[i_layer]
            
            layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                               input_resolution=(patches_resolution[0] // (2 ** i_layer),
                                                 patches_resolution[1] // (2 ** i_layer)),
                               depth=depths[i_layer],
                               num_heads=num_heads[i_layer],
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias, drop=drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               downsample=PatchMergingBlock if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=use_checkpoint,
                               ssd_expansion=ssd_expansion,
                               ssd_ngroups=ssd_ngroups,
                               ssd_chunk_size=ssd_chunk_size,
                               linear_attn_duality = linear_attn_duality,
                               d_state = d_state,
                               **kwargs)
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.no_grad()
    def flops(self, shape=(3, 224, 224), verbose=True):
        # shape = self.__input_shape__[1:]
        supported_ops = {
            "aten::silu": None,  # as relu is in _IGNORED_OPS
            "aten::neg": None,  # as relu is in _IGNORED_OPS
            "aten::exp": None,  # as relu is in _IGNORED_OPS
            "aten::flip": None,  # as permute is in _IGNORED_OPS
        }

        model = copy.deepcopy(self)
        model.cuda().eval()

        input = torch.randn((1, *shape), device=next(model.parameters()).device)
        params = parameter_count(model)[""]
        try:
            Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)
        except Exception as e:
            print('get exception', e)
            print('Error in flop_count, set to default value 1e9')
            return 1e9
        del model, input

        return sum(Gflops.values()) * 1e9

    def forward_features(self, x):
        H, W = x.shape[-2:]
        x = self.patch_embed(x)
        # Patch embed downsample (fixed Stem): ceil(H/2) twice
        H, W = int((H - 1) / 2) + 1, int((W - 1) / 2) + 1
        H, W = int((H - 1) / 2) + 1, int((W - 1) / 2) + 1

        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x, H, W)
            # Downsample at end of stage (stride=2 with padding=1) => ceil(H/2)
            H, W = int((H - 1) / 2) + 1, int((W - 1) / 2) + 1

        x = self.norm(x)  # B L C
        x = self.avgpool(x.transpose(1, 2))  # B C 1
        x = torch.flatten(x, 1)
        return x

    def forward(self, x):
        feats = self.forward_features(x)
        return self.head(feats)


class Backbone_VSSD(VSSD):
    def __init__(self, out_indices=(0, 1, 2, 3), pretrained=None, **kwargs):
        super().__init__(**kwargs)
        norm_layer = nn.LayerNorm

        self.out_indices = out_indices
        for i in out_indices:
            layer = norm_layer(self.layers[i].dim)
            layer_name = f'outnorm{i}'
            self.add_module(layer_name, layer)

        del self.head
        del self.norm
        del self.avgpool
        self.load_pretrained(pretrained,key=kwargs.get('key','model'))

    def load_pretrained(self, ckpt=None, key="model"):
        if ckpt is None:
            return

        try:
            _ckpt = torch.load(open(ckpt, "rb"), map_location=torch.device("cpu"))
            print(f"Successfully load ckpt {ckpt} from {key}")
            incompatibleKeys = self.load_state_dict(_ckpt[key], strict=False)
            print(incompatibleKeys)
        except Exception as e:
            print(f"Failed loading checkpoint form {ckpt}: {e}")


    def forward(self, x):
        def _forward_single(inp: torch.Tensor):
            H, W = inp.shape[-2:]
            t = self.patch_embed(inp)  # (B, L, C)

            # Patch embed downsample (fixed Stem): ceil(H/2) twice
            H, W = int((H - 1) / 2) + 1, int((W - 1) / 2) + 1
            H, W = int((H - 1) / 2) + 1, int((W - 1) / 2) + 1

            _outs = []
            x_local = t
            for i, layer in enumerate(self.layers):
                # NOTE: BasicLayer.forward returns the *post-downsample* tokens.
                # For segmentation, we need to export per-stage features BEFORE downsample.
                o = x_local
                for blk in layer.blocks:
                    o = blk(o, H, W)
                x_local = o
                if i in self.out_indices:
                    norm_layer = getattr(self, f"outnorm{i}")
                    out = norm_layer(o)
                    B0, L0, C0 = out.shape
                    assert L0 == int(H) * int(W), "token length mismatch in backbone forward"
                    out = out.view(B0, H, W, C0).permute(0, 3, 1, 2).contiguous()  # (B,C,H,W)
                    _outs.append(out)
                # H/W for next layer (only when downsample exists)
                if layer.downsample is not None:
                    x_local = layer.downsample(x_local, H, W)
                    H, W = int((H - 1) / 2) + 1, int((W - 1) / 2) + 1
            return _outs, x_local

        outs, x_last = _forward_single(x)
        if len(self.out_indices) == 0:
            return x_last
        return outs


# Backward-compat aliases (older configs / imports)
VMAMBA2Block = VSSDBlock
VMAMBA2 = VSSD
Backbone_VMAMBA2 = Backbone_VSSD
