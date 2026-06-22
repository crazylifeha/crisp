"""CRISP core model with a VSSD backbone and multi-prototype decoding."""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple, Type

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
import inspect
import os

try:
    from .mamba2 import Backbone_VSSD  # type: ignore
except Exception:
    try:
        from crisp.models.mamba2 import Backbone_VSSD  # type: ignore
    except Exception:
        Backbone_VSSD = None


def compute_contrastive_loss(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Inter-class contrastive loss using cosine similarity for single-prototype tokens."""
    b, num_classes, d = x.shape
    class_means = torch.mean(x, dim=0)  # (C, D)
    class_means_norm = F.normalize(class_means, dim=-1, eps=eps)
    inter_sim = torch.matmul(class_means_norm, class_means_norm.t())
    mask = torch.eye(num_classes, device=x.device).bool()
    inter_loss = F.relu(inter_sim[~mask]).mean()
    intra_sim = (F.normalize(x, dim=-1, eps=eps) * class_means_norm.unsqueeze(0)).sum(dim=2)
    intra_loss = 1.0 - intra_sim.mean()
    return intra_loss + inter_loss


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int,
        sigmoid_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )
        self.sigmoid_output = sigmoid_output

    def forward(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = torch.sigmoid(x)
        return x


class FeatureMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int = 256):
        super().__init__()
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = hidden_states.flatten(2).transpose(1, 2)
        hidden_states = self.proj(hidden_states)
        return hidden_states


class DynamicQueryModule(nn.Module):
    def __init__(self, transformer_dim: int, token_length: int, query_ratio: int):
        super().__init__()
        self.transformer_dim = transformer_dim
        self.token_length = token_length
        self.query_ratio = query_ratio

        self.basic_queries = nn.Embedding(token_length, transformer_dim)
        self.token_mlp = nn.Linear(transformer_dim, query_ratio * transformer_dim)

    def forward(self, query_weights: Tensor) -> Tuple[Tensor, Tensor]:
        batch_size = query_weights.shape[0]
        basic_queries = self.basic_queries.weight.unsqueeze(0)  # (1, T, C)
        query_embed = self.token_mlp(basic_queries)  # (1, T, r*C)
        # (T, r, C) weighted by (B, T, r) -> (B, T, C), equivalent to batched conv1d
        query_embed = query_embed.view(self.token_length, self.query_ratio, self.transformer_dim)
        dynamic_queries = torch.einsum("trc,btr->btc", query_embed, query_weights)
        return dynamic_queries, basic_queries.expand(batch_size, -1, -1)


class Modulator(nn.Module):
    def __init__(self, transformer_dim: int, token_length: int, query_ratio: int, hidden_sizes):
        super().__init__()
        self.token_length = token_length
        self.query_ratio = query_ratio

        self.mlp1 = FeatureMLP(input_dim=hidden_sizes[-1], output_dim=transformer_dim)
        self.gmp_branch = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(transformer_dim // 2, transformer_dim // 2, kernel_size=1),
        )
        self.gap_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(transformer_dim // 2, transformer_dim // 2, kernel_size=1),
        )
        self.mlp2 = nn.Sequential(
            nn.Linear(transformer_dim, transformer_dim * 2),
            nn.ReLU(),
            nn.Linear(transformer_dim * 2, token_length * query_ratio),
        )

    def forward(self, x: Tensor) -> Tensor:
        bs, _, h, w = x.shape
        x = self.mlp1(x)  # (B, HW, C)
        x = x.permute(0, 2, 1).reshape(bs, -1, h, w)
        x1, x2 = x.chunk(2, dim=1)
        max_attn = self.gmp_branch(x1)
        avg_attn = self.gap_branch(x2)
        cat = torch.cat([max_attn, avg_attn], dim=1).flatten(1)
        fused = self.mlp2(cat).view(bs, self.token_length, self.query_ratio)
        # training: fp32 for AMP stability; eval: native dtype for speed
        if self.training:
            fused_dtype = fused.dtype
            fused = F.softmax(fused.float(), dim=-1).to(fused_dtype)
        else:
            fused = F.softmax(fused, dim=-1)
        return fused


class PositionEmbeddingRandom(nn.Module):
    def __init__(self, num_pos_feats: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((2, num_pos_feats)),
        )

    def _pe_encoding(self, coords: Tensor) -> Tensor:
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> Tensor:
        h, w = size
        cache_key = (h, w)
        if not hasattr(self, "_pe_cache"):
            self._pe_cache: dict = {}
        if cache_key in self._pe_cache:
            return self._pe_cache[cache_key].to(
                self.positional_encoding_gaussian_matrix.device
            )
        device: Any = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=device, dtype=torch.float32)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w
        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        pe = pe.permute(2, 0, 1)
        self._pe_cache[cache_key] = pe
        return pe


class Attention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, downsample_rate: int = 1) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        assert self.internal_dim % self.num_heads == 0

        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)

    def _separate_heads(self, x: Tensor, num_heads: int) -> Tensor:
        b, n, c = x.shape
        x = x.reshape(b, n, num_heads, c // num_heads)
        return x.transpose(1, 2)

    def _recombine_heads(self, x: Tensor) -> Tensor:
        b, n_heads, n_tokens, c_per_head = x.shape
        x = x.transpose(1, 2)
        return x.reshape(b, n_tokens, n_heads * c_per_head)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        q = self._separate_heads(self.q_proj(q), self.num_heads)
        k = self._separate_heads(self.k_proj(k), self.num_heads)
        v = self._separate_heads(self.v_proj(v), self.num_heads)

        _, _, _, c_per_head = q.shape
        orig_dtype = q.dtype
        # training: fp32 for AMP stability; eval: native dtype for speed
        if self.training:
            q, k, v = q.float(), k.float(), v.float()
        attn = (q @ k.permute(0, 1, 3, 2)) / math.sqrt(c_per_head)
        # torch.softmax already subtracts max internally for numerical stability;
        # the explicit subtraction here is redundant and only wastes a GPU reduction.
        attn = torch.softmax(attn, dim=-1)
        out = attn @ v
        if self.training:
            out = out.to(orig_dtype)
        out = self._recombine_heads(out)
        return self.out_proj(out)


class MLPBlock(nn.Module):
    def __init__(self, embedding_dim: int, mlp_dim: int, act: Type[nn.Module] = nn.GELU) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: Tensor) -> Tensor:
        return self.lin2(self.act(self.lin1(x)))


class InteractorBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int = 2048,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        skip_first_layer_pe: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = Attention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.cross_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = MLPBlock(embedding_dim, mlp_dim, activation)
        self.norm3 = nn.LayerNorm(embedding_dim)
        self.norm4 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(self, queries: Tensor, keys: Tensor, query_pe: Tensor, key_pe: Tensor) -> Tuple[Tensor, Tensor]:
        # token -> image
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
        queries = self.norm2(queries + attn_out)

        # MLP on queries
        queries = self.norm3(queries + self.mlp(queries))

        # image -> token
        q2 = keys + key_pe
        k2 = queries + query_pe
        attn_out2 = self.cross_attn_image_to_token(q=q2, k=k2, v=queries)
        keys = self.norm4(keys + attn_out2)

        return queries, keys


class Interactor(nn.Module):
    def __init__(
        self,
        l: int,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                InteractorBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_dim=mlp_dim,
                    activation=activation,
                    attention_downsample_rate=attention_downsample_rate,
                    skip_first_layer_pe=(i == 0),
                )
                for i in range(l)
            ]
        )
        self.final_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate
        )
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def forward(self, image_embedding: Tensor, image_pe: Tensor, point_embedding: Tensor) -> Tuple[Tensor, Tensor]:
        bs, c, h, w = image_embedding.shape
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)  # (B,HW,C)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)
        queries = point_embedding
        keys = image_embedding
        for layer in self.layers:
            queries, keys = layer(queries=queries, keys=keys, query_pe=point_embedding, key_pe=image_pe)
        q = queries + point_embedding
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)
        queries = self.norm_final_attn(queries + attn_out)
        # Return keys already as (B,C,H,W) so callers skip an extra transpose+view
        keys = keys.transpose(1, 2).view(bs, c, h, w)
        return queries, keys


class Decoder(nn.Module):
    def __init__(
        self,
        *,
        token_length: int,
        transformer_dim: int,
        interactor: nn.Module,
        activation: Type[nn.Module] = nn.GELU,
        query_ratio: int = 4,
        use_aux: bool = True,
        num_classes: int,
        hidden_sizes=None,
        has_interactor: bool = True,
        has_contrastive_loss: bool = False,
    ) -> None:
        super().__init__()
        self.has_contrastive_loss = has_contrastive_loss
        self.has_interactor = has_interactor
        self.use_aux = use_aux
        self.transformer_dim = transformer_dim
        self.interactor = interactor
        self.token_length = token_length
        self.num_classes = num_classes
        self.token = DynamicQueryModule(transformer_dim, token_length, query_ratio=query_ratio)
        self.feature_modulator = Modulator(transformer_dim, token_length, query_ratio, hidden_sizes=hidden_sizes)

        self.upsampler = nn.Sequential(
            nn.PixelShuffle(2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.PixelShuffle(2),
            activation(),
        )
        self.output_hypernetwork_mlps = MLP(transformer_dim, transformer_dim, transformer_dim // 16, 3)

    def inference(
        self,
        image_embeddings: Tensor,
        image_pe: Tensor,
        tokens: Tensor,
    ) -> Tensor:
        pos_src = image_pe.expand(image_embeddings.size(0), -1, -1, -1)
        b, c, h, w = image_embeddings.shape
        if self.has_interactor:
            hs, src_2d = self.interactor(image_embeddings, pos_src, tokens)  # src_2d: (B,C,H,W)
        else:
            src_2d = image_embeddings  # already (B,C,H,W), no reshape needed
            hs = tokens
        mask_token_out = hs
        upscaled = self.upsampler(src_2d)
        hyper_in = self.output_hypernetwork_mlps(mask_token_out)
        b2, c2, h2, w2 = upscaled.shape
        # compute in fp32 for numerical stability, then cast back
        orig_dtype = upscaled.dtype
        seg = (hyper_in.float() @ upscaled.float().view(b2, c2, h2 * w2)).view(b2, -1, h2, w2)
        seg = seg.to(orig_dtype)
        seg = torch.nan_to_num(seg, nan=0.0, posinf=0.0, neginf=0.0)
        return seg

    def forward(self, image_embeddings: Tensor, image_pe: Tensor, image_feature: Tensor):
        image_feature = self.feature_modulator(image_feature)
        dynamic_token, basic_token = self.token(image_feature)
        contrastive_loss = compute_contrastive_loss(dynamic_token) if self.has_contrastive_loss else None
        dynamic_output = self.inference(image_embeddings, image_pe, dynamic_token)
        if self.training and self.use_aux:
            basic_output = self.inference(image_embeddings, image_pe, basic_token)
            outputs = [dynamic_output, basic_output]
        else:
            outputs = [dynamic_output]

        if self.training and self.has_contrastive_loss and contrastive_loss is not None:
            outputs.append(contrastive_loss)

        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)


# ---------------------------------------------------------------------------
# Loss helpers for MultiProtoDecoder
# ---------------------------------------------------------------------------

def inter_class_margin_loss(
    hyper: torch.Tensor,
    margin: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Hinge loss pushing inter-class cosine similarity below (1 - margin).

    Args:
        hyper: [B, C, D]  — one representative hypervector per class
        margin: target angular separation (0.5 → cos < 0.5)
    Returns:
        scalar loss
    """
    B, C, D = hyper.shape
    h = F.normalize(hyper.float(), dim=-1, eps=eps)          # [B, C, D]
    cos = torch.einsum("bcd,bed->bce", h, h)                 # [B, C, C]
    eye = torch.eye(C, device=cos.device, dtype=torch.bool)
    off = cos[:, ~eye].view(B, -1)                           # [B, C*(C-1)]
    loss = F.relu(off - (1.0 - margin)).mean()
    return loss


def intra_diversity_loss(
    hyper_k: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Encourage orthogonality between K prototypes of the same class.

    Args:
        hyper_k: [B, C, K, D]
    Returns:
        scalar loss
    """
    B, C, K, D = hyper_k.shape
    if K <= 1:
        return hyper_k.new_zeros(())
    h = F.normalize(hyper_k.float(), dim=-1, eps=eps)        # [B, C, K, D]
    gram = torch.einsum("bckd,bcld->bckl", h, h)             # [B, C, K, K]
    eye = torch.eye(K, device=gram.device, dtype=torch.bool)
    off = gram[:, :, ~eye].view(B, C, -1)                    # [B, C, K*(K-1)]
    loss = off.abs().mean()
    return loss


# ---------------------------------------------------------------------------
# MultiProtoDecoder
# ---------------------------------------------------------------------------

class MultiProtoDecoder(nn.Module):
    """
    Drop-in replacement for the original decoder with two targeted fixes:

    Fix-1  Hyper-dim expansion:  transformer_dim // 16  →  hyper_dim (default 64)
           A single PixelShuffle (×2) is used instead of two; the resulting
           feature map is at 1/2 resolution of the input feature map, then
           bilinear-upsampled at prediction time.

    Fix-2  Multi-prototype per class (Kmax ≥ 1):
           Each class token generates Kmax hypervectors.  The per-class logit
           is the *max* over Kmax dot products, i.e.
               logit_c(p) = max_k  hyper_{c,k} · upscaled(p)
           When Kmax == 1 this reduces exactly to the single-prototype head.

    Auxiliary losses (returned only during training):
        "inter_margin" — hinge on off-diagonal cosine between class hypervectors
        "diversity"    — off-diagonal Gram orthogonality within each class (Kmax>1)

    Interface identical to original ``Decoder``:
        forward(image_embeddings, image_pe, image_feature)
        → Tensor  (eval / training without aux)
        → (Tensor, dict)  (training with aux losses)

    The ``inference`` method can be called directly (without aux losses).
    """

    def __init__(
        self,
        *,
        token_length: int,
        transformer_dim: int,
        interactor: nn.Module,
        activation: Type[nn.Module] = nn.GELU,
        query_ratio: int = 4,
        use_aux: bool = True,
        num_classes: int,
        hidden_sizes=None,
        has_interactor: bool = True,
        has_contrastive_loss: bool = False,   # kept for API compat, ignored
        # --- new knobs ---
        Kmax: int = 2,
        hyper_dim: int = 64,
        inter_margin: float = 0.5,
        inter_loss_weight: float = 0.1,
        diversity_loss_weight: float = 0.05,
        # --- Optional returns for external regularizers (off by default) ---
        return_proto_data: bool = False,
        # If False, logits stay as raw cosine sim in [-1, 1] (legacy behavior).
        use_logit_scale: bool = True,
    ) -> None:
        super().__init__()

        if hidden_sizes is None:
            hidden_sizes = [64, 128, 256, 512]

        self.use_logit_scale = bool(use_logit_scale)
        self.has_interactor     = has_interactor
        self.use_aux            = use_aux
        self.transformer_dim    = transformer_dim
        self.token_length       = token_length
        self.num_classes        = num_classes
        self.Kmax               = int(Kmax)
        self.hyper_dim          = int(hyper_dim)
        self.inter_margin       = float(inter_margin)
        self.inter_loss_weight  = float(inter_loss_weight)
        self.diversity_loss_weight = float(diversity_loss_weight)
        self.return_proto_data = bool(return_proto_data)

        # --- Token generation (unchanged from original) ---
        self.token             = DynamicQueryModule(transformer_dim, token_length, query_ratio=query_ratio)
        self.feature_modulator = Modulator(transformer_dim, token_length, query_ratio, hidden_sizes=hidden_sizes)
        self.interactor        = interactor

        # --- Upsampler: ONE PixelShuffle  (transformer_dim → transformer_dim//4) ---
        # Output spatial size = 2× input feature map  (i.e. H/2 for 512-input)
        self.upsampler = nn.Sequential(
            nn.PixelShuffle(2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
        )
        # Ce = transformer_dim // 4
        Ce = transformer_dim // 4

        # --- Hyper-network MLP: token_dim → hyper_dim * Kmax ---
        self.output_hypernetwork_mlps = MLP(
            transformer_dim, transformer_dim, hyper_dim * self.Kmax, num_layers=3
        )

        # --- Optional projection if Ce != hyper_dim ---
        # The upsampler produces Ce channels; the hypervector has hyper_dim dims.
        # We add a learned 1×1 projection so Ce → hyper_dim.
        self.pixel_proj: Optional[nn.Module] = None
        if Ce != hyper_dim:
            self.pixel_proj = nn.Sequential(
                nn.Conv2d(Ce, hyper_dim, kernel_size=1, bias=False),
                activation(),
            )

        # Cosine logits are in [-1, 1]; optional CLIP-style learnable temperature.
        if self.use_logit_scale:
            self.logit_scale = nn.Parameter(torch.tensor(2.3026))  # ln(10) -> initial scale 10
        else:
            self.register_parameter("logit_scale", None)

    # ------------------------------------------------------------------
    def inference(
        self,
        image_embeddings: Tensor,
        image_pe: Tensor,
        tokens: Tensor,
        return_proto: bool = False,
    ):
        """
        Compute segmentation logits (no auxiliary losses).

        Returns:
            seg: [B, num_classes, H_out, W_out]
                 H_out = 4 × H_feat  (two PixelShuffles worth via bilinear)
        """
        pos_src = image_pe.expand(image_embeddings.size(0), -1, -1, -1)
        B, C_feat, H_feat, W_feat = image_embeddings.shape

        # --- Interactor ---
        if self.has_interactor:
            hs, src_2d = self.interactor(image_embeddings, pos_src, tokens)  # src_2d: (B,C,H,W)
        else:
            src_2d = image_embeddings   # already (B,C,H,W), no reshape needed
            hs     = tokens

        upscaled = self.upsampler(src_2d)          # [B, Ce, 2H, 2W]

        if self.pixel_proj is not None:
            upscaled = self.pixel_proj(upscaled)   # [B, hyper_dim, 2H, 2W]

        B_up, D_up, H2, W2 = upscaled.shape

        # --- Hypervectors ---
        # training: fp32 for AMP; eval: native dtype for faster matmul
        hs_in = hs.float() if self.training else hs
        hyper_flat = self.output_hypernetwork_mlps(hs_in)   # [B, C, hyper_dim * Kmax]
        hyper_k    = hyper_flat.view(B, self.num_classes, self.Kmax, self.hyper_dim)  # [B, C, K, hyper_dim]

        # --- Per-prototype logits ---
        # Ensure upscaled channel matches hyper_dim
        if D_up != self.hyper_dim:
            raise RuntimeError(
                f"Dimension mismatch: upscaled has {D_up} channels but hyper_dim={self.hyper_dim}. "
                f"Check pixel_proj initialization."
            )
        up_flat  = upscaled.view(B, self.hyper_dim, H2 * W2)      # [B, hyper_dim, HW]

        # Normalize before dot-product (cosine similarity).
        # Use fp32 during training for AMP stability; keep native dtype for inference speed.
        hyper_n = F.normalize(hyper_k.float() if self.training else hyper_k, dim=-1, eps=1e-6)  # [B,C,K,D]
        up_n    = F.normalize(up_flat.float() if self.training else up_flat, dim=1, eps=1e-6)   # [B,D,HW]

        # Compute [B, C*K, HW] via batched matmul (often faster than einsum)
        hyper_ckd = hyper_n.reshape(B, self.num_classes * self.Kmax, self.hyper_dim)
        seg_ckp = torch.bmm(hyper_ckd, up_n)  # [B, C*K, HW]
        seg_k = seg_ckp.view(B, self.num_classes, self.Kmax, H2, W2)

        # max over K prototypes → [B, C, H2, W2]
        seg = seg_k.max(dim=2).values
        if self.use_logit_scale:
            seg = seg * self.logit_scale.exp().clamp(max=100.0)
        if seg.dtype != upscaled.dtype:
            seg = seg.to(upscaled.dtype)

        # --- Upsample ×2 to recover the second PixelShuffle resolution ---
        seg = F.interpolate(seg, scale_factor=2, mode="bilinear", align_corners=False)

        # NaNs should be prevented by normalized dot-product + eps, but keep this
        # for training robustness. Skip at eval for a tiny speed win.
        if self.training:
            seg = torch.nan_to_num(seg, nan=0.0, posinf=0.0, neginf=0.0)
        if return_proto:
            # Return proto tensors at the pre-final-upsample resolution (H2, W2).
            # The segmentor can resize them to GT resolution as needed.
            return seg, seg_k, hyper_k
        return seg

    # ------------------------------------------------------------------
    def _aux_losses(self, hs: Tensor) -> dict:
        """
        Compute inter-class margin loss and (if Kmax > 1) diversity loss.
        hs: [B, C, transformer_dim]  — updated class tokens
        """
        losses: dict = {}
        B = hs.shape[0]

        hyper_flat = self.output_hypernetwork_mlps(hs.float())         # [B, C, hyper_dim*K] in fp32
        hyper_k    = hyper_flat.view(B, self.num_classes, self.Kmax, self.hyper_dim)

        # representative per class = mean over K
        hyper_mean = hyper_k.mean(dim=2)                               # [B, C, hyper_dim]

        if self.inter_loss_weight > 0:
            losses["inter_margin"] = (
                inter_class_margin_loss(hyper_mean, margin=self.inter_margin)
                * self.inter_loss_weight
            )

        if self.Kmax > 1 and self.diversity_loss_weight > 0:
            losses["diversity"] = (
                intra_diversity_loss(hyper_k) * self.diversity_loss_weight
            )

        return losses

    # ------------------------------------------------------------------
    def forward(
        self,
        image_embeddings: Tensor,
        image_pe: Tensor,
        image_feature: Tensor,
    ):
        """
        Returns:
            training, no aux  → (seg, aux_losses_dict)
            training, use_aux → (seg, aux_seg, aux_losses_dict)
            eval               → seg  (Tensor)
        """
        image_feature_w = self.feature_modulator(image_feature)
        dynamic_token, basic_token = self.token(image_feature_w)

        # Eval: inference() runs interactor internally. Skip the redundant first call.
        if not self.training:
            return self.inference(
                image_embeddings, image_pe, dynamic_token, return_proto=False
            )

        # Training: need hs for _aux_losses
        pos_src = image_pe.expand(image_embeddings.size(0), -1, -1, -1)
        if self.has_interactor:
            hs, _ = self.interactor(image_embeddings, pos_src, dynamic_token)
        else:
            hs = dynamic_token

        if self.return_proto_data:
            dynamic_output, seg_k, hyper_k = self.inference(
                image_embeddings, image_pe, dynamic_token, return_proto=True
            )
        else:
            dynamic_output = self.inference(
                image_embeddings, image_pe, dynamic_token, return_proto=False
            )

        # Training path
        aux_losses = self._aux_losses(hs)
        if self.return_proto_data:
            aux_losses["_seg_k"] = seg_k
            aux_losses["_hyper_k"] = hyper_k

        if self.use_aux:
            basic_output = self.inference(image_embeddings, image_pe, basic_token, return_proto=False)
            return dynamic_output, basic_output, aux_losses

        return dynamic_output, aux_losses


class DynamicDictionaryLearning(nn.Module):
    def __init__(
        self,
        token_length: int,
        num_classes: int,
        backbone_pretrained: bool = False,
        use_aux: bool = True,
        l: int = 3,
        embedding_dim: int = 256,
        has_aggregator: bool = True,
        has_interactor: bool = True,
        has_contrastive_loss: bool = False,
        froze_backbone: bool = False,
        backbone_pretrained_path: str = None,
        # --- MultiProtoDecoder knobs ---
        use_multi_proto: bool = False,
        Kmax: int = 2,
        hyper_dim: int = 64,
        inter_margin: float = 0.5,
        inter_loss_weight: float = 0.1,
        diversity_loss_weight: float = 0.05,
        # Optional: ask decoder to return proto tensors for extra regularizers
        return_proto_data: bool = False,
        use_logit_scale: bool = True,
        # --- CRISP-required backbone knobs ---
        backbone_v_dt_discretize: bool = True,
        backbone_attn_types: tuple = ('mamba2', 'mamba2', 'mamba2', 'mamba2'),
        backbone_force_dco: bool = True,
    ):
        super().__init__()
        expected_tokens = num_classes
        if token_length != expected_tokens:
            raise ValueError(f"token_length must equal num_classes ({expected_tokens})")

        if Backbone_VSSD is None:
            raise ImportError("Backbone_VSSD is unavailable. Ensure `crisp.models.mamba2` is importable.")

        at = tuple(backbone_attn_types)
        if len(at) != 4 or any(t != 'mamba2' for t in at):
            raise ValueError(
                f"CRISP backbone requires all 4 stages to use mamba2, got attn_types={at}."
            )

        if backbone_force_dco:
            import os
            os.environ["DEBUG_DISABLE_DCO"] = "0"

        self.backbone = Backbone_VSSD(
            out_indices=(0, 1, 2, 3),
            pretrained=None,
            img_size=512,
            embed_dim=64,
            depths=[2, 4, 8, 4],
            num_heads=[2, 4, 8, 16],
            drop_path_rate=0.2,
            patch_size=4,
            mlp_ratio=4,
            rms_norm=True,
            fused_add_norm=True,
            final_pool_type='none',
            if_abs_pos_embed=False,
            if_rope=False,
            if_rope_residual=False,
            bimamba_type="v2",
            if_cls_token=False,
            use_middle_cls_token=False,
            return_all_tokens=True,
            postnorm_with_gn=True,
            attn_types=list(backbone_attn_types),
            depths_for_cross_attention=[[0, 2], [0, 2], [0, 2, 4, 6], [0, 2]],
            v_dt_discretize=bool(backbone_v_dt_discretize),
        )
        if backbone_pretrained_path:
            try:
                load_kwargs = {"map_location": "cpu"}
                try:
                    if "weights_only" in inspect.signature(torch.load).parameters:
                        load_kwargs["weights_only"] = False
                except Exception:
                    pass

                # safe_globals exists only in PyTorch ≥ 2.5; fall back to plain load on older builds
                _do_load = lambda: torch.load(backbone_pretrained_path, **load_kwargs)
                if hasattr(torch.serialization, "safe_globals"):
                    from mmengine.logging.history_buffer import HistoryBuffer
                    with torch.serialization.safe_globals([HistoryBuffer, type(None)]):
                        ckpt = _do_load()
                else:
                    ckpt = _do_load()

                if isinstance(ckpt, dict) and "state_dict" in ckpt:
                    state_dict = ckpt["state_dict"]
                elif isinstance(ckpt, dict) and "model" in ckpt:
                    state_dict = ckpt["model"]
                else:
                    state_dict = ckpt

                if not isinstance(state_dict, dict):
                    raise TypeError(f"Unexpected checkpoint format: {type(state_dict)}")

                revised = {}
                for k, v in state_dict.items():
                    # Support multiple checkpoint layouts from prior training code.
                    if k.startswith("module."):
                        k = k[len("module.") :]
                    if k.startswith("net.backbone."):
                        k = k[len("net.backbone.") :]
                    elif k.startswith("backbone."):
                        k = k[len("backbone.") :]
                    else:
                        continue  # skip non-backbone keys
                    revised[k] = v

                missing, unexpected = self.backbone.load_state_dict(revised, strict=False)
                print(
                    f"[VSSD Backbone] Loaded from {backbone_pretrained_path} "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})"
                )
            except Exception as e:
                print(f"Warning: Failed to load VSSD backbone weights: {e}")

        self.multi_scale_features = []
        hidden_sizes = [64, 128, 256, 512]
        self.linear_c = nn.ModuleList(
            [FeatureMLP(input_dim=hidden_sizes[i], output_dim=embedding_dim) for i in range(4)]
        )
        self.has_aggregator = has_aggregator
        self.aggregator = nn.Conv2d(
            in_channels=embedding_dim * 4,
            out_channels=embedding_dim,
            kernel_size=1,
            bias=False,
        )
        self.pe_layer = PositionEmbeddingRandom(embedding_dim // 2)
        _interactor = Interactor(l=l, embedding_dim=embedding_dim, mlp_dim=2048, num_heads=8)
        _common_kwargs = dict(
            token_length=token_length,
            transformer_dim=embedding_dim,
            interactor=_interactor,
            use_aux=use_aux,
            num_classes=num_classes,
            hidden_sizes=hidden_sizes,
            has_interactor=has_interactor,
        )
        if use_multi_proto:
            self.decoder = MultiProtoDecoder(
                **_common_kwargs,
                Kmax=int(Kmax),
                hyper_dim=int(hyper_dim),
                inter_margin=float(inter_margin),
                inter_loss_weight=float(inter_loss_weight),
                diversity_loss_weight=float(diversity_loss_weight),
                return_proto_data=bool(return_proto_data),
                use_logit_scale=bool(use_logit_scale),
            )
        else:
            self.decoder = Decoder(
                **_common_kwargs,
                has_contrastive_loss=has_contrastive_loss,
            )

        if froze_backbone:
            self.backbone.requires_grad_(False)
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def forward(self, x: Tensor):
        self.multi_scale_features.clear()

        features_list = self.backbone(x)
        self.multi_scale_features = list(features_list)

        batch_size = self.multi_scale_features[-1].shape[0]
        target_size = self.multi_scale_features[0].size()[2:]
        all_hidden_states = []
        for encoder_hidden_state, mlp in zip(self.multi_scale_features, self.linear_c):
            height, width = encoder_hidden_state.shape[2], encoder_hidden_state.shape[3]
            encoder_hidden_state = mlp(encoder_hidden_state)
            encoder_hidden_state = encoder_hidden_state.permute(0, 2, 1).reshape(batch_size, -1, height, width)
            encoder_hidden_state = F.interpolate(
                encoder_hidden_state,
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )
            all_hidden_states.append(encoder_hidden_state)

        fused_states = self.aggregator(torch.cat(all_hidden_states[::-1], dim=1)) if self.has_aggregator else all_hidden_states[-1]
        image_pe = self.pe_layer((fused_states.shape[2], fused_states.shape[3])).unsqueeze(0)
        return self.decoder(
            image_embeddings=fused_states,
            image_pe=image_pe,
            image_feature=self.multi_scale_features[-1],
        )
