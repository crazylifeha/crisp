"""mmseg-compatible CRISP wrapper."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmengine.structures import PixelData
from mmseg.registry import MODELS
from mmseg.structures import SegDataSample
from mmseg.utils import SampleList
from mmseg.models.segmentors.base import BaseSegmentor
from mmseg.models.utils import resize

try:
    from .crisp_model import DynamicDictionaryLearning
    from .gaussian_smooth import gaussian_smooth_logits
except ImportError:
    from crisp.models.crisp_model import DynamicDictionaryLearning
    from crisp.models.gaussian_smooth import gaussian_smooth_logits

@MODELS.register_module(force=True)
class CRISPSegmentor(BaseSegmentor):
    """mmseg-compatible segmentor for the released CRISP model."""

    def __init__(
        self,
        num_classes: int = 5,
        token_length: int = 5,
        backbone_pretrained: bool = False,
        backbone_pretrained_path: str = None,
        use_aux: bool = True,
        loss_decode: Sequence[dict] | dict | None = None,
        loss_aux: Sequence[dict] | dict | None = None,
        loss_contrastive_weight: float = 0.0,
        loss_all_proto_weight: float = 0.0,
        ignore_index: int = 255,
        align_corners: bool = False,
        # --- Optional DM2S-style prototype regularizers (off by default) ---
        loss_proto_mi_weight: float = 0.0,
        loss_proto_orth_weight: float = 0.0,
        proto_mi_tau: float = 1.0,
        data_preprocessor=None,
        init_cfg=None,
        froze_backbone: bool = False,
        # --- MultiProtoDecoder knobs ---
        use_multi_proto: bool = False,
        Kmax: int = 2,
        hyper_dim: int = 64,
        inter_margin: float = 0.5,
        inter_loss_weight: float = 0.1,
        diversity_loss_weight: float = 0.05,
        use_logit_scale: bool = True,
        # --- Gaussian window smoothing (inference only) ---
        gaussian_smooth_sigma: float = 0.0,
        # --- Optional: torch.compile for faster inference (PyTorch 2.0+) ---
        use_torch_compile: bool = False,
        # --- CRISP-required backbone knobs ---
        backbone_v_dt_discretize: bool = True,
        backbone_attn_types: Sequence[str] = None,  # None -> all 'mamba2'
        backbone_force_dco: bool = True,  # force DCO on, ignoring DEBUG_DISABLE_DCO
        pretrained=None,  # injected by mmseg init_model, ignored
        train_cfg=None,  # injected by mmseg init_model, ignored
        test_cfg=None,  # injected by mmseg test/eval
    ):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.num_classes = int(num_classes)
        self.align_corners = bool(align_corners)
        self.gaussian_smooth_sigma = float(gaussian_smooth_sigma)
        self.ignore_index = int(ignore_index)
        self.test_cfg = test_cfg or dict(mode='whole')
        self.loss_all_proto_weight = float(loss_all_proto_weight)
        self.loss_proto_mi_weight = float(loss_proto_mi_weight)
        self.loss_proto_orth_weight = float(loss_proto_orth_weight)
        self.proto_mi_tau = float(proto_mi_tau)

        attn_types = tuple(backbone_attn_types) if backbone_attn_types else ('mamba2', 'mamba2', 'mamba2', 'mamba2')
        self.net = DynamicDictionaryLearning(
            token_length=int(token_length),
            num_classes=int(num_classes),
            backbone_pretrained=bool(backbone_pretrained),
            backbone_pretrained_path=backbone_pretrained_path,
            use_aux=bool(use_aux),
            has_contrastive_loss=bool(loss_contrastive_weight > 0),
            froze_backbone=bool(froze_backbone),
            use_multi_proto=bool(use_multi_proto),
            Kmax=int(Kmax),
            hyper_dim=int(hyper_dim),
            inter_margin=float(inter_margin),
            inter_loss_weight=float(inter_loss_weight),
            diversity_loss_weight=float(diversity_loss_weight),
            return_proto_data=bool(
                float(loss_all_proto_weight) > 0.0
                or float(loss_proto_mi_weight) > 0.0
                or float(loss_proto_orth_weight) > 0.0
            ),
            backbone_v_dt_discretize=bool(backbone_v_dt_discretize),
            backbone_attn_types=attn_types,
            backbone_force_dco=bool(backbone_force_dco),
            use_logit_scale=bool(use_logit_scale),
        )
        self.loss_contrastive_weight = float(loss_contrastive_weight)

        if use_torch_compile and hasattr(torch, "compile"):
            try:
                self.net = torch.compile(self.net, mode="reduce-overhead")
            except Exception:
                pass

        self._loss_decode_cfg = loss_decode
        self._loss_aux_cfg = loss_aux

    def init_weights(self):
        super().init_weights()

        if not hasattr(self, 'loss_decode'):
            ld = self._loss_decode_cfg
            la = self._loss_aux_cfg
            if ld is None:
                ld = dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=1.0)
            if la is None:
                la = dict(type="CrossEntropyLoss", use_sigmoid=False, loss_weight=0.0)
            self.loss_decode = self._build_losses(ld)
            self.loss_aux = self._build_losses(la)

    @property
    def out_channels(self) -> int:
        """For mmseg's SegTTAModel compatibility (number of classes)."""
        return int(self.num_classes)

    def _build_losses(self, cfg_or_list):
        if cfg_or_list is None:
            return nn.ModuleList()
        if isinstance(cfg_or_list, dict):
            cfg_or_list = [cfg_or_list]
        losses = []
        for cfg in cfg_or_list:
            losses.append(MODELS.build(cfg))
        return nn.ModuleList(losses)

    def extract_feat(self, inputs: Tensor):
        # CRISP is end-to-end; features are internal.
        return None

    def encode_decode(self, inputs: Tensor, batch_data_samples: SampleList):
        return self._forward(inputs, batch_data_samples)

    def whole_inference(self, inputs: Tensor, batch_img_metas: List[dict]) -> Tensor:
        return self.encode_decode(inputs, batch_img_metas)

    def slide_inference(self, inputs: Tensor, batch_img_metas: List[dict]) -> Tensor:
        h_stride, w_stride = self.test_cfg['stride']
        h_crop, w_crop = self.test_cfg['crop_size']
        batch_size, _, h_img, w_img = inputs.size()
        out_channels = self.out_channels
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = inputs.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = inputs.new_zeros((batch_size, 1, h_img, w_img))

        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = inputs[:, :, y1:y2, x1:x2]
                crop_metas = [dict(meta, img_shape=crop_img.shape[2:]) for meta in batch_img_metas]
                crop_seg_logit = self.encode_decode(crop_img, crop_metas)
                preds += F.pad(
                    crop_seg_logit,
                    (int(x1), int(preds.shape[3] - x2), int(y1), int(preds.shape[2] - y2)),
                )
                count_mat[:, :, y1:y2, x1:x2] += 1

        assert (count_mat == 0).sum() == 0
        return preds / count_mat

    def inference(self, inputs: Tensor, batch_img_metas: List[dict]) -> Tensor:
        mode = self.test_cfg.get('mode', 'whole')
        assert mode in ['slide', 'whole']
        if mode == 'slide':
            return self.slide_inference(inputs, batch_img_metas)
        return self.whole_inference(inputs, batch_img_metas)

    def _forward(self, inputs: Tensor, data_samples: Optional[SampleList] = None) -> Tensor:
        out = self.net(inputs.float())
        if isinstance(out, (tuple, list)):
            # training may return (main, aux, ...) or (main, contrastive) or (main, aux, aux_losses_dict)
            main = out[0]
        else:
            main = out
        return main

    def loss(self, inputs: Tensor, data_samples: SampleList) -> dict:
        gt = torch.stack([ds.gt_sem_seg.data.squeeze(0) for ds in data_samples], dim=0).long()  # (B,H,W)
        out = self.net(inputs.float())

        losses = {}

        main_logits = out[0] if isinstance(out, (tuple, list)) else out
        aux_logits = None
        if isinstance(out, (tuple, list)):
            scalars = []
            class_logits = []
            proto_aux_losses: dict = {}
            proto_internal: dict = {}
            for item in out:
                if isinstance(item, dict):
                    # MultiProtoDecoder aux_losses dict: {"inter_margin": ..., "diversity": ...}
                    for k, v in item.items():
                        if isinstance(k, str) and k.startswith("_"):
                            proto_internal[k] = v
                        else:
                            proto_aux_losses[k] = v
                elif isinstance(item, torch.Tensor):
                    if item.dim() == 0:
                        scalars.append(item)
                    elif item.dim() == 4 and item.shape[1] == self.num_classes:
                        class_logits.append(item)
            if class_logits:
                main_logits = class_logits[0]
            if len(class_logits) > 1:
                aux_logits = class_logits[1]

            # Multi-proto auxiliary losses (inter_margin, diversity)
            for k, v in proto_aux_losses.items():
                losses[f"proto.{k}"] = v

            scalar_idx = 0
            if self.loss_contrastive_weight > 0 and scalar_idx < len(scalars):
                losses["loss_contrastive"] = scalars[scalar_idx] * self.loss_contrastive_weight
                scalar_idx += 1

            # Optional: DM2S-style regularizers
            seg_k = proto_internal.get("_seg_k", None)
            hyper_k = proto_internal.get("_hyper_k", None)

            # Per-prototype CE (prevents dead prototypes). Uses seg_k logits [B,C,K,H,W].
            if (
                isinstance(seg_k, torch.Tensor)
                and seg_k.dim() == 5
                and float(self.loss_all_proto_weight) > 0.0
                and seg_k.shape[2] > 1
            ):
                B0, C0, K0, H0, W0 = seg_k.shape
                if (H0, W0) != (gt.shape[-2], gt.shape[-1]):
                    seg_k_rs = F.interpolate(
                        seg_k.reshape(B0, C0 * K0, H0, W0),
                        size=gt.shape[-2:],
                        mode="bilinear",
                        align_corners=self.align_corners,
                    ).reshape(B0, C0, K0, gt.shape[-2], gt.shape[-1])
                else:
                    seg_k_rs = seg_k
                proto_loss_sum = seg_k_rs.new_tensor(0.0)
                for k in range(int(K0)):
                    for loss_fn in self.loss_decode:
                        proto_loss_sum = proto_loss_sum + loss_fn(
                            seg_k_rs[:, :, k, :, :].float(), gt, ignore_index=self.ignore_index
                        )
                losses["decode.loss_all_proto"] = float(self.loss_all_proto_weight) * proto_loss_sum / float(K0)

            # Soft intra-class orthogonality on hypervectors: hyper_k [B, C, K, D]
            if (
                isinstance(hyper_k, torch.Tensor)
                and hyper_k.dim() == 4
                and float(self.loss_proto_orth_weight) > 0.0
                and hyper_k.shape[2] > 1
            ):
                B0, C0, K0, D0 = hyper_k.shape
                h = F.normalize(hyper_k.float(), dim=-1, eps=1e-6)
                gram = torch.einsum("bckd,bcjd->bckj", h, h)  # [B, C, K, K]
                eye = torch.eye(K0, device=gram.device, dtype=gram.dtype).view(1, 1, K0, K0)
                losses["decode.loss_proto_orth"] = float(self.loss_proto_orth_weight) * ((gram - eye) ** 2).mean()

            # Mutual information / balanced prototype usage on GT pixels using seg_k [B, C, K, H, W]
            if (
                isinstance(seg_k, torch.Tensor)
                and seg_k.dim() == 5
                and float(self.loss_proto_mi_weight) > 0.0
                and seg_k.shape[2] > 1
            ):
                B0, C0, K0, H0, W0 = seg_k.shape
                # Resize once to GT resolution
                if (H0, W0) != (gt.shape[-2], gt.shape[-1]):
                    seg_k_rs = F.interpolate(
                        seg_k.reshape(B0, C0 * K0, H0, W0),
                        size=gt.shape[-2:],
                        mode="bilinear",
                        align_corners=self.align_corners,
                    ).reshape(B0, C0, K0, gt.shape[-2], gt.shape[-1])
                else:
                    seg_k_rs = seg_k

                tau = max(float(self.proto_mi_tau), 1e-6)
                valid = gt != self.ignore_index
                eps = 1e-8
                mi_terms = []
                for cls in range(int(C0)):
                    mask = valid & (gt == cls)
                    if not bool(mask.any()):
                        continue
                    logits_k = seg_k_rs[:, cls].permute(0, 2, 3, 1)[mask]  # [P, K]
                    p = torch.softmax(logits_k.float() / tau, dim=-1)       # [P, K]
                    mean_p = p.mean(dim=0)                                  # [K]
                    # KL(mean_p || uniform) = sum mean_p * log(mean_p * K)
                    mi_c = (mean_p * (mean_p.clamp_min(eps).log() + math.log(float(K0)))).sum()
                    mi_terms.append(mi_c)
                if mi_terms:
                    losses["decode.loss_proto_mi"] = float(self.loss_proto_mi_weight) * torch.stack(mi_terms).mean()

        # Early stop on non-finite values to help diagnose divergence sources.
        if not torch.isfinite(main_logits).all():
            bad = (~torch.isfinite(main_logits)).sum().item()
            raise FloatingPointError(f"CRISP main_logits has non-finite values: {bad}/{main_logits.numel()}")
        if aux_logits is not None and (not torch.isfinite(aux_logits).all()):
            bad = (~torch.isfinite(aux_logits)).sum().item()
            raise FloatingPointError(f"CRISP aux_logits has non-finite values: {bad}/{aux_logits.numel()}")

        # resize logits to gt size if needed
        if main_logits.shape[-2:] != gt.shape[-2:]:
            main_logits = F.interpolate(main_logits, size=gt.shape[-2:], mode="bilinear", align_corners=self.align_corners)
        if aux_logits is not None and aux_logits.shape[-2:] != gt.shape[-2:]:
            aux_logits = F.interpolate(aux_logits, size=gt.shape[-2:], mode="bilinear", align_corners=self.align_corners)

        with torch.no_grad():
            pred_main = main_logits.argmax(dim=1)
            valid_mask = (gt != self.ignore_index)
            if valid_mask.any():
                correct = (pred_main == gt) & valid_mask
                acc_seg = 100.0 * correct.sum().float() / valid_mask.sum().float()
                losses['decode.acc_seg'] = acc_seg
        for i, loss_fn in enumerate(self.loss_decode):
            # NOTE: mmseg CrossEntropyLoss takes ignore_index in forward(), not __init__.
            loss_val = loss_fn(main_logits, gt, ignore_index=self.ignore_index)
            key = f"decode.loss_ce{i}" if len(self.loss_decode) > 1 else "decode.loss_ce"
            losses[key] = losses.get(key, 0) + loss_val

        if aux_logits is not None:
            with torch.no_grad():
                pred_aux = aux_logits.argmax(dim=1)
                if valid_mask.any():
                    correct_aux = (pred_aux == gt) & valid_mask
                    acc_seg_aux = 100.0 * correct_aux.sum().float() / valid_mask.sum().float()
                    losses['aux.acc_seg'] = acc_seg_aux

            for i, loss_fn in enumerate(self.loss_aux):
                loss_val = loss_fn(aux_logits, gt, ignore_index=self.ignore_index)
                key = f"aux.loss_ce{i}" if len(self.loss_aux) > 1 else "aux.loss_ce"
                losses[key] = losses.get(key, 0) + loss_val

        return losses

    def predict(self, inputs: Tensor, data_samples: Optional[SampleList] = None) -> SampleList:
        if data_samples is None:
            seg_logits = self._forward(inputs, data_samples)
        else:
            batch_img_metas = [data_sample.metainfo for data_sample in data_samples]
            seg_logits = self.inference(inputs, batch_img_metas)
        return self.postprocess_result(seg_logits, data_samples)

    def postprocess_result(self, seg_logits: Tensor, data_samples: Optional[List[SegDataSample]] = None) -> SampleList:
        """Postprocess with optional Gaussian window smoothing before argmax."""
        batch_size, C, H, W = seg_logits.shape

        if data_samples is None:
            data_samples = [SegDataSample() for _ in range(batch_size)]
            only_prediction = True
        else:
            only_prediction = False

        for i in range(batch_size):
            if not only_prediction:
                img_meta = data_samples[i].metainfo
                if "img_padding_size" not in img_meta:
                    padding_size = img_meta.get("padding_size", [0] * 4)
                else:
                    padding_size = img_meta["img_padding_size"]
                padding_left, padding_right, padding_top, padding_bottom = padding_size
                i_seg_logits = seg_logits[
                    i : i + 1,
                    :,
                    padding_top : H - padding_bottom,
                    padding_left : W - padding_right,
                ]

                flip = img_meta.get("flip", None)
                if flip:
                    flip_direction = img_meta.get("flip_direction", None)
                    assert flip_direction in ["horizontal", "vertical"]
                    if flip_direction == "horizontal":
                        i_seg_logits = i_seg_logits.flip(dims=(3,))
                    else:
                        i_seg_logits = i_seg_logits.flip(dims=(2,))

                i_seg_logits = resize(
                    i_seg_logits,
                    size=img_meta["ori_shape"],
                    mode="bilinear",
                    align_corners=self.align_corners,
                    warning=False,
                ).squeeze(0)
            else:
                i_seg_logits = seg_logits[i]

            # Gaussian window smoothing (inference only)
            if self.gaussian_smooth_sigma > 0 and C > 1:
                i_seg_probs = gaussian_smooth_logits(
                    i_seg_logits.unsqueeze(0),
                    sigma=self.gaussian_smooth_sigma,
                ).squeeze(0)
                i_seg_pred = i_seg_probs.argmax(dim=0, keepdim=True)
                # seg_logits keeps original for compatibility; pred uses smoothed
            elif C > 1:
                i_seg_pred = i_seg_logits.argmax(dim=0, keepdim=True)
            else:
                i_seg_logits = i_seg_logits.sigmoid()
                thresh = getattr(self, "decode_head", None)
                thresh = getattr(thresh, "threshold", 0.5) if thresh else 0.5
                i_seg_pred = (i_seg_logits > thresh).to(i_seg_logits)

            data_samples[i].set_data({
                "seg_logits": PixelData(**{"data": i_seg_logits}),
                "pred_sem_seg": PixelData(**{"data": i_seg_pred}),
            })

        return data_samples
