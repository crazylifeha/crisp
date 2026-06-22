from __future__ import annotations

import random

import cv2
import numpy as np
from mmcv.transforms import BaseTransform
from mmseg.registry import TRANSFORMS


@TRANSFORMS.register_module()
class RandomScaleFixed(BaseTransform):
    """Random scale from a fixed list of scales."""

    def __init__(self, scale_list=None, keep_ratio: bool = True):
        self.scale_list = scale_list or [0.5, 0.75, 1.0, 1.25, 1.5]
        self.keep_ratio = bool(keep_ratio)

    def transform(self, results: dict) -> dict:
        scale_factor = random.choice(self.scale_list)
        if scale_factor == 1.0:
            return results

        img = results["img"]
        h, w = img.shape[:2]
        new_h = max(1, int(h * scale_factor))
        new_w = max(1, int(w * scale_factor))

        results["img"] = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        for key in results.get("seg_fields", []):
            results[key] = cv2.resize(results[key], (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        results["img_shape"] = results["img"].shape[:2]
        return results

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(scale_list={self.scale_list}, keep_ratio={self.keep_ratio})"


@TRANSFORMS.register_module()
class SmartCrop(BaseTransform):
    """Random crop with a simple class-balance constraint."""

    def __init__(
        self,
        crop_size=(512, 512),
        max_ratio: float = 0.5,
        max_tries: int = 10,
        ignore_index: int = 255,
    ):
        self.crop_size = crop_size if isinstance(crop_size, tuple) else (crop_size, crop_size)
        self.max_ratio = float(max_ratio)
        self.max_tries = int(max_tries)
        self.ignore_index = int(ignore_index)

    def transform(self, results: dict) -> dict:
        img = results["img"]
        h, w = img.shape[:2]
        crop_h, crop_w = self.crop_size

        if h < crop_h or w < crop_w:
            crop_h = min(crop_h, h)
            crop_w = min(crop_w, w)

        seg_fields = results.get("seg_fields", [])
        if not seg_fields:
            return self._simple_random_crop(results, h, w, crop_h, crop_w)

        seg_key = seg_fields[0]
        seg = results[seg_key]

        for _ in range(self.max_tries):
            y1 = 0 if h == crop_h else random.randint(0, max(0, h - crop_h))
            x1 = 0 if w == crop_w else random.randint(0, max(0, w - crop_w))
            y2 = y1 + crop_h
            x2 = x1 + crop_w

            seg_crop = seg[y1:y2, x1:x2]
            if self._is_balanced(seg_crop):
                results["img"] = img[y1:y2, x1:x2]
                for key in seg_fields:
                    results[key] = results[key][y1:y2, x1:x2]
                results["img_shape"] = (crop_h, crop_w)
                return results

        return self._simple_random_crop(results, h, w, crop_h, crop_w)

    def _is_balanced(self, seg_crop: np.ndarray) -> bool:
        labels, counts = np.unique(seg_crop, return_counts=True)
        valid = labels != self.ignore_index
        counts = counts[valid]

        if len(counts) <= 1:
            return False

        total = int(counts.sum())
        if total == 0:
            return False

        return float(counts.max()) / float(total) < self.max_ratio

    def _simple_random_crop(self, results: dict, h: int, w: int, crop_h: int, crop_w: int) -> dict:
        y1 = 0 if h == crop_h else random.randint(0, max(0, h - crop_h))
        x1 = 0 if w == crop_w else random.randint(0, max(0, w - crop_w))
        y2 = y1 + crop_h
        x2 = x1 + crop_w

        results["img"] = results["img"][y1:y2, x1:x2]
        for key in results.get("seg_fields", []):
            results[key] = results[key][y1:y2, x1:x2]
        results["img_shape"] = (crop_h, crop_w)
        return results

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(crop_size={self.crop_size}, max_ratio={self.max_ratio}, "
            f"max_tries={self.max_tries}, ignore_index={self.ignore_index})"
        )


@TRANSFORMS.register_module()
class RandomRotate90(BaseTransform):
    """Randomly rotate by 0/90/180/270 degrees (k*90) with a given probability."""

    def __init__(self, prob: float = 0.25) -> None:
        self.prob = float(prob)
        assert 0.0 <= self.prob <= 1.0

    def transform(self, results: dict) -> dict:
        if random.random() >= self.prob:
            return results

        k = int(np.random.randint(0, 4))
        if k == 0:
            return results

        results["img"] = np.ascontiguousarray(np.rot90(results["img"], k))
        for key in results.get("seg_fields", []):
            results[key] = np.ascontiguousarray(np.rot90(results[key], k))

        results["img_shape"] = results["img"].shape[:2]
        return results

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(prob={self.prob})"


@TRANSFORMS.register_module()
class RemapLabels(BaseTransform):
    """Remap specific label values in ``gt_seg_map`` according to a dict.

    Example: ``dict(type="RemapLabels", remap_dict={5: 255})`` maps label 5 to
    the ignore index.
    """

    def __init__(self, remap_dict):
        self.remap_dict = {int(k): int(v) for k, v in remap_dict.items()}

    def transform(self, results: dict) -> dict:
        seg_map = results.get("gt_seg_map", None)
        if seg_map is None:
            return results
        seg_map = np.asarray(seg_map, dtype=np.uint8)
        for old_label, new_label in self.remap_dict.items():
            seg_map[seg_map == old_label] = new_label
        results["gt_seg_map"] = seg_map
        return results

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(remap_dict={self.remap_dict})"
