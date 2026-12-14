from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
from efficientnet_pytorch import EfficientNet
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torch
import torch.nn as nn

from .base import (
    BaseModule4Detector,
    CropSpec,
    compute_suspicion_level,
    resolve_torch_device,
)
from .weight_store import get_cache_dir


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    """Safely read an image from disk with Unicode path support."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size > 0:
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    try:
        with Image.open(path) as pil_img:
            return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _imwrite_unicode(path: Path, image_bgr: np.ndarray) -> bool:
    """Safely write a lossless PNG image with Unicode path support."""
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        return False
    encoded.tofile(str(path))
    return True


def _crop_unrotated_raw_bbox(
    frame_bgr: np.ndarray,
    bbox: List[float],
    output_size: Tuple[int, int] = (380, 380),
    bbox_margin: float = 1.3,
) -> Tuple[np.ndarray, float]:
    """
    Fallback single-pass unrotated 1.3x raw bbox crop (with BORDER_REPLICATE)
    used only when Module 2 did not pre-export `sbi_raw_bbox_380`.
    """
    out_w, out_h = int(output_size[0]), int(output_size[1])
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1, 1.0) * float(bbox_margin)
    x_off = cx - 0.5 * side
    y_off = cy - 0.5 * side
    sx = out_w / side
    sy = out_h / side

    matrix = np.array(
        [[sx, 0.0, -x_off * sx], [0.0, sy, -y_off * sy]],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(
        frame_bgr,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    h, w = frame_bgr.shape[:2]
    src_mask = np.full((h, w), 255, dtype=np.uint8)
    warped_mask = cv2.warpAffine(
        src_mask,
        matrix,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    padded_ratio = round(float(np.mean(warped_mask == 0)), 4)
    return warped, padded_ratio


class SBINet(nn.Module):
    """
    Official Self-Blended Images (CVPR 2022) EfficientNet-B4 binary classifier.
    - Accepts RGB tensors in [0.0, 1.0] of shape [B, 3, 380, 380] (no ImageNet mean/std shift).
    - Outputs [B, 2] logits where index 0 = REAL and index 1 = FAKE (face-swap / blended).
    - Uses non-memory-efficient Swish + dedicated `cam_target` Identity hook on the final
      [B, 1792, 12, 12] spatial feature map so Grad-CAM backward hooks never collide.
    """

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.net = EfficientNet.from_name("efficientnet-b4", num_classes=num_classes)
        self.net.set_swish(memory_efficient=False)
        self.cam_target = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cam_target(self.net.extract_features(x))
        pooled = self.net._avg_pooling(feat)
        pooled = pooled.flatten(start_dim=1)
        pooled = self.net._dropout(pooled)
        return self.net._fc(pooled)


def _extract_sbi_state_dict(raw_ckpt: Any) -> Dict[str, torch.Tensor]:
    """Normalize official `FFraw.tar` / `FFc23.tar` or custom EfficientNet-B4 checkpoints."""
    if isinstance(raw_ckpt, dict):
        for key in ("model", "state_dict", "net", "model_state_dict"):
            if key in raw_ckpt and isinstance(raw_ckpt[key], dict):
                raw_ckpt = raw_ckpt[key]
                break

    if not isinstance(raw_ckpt, dict):
        raise ValueError("Unsupported SBI checkpoint format: expected a state_dict dictionary.")

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in raw_ckpt.items():
        if not isinstance(v, torch.Tensor):
            continue
        new_k = k[7:] if k.startswith("module.") else k
        if new_k.startswith(("cel.", "optimizer.", "loss_func.")):
            continue
        if not new_k.startswith("net."):
            new_k = f"net.{new_k}"
        cleaned[new_k] = v
    return cleaned


def _compute_seam_focus_ratio(cam_2d: np.ndarray) -> float:
    """
    Compare Grad-CAM activation along the facial blending perimeter ring
    (jawline/cheeks/forehead zone in a 1.3x bbox crop) vs. the inner facial core.
    """
    h, w = cam_2d.shape[:2]
    if h < 8 or w < 8:
        return 1.0
    yy, xx = np.ogrid[:h, :w]
    cy, cx = 0.52 * h, 0.50 * w
    ry = (yy - cy) / max(0.5 * h, 1.0)
    rx = (xx - cx) / max(0.5 * w, 1.0)
    r = np.sqrt(rx * rx + ry * ry)

    core_mask = r < 0.42
    seam_ring_mask = (r >= 0.42) & (r <= 0.82)
    core_mean = float(np.mean(cam_2d[core_mask])) if np.any(core_mask) else 0.0
    seam_mean = float(np.mean(cam_2d[seam_ring_mask])) if np.any(seam_ring_mask) else 0.0
    return round(seam_mean / max(core_mean, 1e-4), 4)


class SBIDetector(BaseModule4Detector):
    """
    Module 4 Plugin: Self-Blended Images — SBIDetector (EfficientNet-B4, CVPR 2022)
    - Uses unrotated 1.3x raw bounding-box crops at 380x380 (`BORDER_REPLICATE`) to
      preserve natural blending seams along the cheeks, jawline, and forehead without
      interpolation or landmark-rotation distortion.
    - Specializes in face-swap and facial reenactment blending artifacts with low
      false-positive rates on real faces.
    """

    detector_id: str = "sbi"
    display_name: str = "SBI EfficientNet-B4 (CVPR 2022)"
    paradigm: str = "Face-Swap Blending Seam Forensics"
    input_size: int = 380
    input_source: str = "raw_bbox"
    requires_face: bool = True
    crop_spec: Optional[CropSpec] = CropSpec(
        spec_id="sbi_raw_bbox_380",
        crop_mode="raw_bbox",
        output_size=(380, 380),
        bbox_margin=1.3,
        border_mode="replicate",
    )

    _MANUAL_FILENAMES: Tuple[str, ...] = ("sbi_ffraw.tar", "FFraw.tar", "FFc23.tar", "sbi_ffc23.tar")

    def __init__(self, weights_path: Optional[str] = None) -> None:
        super().__init__(weights_path=weights_path)
        self.model: Optional[SBINet] = None
        self.loaded_weights_path: Optional[str] = None

    def _find_manual_alias_weights(self) -> Optional[str]:
        cache_root = Path(get_cache_dir())
        fallback_root = Path("weights/module_4")
        for root in (cache_root, fallback_root):
            for fname in self._MANUAL_FILENAMES:
                cand = root / fname
                if cand.exists() and cand.stat().st_size > 0:
                    return str(cand.resolve())
        return None

    def has_local_weights(self) -> bool:
        if super().has_local_weights():
            return True
        return self._find_manual_alias_weights() is not None

    def resolve_weights_path(self, auto_download: bool = True) -> str:
        if not self.custom_weights_path and not super().has_local_weights():
            alias_hit = self._find_manual_alias_weights()
            if alias_hit:
                return alias_hit
        return super().resolve_weights_path(auto_download=auto_download)

    def load(self, device: str = "auto", auto_download: bool = True) -> None:
        if self._is_loaded and self.model is not None:
            return

        ckpt_path = self.resolve_weights_path(auto_download=auto_download)
        self.device = resolve_torch_device(device)

        try:
            raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        state_dict = _extract_sbi_state_dict(raw_ckpt)
        model = SBINet(num_classes=2)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"SBI checkpoint architecture mismatch at '{ckpt_path}'. "
                f"Missing keys: {missing[:6]} | Unexpected keys: {unexpected[:6]}"
            )

        model.requires_grad_(False)
        model.to(self.device)
        model.eval()

        self.model = model
        self.loaded_weights_path = str(Path(ckpt_path).resolve())
        self._is_loaded = True

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        super().unload()

    def _preprocess_crop(self, image_path: str) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Load 380x380 unrotated face crop as RGB and scale to [0.0, 1.0] float32
        matching official `mapooon/SelfBlendedImages` inference (`img.float() / 255`).
        """
        img_bgr = _imread_unicode(Path(image_path))
        if img_bgr is None:
            raise ValueError(f"Unable to read face crop image: {image_path}")

        rgb_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if rgb_u8.shape[0] != self.input_size or rgb_u8.shape[1] != self.input_size:
            rgb_u8 = cv2.resize(
                rgb_u8,
                (self.input_size, self.input_size),
                interpolation=cv2.INTER_CUBIC,
            )

        rgb_01 = rgb_u8.astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb_01).permute(2, 0, 1).contiguous()
        return tensor, rgb_01

    def _resolve_or_extract_sbi_crop(
        self,
        frame_path: str,
        frame_stem: str,
        f_info: Dict[str, Any],
        fallback_crops_dir: Path,
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        """
        Prefer Module 2's pre-exported `sbi_raw_bbox_380` crop; if absent (e.g. standalone
        invocation on a legacy manifest), extract the exact unrotated 1.3x 380x380 crop
        directly from `frame_path` to avoid feeding landmark-rotated aligned crops.
        """
        spec = self.get_crop_spec()
        if spec:
            crop_entry = (f_info.get("model_crops") or {}).get(spec["spec_id"])
            if crop_entry and crop_entry.get("path") and Path(crop_entry["path"]).exists():
                return str(Path(crop_entry["path"]).resolve()), self.get_face_crop_meta(f_info)

        bbox = f_info.get("bbox")
        if frame_path and Path(frame_path).exists() and isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            raw_bgr = _imread_unicode(Path(frame_path))
            if raw_bgr is not None:
                crop_bgr, pad_ratio = _crop_unrotated_raw_bbox(
                    frame_bgr=raw_bgr,
                    bbox=list(bbox[:4]),
                    output_size=(self.input_size, self.input_size),
                    bbox_margin=1.3,
                )
                face_idx = int(f_info.get("face_index", 0))
                fb_path = fallback_crops_dir / f"{frame_stem}_face_{face_idx:02d}_sbi_380.png"
                if _imwrite_unicode(fb_path, crop_bgr):
                    base_warn = bool(f_info.get("unreliable_pose_warning", False))
                    return str(fb_path.resolve()), {
                        "padded_ratio": pad_ratio,
                        "unreliable_pose_warning": bool(base_warn or pad_ratio > 0.15),
                        "output_size": [self.input_size, self.input_size],
                        "crop_mode": "raw_bbox",
                    }

        fallback = self.resolve_face_crop_path(f_info)
        return fallback, self.get_face_crop_meta(f_info)

    def analyze_case(
        self,
        m2_manifest: Dict[str, Any],
        output_dir: str,
        batch_size: int = 4,
        enable_gradcam: bool = True,
    ) -> Dict[str, Any]:
        if not self._is_loaded or self.model is None:
            raise RuntimeError("SBIDetector.load() must be called before analyze_case().")

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        fallback_crops_dir = out_path / "crops"

        frames_detail = m2_manifest.get("frames_detail", []) or []
        face_jobs: List[Dict[str, Any]] = []

        for frame_pos, frame_rec in enumerate(frames_detail):
            frame_idx = int(frame_rec.get("frame_display_index", frame_pos + 1))
            frame_path = frame_rec.get("frame_path", "")
            frame_stem = Path(frame_path).stem if frame_path else f"frame_{frame_idx:05d}"

            for f_info in frame_rec.get("faces", []) or []:
                crop_path, crop_meta = self._resolve_or_extract_sbi_crop(
                    frame_path=frame_path,
                    frame_stem=frame_stem,
                    f_info=f_info,
                    fallback_crops_dir=fallback_crops_dir,
                )
                if not crop_path or not Path(crop_path).exists():
                    continue

                face_idx = int(f_info.get("face_index", 0))
                face_jobs.append(
                    {
                        "frame_pos": frame_pos,
                        "frame_index": frame_idx,
                        "frame_stem": frame_stem,
                        "face_index": face_idx,
                        "global_face_id": f_info.get("global_face_id") or f"Face #{face_idx}",
                        "input_crop_path": crop_path,
                        "aligned_face_path": f_info.get("aligned_face_path") or crop_path,
                        "crop_meta": crop_meta,
                    }
                )

        face_results_by_frame: Dict[int, List[Dict[str, Any]]] = {
            i: [] for i in range(len(frames_detail))
        }

        if face_jobs:
            cam_ctx: Optional[GradCAM] = None
            detach_handle = None
            if enable_gradcam:
                try:
                    # Truncate autograd before `cam_target` so the 32 MBConv blocks at 380x380
                    # never retain activations during Grad-CAM (<1 MB overhead, identical map).
                    detach_handle = self.model.cam_target.register_forward_pre_hook(
                        lambda _m, inp: (inp[0].detach().requires_grad_(True),)
                    )
                    cam_ctx = GradCAM(
                        model=self.model,
                        target_layers=[self.model.cam_target],
                    )
                except Exception as exc:
                    print(f"[!] Warning: Grad-CAM initialization failed for sbi: {exc}")
                    if detach_handle is not None:
                        detach_handle.remove()
                        detach_handle = None
                    cam_ctx = None

            try:
                step = 1 if self.device.type == "cpu" else max(1, int(batch_size))
                for start in range(0, len(face_jobs), step):
                    chunk = face_jobs[start : start + step]
                    tensors: List[torch.Tensor] = []
                    rgb_01_list: List[np.ndarray] = []

                    for job in chunk:
                        t, rgb_01 = self._preprocess_crop(job["input_crop_path"])
                        tensors.append(t)
                        rgb_01_list.append(rgb_01)

                    x_batch = torch.stack(tensors, dim=0).to(self.device)

                    with torch.no_grad():
                        logits = self.model(x_batch)
                        probs = torch.softmax(logits, dim=1)

                    for i, job in enumerate(chunk):
                        real_prob = round(float(probs[i, 0].item()), 4)
                        fake_prob = round(float(probs[i, 1].item()), 4)
                        real_logit = round(float(logits[i, 0].item()), 4)
                        fake_logit = round(float(logits[i, 1].item()), 4)

                        gradcam_path_str: Optional[str] = None
                        xai_metrics: Dict[str, float] = {
                            "max_activation": 0.0,
                            "mean_activation": 0.0,
                            "high_activation_area_ratio": 0.0,
                            "seam_focus_ratio": 0.0,
                        }

                        if cam_ctx is not None:
                            try:
                                with torch.enable_grad():
                                    cam_arr = cam_ctx(
                                        input_tensor=x_batch[i : i + 1],
                                        targets=[ClassifierOutputTarget(1)],
                                    )
                                cam_2d = np.nan_to_num(
                                    cam_arr[0], nan=0.0, posinf=1.0, neginf=0.0
                                )
                                cam_2d = np.clip(cam_2d, 0.0, 1.0)
                                overlay_rgb = show_cam_on_image(
                                    rgb_01_list[i], cam_2d, use_rgb=True, image_weight=0.55
                                )
                                overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)

                                clean_gid = (
                                    str(job["global_face_id"])
                                    .replace(" ", "_")
                                    .replace("#", "")
                                )
                                cam_file = (
                                    out_path
                                    / f"{job['frame_stem']}_{clean_gid}_sbi_gradcam.png"
                                )
                                if _imwrite_unicode(cam_file, overlay_bgr):
                                    gradcam_path_str = str(cam_file.resolve())

                                xai_metrics = {
                                    "max_activation": round(float(np.max(cam_2d)), 4),
                                    "mean_activation": round(float(np.mean(cam_2d)), 4),
                                    "high_activation_area_ratio": round(
                                        float(np.mean(cam_2d > 0.6)), 4
                                    ),
                                    "seam_focus_ratio": _compute_seam_focus_ratio(cam_2d),
                                }
                                del cam_arr
                            except Exception as exc:
                                print(f"[!] Warning: Grad-CAM forward/backward failed for sbi: {exc}")

                        meta = job["crop_meta"]
                        out_sz = meta.get("output_size") or [self.input_size, self.input_size]

                        face_results_by_frame[job["frame_pos"]].append(
                            {
                                "face_index": job["face_index"],
                                "global_face_id": job["global_face_id"],
                                "prediction_label": "FAKE" if fake_prob >= 0.50 else "REAL",
                                "fake_probability": fake_prob,
                                "real_probability": real_prob,
                                "suspicion_level": compute_suspicion_level(fake_prob),
                                "input_crop_path": job["input_crop_path"],
                                "aligned_face_path": job["aligned_face_path"],
                                "input_size": [int(out_sz[0]), int(out_sz[1])],
                                "gradcam_overlay_path": gradcam_path_str,
                                "padded_ratio": round(float(meta.get("padded_ratio", 0.0)), 4),
                                "unreliable_pose_warning": bool(
                                    meta.get("unreliable_pose_warning", False)
                                ),
                                "logits": {"real": real_logit, "fake": fake_logit},
                                "xai_metrics": xai_metrics,
                            }
                        )

                    del x_batch, logits, probs, tensors, rgb_01_list
            finally:
                if detach_handle is not None:
                    detach_handle.remove()
                if cam_ctx is not None and hasattr(cam_ctx, "activations_and_grads"):
                    cam_ctx.activations_and_grads.release()

        frame_records: List[Dict[str, Any]] = []
        evaluated_scores: List[float] = []

        for frame_pos, frame_rec in enumerate(frames_detail):
            frame_idx = int(frame_rec.get("frame_display_index", frame_pos + 1))
            f_list = face_results_by_frame.get(frame_pos, [])
            if f_list:
                peak_face = max(f_list, key=lambda x: float(x["fake_probability"]))
                frame_score = float(peak_face["fake_probability"])
                evaluated_scores.append(frame_score)
                frame_records.append(
                    {
                        "frame_index": frame_idx,
                        "frame_path": frame_rec.get("frame_path", ""),
                        "evaluated": True,
                        "fake_probability": round(frame_score, 4),
                        "suspicion_level": compute_suspicion_level(frame_score),
                        "peak_face_id": peak_face["global_face_id"],
                        "faces": f_list,
                    }
                )
            else:
                frame_records.append(
                    {
                        "frame_index": frame_idx,
                        "frame_path": frame_rec.get("frame_path", ""),
                        "evaluated": False,
                        "fake_probability": None,
                        "suspicion_level": "low",
                        "peak_face_id": None,
                        "faces": [],
                    }
                )

        if evaluated_scores:
            mean_score = round(float(np.mean(evaluated_scores)), 4)
            max_score = round(float(np.max(evaluated_scores)), 4)
            sorted_desc = sorted(evaluated_scores, reverse=True)
            k = max(1, math.ceil(0.30 * len(sorted_desc)))
            topk_score = round(float(np.mean(sorted_desc[:k])), 4)
        else:
            mean_score = max_score = topk_score = 0.0

        summary_primary = mean_score if len(frame_records) > 1 else max_score

        return {
            "detector_id": self.detector_id,
            "display_name": self.display_name,
            "paradigm": self.paradigm,
            "input_size": self.input_size,
            "weights_path": self.loaded_weights_path,
            "device_used": str(self.device),
            "frames": frame_records,
            "summary": {
                "frames_evaluated": len(evaluated_scores),
                "faces_evaluated": sum(len(fr["faces"]) for fr in frame_records),
                "mean_fake_probability": mean_score,
                "max_fake_probability": max_score,
                "topk_fake_probability": topk_score,
                "suspicion_level": compute_suspicion_level(summary_primary),
            },
        }
