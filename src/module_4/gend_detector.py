from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from safetensors.torch import load_file as load_safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionConfig, CLIPVisionModel

from .base import (
    BaseModule4Detector,
    CropSpec,
    compute_suspicion_level,
    resolve_torch_device,
)

# Exact openai/clip-vit-large-patch14 vision configuration so CLIPVisionModel
# instantiates offline in <0.1s without re-downloading 1.7 GB from HF Hub.
_CLIP_VIT_L14_VISION_CFG: Dict[str, Any] = {
    "hidden_size": 1024,
    "intermediate_size": 4096,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "num_channels": 3,
    "image_size": 224,
    "patch_size": 14,
    "hidden_act": "quick_gelu",
    "layer_norm_eps": 1e-5,
    "projection_dim": 768,
}

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

_CANONICAL_LANDMARKS_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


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


def _reshape_transform_vit(tensor: torch.Tensor) -> torch.Tensor:
    """Reshape CLIP ViT-L/14 token sequence [B, 257, 1024] -> spatial [B, 1024, 16, 16] for Grad-CAM."""
    if tensor.dim() == 3:
        num_patches = tensor.size(1) - 1
        side = int(round(num_patches ** 0.5))
        if side * side == num_patches:
            result = tensor[:, 1:, :].reshape(
                tensor.size(0), side, side, tensor.size(2)
            )
            return result.permute(0, 3, 1, 2).contiguous()
    return tensor


def _detach_for_cam_hook(_module: nn.Module, _inp: Any, out: Any) -> Any:
    """
    Truncate the autograd graph after encoder block -2 so Grad-CAM only tracks
    the final transformer block + LinearProbe (~95% lower RAM & ~20x faster CPU backward).
    """
    if isinstance(out, tuple):
        return (out[0].detach().requires_grad_(True), *out[1:])
    return out.detach().requires_grad_(True)


def _crop_aligned_bbox_margin(
    frame_bgr: np.ndarray,
    bbox: List[float],
    landmarks: Optional[Dict[str, Any]],
    output_size: Tuple[int, int] = (224, 224),
    bbox_margin: float = 1.3,
) -> Tuple[np.ndarray, float]:
    """
    Fallback single-pass upright aligned + enlarged bbox crop (with BORDER_REPLICATE),
    matching Module 2's `aligned_bbox_margin` protocol for legacy manifests.
    """
    out_w, out_h = int(output_size[0]), int(output_size[1])
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]

    lm_keys = ["left_eye", "right_eye", "nose", "mouth_left", "mouth_right"]
    pts_list = []
    if isinstance(landmarks, dict):
        for k in lm_keys:
            pt = landmarks.get(k)
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                pts_list.append([float(pt[0]), float(pt[1])])

    if len(pts_list) == 5:
        src_pts = np.asarray(pts_list, dtype=np.float32)
        m_upright, _ = cv2.estimateAffinePartial2D(
            src_pts, _CANONICAL_LANDMARKS_112, method=cv2.LMEDS
        )
        if m_upright is None:
            m_upright = cv2.getAffineTransform(
                src_pts[[0, 1, 3]], _CANONICAL_LANDMARKS_112[[0, 1, 3]]
            )
        corners = np.array(
            [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
            dtype=np.float32,
        )
        aligned_corners = corners @ m_upright.T
        ux1, uy1 = aligned_corners.min(axis=0)
        ux2, uy2 = aligned_corners.max(axis=0)
        cx = 0.5 * (float(ux1) + float(ux2))
        cy = 0.5 * (float(uy1) + float(uy2))
        side = max(float(ux2 - ux1), float(uy2 - uy1), 1.0) * float(bbox_margin)
        x_off = cx - 0.5 * side
        y_off = cy - 0.5 * side
        sx = out_w / side
        sy = out_h / side
        s_mat = np.array(
            [[sx, 0.0, -x_off * sx], [0.0, sy, -y_off * sy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        m_upright_3x3 = np.vstack([m_upright, [0.0, 0.0, 1.0]]).astype(np.float32)
        matrix = (s_mat @ m_upright_3x3)[:2, :]
    else:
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


class _LinearProbe(nn.Module):
    def __init__(
        self, input_dim: int, num_classes: int = 2, normalize_inputs: bool = True
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        self.normalize_inputs = normalize_inputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.normalize_inputs:
            x = F.normalize(x, p=2, dim=1)
        return self.linear(x)


class _CLIPEncoder(nn.Module):
    def __init__(self, vision_cfg: CLIPVisionConfig) -> None:
        super().__init__()
        self.vision_model = CLIPVisionModel(vision_cfg)
        self.visual_projection = nn.Linear(
            vision_cfg.hidden_size, vision_cfg.projection_dim, bias=False
        )

    def forward(self, preprocessed_images: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_values=preprocessed_images).pooler_output


class GenDCLIPNet(nn.Module):
    """
    Standalone mirror of `yermandy/GenD_CLIP_L_14` (CLIP ViT-L/14 + LinearNorm probe).
    Avoids `CLIPModel.from_pretrained("openai/clip-vit-large-patch14")` inside the HF
    script so loading uses only the local cached `model.safetensors`.
    Outputs [B, 2] logits (index 0 = REAL, index 1 = FAKE).
    """

    def __init__(self) -> None:
        super().__init__()
        vision_cfg = CLIPVisionConfig(**_CLIP_VIT_L14_VISION_CFG)
        self.feature_extractor = _CLIPEncoder(vision_cfg)
        self.model = _LinearProbe(
            input_dim=vision_cfg.hidden_size,
            num_classes=2,
            normalize_inputs=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        return self.model(features)


def _normalize_gend_state_dict(
    raw_ckpt: Dict[str, Any], target_keys: set[str]
) -> Dict[str, torch.Tensor]:
    """Map `yermandy/GenD_CLIP_L_14` checkpoint keys cleanly across transformers v4/v5."""
    expects_nested_vm = any(
        k.startswith("feature_extractor.vision_model.vision_model.")
        for k in target_keys
    )
    cleaned: Dict[str, torch.Tensor] = {}

    for k, v in raw_ckpt.items():
        if not isinstance(v, torch.Tensor):
            continue
        new_k = k[7:] if k.startswith("module.") else k

        if expects_nested_vm and new_k.startswith("feature_extractor.vision_model."):
            if not new_k.startswith("feature_extractor.vision_model.vision_model."):
                new_k = new_k.replace(
                    "feature_extractor.vision_model.",
                    "feature_extractor.vision_model.vision_model.",
                    1,
                )
        elif not expects_nested_vm and new_k.startswith(
            "feature_extractor.vision_model.vision_model."
        ):
            new_k = new_k.replace(
                "feature_extractor.vision_model.vision_model.",
                "feature_extractor.vision_model.",
                1,
            )

        cleaned[new_k] = v

    return cleaned


class GenDDetector(BaseModule4Detector):
    """
    Module 4 Plugin: GenD CLIP ViT-L/14 (WACV 2026)
    - Uses upright-aligned 1.3x bbox face crops at 224x224 with edge-replicated borders
      (`aligned_bbox_margin` + `replicate`) to avoid artificial flat-color border artifacts.
    - Specializes in generalizable face manipulation and partial deepfake detection
      via L2-normalized CLIP ViT-L/14 visual embeddings + linear probe (`LinearNorm`).
    """

    detector_id: str = "gend"
    display_name: str = "GenD CLIP ViT-L/14 (WACV 2026)"
    paradigm: str = "Generalizable Face Manipulation Forensics"
    input_size: int = 224
    input_source: str = "aligned_face"
    requires_face: bool = True
    crop_spec: Optional[CropSpec] = CropSpec(
        spec_id="gend_clip_224",
        crop_mode="aligned_bbox_margin",
        output_size=(224, 224),
        bbox_margin=1.3,
        border_mode="replicate",
    )

    DEFAULT_HF_MODEL: str = "yermandy/GenD_CLIP_L_14"

    def __init__(
        self,
        weights_path: Optional[str] = None,
        hf_model_name: str = DEFAULT_HF_MODEL,
    ) -> None:
        super().__init__(weights_path=weights_path)
        self.hf_model_name = hf_model_name
        self.model: Optional[GenDCLIPNet] = None
        self.loaded_weights_path: Optional[str] = None

    def load(self, device: str = "auto", auto_download: bool = True) -> None:
        if self._is_loaded and self.model is not None:
            return

        self.device = resolve_torch_device(device)
        weights_ref = self.resolve_weights_path(auto_download=auto_download)
        weights_p = Path(weights_ref)

        if weights_p.is_dir():
            candidates = (
                list(weights_p.glob("model.safetensors"))
                + list(weights_p.glob("*.safetensors"))
                + list(weights_p.glob("*.bin"))
                + list(weights_p.glob("*.pth"))
            )
            if not candidates:
                raise FileNotFoundError(
                    f"No weights file (.safetensors/.bin/.pth) found in '{weights_p}'."
                )
            ckpt_file = candidates[0]
        else:
            ckpt_file = weights_p

        if ckpt_file.suffix.lower() == ".safetensors":
            raw_ckpt = load_safetensors(str(ckpt_file), device="cpu")
        else:
            try:
                raw_ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
            except Exception:
                raw_ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=False)
            if isinstance(raw_ckpt, dict):
                for key in ("state_dict", "model", "model_state_dict"):
                    if key in raw_ckpt and isinstance(raw_ckpt[key], dict):
                        raw_ckpt = raw_ckpt[key]
                        break

        net = GenDCLIPNet()
        target_keys = set(net.state_dict().keys())
        state_dict = _normalize_gend_state_dict(raw_ckpt, target_keys)

        missing, unexpected = net.load_state_dict(state_dict, strict=False)
        critical_missing = [
            k
            for k in missing
            if not k.endswith("position_ids") and not k.startswith("feature_extractor.visual_projection.")
        ]
        if critical_missing:
            raise RuntimeError(
                f"GenD checkpoint mismatch at '{ckpt_file}'. "
                f"Missing critical keys: {critical_missing[:8]} | Unexpected: {unexpected[:8]}"
            )

        # Freeze weights so Grad-CAM never allocates 1.2 GB of parameter .grad buffers.
        net.requires_grad_(False)
        net.to(self.device)
        net.eval()

        self.model = net
        self.loaded_weights_path = str(ckpt_file.resolve())
        self._is_loaded = True

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        super().unload()

    def _preprocess_crop(self, image_path: str) -> Tuple[torch.Tensor, np.ndarray]:
        """
        Load 224x224 face crop as RGB, scale to [0, 1], and apply CLIP normalization.
        Returns (tensor [3, 224, 224], rgb_float_01 [224, 224, 3]).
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
        norm = (rgb_01 - _CLIP_MEAN) / _CLIP_STD
        tensor = torch.from_numpy(norm).permute(2, 0, 1).contiguous()
        return tensor, rgb_01

    def _resolve_or_extract_gend_crop(
        self,
        frame_path: str,
        frame_stem: str,
        f_info: Dict[str, Any],
        fallback_crops_dir: Path,
    ) -> Tuple[Optional[str], Dict[str, Any]]:
        """
        Prefer Module 2's pre-exported `gend_clip_224` crop; if absent (e.g. legacy
        manifest), extract the single-pass `aligned_bbox_margin` 224x224 crop directly.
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
                crop_bgr, pad_ratio = _crop_aligned_bbox_margin(
                    frame_bgr=raw_bgr,
                    bbox=list(bbox[:4]),
                    landmarks=f_info.get("landmarks"),
                    output_size=(self.input_size, self.input_size),
                    bbox_margin=1.3,
                )
                face_idx = int(f_info.get("face_index", 0))
                fb_path = fallback_crops_dir / f"{frame_stem}_face_{face_idx:02d}_gend_224.png"
                if _imwrite_unicode(fb_path, crop_bgr):
                    base_warn = bool(f_info.get("unreliable_pose_warning", False))
                    return str(fb_path.resolve()), {
                        "padded_ratio": pad_ratio,
                        "unreliable_pose_warning": bool(base_warn or pad_ratio > 0.15),
                        "output_size": [self.input_size, self.input_size],
                        "crop_mode": "aligned_bbox_margin",
                    }

        fallback = self.resolve_face_crop_path(f_info)
        return fallback, self.get_face_crop_meta(f_info)

    def _resolve_gradcam_layers(self) -> Tuple[nn.Module, nn.Module]:
        """
        Return `(detach_block_prev, target_layer)` where `target_layer` is
        `encoder.layers[-1].layer_norm1` and `detach_block_prev` is `encoder.layers[-2]`.
        """
        assert self.model is not None
        vm = self.model.feature_extractor.vision_model
        vision_core = getattr(vm, "vision_model", vm)
        detach_block = vision_core.encoder.layers[-2]
        last_block = vision_core.encoder.layers[-1]
        target_layer = getattr(last_block, "layer_norm1", getattr(last_block, "ln_1", last_block))
        return detach_block, target_layer

    def analyze_case(
        self,
        m2_manifest: Dict[str, Any],
        output_dir: str,
        batch_size: int = 4,
        enable_gradcam: bool = True,
    ) -> Dict[str, Any]:
        if not self._is_loaded or self.model is None:
            raise RuntimeError("GenDDetector.load() must be called before analyze_case().")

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
                crop_path, crop_meta = self._resolve_or_extract_gend_crop(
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
                    detach_block, target_layer = self._resolve_gradcam_layers()
                    detach_handle = detach_block.register_forward_hook(_detach_for_cam_hook)
                    cam_ctx = GradCAM(
                        model=self.model,
                        target_layers=[target_layer],
                        reshape_transform=_reshape_transform_vit,
                    )
                except Exception as exc:
                    print(f"[!] Warning: Grad-CAM initialization failed for gend: {exc}")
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
                                    / f"{job['frame_stem']}_{clean_gid}_gend_gradcam.png"
                                )
                                if _imwrite_unicode(cam_file, overlay_bgr):
                                    gradcam_path_str = str(cam_file.resolve())

                                xai_metrics = {
                                    "max_activation": round(float(np.max(cam_2d)), 4),
                                    "mean_activation": round(float(np.mean(cam_2d)), 4),
                                    "high_activation_area_ratio": round(
                                        float(np.mean(cam_2d > 0.6)), 4
                                    ),
                                }
                                del cam_arr
                            except Exception as exc:
                                print(f"[!] Warning: Grad-CAM forward/backward failed for gend: {exc}")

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
