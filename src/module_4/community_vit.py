from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import timm
import torch
import torch.nn as nn
from safetensors.torch import load_file
from torchvision import transforms

from .base import (
    BaseModule4Detector,
    CropSpec,
    compute_suspicion_level,
    resolve_torch_device,
)


def _reshape_transform_vit(tensor: torch.Tensor) -> torch.Tensor:
    """Reshape 1D ViT patch tokens (excluding CLS) into a 2D spatial tensor for Grad-CAM."""
    if tensor.dim() == 3:
        num_patches = tensor.size(1) - 1
        side = int(round(num_patches ** 0.5))
        if side * side == num_patches:
            result = tensor[:, 1:, :].reshape(tensor.size(0), side, side, tensor.size(2))
            return result.permute(0, 3, 1, 2)
    return tensor


def _imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        return False
    encoded.tofile(str(path))
    return True


class CommunityForensicsDetector(BaseModule4Detector):
    """
    Module 4 Plugin: Community Forensics ViT-S/16 (2026 Frontier Fine-Tune)
    - Base architecture: OwensLab/commfor-model-384 (timm vit_small_patch16_384, 21.8M params)
    - Checkpoint: Thermostatic/community-forensics-frontier-detector-2026-08
    - Input: whole raw frame (short-edge 440 -> center-crop 384x384) + ImageNet normalization
    - Calibration: sigmoid(slope * raw_logit + intercept), threshold = 0.65 (raw_logit >= 1.359375)
    """

    detector_id: str = "commfor"
    display_name: str = "Community Forensics ViT-S/16 (2026 Frontier)"
    paradigm: str = "AI-Generated Full-Frame Forensics"
    input_size: int = 384
    input_source: str = "raw_frame"
    requires_face: bool = False
    crop_spec: Optional[CropSpec] = CropSpec(
        spec_id="commfor_raw_frame",
        crop_mode="raw_frame",
        output_size=(384, 384),
        border_mode="none",
    )

    def __init__(self, weights_path: Optional[str] = None) -> None:
        super().__init__(weights_path=weights_path)
        self.model: Optional[nn.Module] = None
        self.cam = None
        self._loaded_weights_path: str = ""
        self._transform: Optional[transforms.Compose] = None

        # Defaults matching Thermostatic/community-forensics-frontier-detector-2026-08 config.json
        self._image_mean: List[float] = [0.485, 0.456, 0.406]
        self._image_std: List[float] = [0.229, 0.224, 0.225]
        self._resize_short: int = 440
        self._crop_size: int = 384
        self._cal_slope: float = 1.0
        self._cal_intercept: float = -0.7403357915937764
        self._prob_threshold: float = 0.65

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

    @staticmethod
    def _load_clean_state_dict(weights_file: Path, model: nn.Module) -> None:
        if weights_file.suffix.lower() == ".safetensors":
            raw_sd = load_file(str(weights_file))
        else:
            ckpt = torch.load(str(weights_file), map_location="cpu")
            raw_sd = ckpt.get("state_dict", ckpt)

        target_keys = set(model.state_dict().keys())
        cleaned_sd: Dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            nk = k
            for prefix in ("model.", "vit.", "backbone."):
                if nk.startswith(prefix) and nk[len(prefix):] in target_keys:
                    nk = nk[len(prefix):]
                    break
            if nk not in target_keys:
                if nk.startswith("fc."):
                    nk = "head." + nk[3:]
                elif nk.startswith("classifier."):
                    nk = "head." + nk[11:]
            cleaned_sd[nk] = v

        missing, unexpected = model.load_state_dict(cleaned_sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint key mismatch for {weights_file.name}: "
                f"missing={len(missing)}, unexpected={len(unexpected)}"
            )

    def _apply_repo_config(self, cfg_file: Path) -> None:
        if not cfg_file.exists():
            return
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        self._image_mean = list(cfg.get("image_mean", self._image_mean))
        self._image_std = list(cfg.get("image_std", self._image_std))
        self._resize_short = int(cfg.get("resize_short_edge", self._resize_short))
        self._crop_size = int(cfg.get("input_size", self._crop_size))
        self._prob_threshold = float(
            cfg.get("target_probability_threshold", self._prob_threshold)
        )
        cal = cfg.get("calibration") or {}
        if cal:
            self._cal_slope = float(cal.get("slope", self._cal_slope))
            self._cal_intercept = float(cal.get("intercept", self._cal_intercept))

    def load(self, device: str = "auto", auto_download: bool = True) -> None:
        if self._is_loaded and self.model is not None:
            return

        self.device = resolve_torch_device(device)
        weights_ref = self.resolve_weights_path(auto_download=auto_download)
        weights_p = Path(weights_ref)

        if weights_p.is_dir():
            cfg_file = weights_p / "config.json"
            weights_file = weights_p / "model.safetensors"
            if not weights_file.exists():
                candidates = list(weights_p.glob("*.safetensors")) + list(weights_p.glob("*.pth"))
                if not candidates:
                    raise FileNotFoundError(f"No weight file found inside {weights_p}")
                weights_file = candidates[0]
        else:
            weights_file = weights_p
            cfg_file = weights_p.parent / "config.json"

        self._apply_repo_config(cfg_file)
        self._transform = transforms.Compose(
            [
                transforms.Resize(
                    self._resize_short,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.CenterCrop(self._crop_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=self._image_mean, std=self._image_std),
            ]
        )

        self.model = timm.create_model(
            "vit_small_patch16_384", pretrained=False, num_classes=1
        )
        self._load_clean_state_dict(weights_file, self.model)
        self.model.to(self.device)
        self.model.eval()
        self._loaded_weights_path = str(weights_file.resolve())

        from pytorch_grad_cam import GradCAM

        try:
            target_layer = self.model.blocks[-1].norm1
            self.cam = GradCAM(
                model=self.model,
                target_layers=[target_layer],
                reshape_transform=_reshape_transform_vit,
            )
        except Exception as exc:
            print(f"[!] Warning: Grad-CAM initialization failed for commfor: {exc}")
            self.cam = None

        self._is_loaded = True

    def unload(self) -> None:
        if self.cam is not None:
            del self.cam
            self.cam = None
        if self.model is not None:
            del self.model
            self.model = None
        self._transform = None
        super().unload()

    def _build_visual_crop(self, pil_img: Image.Image) -> Image.Image:
        return transforms.CenterCrop(self._crop_size)(
            transforms.Resize(
                self._resize_short,
                interpolation=transforms.InterpolationMode.BICUBIC,
            )(pil_img)
        )

    def _score_logit(self, raw_logit: float) -> Tuple[float, float]:
        cal_logit = self._cal_slope * raw_logit + self._cal_intercept
        prob_fake = float(torch.sigmoid(torch.tensor(cal_logit)).item())
        prob_real = 1.0 - prob_fake
        return prob_fake, prob_real

    def analyze_case(
        self,
        m2_manifest: Dict[str, Any],
        output_dir: str,
        batch_size: int = 4,
        enable_gradcam: bool = True,
    ) -> Dict[str, Any]:
        if not self._is_loaded or self.model is None or self._transform is None:
            raise RuntimeError("CommunityForensicsDetector must be loaded before analyze_case().")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        frames_detail = m2_manifest.get("frames_detail", []) or []

        frame_results: List[Dict[str, Any]] = []
        eval_scores: List[float] = []

        for idx, frame_rec in enumerate(frames_detail):
            frame_idx = int(frame_rec.get("frame_display_index", idx + 1))
            frame_path = frame_rec.get("frame_path", "")

            if not frame_path or not Path(frame_path).exists():
                frame_results.append(
                    {
                        "frame_index": frame_idx,
                        "frame_path": frame_path,
                        "evaluated": False,
                        "fake_probability": None,
                        "suspicion_level": "low",
                        "peak_face_id": None,
                        "faces": [],
                    }
                )
                continue

            pil_img = Image.open(frame_path).convert("RGB")
            input_tensor = self._transform(pil_img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                logits = self.model(input_tensor)
            raw_logit = float(logits.reshape(-1)[0].item())

            prob_fake, prob_real = self._score_logit(raw_logit)
            sev = compute_suspicion_level(prob_fake)
            pred_label = "FAKE" if prob_fake >= self._prob_threshold else "REAL"
            eval_scores.append(prob_fake)

            vis_pil = self._build_visual_crop(pil_img)
            vis_rgb = np.array(vis_pil, dtype=np.uint8)
            vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)

            frame_stem = Path(frame_path).stem
            crop_file = out_dir / f"{frame_stem}_commfor_crop.png"
            crop_path_str = (
                str(crop_file.resolve()) if _imwrite_unicode(crop_file, vis_bgr) else frame_path
            )

            gradcam_path_str: Optional[str] = None
            xai_metrics = {
                "max_activation": 0.0,
                "mean_activation": 0.0,
                "high_activation_area_ratio": 0.0,
            }

            if enable_gradcam and self.cam is not None:
                try:
                    from pytorch_grad_cam.utils.image import show_cam_on_image
                    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

                    targets = [ClassifierOutputTarget(0)]
                    with torch.enable_grad():
                        grayscale_cam = self.cam(
                            input_tensor=input_tensor, targets=targets
                        )[0, :]

                    img_float = vis_rgb.astype(np.float32) / 255.0
                    overlay_rgb = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)
                    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
                    cam_file = out_dir / f"{frame_stem}_commfor_gradcam.png"
                    if _imwrite_unicode(cam_file, overlay_bgr):
                        gradcam_path_str = str(cam_file.resolve())

                    xai_metrics = {
                        "max_activation": round(float(np.max(grayscale_cam)), 4),
                        "mean_activation": round(float(np.mean(grayscale_cam)), 4),
                        "high_activation_area_ratio": round(
                            float(np.mean(grayscale_cam > 0.6)), 4
                        ),
                    }
                except Exception as exc:
                    print(f"[!] Error generating Grad-CAM for commfor: {exc}")

            face_entry = {
                "face_index": 0,
                "global_face_id": "Full Frame",
                "prediction_label": pred_label,
                "fake_probability": round(prob_fake, 4),
                "real_probability": round(prob_real, 4),
                "suspicion_level": sev,
                "input_crop_path": crop_path_str,
                "input_size": [self._crop_size, self._crop_size],
                "gradcam_overlay_path": gradcam_path_str,
                "padded_ratio": 0.0,
                "unreliable_pose_warning": False,
                "logits": {"real": round(-raw_logit, 4), "fake": round(raw_logit, 4)},
                "xai_metrics": xai_metrics,
            }

            frame_results.append(
                {
                    "frame_index": frame_idx,
                    "frame_path": frame_path,
                    "evaluated": True,
                    "fake_probability": round(prob_fake, 4),
                    "suspicion_level": sev,
                    "peak_face_id": "Full Frame",
                    "faces": [face_entry],
                }
            )

        if eval_scores:
            mean_s = round(float(np.mean(eval_scores)), 4)
            max_s = round(float(np.max(eval_scores)), 4)
            sorted_desc = sorted(eval_scores, reverse=True)
            k = max(1, math.ceil(0.30 * len(sorted_desc)))
            topk_s = round(float(np.mean(sorted_desc[:k])), 4)
        else:
            mean_s = max_s = topk_s = 0.0

        summary_primary = mean_s if len(frame_results) > 1 else max_s

        return {
            "detector_id": self.detector_id,
            "display_name": self.display_name,
            "paradigm": self.paradigm,
            "input_size": self.input_size,
            "weights_path": self._loaded_weights_path,
            "device_used": str(self.device),
            "frames": frame_results,
            "summary": {
                "frames_evaluated": len(eval_scores),
                "mean_fake_probability": mean_s,
                "max_fake_probability": max_s,
                "topk_fake_probability": topk_s,
                "suspicion_level": compute_suspicion_level(summary_primary),
            },
        }