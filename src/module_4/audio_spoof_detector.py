from __future__ import annotations

import gc
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import cv2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
from safetensors.torch import load_file as load_safetensors
from scipy.io import wavfile
import torch
import torch.nn as nn

from ._spectra_aasist3 import SpectraAASIST3Model
from .base import (
    BaseModule4Detector,
    CropSpec,
    compute_suspicion_level,
    resolve_torch_device,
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


def _resolve_ffmpeg_binary() -> Optional[str]:
    """
    Resolve an executable `ffmpeg` binary:
      1. System PATH (`shutil.which("ffmpeg")`)
      2. WinGet user shim on Windows
      3. Bundled `imageio_ffmpeg.get_ffmpeg_exe()` fallback
    """
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_link = Path(local_app) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
        if winget_link.exists():
            return str(winget_link)

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass

    return None


def _pcm_to_float32(data: np.ndarray) -> np.ndarray:
    """Convert scipy wavfile array (int16/int32/uint8/float) into mono float32 in [-1, 1]."""
    if data.ndim > 1:
        data = np.mean(data.astype(np.float32), axis=1)
    if np.issubdtype(data.dtype, np.floating):
        arr = data.astype(np.float32)
    elif data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        arr = (data.astype(np.float32) - 128.0) / 128.0
    else:
        arr = data.astype(np.float32)
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)


def _compute_rms_envelope(
    waveform: np.ndarray,
    sr: int = 16000,
    win_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute short-time RMS speech energy envelope over 25ms windows with 10ms hop."""
    win_len = max(1, int(round(sr * win_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))
    n = int(waveform.shape[0])
    if n < win_len:
        rms = float(np.sqrt(np.mean(waveform * waveform))) if n > 0 else 0.0
        return np.array([0.0], dtype=np.float32), np.array([rms], dtype=np.float32)

    sq = waveform.astype(np.float64) ** 2
    csum = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(0, n - win_len + 1, hop_len, dtype=np.int64)
    ends = starts + win_len
    win_means = np.maximum((csum[ends] - csum[starts]) / float(win_len), 0.0)
    rms_vals = np.sqrt(win_means).astype(np.float32)
    times = ((starts + 0.5 * win_len) / float(sr)).astype(np.float32)
    return times, rms_vals


def _preemphasis(waveform: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """First-order high-frequency pre-emphasis (y[t] = x[t] - 0.97*x[t-1]) boosting 4-8 kHz vocoder cues."""
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if arr.size <= 1:
        return arr.copy()
    out = arr.copy()
    out[1:] = arr[1:] - coeff * arr[:-1]
    return out


def _pad_fixed_window(waveform: np.ndarray, target_len: int = 64600) -> np.ndarray:
    """Deterministic fixed-length window (64,600 samples ~4.04s @ 16 kHz); tile-repeats shorter clips."""
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    n = arr.shape[0]
    if n == 0:
        return np.zeros(target_len, dtype=np.float32)
    if n >= target_len:
        return arr[:target_len].astype(np.float32)
    reps = (target_len // n) + 1
    return np.tile(arr, reps)[:target_len].astype(np.float32)


def _extract_patch_norm(
    gray_img: np.ndarray,
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    grid_size: Tuple[int, int] = (48, 32),
) -> Optional[np.ndarray]:
    """Extract and z-normalize a grayscale ROI patch so global lighting shifts cancel out."""
    img_h, img_w = gray_img.shape[:2]
    x1 = max(0, int(round(cx - half_w)))
    x2 = min(img_w, int(round(cx + half_w)))
    y1 = max(0, int(round(cy - half_h)))
    y2 = min(img_h, int(round(cy + half_h)))
    if (x2 - x1) < 10 or (y2 - y1) < 8:
        return None

    patch = gray_img[y1:y2, x1:x2]
    resized = cv2.resize(patch, grid_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    mean_v = float(np.mean(resized))
    std_v = float(np.std(resized))
    if std_v < 2.0:
        return (resized - mean_v) / 2.0
    return (resized - mean_v) / std_v


def _match_face_in_burst(
    anchor_bbox: List[float], burst_faces: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Match the anchor face across consecutive burst frames using bbox center + IoU."""
    if not burst_faces or len(anchor_bbox) < 4:
        return None

    ax1, ay1, ax2, ay2 = [float(v) for v in anchor_bbox[:4]]
    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    aw, ah = max(ax2 - ax1, 1.0), max(ay2 - ay1, 1.0)
    diag = math.hypot(aw, ah)

    best_face: Optional[Dict[str, Any]] = None
    best_score = -1e9

    for cand in burst_faces:
        cb = cand.get("bbox") or []
        if len(cb) < 4:
            continue
        cx1, cy1, cx2, cy2 = [float(v) for v in cb[:4]]
        ccx, ccy = 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2)
        dist_ratio = math.hypot(ccx - acx, ccy - acy) / max(diag, 1.0)
        if dist_ratio > 0.65:
            continue

        ix1, iy1 = max(ax1, cx1), max(ay1, cy1)
        ix2, iy2 = min(ax2, cx2), min(ay2, cy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = aw * ah + max(cx2 - cx1, 1.0) * max(cy2 - cy1, 1.0) - inter
        iou = inter / max(union, 1e-6)
        score = iou - 0.5 * dist_ratio
        if score > best_score:
            best_score = score
            best_face = cand

    return best_face


class AudioSpoofDetector(BaseModule4Detector):
    """
    Module 4 Plugin: Speech Anti-Spoofing & Lip-Activity Consistency (`audio_spoof`)
    - Backbone: Wav2Vec 2.0 XLS-R-300M + Spectra-AASIST3 Spectro-Temporal Graph Attention
      (`lab260/Spectra-AASIST3`, Apache-2.0; grounded in Tak et al. Wav2Vec2-AASIST + KAN-GAT).
    - Applies 0.97 pre-emphasis to expose high-frequency neural vocoder & diffusion speech
      artifacts (catching modern joint audio-video generators like Veo 3 / LTX-2 / MagiHuman
      while maintaining near-zero false positives on AAC-compressed bona-fide human speech).
    - Extracts 16 kHz mono WAV via `ffmpeg`, scores up to 6 evenly spaced 5s speech segments,
      plots a 2-panel speech anti-spoofing & energy/lip-activity timeline, and runs an
      auxiliary Lip-Activity vs. Speech Energy consistency check on Module 2's 5-frame bursts.
    - Cleanly reports `Not Applicable` on static images, silent videos, or videos without audio.
    """

    detector_id: str = "audio_spoof"
    display_name: str = "Wav2Vec2 Audio & Lip-Sync (XLS-R + AASIST3)"
    paradigm: str = "Speech Anti-Spoofing & Lip-Activity Consistency"
    input_size: int = 16000
    input_source: str = "audio_stream"
    requires_face: bool = False
    crop_spec: Optional[CropSpec] = None

    DEFAULT_HF_MODEL: str = "lab260/Spectra-AASIST3"
    SAMPLE_RATE: int = 16000
    SEGMENT_SECONDS: float = 5.0
    MAX_SEGMENTS: int = 6

    def __init__(
        self,
        weights_path: Optional[str] = None,
        hf_model_name: str = DEFAULT_HF_MODEL,
    ) -> None:
        super().__init__(weights_path=weights_path)
        self.hf_model_name = hf_model_name
        self.model: Optional[SpectraAASIST3Model] = None
        self.loaded_weights_path: str = hf_model_name
        self._resolved_weights_file: Optional[Path] = None

    def load(self, device: str = "auto", auto_download: bool = True) -> None:
        """
        Resolve and verify cached weights upfront (thread-safe for parallel mode),
        deferring the 1.2 GB Wav2Vec2-AASIST3 weight allocation in RAM until `analyze_case()`
        confirms the input is a video with an active speech stream.
        """
        if self._is_loaded:
            return

        self.device = resolve_torch_device(device)
        weights_ref = self.resolve_weights_path(auto_download=auto_download)
        weights_p = Path(weights_ref)
        if weights_p.is_dir():
            st_cand = weights_p / "model.safetensors"
            if not st_cand.exists():
                raise FileNotFoundError(f"Missing model.safetensors in '{weights_p}'")
            self._resolved_weights_file = st_cand
        else:
            self._resolved_weights_file = weights_p

        self.loaded_weights_path = str(self._resolved_weights_file.resolve())
        self._is_loaded = True

    def _ensure_neural_model_loaded(self) -> None:
        if self.model is not None:
            return
        if self._resolved_weights_file is None or not self._resolved_weights_file.exists():
            raise RuntimeError("Spectra-AASIST3 weights file not resolved before inference.")

        net = SpectraAASIST3Model()
        if self._resolved_weights_file.suffix.lower() == ".safetensors":
            state_dict = load_safetensors(str(self._resolved_weights_file), device="cpu")
        else:
            ckpt = torch.load(str(self._resolved_weights_file), map_location="cpu", weights_only=True)
            state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

        missing, unexpected = net.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Spectra-AASIST3 checkpoint mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        net.to(self.device)
        net.eval()
        self.model = net

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        self._resolved_weights_file = None
        gc.collect()
        super().unload()

    def _extract_mono_16k_wav(
        self, source_video: Path, dest_wav: Path
    ) -> Tuple[Optional[np.ndarray], Optional[str], Optional[str]]:
        """
        Extract 16 kHz mono 16-bit PCM WAV via ffmpeg.
        Returns `(waveform_float32, na_reason, na_badge)`.
        """
        ffmpeg_exe = _resolve_ffmpeg_binary()
        if not ffmpeg_exe:
            raise RuntimeError(
                "ffmpeg executable not found. Install ffmpeg or `imageio-ffmpeg` to run audio_spoof."
            )

        dest_wav.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(source_video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(self.SAMPLE_RATE),
            "-acodec",
            "pcm_s16le",
            str(dest_wav),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return None, "Not Applicable — Audio extraction timed out on video container.", "Audio Timeout"

        if proc.returncode != 0 or not dest_wav.exists() or dest_wav.stat().st_size <= 44:
            if dest_wav.exists():
                dest_wav.unlink(missing_ok=True)
            return (
                None,
                "Not Applicable — Video file does not contain an extractable audio track.",
                "No Audio Track",
            )

        try:
            sr, pcm = wavfile.read(str(dest_wav))
        except Exception:
            dest_wav.unlink(missing_ok=True)
            return None, "Not Applicable — Extracted WAV stream could not be decoded.", "Invalid Audio"

        waveform = _pcm_to_float32(pcm)
        if sr != self.SAMPLE_RATE and sr > 0 and waveform.size > 0:
            new_len = max(1, int(round(waveform.size * self.SAMPLE_RATE / float(sr))))
            x_old = np.linspace(0.0, 1.0, waveform.size, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
            waveform = np.interp(x_new, x_old, waveform).astype(np.float32)

        dur_s = waveform.size / float(self.SAMPLE_RATE)
        if dur_s < 0.50:
            dest_wav.unlink(missing_ok=True)
            return (
                None,
                f"Not Applicable — Audio duration ({dur_s:.2f}s) is too short for speech forensics.",
                "Audio Too Short",
            )

        _, rms_env = _compute_rms_envelope(waveform, sr=self.SAMPLE_RATE)
        global_rms = float(np.sqrt(np.mean(waveform * waveform)))
        peak_abs = float(np.max(np.abs(waveform)))
        p95_rms = float(np.percentile(rms_env, 95)) if rms_env.size else 0.0
        active_thresh = max(0.004, 0.12 * p95_rms)
        active_seconds = float(np.sum(rms_env >= active_thresh)) * 0.010

        if global_rms < 0.003 or peak_abs < 0.020 or active_seconds < 0.30:
            dest_wav.unlink(missing_ok=True)
            return (
                None,
                "Not Applicable — Audio track is silent or contains insufficient speech energy.",
                "Silent Audio",
            )

        return waveform, None, None

    def _plan_and_score_segments(
        self,
        waveform: np.ndarray,
        batch_size: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Slice up to 6 evenly spaced 5.0s segments across the audio timeline, apply
        0.97 pre-emphasis on the full waveform, and score active speech segments
        with Wav2Vec 2.0 XLS-R-300M + Spectra-AASIST3.
        """
        self._ensure_neural_model_loaded()
        assert self.model is not None
        dur_s = waveform.size / float(self.SAMPLE_RATE)
        seg_len_s = self.SEGMENT_SECONDS
        win_samples = SpectraAASIST3Model.WINDOW_SAMPLES  # 64,600 (~4.04s @ 16 kHz)
        preemph_full = _preemphasis(waveform, coeff=SpectraAASIST3Model.PREEMPH_COEFF)

        windows: List[Tuple[float, float]] = []
        if dur_s <= seg_len_s + 0.20:
            windows.append((0.0, dur_s))
        else:
            n_segs = min(self.MAX_SEGMENTS, max(2, int(math.ceil(dur_s / seg_len_s))))
            starts = np.linspace(0.0, max(0.0, dur_s - seg_len_s), n_segs)
            for st in starts:
                st_f = float(st)
                windows.append((st_f, min(dur_s, st_f + seg_len_s)))

        segments: List[Dict[str, Any]] = []
        # Each active 5s segment is covered by 1 (if <= 4.25s) or 2 overlapping 64,600-sample crops
        crop_tensors: List[np.ndarray] = []
        crop_to_seg: List[int] = []

        for idx, (st_s, en_s) in enumerate(windows):
            i0 = max(0, int(round(st_s * self.SAMPLE_RATE)))
            i1 = min(waveform.size, int(round(en_s * self.SAMPLE_RATE)))
            raw_seg = waveform[i0:i1]
            pe_seg = preemph_full[i0:i1]

            _, seg_env = _compute_rms_envelope(raw_seg, sr=self.SAMPLE_RATE)
            seg_rms = float(np.sqrt(np.mean(raw_seg * raw_seg))) if raw_seg.size else 0.0
            seg_p95 = float(np.percentile(seg_env, 95)) if seg_env.size else 0.0
            seg_active_s = float(np.sum(seg_env >= max(0.004, 0.12 * seg_p95))) * 0.010

            is_active = (raw_seg.size >= int(0.45 * self.SAMPLE_RATE)) and (
                seg_rms >= 0.003 and seg_active_s >= 0.25
            )
            seg_rec: Dict[str, Any] = {
                "segment_id": idx + 1,
                "start_sec": round(st_s, 2),
                "end_sec": round(en_s, 2),
                "duration_sec": round(en_s - st_s, 2),
                "rms_energy": round(seg_rms, 4),
                "active_speech_sec": round(seg_active_s, 2),
                "evaluated": is_active,
                "status": "evaluated" if is_active else "silent_skipped",
                "fake_probability": None,
                "real_probability": None,
                "suspicion_level": "low",
                "logits": None,
            }
            segments.append(seg_rec)
            if is_active:
                crop_tensors.append(_pad_fixed_window(pe_seg, win_samples))
                crop_to_seg.append(idx)
                if pe_seg.shape[0] > win_samples + int(0.25 * self.SAMPLE_RATE):
                    crop_tensors.append(_pad_fixed_window(pe_seg[-win_samples:], win_samples))
                    crop_to_seg.append(idx)

        if not crop_tensors:
            return segments

        seg_logits_acc: Dict[int, List[torch.Tensor]] = {}
        step = max(1, int(batch_size))

        for start in range(0, len(crop_tensors), step):
            batch_np = np.stack(crop_tensors[start : start + step], axis=0)
            batch_t = torch.from_numpy(batch_np).to(self.device, dtype=torch.float32)
            with torch.no_grad():
                logits = self.model(batch_t).reshape(-1, 2).detach().cpu().float()

            for local_i, seg_pos in enumerate(crop_to_seg[start : start + step]):
                seg_logits_acc.setdefault(seg_pos, []).append(logits[local_i])

        # In Spectra-AASIST3: index 0 = SPOOF / FAKE, index 1 = BONA-FIDE / REAL
        for seg_pos, lg_list in seg_logits_acc.items():
            mean_lg = torch.stack(lg_list, dim=0).mean(dim=0)
            probs = torch.softmax(mean_lg, dim=-1)
            p_fake = round(float(probs[0].item()), 4)
            p_real = round(float(probs[1].item()), 4)
            l_fake = round(float(mean_lg[0].item()), 4)
            l_real = round(float(mean_lg[1].item()), 4)

            segments[seg_pos]["fake_probability"] = p_fake
            segments[seg_pos]["real_probability"] = p_real
            segments[seg_pos]["suspicion_level"] = compute_suspicion_level(p_fake)
            segments[seg_pos]["prediction_label"] = "FAKE" if p_fake >= 0.50 else "REAL"
            segments[seg_pos]["logits"] = {"real": l_real, "fake": l_fake}

        return segments

    def _evaluate_frame_lip_sync(
        self,
        frame_rec: Dict[str, Any],
        anchor_time_s: float,
        waveform: np.ndarray,
        p95_global_rms: float,
    ) -> Dict[str, Any]:
        """
        Auxiliary Lip-Activity vs. Speech Energy check at `anchor_time_s`:
        - Measures local 16 kHz RMS speech energy in a +-0.22s window around `anchor_time_s`.
        - Tracks the primary face across Module 2's 5 consecutive `burst_frames`, extracting
          illumination-normalized Mouth ROIs and subtracting upper-face rigid motion so
          camera shake does not masquerade as lip articulation.
        """
        win_half = int(round(0.22 * self.SAMPLE_RATE))
        center_sample = int(round(anchor_time_s * self.SAMPLE_RATE))
        s0 = max(0, center_sample - win_half)
        s1 = min(waveform.size, center_sample + win_half)
        audio_slice = waveform[s0:s1]

        local_rms = (
            float(np.sqrt(np.mean(audio_slice * audio_slice)))
            if audio_slice.size > 0
            else 0.0
        )
        speech_energy_norm = round(
            float(np.clip(local_rms / max(p95_global_rms, 0.012), 0.0, 1.0)), 4
        )
        if speech_energy_norm >= 0.25 and local_rms >= 0.006:
            speech_state = "speaking"
        elif speech_energy_norm <= 0.08 or local_rms < 0.0035:
            speech_state = "quiet"
        else:
            speech_state = "low_energy"

        faces = frame_rec.get("faces") or []
        burst_frames = frame_rec.get("burst_frames") or []

        if not faces or len(burst_frames) < 2:
            return {
                "applicable": False,
                "anchor_time_sec": round(anchor_time_s, 2),
                "tracked_face_id": None,
                "tracked_burst_frames": len(burst_frames),
                "local_rms": round(local_rms, 4),
                "speech_energy_norm": speech_energy_norm,
                "speech_state": speech_state,
                "lip_activity_score": None,
                "status": "no_tracked_face",
                "mismatch_warning": False,
                "detail": "Insufficient face/burst frames at this moment for lip-activity comparison.",
            }

        # Pick largest / primary face in anchor frame
        primary_face = max(
            faces,
            key=lambda f: max(0.0, float(f["bbox"][2]) - float(f["bbox"][0]))
            * max(0.0, float(f["bbox"][3]) - float(f["bbox"][1]))
            if len(f.get("bbox", [])) >= 4
            else 0.0,
        )
        anchor_bbox = primary_face.get("bbox", [])
        face_gid = primary_face.get("global_face_id") or f"Face #{primary_face.get('face_index', 0)}"

        mouth_patches: List[np.ndarray] = []
        rigid_patches: List[np.ndarray] = []
        mouth_aspect_vals: List[float] = []

        for b_rec in burst_frames:
            b_path = b_rec.get("frame_path")
            b_faces = b_rec.get("faces") or []
            if not b_path or not Path(b_path).exists() or not b_faces:
                continue

            matched = _match_face_in_burst(anchor_bbox, b_faces)
            if matched is None:
                continue

            lms = matched.get("landmarks") or {}
            ml = lms.get("mouth_left")
            mr = lms.get("mouth_right")
            le = lms.get("left_eye")
            re = lms.get("right_eye")
            nose = lms.get("nose")
            if not (ml and mr and le and re and nose):
                continue

            img_bgr = _imread_unicode(Path(b_path))
            if img_bgr is None:
                continue
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            mouth_w = max(math.hypot(float(mr[0]) - float(ml[0]), float(mr[1]) - float(ml[1])), 8.0)
            eye_w = max(math.hypot(float(re[0]) - float(le[0]), float(re[1]) - float(le[1])), 8.0)

            mcx = 0.5 * (float(ml[0]) + float(mr[0]))
            mcy = 0.5 * (float(ml[1]) + float(mr[1])) + 0.06 * mouth_w
            m_patch = _extract_patch_norm(
                gray, mcx, mcy, half_w=0.68 * mouth_w, half_h=0.52 * mouth_w, grid_size=(48, 32)
            )
            if m_patch is None:
                continue

            ecx = 0.5 * (float(le[0]) + float(re[0]))
            ecy = 0.5 * (float(le[1]) + float(re[1]))
            r_patch = _extract_patch_norm(
                gray, ecx, ecy, half_w=0.55 * eye_w, half_h=0.28 * eye_w, grid_size=(48, 24)
            )

            mouth_patches.append(m_patch)
            if r_patch is not None:
                rigid_patches.append(r_patch)

            nose_mouth_dy = abs(mcy - float(nose[1])) / eye_w
            mouth_aspect_vals.append(nose_mouth_dy + 0.5 * (mouth_w / eye_w))

        if len(mouth_patches) < 2:
            return {
                "applicable": False,
                "anchor_time_sec": round(anchor_time_s, 2),
                "tracked_face_id": face_gid,
                "tracked_burst_frames": len(mouth_patches),
                "local_rms": round(local_rms, 4),
                "speech_energy_norm": speech_energy_norm,
                "speech_state": speech_state,
                "lip_activity_score": None,
                "status": "insufficient_burst_tracking",
                "mismatch_warning": False,
                "detail": f"Could not track {face_gid}'s mouth region across >= 2 burst frames.",
            }

        mouth_diffs = [
            float(np.mean(np.abs(mouth_patches[k + 1] - mouth_patches[k])))
            for k in range(len(mouth_patches) - 1)
        ]
        mean_mouth_delta = float(np.mean(mouth_diffs))

        if len(rigid_patches) >= 2:
            rigid_diffs = [
                float(np.mean(np.abs(rigid_patches[k + 1] - rigid_patches[k])))
                for k in range(len(rigid_patches) - 1)
            ]
            rigid_baseline = 0.55 * float(np.mean(rigid_diffs))
        else:
            rigid_baseline = 0.0

        net_mouth_delta = max(0.0, mean_mouth_delta - rigid_baseline)
        lm_jitter = float(np.std(mouth_aspect_vals)) if len(mouth_aspect_vals) >= 2 else 0.0

        # Scale physical z-normalized patch change (~0.05 static -> ~0.35+ active articulation) into [0, 1]
        lip_activity = float(np.clip((net_mouth_delta / 0.30) + 2.5 * lm_jitter, 0.0, 1.0))
        lip_activity = round(lip_activity, 4)

        multi_person_scene = len(faces) > 1
        mismatch_warn = False
        status = "consistent"

        if (not multi_person_scene) and speech_energy_norm >= 0.35 and local_rms >= 0.008 and lip_activity < 0.11:
            mismatch_warn = True
            status = "voice_without_lip_motion"
            detail = (
                f"Active speech energy ({speech_energy_norm * 100:.0f}%) detected at {anchor_time_s:.2f}s, "
                f"but {face_gid}'s mouth remained nearly static across {len(mouth_patches)} burst frames "
                f"(lip activity {lip_activity * 100:.0f}%)."
            )
        elif lip_activity >= 0.48 and speech_energy_norm <= 0.06 and local_rms < 0.0035:
            mismatch_warn = True
            status = "lip_motion_during_silence"
            detail = (
                f"Pronounced mouth motion ({lip_activity * 100:.0f}%) observed on {face_gid} at {anchor_time_s:.2f}s "
                f"while the audio track is nearly silent ({speech_energy_norm * 100:.0f}% speech energy)."
            )
        else:
            detail = (
                f"Lip activity ({lip_activity * 100:.0f}%) on {face_gid} aligns plausibly with local speech energy "
                f"({speech_energy_norm * 100:.0f}%) across {len(mouth_patches)} burst frames."
            )

        return {
            "applicable": True,
            "anchor_time_sec": round(anchor_time_s, 2),
            "tracked_face_id": face_gid,
            "tracked_burst_frames": len(mouth_patches),
            "local_rms": round(local_rms, 4),
            "speech_energy_norm": speech_energy_norm,
            "speech_state": speech_state,
            "lip_activity_score": lip_activity,
            "status": status,
            "mismatch_warning": mismatch_warn,
            "detail": detail,
        }

    def _plot_timeline(
        self,
        dest_png: Path,
        duration_s: float,
        env_times: np.ndarray,
        env_rms_norm: np.ndarray,
        segments: List[Dict[str, Any]],
        lip_checks: List[Dict[str, Any]],
    ) -> Optional[str]:
        """
        Thread-safe 2-panel forensic figure:
          - Top: Segment-level Wav2Vec2 P(Fake Speech) across the video timeline.
          - Bottom: Normalized 16 kHz Speech Energy envelope vs. Module 2 Burst Lip-Activity.
        """
        fig = Figure(figsize=(8.6, 4.5), dpi=140)
        canvas = FigureCanvasAgg(fig)
        ax_top, ax_bot = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]})

        max_t = max(duration_s, 0.5)

        # --- Top Panel: Speech Anti-Spoofing Timeline ---
        ax_top.axhspan(0.0, 35.0, color="#21c354", alpha=0.10)
        ax_top.axhspan(35.0, 65.0, color="#ffbd2e", alpha=0.12)
        ax_top.axhspan(65.0, 100.0, color="#ff4b4b", alpha=0.12)
        ax_top.axhline(35.0, color="#21c354", linestyle=":", linewidth=0.9, alpha=0.7)
        ax_top.axhline(65.0, color="#ff4b4b", linestyle="--", linewidth=0.9, alpha=0.7)

        centers_x: List[float] = []
        centers_y: List[float] = []

        for seg in segments:
            st_s = float(seg["start_sec"])
            en_s = float(seg["end_sec"])
            mid_s = 0.5 * (st_s + en_s)

            if not seg.get("evaluated") or seg.get("fake_probability") is None:
                ax_top.plot(
                    [st_s, en_s],
                    [5.0, 5.0],
                    color="#8c96a6",
                    linestyle="--",
                    linewidth=2.2,
                    alpha=0.7,
                )
                ax_top.text(
                    mid_s,
                    9.0,
                    "Silent",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#667085",
                )
                continue

            pct = float(seg["fake_probability"]) * 100.0
            sev = str(seg.get("suspicion_level", "low")).lower()
            bar_color = "#d92d20" if sev == "high" else ("#dc6803" if sev == "medium" else "#15803d")

            ax_top.plot([st_s, en_s], [pct, pct], color=bar_color, linewidth=4.0, solid_capstyle="round")
            ax_top.scatter([mid_s], [pct], color=bar_color, s=36, zorder=4)
            label_y = pct - 11.0 if pct > 84.0 else pct + 5.0
            ax_top.text(
                mid_s,
                max(3.0, min(95.0, label_y)),
                f"S{seg['segment_id']}: {pct:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color=bar_color,
            )
            centers_x.append(mid_s)
            centers_y.append(pct)

        if len(centers_x) >= 2:
            ax_top.plot(centers_x, centers_y, color="#344054", linestyle="-", linewidth=1.2, alpha=0.55)

        ax_top.set_ylim(0.0, 104.0)
        ax_top.set_xlim(0.0, max_t)
        ax_top.set_ylabel("P(Fake Speech) %", fontsize=8.5, fontweight="bold")
        ax_top.set_title(
            "Wav2Vec 2.0 Speech Anti-Spoofing & Lip-Activity Timeline",
            fontsize=10.0,
            fontweight="bold",
            pad=7,
        )
        ax_top.grid(True, linestyle=":", alpha=0.35)

        # --- Bottom Panel: Speech Energy vs. Burst Lip-Activity ---
        if env_times.size > 0 and env_rms_norm.size > 0:
            env_pct = env_rms_norm * 100.0
            ax_bot.fill_between(env_times, 0.0, env_pct, color="#2563eb", alpha=0.22)
            ax_bot.plot(
                env_times,
                env_pct,
                color="#1d4ed8",
                linewidth=1.1,
                label="Speech Energy (16 kHz RMS)",
            )

        ok_t, ok_v = [], []
        warn_t, warn_v = [], []
        for lc in lip_checks:
            if not lc.get("applicable") or lc.get("lip_activity_score") is None:
                continue
            t_val = float(lc["anchor_time_sec"])
            l_pct = float(lc["lip_activity_score"]) * 100.0
            if lc.get("mismatch_warning"):
                warn_t.append(t_val)
                warn_v.append(l_pct)
            else:
                ok_t.append(t_val)
                ok_v.append(l_pct)

        if ok_t:
            ax_bot.scatter(
                ok_t,
                ok_v,
                color="#16a34a",
                edgecolors="white",
                linewidths=0.8,
                s=46,
                zorder=5,
                label="Burst Lip-Activity (Consistent)",
            )
        if warn_t:
            ax_bot.scatter(
                warn_t,
                warn_v,
                marker="D",
                color="#dc2626",
                edgecolors="white",
                linewidths=0.8,
                s=52,
                zorder=6,
                label="Burst Lip-Activity (Mismatch Warning)",
            )

        ax_bot.set_ylim(0.0, 105.0)
        ax_bot.set_xlim(0.0, max_t)
        ax_bot.set_xlabel("Video Timeline (seconds)", fontsize=8.5, fontweight="bold")
        ax_bot.set_ylabel("Activity / Energy %", fontsize=8.5, fontweight="bold")
        ax_bot.grid(True, linestyle=":", alpha=0.35)
        ax_bot.legend(loc="upper right", fontsize=7.5, framealpha=0.88)

        fig.tight_layout()
        buf = io.BytesIO()
        canvas.print_png(buf)
        png_bytes = buf.getvalue()
        if not png_bytes:
            return None

        dest_png.parent.mkdir(parents=True, exist_ok=True)
        dest_png.write_bytes(png_bytes)
        return str(dest_png.resolve())

    def _build_not_applicable_result(
        self,
        frames_detail: List[Dict[str, Any]],
        reason: str,
        badge: str,
    ) -> Dict[str, Any]:
        frame_records: List[Dict[str, Any]] = []
        for idx, frame_rec in enumerate(frames_detail):
            frame_idx = int(frame_rec.get("frame_display_index", idx + 1))
            frame_records.append(
                {
                    "frame_index": frame_idx,
                    "frame_path": frame_rec.get("frame_path", ""),
                    "evaluated": False,
                    "not_applicable": True,
                    "not_applicable_reason": reason,
                    "na_badge": badge,
                    "fake_probability": None,
                    "suspicion_level": "low",
                    "peak_face_id": None,
                    "faces": [],
                    "timeline_plot_path": None,
                    "audio_metrics": None,
                    "lip_sync": None,
                }
            )

        return {
            "detector_id": self.detector_id,
            "display_name": self.display_name,
            "paradigm": self.paradigm,
            "input_size": self.input_size,
            "weights_path": self.loaded_weights_path,
            "device_used": str(self.device),
            "frames": frame_records,
            "summary": {
                "applicable": False,
                "not_applicable_reason": reason,
                "na_badge": badge,
                "frames_evaluated": 0,
                "segments_total": 0,
                "segments_evaluated": 0,
                "timeline_plot_path": None,
                "lip_sync_checked_frames": 0,
                "lip_sync_mismatch_frames": 0,
                "mean_fake_probability": 0.0,
                "max_fake_probability": 0.0,
                "topk_fake_probability": 0.0,
                "suspicion_level": "low",
            },
        }

    def analyze_case(
        self,
        m2_manifest: Dict[str, Any],
        output_dir: str,
        batch_size: int = 4,
        enable_gradcam: bool = True,
    ) -> Dict[str, Any]:
        if not self._is_loaded:
            raise RuntimeError("AudioSpoofDetector.load() must be called before analyze_case().")

        frames_detail = m2_manifest.get("frames_detail", []) or []
        meta = m2_manifest.get("forensics_metadata", {}) or {}
        media_type = str(meta.get("media_type", "")).upper()

        if media_type != "VIDEO":
            return self._build_not_applicable_result(
                frames_detail=frames_detail,
                reason="Not Applicable — Static image input contains no audio stream.",
                badge="Image Only",
            )

        source_path_str = meta.get("source_path") or ""
        source_path = Path(source_path_str) if source_path_str else None
        if source_path is None or not source_path.exists():
            return self._build_not_applicable_result(
                frames_detail=frames_detail,
                reason="Not Applicable — Source video path is unavailable for audio extraction.",
                badge="No Video Source",
            )

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        wav_path = out_path / "extracted_16k_mono.wav"

        waveform, na_reason, na_badge = self._extract_mono_16k_wav(source_path, wav_path)
        if waveform is None:
            return self._build_not_applicable_result(
                frames_detail=frames_detail,
                reason=na_reason or "Not Applicable — No active speech audio.",
                badge=na_badge or "No Audio",
            )

        duration_s = round(waveform.size / float(self.SAMPLE_RATE), 3)
        env_times, env_rms = _compute_rms_envelope(waveform, sr=self.SAMPLE_RATE)
        p95_rms = float(np.percentile(env_rms, 95)) if env_rms.size else 0.015
        env_rms_norm = np.clip(env_rms / max(p95_rms, 0.012), 0.0, 1.0)

        segments = self._plan_and_score_segments(waveform, batch_size=batch_size)
        eval_segments = [s for s in segments if s.get("evaluated") and s.get("fake_probability") is not None]

        if not eval_segments:
            wav_path.unlink(missing_ok=True)
            return self._build_not_applicable_result(
                frames_detail=frames_detail,
                reason="Not Applicable — No active speech segments were found in the audio track.",
                badge="Silent Audio",
            )

        fps = float(meta.get("fps") or 25.0)
        burst_span_s = 5.0 / max(fps, 1.0)
        n_frames = len(frames_detail)
        lip_checks: List[Dict[str, Any]] = []

        for idx, frame_rec in enumerate(frames_detail):
            if n_frames > 1:
                anchor_t = (idx / float(n_frames - 1)) * max(duration_s - burst_span_s, 0.0)
            else:
                anchor_t = 0.5 * duration_s
            lip_checks.append(
                self._evaluate_frame_lip_sync(
                    frame_rec=frame_rec,
                    anchor_time_s=anchor_t,
                    waveform=waveform,
                    p95_global_rms=p95_rms,
                )
            )

        timeline_png = out_path / "audio_spoof_timeline.png"
        timeline_plot_path = self._plot_timeline(
            dest_png=timeline_png,
            duration_s=duration_s,
            env_times=env_times,
            env_rms_norm=env_rms_norm,
            segments=segments,
            lip_checks=lip_checks,
        )

        seg_scores = [float(s["fake_probability"]) for s in eval_segments]
        mean_seg = round(float(np.mean(seg_scores)), 4)
        max_seg = round(float(np.max(seg_scores)), 4)
        sorted_seg = sorted(seg_scores, reverse=True)
        k_seg = max(1, math.ceil(0.30 * len(sorted_seg)))
        topk_seg = round(float(np.mean(sorted_seg[:k_seg])), 4)

        lip_applicable_cnt = sum(1 for lc in lip_checks if lc.get("applicable"))
        lip_mismatch_cnt = sum(1 for lc in lip_checks if lc.get("mismatch_warning"))

        frame_records: List[Dict[str, Any]] = []
        for idx, frame_rec in enumerate(frames_detail):
            frame_idx = int(frame_rec.get("frame_display_index", idx + 1))
            lip_info = lip_checks[idx]
            anchor_t = float(lip_info["anchor_time_sec"])

            covering = [
                s for s in eval_segments if float(s["start_sec"]) - 0.05 <= anchor_t <= float(s["end_sec"]) + 0.05
            ]
            if covering:
                matched_seg = max(covering, key=lambda s: float(s["fake_probability"]))
            else:
                matched_seg = min(
                    eval_segments,
                    key=lambda s: abs(0.5 * (float(s["start_sec"]) + float(s["end_sec"])) - anchor_t),
                )

            f_prob = round(float(matched_seg["fake_probability"]), 4)
            r_prob = round(float(matched_seg["real_probability"]), 4)
            f_sev = compute_suspicion_level(f_prob)
            seg_label = (
                f"Segment #{matched_seg['segment_id']} "
                f"({matched_seg['start_sec']:.1f}s–{matched_seg['end_sec']:.1f}s)"
            )

            pseudo_entry = {
                "face_index": 0,
                "global_face_id": seg_label,
                "prediction_label": "FAKE" if f_prob >= 0.50 else "REAL",
                "fake_probability": f_prob,
                "real_probability": r_prob,
                "suspicion_level": f_sev,
                "input_crop_path": timeline_plot_path,
                "input_size": [self.SAMPLE_RATE, 1],
                "gradcam_overlay_path": None,
                "padded_ratio": 0.0,
                "unreliable_pose_warning": False,
                "logits": matched_seg.get("logits") or {},
                "xai_metrics": {},
            }

            frame_records.append(
                {
                    "frame_index": frame_idx,
                    "frame_path": frame_rec.get("frame_path", ""),
                    "evaluated": True,
                    "not_applicable": False,
                    "fake_probability": f_prob,
                    "real_probability": r_prob,
                    "suspicion_level": f_sev,
                    "peak_face_id": seg_label,
                    "faces": [pseudo_entry],
                    "timeline_plot_path": timeline_plot_path,
                    "wav_path": str(wav_path.resolve()),
                    "matched_segment": matched_seg,
                    "audio_metrics": {
                        "duration_sec": duration_s,
                        "sample_rate_hz": self.SAMPLE_RATE,
                        "segments_total": len(segments),
                        "segments_evaluated": len(eval_segments),
                        "mean_audio_fake_probability": mean_seg,
                        "max_audio_fake_probability": max_seg,
                        "segments": segments,
                    },
                    "lip_sync": lip_info,
                }
            )

        return {
            "detector_id": self.detector_id,
            "display_name": self.display_name,
            "paradigm": self.paradigm,
            "input_size": self.input_size,
            "weights_path": self.loaded_weights_path,
            "device_used": str(self.device),
            "frames": frame_records,
            "summary": {
                "applicable": True,
                "frames_evaluated": len(frame_records),
                "segments_total": len(segments),
                "segments_evaluated": len(eval_segments),
                "audio_duration_sec": duration_s,
                "timeline_plot_path": timeline_plot_path,
                "wav_path": str(wav_path.resolve()),
                "lip_sync_checked_frames": lip_applicable_cnt,
                "lip_sync_mismatch_frames": lip_mismatch_cnt,
                "mean_fake_probability": mean_seg,
                "max_fake_probability": max_seg,
                "topk_fake_probability": topk_seg,
                "suspicion_level": compute_suspicion_level(mean_seg),
            },
        }
