from __future__ import annotations

import base64
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import platform
from typing import Any, Dict, List, Optional

from PIL import Image
import torch

from .fusion_engine import MultimodalFusionEngine


def _encode_image_data_uri(image_path: Optional[str], max_dim: int = 760) -> Optional[str]:
    """
    Convert an artifact image on disk into a self-contained Base64 data URI
    resized cleanly for crisp A4 PDF/HTML forensic exhibits without bloated file sizes.
    """
    if not image_path or not os.path.exists(image_path):
        return None
    try:
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                rgb = rgb.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=88, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _format_bytes(num_bytes: Optional[int]) -> str:
    if num_bytes is None:
        return "N/A"
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{num_bytes:,} bytes ({val:.2f} {unit})" if unit != "B" else f"{num_bytes:,} bytes"
        val /= 1024.0
    return f"{num_bytes:,} bytes"


def _select_best_m3_visual(frame_m3: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Pick the most informative Module 3 physical diagnostic chart for a given frame."""
    summary = frame_m3.get("summary", {}) or {}
    candidates: List[tuple[float, str, Optional[str], str]] = []

    if summary.get("boundary_evaluated"):
        b_res = frame_m3.get("boundary", {}) or {}
        b_img = b_res.get("boundary_heatmap_path") or b_res.get("boundary_overlay_path")
        candidates.append(
            (
                float(summary.get("boundary_score", 0.0) or 0.0),
                "Module 3 — Face-Boundary & Chrominance Transition Heatmap",
                b_img,
                f"Boundary Score: {float(summary.get('boundary_score', 0.0)):.3f}",
            )
        )

    if summary.get("temporal_applicable"):
        t_res = frame_m3.get("temporal", {}) or {}
        t_faces = t_res.get("faces", []) or []
        t_img = None
        if t_faces:
            peak_tf = max(t_faces, key=lambda x: float(x.get("temporal_score", 0.0) or 0.0))
            t_img = peak_tf.get("temporal_heatmap_path") or peak_tf.get("temporal_plot_path")
        candidates.append(
            (
                float(summary.get("temporal_score", 0.0) or 0.0),
                "Module 3 — 5-Frame Burst Temporal Texture Flicker Map",
                t_img,
                f"Temporal Score: {float(summary.get('temporal_score', 0.0)):.3f}",
            )
        )

    n_res = frame_m3.get("noise", {}) or {}
    n_img = n_res.get("noise_heatmap_path") or n_res.get("noise_residual_path")
    candidates.append(
        (
            float(summary.get("noise_score", 0.0) or 0.0),
            "Module 3 — 5x5 SRM High-Pass Pixel Grain Dispersion Map",
            n_img,
            f"SRM Noise Score: {float(summary.get('noise_score', 0.0)):.3f}",
        )
    )

    f_faces = frame_m3.get("fft_unwarped_faces", []) or []
    f_full = frame_m3.get("fft_full_frame", {}) or {}
    f_img = None
    if f_faces:
        peak_ff = max(f_faces, key=lambda x: float(x.get("fft_score", 0.0) or 0.0))
        f_img = peak_ff.get("fft_radial_plot_path") or peak_ff.get("fft_spectrum_path")
    if not f_img:
        f_img = f_full.get("fft_radial_plot_path") or f_full.get("fft_spectrum_path")
    candidates.append(
        (
            float(summary.get("effective_fft_score", 0.0) or 0.0),
            "Module 3 — 2D-FFT Radial Spectral Decay & Grid Analysis",
            f_img,
            f"Effective 2D-FFT Score: {float(summary.get('effective_fft_score', 0.0)):.3f}",
        )
    )

    valid = [c for c in candidates if c[2] and os.path.exists(c[2])]
    if not valid:
        return None
    valid.sort(key=lambda c: c[0], reverse=True)
    best = valid[0]
    uri = _encode_image_data_uri(best[2])
    if not uri:
        return None
    return {
        "title": best[1],
        "caption": best[3],
        "source_path": best[2],
        "data_uri": uri,
    }


def _collect_visual_exhibits(
    m2_manifest: Dict[str, Any],
    m3_manifest: Optional[Dict[str, Any]],
    m4_manifest: Optional[Dict[str, Any]],
    fusion_result: Dict[str, Any],
    max_key_frames: int = 2,
) -> List[Dict[str, Any]]:
    """
    Assemble traceable Figure Exhibits (Exhibit E-1, E-2, ...) from the highest-salience
    keyframes plus the Audio Anti-Spoofing Timeline when applicable.
    """
    exhibits: List[Dict[str, Any]] = []
    exhibit_counter = 1

    notable = fusion_result.get("notable_frames", []) or []
    selected_indices = [int(item["frame_index"]) for item in notable[:max_key_frames]]

    m2_by_idx = {
        int(f.get("frame_display_index", i + 1)): f
        for i, f in enumerate(m2_manifest.get("frames_detail", []) or [])
    }
    m3_by_idx = {
        int(f.get("frame_index", i + 1)): f
        for i, f in enumerate((m3_manifest or {}).get("frames_detail", []) or [])
    }
    m4_by_idx = {
        int(f.get("frame_index", i + 1)): f
        for i, f in enumerate((m4_manifest or {}).get("frames_detail", []) or [])
    }
    det_sums = (m4_manifest or {}).get("detector_summaries", {}) or {}

    for f_idx in selected_indices:
        f2 = m2_by_idx.get(f_idx, {})
        f3 = m3_by_idx.get(f_idx, {})
        f4 = m4_by_idx.get(f_idx, {})

        panels: List[Dict[str, str]] = []

        # Panel 1: Annotated Frame or Raw Keyframe or Canonical Aligned Face
        primary_img = f2.get("annotated_frame_path")
        primary_title = f"Frame #{f_idx} — Localization & 5-Landmark Geometry"
        if not primary_img or not os.path.exists(primary_img):
            primary_img = f2.get("frame_path")
            primary_title = f"Frame #{f_idx} — Unedited Raw Keyframe"
        uri_p1 = _encode_image_data_uri(primary_img)
        if uri_p1:
            faces_cnt = int(f2.get("faces_detected", len(f2.get("faces", []) or [])))
            panels.append(
                {
                    "title": primary_title,
                    "caption": f"Source: {Path(f2.get('frame_path', f'frame_{f_idx}')).name} (Faces verified: {faces_cnt})",
                    "data_uri": uri_p1,
                }
            )

        # Panel 2: Best Module 3 Physical Diagnostic Chart
        if f3:
            m3_vis = _select_best_m3_visual(f3)
            if m3_vis:
                panels.append(m3_vis)

        # Panel 3+: Top Grad-CAM XAI Heatmaps from Module 4 Visual Specialists
        gradcam_candidates: List[tuple[float, str, str, str]] = []
        for det_id, det_rec in (f4.get("detectors") or {}).items():
            if det_id == "audio_spoof" or not det_rec.get("evaluated"):
                continue
            d_name = (det_sums.get(det_id) or {}).get("display_name", det_id.upper())
            for face_item in det_rec.get("faces", []) or []:
                cam_p = face_item.get("gradcam_overlay_path") or face_item.get("input_crop_path")
                if cam_p and os.path.exists(cam_p):
                    prob = float(face_item.get("fake_probability", 0.0) or 0.0)
                    gid = face_item.get("global_face_id", "ROI")
                    gradcam_candidates.append(
                        (
                            prob,
                            f"{d_name} — Grad-CAM XAI ({gid})",
                            cam_p,
                            f"Instrument Anomaly Score: {prob:.3f} ({prob * 100:.1f}%)",
                        )
                    )

        gradcam_candidates.sort(key=lambda x: x[0], reverse=True)
        for _, g_title, g_path, g_cap in gradcam_candidates[:2]:
            g_uri = _encode_image_data_uri(g_path)
            if g_uri:
                panels.append(
                    {
                        "title": g_title,
                        "caption": g_cap,
                        "data_uri": g_uri,
                    }
                )

        if panels:
            exhibits.append(
                {
                    "exhibit_id": f"Exhibit E-{exhibit_counter}",
                    "heading": f"Keyframe #{f_idx} Multi-Layer Visual & XAI Inspection",
                    "panels": panels[:4],
                }
            )
            exhibit_counter += 1

    # Dedicated Audio Anti-Spoofing & Lip-Activity Timeline Exhibit (when applicable)
    audio_pillar = (fusion_result.get("pillars") or {}).get("audio_av", {}) or {}
    tl_path = audio_pillar.get("timeline_plot_path")
    if audio_pillar.get("applicable") and tl_path and os.path.exists(tl_path):
        tl_uri = _encode_image_data_uri(tl_path, max_dim=1100)
        if tl_uri:
            exhibits.append(
                {
                    "exhibit_id": f"Exhibit E-{exhibit_counter}",
                    "heading": "Acoustic Speech Anti-Spoofing & Burst Lip-Activity Timeline",
                    "wide": True,
                    "panels": [
                        {
                            "title": f"{audio_pillar.get('display_name', 'Audio Anti-Spoofing')} (16 kHz Mono Stream)",
                            "caption": (
                                f"Mean Speech Anomaly Score: {audio_pillar['mean_fake_probability']:.3f} | "
                                f"Peak Segment Score: {audio_pillar['max_fake_probability']:.3f} | "
                                f"Lip-Sync Mismatches: {audio_pillar['lip_sync_mismatch_frames']}/{audio_pillar['lip_sync_checked_frames']}"
                            ),
                            "data_uri": tl_uri,
                        }
                    ],
                }
            )

    return exhibits


def build_forensic_dossier(
    m2_manifest: Dict[str, Any],
    m3_manifest: Optional[Dict[str, Any]] = None,
    m4_manifest: Optional[Dict[str, Any]] = None,
    source_path: Optional[str] = None,
    original_filename: Optional[str] = None,
    baseline_hashes: Optional[Dict[str, Any]] = None,
    raw_metadata: Optional[Dict[str, Any]] = None,
    applied_settings: Optional[Dict[str, Any]] = None,
    admin_metadata: Optional[Dict[str, str]] = None,
    fusion_result: Optional[Dict[str, Any]] = None,
    m4_error: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compile a complete, standards-aligned 9-section Digital Multimedia Forensic Dossier
    integrating outputs across Module 1, Module 2, Module 3, and Module 4.
    """
    m2_meta = m2_manifest.get("forensics_metadata", {}) or {}
    resolved_source = source_path or m2_meta.get("source_path")
    resolved_filename = (
        original_filename
        or m2_meta.get("source_file")
        or (Path(resolved_source).name if resolved_source else "questioned_exhibit")
    )
    case_id = str(m2_meta.get("case_id", "CASE_UNSPECIFIED"))
    media_type = str(m2_meta.get("media_type", "IMAGE")).upper()

    if fusion_result is None:
        engine = MultimodalFusionEngine()
        fusion_result = engine.evaluate(
            source_path=resolved_source,
            baseline_hashes=baseline_hashes,
            raw_metadata=raw_metadata,
            m2_manifest=m2_manifest,
            m3_manifest=m3_manifest,
            m4_manifest=m4_manifest,
            m4_error=m4_error,
        )

    now_local = datetime.now().astimezone()
    now_utc = now_local.astimezone(timezone.utc)
    custody = fusion_result["chain_of_custody"]
    sha_prefix = (custody.get("current_sha256") or custody.get("baseline_sha256") or "00000000")[:8].upper()
    report_id = f"DFR-{now_utc.strftime('%Y%m%d-%H%M%S')}-{sha_prefix}"

    admin = admin_metadata or {}
    examiner_name = (admin.get("examiner_name") or "").strip() or (
        "Unassigned (Automated Toolkit Triage — Pending Human Examiner Sign-Off)"
    )
    laboratory_unit = (admin.get("laboratory_unit") or "").strip() or "Digital Media & Deepfake Forensics Laboratory"
    case_ref = (admin.get("case_reference") or "").strip() or case_id
    requesting_party = (admin.get("requesting_authority") or "").strip() or "Internal Investigative / Academic Examination"
    exam_scope = (admin.get("examination_scope") or "").strip() or (
        "Authenticate digital multimedia integrity and evaluate technical indicators of facial manipulation, "
        "full-scene generative synthesis (AIGC), or synthetic voice spoofing."
    )
    examiner_notes = (admin.get("examiner_notes") or "").strip()

    prep_cfg = m2_manifest.get("preprocessing_settings", {}) or {}
    m4_cfg = (m4_manifest or {}).get("module4_settings", {}) or {}
    det_sums = (m4_manifest or {}).get("detector_summaries", {}) or {}
    det_exec = (m4_manifest or {}).get("detectors_executed", []) or []
    det_skip = (m4_manifest or {}).get("detectors_skipped", []) or []

    # Build clean Module 4 specialist table rows (including audio_spoof)
    m4_rows: List[Dict[str, Any]] = []
    for det_id in det_exec:
        ds = det_sums.get(det_id, {}) or {}
        is_app = ds.get("applicable", True) is not False and (
            det_id == "audio_spoof" or int(ds.get("frames_evaluated", 0) or 0) > 0
        )
        crop_spec = ds.get("crop_spec")
        if crop_spec:
            roi_desc = f"{crop_spec['output_size'][0]}x{crop_spec['output_size'][1]} ({crop_spec['crop_mode']}, {crop_spec.get('bbox_margin', 1.0)}x)"
        elif det_id == "audio_spoof":
            roi_desc = "16 kHz Mono PCM (5.0s Windows)"
        else:
            sz = ds.get("input_size", "Native")
            roi_desc = f"Whole-Frame ({sz}x{sz})"

        m4_rows.append(
            {
                "detector_id": det_id,
                "display_name": ds.get("display_name", det_id.upper()),
                "paradigm": ds.get("paradigm", "Deep Learning Specialist"),
                "roi_spec": roi_desc,
                "applicable": bool(is_app),
                "na_badge": ds.get("na_badge") or ("No Face ROI" if not is_app else None),
                "mean_score": round(float(ds.get("mean_fake_probability", 0.0) or 0.0), 4) if is_app else None,
                "max_score": round(float(ds.get("max_fake_probability", 0.0) or 0.0), 4) if is_app else None,
                "topk_score": round(float(ds.get("topk_fake_probability", ds.get("mean_fake_probability", 0.0)) or 0.0), 4)
                if is_app
                else None,
                "suspicion_level": str(ds.get("suspicion_level", "low")).upper() if is_app else "N/A",
                "device_used": ds.get("device_used", m4_cfg.get("device_target", "cpu")),
                "weights_name": Path(str(ds.get("weights_path", ""))).name if ds.get("weights_path") else "Cached Checkpoint",
            }
        )

    exhibits = _collect_visual_exhibits(
        m2_manifest=m2_manifest,
        m3_manifest=m3_manifest,
        m4_manifest=m4_manifest,
        fusion_result=fusion_result,
        max_key_frames=2,
    )

    # Sort frame table chronologically for Section 6/7 traceability
    chronological_frames = sorted(
        fusion_result.get("notable_frames", []),
        key=lambda x: int(x["frame_index"]),
    )

    return {
        "report_header": {
            "report_id": report_id,
            "case_id": case_id,
            "case_reference": case_ref,
            "laboratory_unit": laboratory_unit,
            "examiner_name": examiner_name,
            "requesting_authority": requesting_party,
            "examination_scope": exam_scope,
            "examiner_notes": examiner_notes,
            "generated_at_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "generated_at_local": now_local.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "toolkit_version": "Multimodal Digital & Deepfake Forensics Toolkit v2.0 (2026 Modern Stack)",
        },
        "evidence_item": {
            "original_filename": resolved_filename,
            "working_path": str(resolved_source) if resolved_source else "N/A",
            "media_type": media_type,
            "fps": m2_meta.get("fps"),
            "file_size_display": _format_bytes(custody.get("file_size_bytes")),
            "chain_of_custody": custody,
            "metadata_provenance": fusion_result["metadata_provenance"],
        },
        "methodology_and_environment": {
            "runtime_environment": {
                "os_platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
                "python_version": platform.python_version(),
                "pytorch_version": torch.__version__,
                "compute_device": m4_cfg.get("device_target", "cuda" if torch.cuda.is_available() else "cpu"),
                "module4_execution_mode": m4_cfg.get("execution_mode", "Disabled / Not Executed"),
            },
            "locked_parameters": {
                "face_detector_backend": prep_cfg.get("ai_detector", "RETINAFACE"),
                "confidence_threshold": prep_cfg.get("confidence_threshold", 0.80),
                "display_roi_resolution": prep_cfg.get("canonical_resolution", "256x256"),
                "border_padding_mode": f"BORDER_{str(prep_cfg.get('border_mode', 'replicate')).upper()} (Step-Edge Suppression)",
                "target_keyframes": prep_cfg.get("target_frames_limit", 1),
                "temporal_burst_window": f"{prep_cfg.get('burst_length', 1)} consecutive frames/anchor",
                "gradcam_xai_enabled": bool(m4_cfg.get("gradcam_enabled", (applied_settings or {}).get("m4_gradcam", True))),
            },
            "sample_quality": fusion_result["sample_quality"],
            "decommissioned_baselines_notice": (
                "Per ISO/IEC 27042 tool-fitness validation, historical baselines Error Level Analysis "
                "(src/module_3/ela_analyzer.py) and F3-Net (src/module_4/f3net_detector.py) remain archived in the "
                "repository for comparative documentation only and are excluded from active evidentiary scoring."
            ),
        },
        "module3_findings": {
            "pillar": fusion_result["pillars"]["physical_signal"],
            "translator_summary": (m3_manifest or {}).get("interpretation", {}),
        },
        "module4_findings": {
            "enabled": m4_manifest is not None,
            "m4_error": fusion_result.get("m4_error") or m4_error,
            "visual_pillar": fusion_result["pillars"]["visual_dl"],
            "audio_pillar": fusion_result["pillars"]["audio_av"],
            "specialist_rows": m4_rows,
            "detectors_skipped": det_skip,
            "translator_summary": (m4_manifest or {}).get("interpretation", {}),
        },
        "frame_audit_matrix": chronological_frames,
        "visual_exhibits": exhibits,
        "evaluative_synthesis": {
            "propositions": fusion_result["propositions"],
            "outcome": fusion_result["fusion_outcome"],
            "standards_referenced": fusion_result["standards_referenced"],
        },
        "audit_manifests": {
            "case_root": (m2_manifest.get("artifacts_directory") or {}).get("root", "N/A"),
            "module2_manifest": m2_manifest.get("manifest_path", "preprocessing_manifest.json"),
            "module3_manifest": ((m3_manifest or {}).get("artifacts_directory") or {}).get("manifest", "N/A"),
            "module4_manifest": ((m4_manifest or {}).get("artifacts_directory") or {}).get("manifest", "N/A"),
        },
    }
