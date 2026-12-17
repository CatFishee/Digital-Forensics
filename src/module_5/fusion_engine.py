from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import ExifTags, Image

from src.module_1.integrity import calculate_hashes


# Standard toolkit anomaly thresholds used across Modules 3 & 4 (instrument observation layer)
HIGH_THRESHOLD = 0.65
MEDIUM_THRESHOLD = 0.35
STRONG_SINGLE_SPECIALIST_THRESHOLD = 0.82


def _clamp01(val: float) -> float:
    return float(max(0.0, min(1.0, val)))


def _severity_bucket(score: Optional[float]) -> str:
    if score is None:
        return "not_applicable"
    if score >= HIGH_THRESHOLD:
        return "high"
    if score >= MEDIUM_THRESHOLD:
        return "medium"
    return "low"


def _resolve_ffmpeg_exe() -> Optional[str]:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return None


def _probe_fallback_container_metadata(source_path: Optional[str], media_type: str) -> Dict[str, str]:
    """
    Lightweight built-in container & header probe using Pillow (for images) and
    bundled FFmpeg stderr stream inspection (for videos) when external ExifTool
    is not installed on the host workstation.
    """
    if not source_path or not os.path.exists(source_path):
        return {}

    p = Path(source_path)
    attrs: Dict[str, str] = {
        "FileType": p.suffix.lstrip(".").upper() or media_type,
    }

    if media_type == "IMAGE":
        try:
            with Image.open(p) as img:
                attrs["Format"] = str(img.format or attrs["FileType"])
                attrs["ColorMode"] = str(img.mode)
                attrs["ImageSize"] = f"{img.width}x{img.height}"
                exif_obj = img.getexif()
                if exif_obj:
                    tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif_obj.items()}
                    for key in ("Make", "Model", "LensModel", "Software", "DateTime", "Artist"):
                        if key in tag_map and tag_map[key] is not None:
                            val_s = str(tag_map[key]).strip()
                            if val_s and len(val_s) <= 140:
                                attrs[key] = val_s
                info_dict = getattr(img, "info", {}) or {}
                for ik in ("Software", "Comment", "Description", "parameters", "prompt"):
                    if ik in info_dict and ik not in attrs:
                        val_s = str(info_dict[ik]).strip()
                        if val_s and len(val_s) <= 140:
                            attrs[f"Header_{ik}"] = val_s
        except Exception:
            pass
        return attrs

    # Video fallback via bundled ffmpeg -i header inspection
    ffmpeg_exe = _resolve_ffmpeg_exe()
    if not ffmpeg_exe:
        return attrs

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
            creationflags=creationflags,
        )
        stderr_txt = proc.stderr.decode("utf-8", errors="replace")

        dur_m = re.search(r"Duration:\s*([0-9:.]+),\s*start:\s*[0-9.-]+,\s*bitrate:\s*([^\r\n]+)", stderr_txt)
        if dur_m:
            attrs["Duration"] = dur_m.group(1).strip()
            attrs["Bitrate"] = dur_m.group(2).strip()

        enc_m = re.search(r"^\s*encoder\s*:\s*(.+)$", stderr_txt, flags=re.IGNORECASE | re.MULTILINE)
        if enc_m:
            attrs["Encoder"] = enc_m.group(1).strip()[:120]

        vid_m = re.search(r"Stream #\d+:\d+.*?: Video:\s*([^\r\n]+)", stderr_txt)
        if vid_m:
            v_desc = vid_m.group(1).strip()
            attrs["VideoCodec"] = v_desc.split(",")[0].strip()
            res_m = re.search(r"\b(\d{2,5}x\d{2,5})\b", v_desc)
            if res_m:
                attrs["ImageSize"] = res_m.group(1)
            fps_m = re.search(r"(\d+(?:\.\d+)?)\s*fps", v_desc)
            if fps_m:
                attrs["VideoFrameRate"] = f"{fps_m.group(1)} fps"

        aud_m = re.search(r"Stream #\d+:\d+.*?: Audio:\s*([^\r\n]+)", stderr_txt)
        if aud_m:
            a_desc = aud_m.group(1).strip()
            parts = [x.strip() for x in a_desc.split(",")]
            if parts:
                attrs["AudioFormat"] = parts[0]
            if len(parts) >= 2 and "Hz" in parts[1]:
                attrs["AudioSampleRate"] = parts[1]
            if len(parts) >= 3:
                attrs["AudioChannels"] = parts[2]
        else:
            attrs["AudioStream"] = "None (Trackless Video)"
    except Exception:
        pass

    return attrs


def reverify_evidence_hashes(
    source_path: Optional[str],
    baseline_hashes: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    ISO/IEC 27037:2012 Two-Point Chain-of-Custody Integrity Re-Verification.
    Compares freshly computed MD5 and SHA-256 digests of the evidence file on disk
    against the immutable baseline recorded at initial evidence ingestion.
    """
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    base_info = baseline_hashes or {}
    base_md5 = base_info.get("MD5")
    base_sha256 = base_info.get("SHA-256")
    ingested_at_utc = base_info.get("ingested_at_utc")
    upload_buffer_verified = base_info.get("upload_buffer_verified")

    if not source_path or not os.path.exists(source_path):
        return {
            "verified": False,
            "two_point_verified": False,
            "status_code": "SOURCE_UNAVAILABLE",
            "status_label": "UNVERIFIED (Source Path Unavailable)",
            "ingested_at_utc": ingested_at_utc,
            "checked_at_utc": now_utc,
            "upload_buffer_verified": upload_buffer_verified,
            "baseline_md5": base_md5,
            "current_md5": None,
            "baseline_sha256": base_sha256,
            "current_sha256": None,
            "file_size_bytes": None,
        }

    current_hashes = calculate_hashes(source_path) or {}
    cur_md5 = current_hashes.get("MD5")
    cur_sha256 = current_hashes.get("SHA-256")
    size_bytes = os.path.getsize(source_path)

    if base_sha256 and cur_sha256:
        matched = (base_sha256.lower() == cur_sha256.lower()) and (
            not base_md5 or (cur_md5 and base_md5.lower() == cur_md5.lower())
        )
        has_distinct_ingestion = bool(ingested_at_utc)
        if matched:
            label = (
                "VERIFIED MATCH (Ingestion Baseline == Current Disk Bitstream)"
                if has_distinct_ingestion
                else "HASH VERIFIED (Single-Point Session Digest Match)"
            )
            code = "VERIFIED_MATCH" if has_distinct_ingestion else "SINGLE_POINT_MATCH"
        else:
            label = "INTEGRITY ALERT (Hash Mismatch Against Ingestion Baseline)"
            code = "HASH_MISMATCH_ALERT"

        return {
            "verified": bool(matched),
            "two_point_verified": bool(matched and has_distinct_ingestion),
            "status_code": code,
            "status_label": label,
            "ingested_at_utc": ingested_at_utc or "Not Logged Prior to Current Check",
            "checked_at_utc": now_utc,
            "upload_buffer_verified": upload_buffer_verified,
            "baseline_md5": base_md5,
            "current_md5": cur_md5,
            "baseline_sha256": base_sha256,
            "current_sha256": cur_sha256,
            "file_size_bytes": size_bytes,
        }

    return {
        "verified": bool(cur_sha256),
        "two_point_verified": False,
        "status_code": "COMPUTED_AT_REPORTING",
        "status_label": "BASELINE ESTABLISHED AT REPORTING (No Prior Ingestion Log)",
        "ingested_at_utc": None,
        "checked_at_utc": now_utc,
        "upload_buffer_verified": None,
        "baseline_md5": cur_md5,
        "current_md5": cur_md5,
        "baseline_sha256": cur_sha256,
        "current_sha256": cur_sha256,
        "file_size_bytes": size_bytes,
    }


def analyze_metadata_provenance(
    raw_metadata: Optional[Dict[str, Any]],
    media_type: str,
    source_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ISO/IEC 27042 & SWGDE 18-I-001 / 23-V-001 container and EXIF provenance inspection.
    - Falls back automatically to Pillow / bundled FFmpeg stream probing when ExifTool is absent.
    - Separates neutral C2PA/JUMBF Content Credentials containers from explicit AI generation assertions
      (`trainedAlgorithmicMedia`, `SynthID`, etc.) using strict word-boundary matching.
    """
    exiftool_ok = isinstance(raw_metadata, dict) and bool(raw_metadata) and ("Error" not in raw_metadata)

    flat: Dict[str, str] = {}
    if exiftool_ok and isinstance(raw_metadata, dict):
        for k, v in raw_metadata.items():
            short_k = k.split(":")[-1]
            val_s = str(v).strip()
            if val_s and len(val_s) <= 180:
                flat[short_k] = val_s
        extraction_source = "ExifTool"
    else:
        flat = _probe_fallback_container_metadata(source_path=source_path, media_type=media_type)
        extraction_source = "FFmpeg/Pillow Container Probe (ExifTool binary not present on host)"

    if not flat:
        err_detail = (raw_metadata or {}).get("Error", "No readable container attributes.") if isinstance(raw_metadata, dict) else "Metadata unavailable."
        return {
            "exiftool_available": False,
            "extraction_source": "Unavailable",
            "note": str(err_detail),
            "selected_attributes": {},
            "provenance_flags": [
                f"Container metadata inspection unavailable ({err_detail}); provenance omitted from automated assessment."
            ],
            "has_camera_optics_tags": False,
            "has_transcode_or_editor_tags": False,
            "has_c2pa_manifest": False,
            "has_explicit_ai_declaration": False,
        }

    priority_keys = [
        "FileType",
        "Format",
        "MIMEType",
        "ImageSize",
        "ImageWidth",
        "ImageHeight",
        "VideoCodec",
        "CompressorID",
        "VideoFrameRate",
        "Duration",
        "Bitrate",
        "AudioFormat",
        "AudioSampleRate",
        "AudioChannels",
        "AudioStream",
        "Make",
        "Model",
        "LensModel",
        "Software",
        "Encoder",
        "WritingApp",
        "CreateDate",
        "DateTime",
    ]
    selected: Dict[str, str] = {}
    for pk in priority_keys:
        if pk in flat:
            selected[pk] = flat[pk]
    if len(selected) < 8:
        for k, v in flat.items():
            if k not in selected and k not in {"SourceFile", "Directory", "FileName", "FilePermissions"}:
                selected[k] = v
            if len(selected) >= 14:
                break

    # Exclude file paths/names from token matching so user filenames never trigger metadata flags!
    header_only_items = {
        k: v
        for k, v in flat.items()
        if k.lower() not in {"sourcefile", "directory", "filename", "filepermissions"}
    }
    joined_headers = " | ".join(f"{k}={v}" for k, v in header_only_items.items())

    has_camera = any(k in flat for k in ("Make", "Model", "LensModel", "ExposureTime", "FNumber", "ISO"))

    editor_patterns = {
        "Lavf/FFmpeg": r"\b(?:lavf|ffmpeg)\b",
        "HandBrake": r"\bhandbrake\b",
        "Adobe Suite": r"\b(?:adobe|premiere|after\s+effects|photoshop)\b",
        "DaVinci Resolve": r"\bdavinci\b",
        "CapCut": r"\bcapcut\b",
        "Canva": r"\bcanva\b",
        "GIMP": r"\bgimp\b",
    }
    found_editors = [
        label for label, pat in editor_patterns.items() if re.search(pat, joined_headers, flags=re.IGNORECASE)
    ]

    # Neutral C2PA / JUMBF provenance manifest check (used by both genuine Sony/Leica cameras and AI tools)
    has_c2pa = bool(re.search(r"\b(?:c2pa|jumbf|contentcredentials)\b", joined_headers, flags=re.IGNORECASE))

    # Strict explicit algorithmic/AI generation declarations only (word-bounded, excluding filename)
    ai_declaration_patterns = {
        "IPTC/C2PA trainedAlgorithmicMedia": r"\b(?:trainedalgorithmicmedia|compositewithtrainedalgorithmicmedia)\b",
        "Google SynthID": r"\bsynthid\b",
        "Midjourney": r"\bmidjourney\b",
        "Stable Diffusion / ComfyUI": r"\b(?:stable\s+diffusion|comfyui|automatic1111)\b",
        "OpenAI DALL-E / Sora": r"\b(?:dall-e|openai\s+sora)\b",
        "ElevenLabs": r"\belevenlabs\b",
    }
    found_ai_declarations = [
        label
        for label, pat in ai_declaration_patterns.items()
        if re.search(pat, joined_headers, flags=re.IGNORECASE)
    ]

    flags: List[str] = []
    if not exiftool_ok:
        flags.append(
            f"Container attributes extracted via built-in {extraction_source}."
        )
    if found_ai_declarations:
        flags.append(
            f"Explicit algorithmic/generative media declaration found in metadata headers: {', '.join(found_ai_declarations)}."
        )
    elif has_c2pa:
        flags.append(
            "C2PA / JUMBF Content Credentials container detected without an explicit algorithmic-generation assertion "
            "(note: C2PA manifests may be embedded by either authentic C2PA cameras or editing tools; manual signature verification advised)."
        )
    if found_editors:
        flags.append(
            f"Muxing, transcoding, or post-production software signature detected ({', '.join(found_editors)}); "
            "exhibit is an encoded/transcoded derivative rather than an untouched camera sensor dump."
        )
    if not has_camera:
        flags.append(
            f"No optical camera acquisition tags (Make/Model/Lens/Exposure) present in {media_type} headers "
            "(routine in both synthetic media and social-platform re-encoded uploads)."
        )
    else:
        cam_desc = " ".join(x for x in (flat.get("Make", ""), flat.get("Model", "")) if x).strip()
        flags.append(
            f"Optical acquisition header tags present ({cam_desc or 'Camera EXIF'}); EXIF fields are mutable and require signal/neural corroboration."
        )

    return {
        "exiftool_available": exiftool_ok,
        "extraction_source": extraction_source,
        "note": f"Attributes extracted via {extraction_source}.",
        "selected_attributes": selected,
        "provenance_flags": flags,
        "found_editors": found_editors,
        "found_ai_declarations": found_ai_declarations,
        "has_camera_optics_tags": has_camera,
        "has_transcode_or_editor_tags": bool(found_editors),
        "has_c2pa_manifest": has_c2pa,
        "has_explicit_ai_declaration": bool(found_ai_declarations),
    }


def summarize_sample_quality(m2_manifest: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate Module 2 ROI quality, face availability, edge-padding ratios,
    and pose reliability caveats that constrain downstream detectors.
    """
    exec_sum = m2_manifest.get("execution_summary", {}) or {}
    frames = m2_manifest.get("frames_detail", []) or []
    total_frames = int(exec_sum.get("final_frames_analyzed", len(frames)))
    discarded_frames = int(exec_sum.get("discarded_blank_or_extreme_frames", 0))
    total_faces = int(exec_sum.get("total_faces_extracted", 0))

    total_face_instances = 0
    unreliable_face_instances = 0
    max_padded_ratio = 0.0
    frames_with_faces = 0

    for fr in frames:
        faces = fr.get("faces", []) or []
        if faces:
            frames_with_faces += 1
        for f_info in faces:
            total_face_instances += 1
            pad_r = float(f_info.get("padded_ratio", 0.0) or 0.0)
            max_padded_ratio = max(max_padded_ratio, pad_r)
            if bool(f_info.get("unreliable_pose_warning", False)) or pad_r > 0.15:
                unreliable_face_instances += 1

    unreliable_ratio = (
        round(unreliable_face_instances / total_face_instances, 4)
        if total_face_instances > 0
        else 0.0
    )
    severe_pose_caveat = total_face_instances > 0 and unreliable_ratio >= 0.50

    caveats: List[str] = []
    if total_faces == 0:
        caveats.append(
            "No human faces passed geometric landmark verification; face-centric analyzers (SBI, GenD, Boundary, Temporal) "
            "were constrained, placing primary visual reliance on whole-frame analysis."
        )
    if unreliable_face_instances > 0:
        caveats.append(
            f"{unreliable_face_instances}/{total_face_instances} detected face ROI(s) triggered an edge-clipping or extreme profile warning "
            f"(peak border replication ratio: {max_padded_ratio * 100:.1f}%). Perimeter-sensitive scores (SBI & Face-Boundary) were down-weighted accordingly."
        )
    if discarded_frames > 0:
        caveats.append(
            f"{discarded_frames} blank, monochrome, or washed-out frame(s) were filtered out during Module 2 timeline sampling."
        )

    return {
        "frames_analyzed": total_frames,
        "frames_with_faces": frames_with_faces,
        "discarded_blank_frames": discarded_frames,
        "total_faces_extracted": total_faces,
        "unreliable_face_instances": unreliable_face_instances,
        "unreliable_face_ratio": unreliable_ratio,
        "max_padded_ratio": round(max_padded_ratio, 4),
        "severe_pose_caveat": severe_pose_caveat,
        "quality_caveats": caveats,
    }


class MultimodalFusionEngine:
    """
    Module 5 Decision-Support Multimodal Fusion Engine.

    Methodological Foundation:
      - SWGDE 18-I-001 & SWGDE 23-V-001: Produces asymmetric, qualified authentication proposals
        for human examiner review; avoids asserting universal negatives ("100% authentic") and omits
        uncalibrated percentage probabilities from the narrative conclusion.
      - ENFSI BPM-DI-003 & Evaluative Reporting Framework: Separates factual instrument observations
        from evaluative interpretation under competing propositions (H1 vs. H2).
      - ISO/IEC 27037:2012 & ISO/IEC 27042:2015: Enforces two-point Chain-of-Custody hash verification,
        intra-modality vs. orthogonal-modality corroboration rules, and alternative compression hypotheses.
    """

    PROPOSITION_H1 = (
        "H1 (Manipulation / Synthetic Proposition): One or more visual or acoustic streams of the questioned "
        "media contain artificially synthesized, face-swapped, edited, or voice-cloned content."
    )
    PROPOSITION_H2 = (
        "H2 (Authenticity Proposition): The questioned media is an unaltered camera/microphone capture "
        "subjected only to standard acquisition and lossy encoding processes."
    )

    def evaluate(
        self,
        source_path: Optional[str],
        baseline_hashes: Optional[Dict[str, Any]],
        raw_metadata: Optional[Dict[str, Any]],
        m2_manifest: Dict[str, Any],
        m3_manifest: Optional[Dict[str, Any]],
        m4_manifest: Optional[Dict[str, Any]],
        m4_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        media_type = str(
            m2_manifest.get("forensics_metadata", {}).get("media_type", "IMAGE")
        ).upper()
        is_video = media_type == "VIDEO"

        custody = reverify_evidence_hashes(source_path, baseline_hashes)
        provenance = analyze_metadata_provenance(
            raw_metadata=raw_metadata,
            media_type=media_type,
            source_path=source_path,
        )
        quality = summarize_sample_quality(m2_manifest)

        pillar_visual = self._evaluate_visual_dl_pillar(m4_manifest, quality, is_video, m4_error=m4_error)
        pillar_audio = self._evaluate_audio_av_pillar(m4_manifest, is_video, m4_error=m4_error)
        pillar_physical = self._evaluate_physical_pillar(m3_manifest, quality, is_video)

        fusion = self._fuse_pillars(
            pillar_visual=pillar_visual,
            pillar_audio=pillar_audio,
            pillar_physical=pillar_physical,
            provenance=provenance,
            quality=quality,
            m4_enabled=m4_manifest is not None,
            m4_error=m4_error,
        )

        frame_ranking = self._rank_notable_frames(
            m2_manifest=m2_manifest,
            m3_manifest=m3_manifest,
            m4_manifest=m4_manifest,
        )

        return {
            "standards_referenced": [
                "SWGDE 18-I-001 (Best Practices for Image Authentication)",
                "SWGDE 23-V-001 (Best Practices for Digital Video Authentication)",
                "ENFSI BPM-DI-003 (Best Practice Manual for Digital Image Authentication)",
                "ENFSI Guideline for Evaluative Reporting in Forensic Science (Propositions H1/H2)",
                "ISO/IEC 27037:2012 & ISO/IEC 27042:2015 (Digital Evidence Integrity & Interpretation)",
                "NIST SP 800-86 (Forensic Reporting Architecture)",
            ],
            "propositions": {
                "H1": self.PROPOSITION_H1,
                "H2": self.PROPOSITION_H2,
            },
            "m4_error": m4_error,
            "chain_of_custody": custody,
            "metadata_provenance": provenance,
            "sample_quality": quality,
            "pillars": {
                "visual_dl": pillar_visual,
                "audio_av": pillar_audio,
                "physical_signal": pillar_physical,
            },
            "fusion_outcome": fusion,
            "notable_frames": frame_ranking,
        }

    def _evaluate_visual_dl_pillar(
        self,
        m4_manifest: Optional[Dict[str, Any]],
        quality: Dict[str, Any],
        is_video: bool,
        m4_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not m4_manifest:
            reason = (
                f"Module 4 terminated with runtime error: {m4_error}"
                if m4_error
                else "Module 4 Deep Learning framework was disabled by operator configuration."
            )
            return {
                "applicable": False,
                "reason": reason,
                "score": None,
                "severity": "not_applicable",
                "detectors": [],
                "evaluated_count": 0,
                "high_detectors": [],
                "peak_high_detectors": [],
                "elevated_detectors": [],
                "agreement_code": "NOT_EVALUATED",
                "agreement_label": "Runtime Error" if m4_error else "Not Evaluated",
            }

        det_sums = m4_manifest.get("detector_summaries", {}) or {}
        det_exec = m4_manifest.get("detectors_executed", []) or []

        base_weights = {
            "gend": 1.05,
            "sbi": 1.00,
            "commfor": 1.00,
        }

        channels: List[Dict[str, Any]] = []
        weighted_num = 0.0
        weighted_den = 0.0
        rep_scores: List[float] = []
        high_dets: List[str] = []
        peak_high_dets: List[str] = []
        elevated_dets: List[str] = []

        for det_id in det_exec:
            if det_id == "audio_spoof":
                continue
            ds = det_sums.get(det_id, {}) or {}
            if ds.get("applicable") is False:
                continue

            frames_eval = int(ds.get("frames_evaluated", 0) or 0)
            if frames_eval <= 0:
                channels.append(
                    {
                        "detector_id": det_id,
                        "display_name": ds.get("display_name", det_id.upper()),
                        "paradigm": ds.get("paradigm", "Visual Deep Learning"),
                        "evaluated": False,
                        "mean_score": None,
                        "topk_score": None,
                        "max_score": None,
                        "representative_score": None,
                        "reliability_weight": 0.0,
                        "severity": "not_applicable",
                        "note": "No eligible ROI/frame available for this specialist.",
                    }
                )
                continue

            mean_p = _clamp01(float(ds.get("mean_fake_probability", 0.0) or 0.0))
            max_p = _clamp01(float(ds.get("max_fake_probability", mean_p) or 0.0))
            topk_p = _clamp01(float(ds.get("topk_fake_probability", mean_p) or mean_p))
            # Directly align with Module 4's native summary metric (`topk_fake_probability` on multi-frame
            # video matching runner.py, `mean_fake_probability` on single-frame image) — no third formula!
            rep_p = topk_p if (is_video and frames_eval > 1) else mean_p

            w = base_weights.get(det_id, 1.0)
            note = "Standard reliability weight."
            if det_id == "sbi" and quality.get("severe_pose_caveat"):
                w *= 0.65
                note = "Down-weighted (0.65x) due to edge-clipped or extreme-profile face crop caveat."
            elif det_id == "gend" and quality.get("severe_pose_caveat"):
                w *= 0.85
                note = "Moderated (0.85x) due to extreme-profile face crop caveat."

            sev = _severity_bucket(rep_p)
            disp_name = ds.get("display_name", det_id.upper())
            if rep_p >= HIGH_THRESHOLD:
                high_dets.append(disp_name)
            if max_p >= HIGH_THRESHOLD:
                peak_high_dets.append(disp_name)
            if rep_p >= MEDIUM_THRESHOLD or max_p >= HIGH_THRESHOLD:
                elevated_dets.append(disp_name)

            weighted_num += w * rep_p
            weighted_den += w
            rep_scores.append(rep_p)

            channels.append(
                {
                    "detector_id": det_id,
                    "display_name": disp_name,
                    "paradigm": ds.get("paradigm", "Visual Deep Learning"),
                    "evaluated": True,
                    "frames_evaluated": frames_eval,
                    "mean_score": round(mean_p, 4),
                    "topk_score": round(topk_p, 4),
                    "max_score": round(max_p, 4),
                    "representative_score": round(rep_p, 4),
                    "reliability_weight": round(w, 2),
                    "severity": sev,
                    "note": note,
                }
            )

        if weighted_den <= 0.0 or not rep_scores:
            return {
                "applicable": False,
                "reason": "No visual deep learning detector had eligible frames/faces to evaluate.",
                "score": None,
                "severity": "not_applicable",
                "detectors": channels,
                "evaluated_count": 0,
                "high_detectors": [],
                "peak_high_detectors": [],
                "elevated_detectors": [],
                "agreement_code": "NO_ELIGIBLE_ROI",
                "agreement_label": "No Eligible Visual ROI",
            }

        w_mean = weighted_num / weighted_den
        max_spec = max(rep_scores)
        pillar_score = _clamp01(0.50 * max_spec + 0.50 * w_mean)

        spread = max(rep_scores) - min(rep_scores) if len(rep_scores) > 1 else 0.0
        if len(rep_scores) == 1:
            agreement_code = "SINGLE_SPECIALIST"
            agreement = "Single Eligible Visual Specialist"
        elif len(high_dets) == len(rep_scores):
            agreement_code = "CONSENSUS_HIGH"
            agreement = "Multi-Specialist Consensus (High Anomaly)"
        elif len(elevated_dets) == 0:
            agreement_code = "CONSENSUS_LOW"
            agreement = "Multi-Specialist Consensus (Low Anomaly)"
        elif spread >= 0.45:
            agreement_code = "DOMAIN_DIVERGENCE"
            agreement = "Specialist Divergence (Domain-Specific Pattern)"
        else:
            agreement_code = "PARTIAL_AGREEMENT"
            agreement = "Partial Cross-Detector Agreement"

        return {
            "applicable": True,
            "reason": f"Evaluated across {len(rep_scores)} active visual deep learning specialist(s).",
            "score": round(pillar_score, 4),
            "weighted_mean_score": round(w_mean, 4),
            "peak_specialist_score": round(max_spec, 4),
            "severity": _severity_bucket(pillar_score),
            "detectors": channels,
            "evaluated_count": len(rep_scores),
            "high_detectors": high_dets,
            "peak_high_detectors": peak_high_dets,
            "elevated_detectors": elevated_dets,
            "agreement_code": agreement_code,
            "agreement_label": agreement,
        }

    def _evaluate_audio_av_pillar(
        self,
        m4_manifest: Optional[Dict[str, Any]],
        is_video: bool,
        m4_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not is_video:
            return {
                "applicable": False,
                "na_badge": "Image Only",
                "reason": "Static image exhibit contains no audio stream.",
                "score": None,
                "severity": "not_applicable",
            }
        if not m4_manifest:
            badge = "Module 4 Error" if m4_error else "Module 4 Disabled"
            reason = (
                f"Audio anti-spoofing did not run due to Module 4 error: {m4_error}"
                if m4_error
                else "Audio anti-spoofing was not executed because Module 4 was disabled."
            )
            return {
                "applicable": False,
                "na_badge": badge,
                "reason": reason,
                "score": None,
                "severity": "not_applicable",
            }

        ds = (m4_manifest.get("detector_summaries", {}) or {}).get("audio_spoof")
        if not ds:
            return {
                "applicable": False,
                "na_badge": "Detector Deselected",
                "reason": "Audio anti-spoofing specialist was not selected in active settings.",
                "score": None,
                "severity": "not_applicable",
            }

        if ds.get("applicable") is False:
            return {
                "applicable": False,
                "na_badge": ds.get("na_badge") or "Not Applicable",
                "reason": ds.get("not_applicable_reason")
                or "Video contains no active speech stream suitable for vocal anti-spoofing.",
                "score": None,
                "severity": "not_applicable",
            }

        mean_a = _clamp01(float(ds.get("mean_fake_probability", 0.0) or 0.0))
        max_a = _clamp01(float(ds.get("max_fake_probability", mean_a) or 0.0))
        topk_a = _clamp01(float(ds.get("topk_fake_probability", mean_a) or mean_a))
        segs_eval = int(ds.get("segments_evaluated", 0) or 0)
        segs_total = int(ds.get("segments_total", segs_eval) or 0)
        lip_checked = int(ds.get("lip_sync_checked_frames", 0) or 0)
        lip_mismatch = int(ds.get("lip_sync_mismatch_frames", 0) or 0)

        # Use Module 4's native topk_fake_probability when multiple speech segments exist
        rep_a = topk_a if segs_eval > 1 else mean_a
        lip_ratio = (lip_mismatch / lip_checked) if lip_checked > 0 else 0.0
        lip_boost = min(0.06, 0.10 * lip_ratio) if lip_mismatch > 0 else 0.0
        audio_score = _clamp01(rep_a + lip_boost)

        return {
            "applicable": True,
            "na_badge": None,
            "display_name": ds.get("display_name", "Audio Anti-Spoofing & Lip-Sync"),
            "reason": f"Evaluated {segs_eval}/{segs_total} speech segment(s) at 16 kHz mono WAV.",
            "score": round(audio_score, 4),
            "mean_fake_probability": round(mean_a, 4),
            "topk_fake_probability": round(topk_a, 4),
            "max_fake_probability": round(max_a, 4),
            "segments_evaluated": segs_eval,
            "segments_total": segs_total,
            "lip_sync_checked_frames": lip_checked,
            "lip_sync_mismatch_frames": lip_mismatch,
            "timeline_plot_path": ds.get("timeline_plot_path"),
            "severity": _severity_bucket(audio_score),
        }

    def _evaluate_physical_pillar(
        self,
        m3_manifest: Optional[Dict[str, Any]],
        quality: Dict[str, Any],
        is_video: bool,
    ) -> Dict[str, Any]:
        if not m3_manifest:
            return {
                "applicable": False,
                "reason": "Module 3 physical signal manifest unavailable.",
                "score": None,
                "severity": "not_applicable",
                "channels": [],
                "elevated_channels": [],
            }

        es = m3_manifest.get("execution_summary", {}) or {}
        m3_frames = m3_manifest.get("frames_detail", []) or []

        # Re-aggregate Face-Boundary strictly over frames where `boundary_evaluated == True`
        # so face-less frames (0.0) never dilute genuine boundary measurements!
        eval_boundary_scores = [
            float(r["summary"]["boundary_score"])
            for r in m3_frames
            if (r.get("summary") or {}).get("boundary_evaluated")
        ]
        if eval_boundary_scores:
            boundary_applicable = True
            bound_mean = float(np.mean(eval_boundary_scores))
            bound_max = float(np.max(eval_boundary_scores))
            sorted_b = sorted(eval_boundary_scores, reverse=True)
            bound_topk = float(np.mean(sorted_b[: max(1, int(np.ceil(0.30 * len(sorted_b))))]))
        elif int(quality.get("total_faces_extracted", 0)) > 0 and not m3_frames:
            boundary_applicable = True
            bound_mean = float(es.get("mean_boundary_score", 0.0) or 0.0)
            bound_max = float(es.get("max_boundary_score", 0.0) or 0.0)
            bound_topk = bound_mean
        else:
            boundary_applicable = False
            bound_mean = bound_max = bound_topk = 0.0

        eval_temp_scores = [
            float(r["summary"]["temporal_score"])
            for r in m3_frames
            if (r.get("summary") or {}).get("temporal_applicable")
        ]
        temporal_analyzed = bool(es.get("temporal_analyzed", False)) or bool(eval_temp_scores)
        if eval_temp_scores:
            temp_mean = float(np.mean(eval_temp_scores))
            temp_max = float(np.max(eval_temp_scores))
            sorted_t = sorted(eval_temp_scores, reverse=True)
            temp_topk = float(np.mean(sorted_t[: max(1, int(np.ceil(0.30 * len(sorted_t))))]))
        else:
            temp_mean = float(es.get("mean_temporal_score", 0.0) or 0.0)
            temp_max = float(es.get("max_temporal_score", 0.0) or 0.0)
            temp_topk = temp_mean

        noise_list = [float((r.get("summary") or {}).get("noise_score", 0.0)) for r in m3_frames]
        noise_mean = float(es.get("mean_noise_score", 0.0) or 0.0)
        noise_max = float(es.get("max_noise_score", 0.0) or 0.0)
        if noise_list:
            sn = sorted(noise_list, reverse=True)
            noise_topk = float(np.mean(sn[: max(1, int(np.ceil(0.30 * len(sn))))]))
        else:
            noise_topk = noise_mean

        fft_list = [float((r.get("summary") or {}).get("effective_fft_score", 0.0)) for r in m3_frames]
        fft_mean = float(es.get("mean_fft_score", 0.0) or 0.0)
        fft_max = float(es.get("max_fft_score", 0.0) or 0.0)
        if fft_list:
            sf = sorted(fft_list, reverse=True)
            fft_topk = float(np.mean(sf[: max(1, int(np.ceil(0.30 * len(sf))))]))
        else:
            fft_topk = fft_mean

        raw_channels = [
            {
                "channel_id": "boundary",
                "name": "Face-Boundary Blending & Lab Chrominance",
                "applicable": boundary_applicable,
                "mean_score": bound_mean,
                "topk_score": bound_topk,
                "max_score": bound_max,
                "weight": 0.65 if quality.get("severe_pose_caveat") else 1.00,
            },
            {
                "channel_id": "temporal",
                "name": "5-Frame Burst Temporal Flicker & Landmark Jitter",
                "applicable": is_video and temporal_analyzed,
                "mean_score": temp_mean,
                "topk_score": temp_topk,
                "max_score": temp_max,
                "weight": 1.05,
            },
            {
                "channel_id": "noise",
                "name": "5x5 SRM High-Pass Pixel Grain Consistency",
                "applicable": True,
                "mean_score": noise_mean,
                "topk_score": noise_topk,
                "max_score": noise_max,
                "weight": 0.90,
            },
            {
                "channel_id": "fft",
                "name": "2D-FFT Radial 1/f Decay & Periodic Grid Spectrum",
                "applicable": True,
                "mean_score": fft_mean,
                "topk_score": fft_topk,
                "max_score": fft_max,
                "weight": 0.95,
            },
        ]

        formatted: List[Dict[str, Any]] = []
        w_num = 0.0
        w_den = 0.0
        active_reps: List[float] = []
        elevated: List[str] = []

        for ch in raw_channels:
            if not ch["applicable"]:
                formatted.append(
                    {
                        "channel_id": ch["channel_id"],
                        "name": ch["name"],
                        "applicable": False,
                        "mean_score": None,
                        "topk_score": None,
                        "max_score": None,
                        "representative_score": None,
                        "severity": "not_applicable",
                    }
                )
                continue

            rep = _clamp01(ch["topk_score"]) if is_video else _clamp01(ch["mean_score"])
            sev = _severity_bucket(rep)
            if rep >= MEDIUM_THRESHOLD:
                elevated.append(ch["name"])
            w_num += ch["weight"] * rep
            w_den += ch["weight"]
            active_reps.append(rep)
            formatted.append(
                {
                    "channel_id": ch["channel_id"],
                    "name": ch["name"],
                    "applicable": True,
                    "mean_score": round(ch["mean_score"], 4),
                    "topk_score": round(ch["topk_score"], 4),
                    "max_score": round(ch["max_score"], 4),
                    "representative_score": round(rep, 4),
                    "severity": sev,
                }
            )

        if w_den <= 0.0 or not active_reps:
            return {
                "applicable": False,
                "reason": "No physical signal channels were applicable.",
                "score": None,
                "severity": "not_applicable",
                "channels": formatted,
                "elevated_channels": [],
            }

        w_mean = w_num / w_den
        p_score = _clamp01(0.45 * max(active_reps) + 0.55 * w_mean)
        return {
            "applicable": True,
            "reason": f"Evaluated {len(active_reps)} physical/signal forensic channel(s) on unwarped raw frames.",
            "score": round(p_score, 4),
            "mean_module3_score": round(float(es.get("mean_module3_score", 0.0) or 0.0), 4),
            "max_module3_score": round(float(es.get("max_module3_score", 0.0) or 0.0), 4),
            "severity": _severity_bucket(p_score),
            "channels": formatted,
            "elevated_channels": elevated,
        }

    def _fuse_pillars(
        self,
        pillar_visual: Dict[str, Any],
        pillar_audio: Dict[str, Any],
        pillar_physical: Dict[str, Any],
        provenance: Dict[str, Any],
        quality: Dict[str, Any],
        m4_enabled: bool,
        m4_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        vis_ok = bool(pillar_visual.get("applicable"))
        aud_ok = bool(pillar_audio.get("applicable"))
        phy_ok = bool(pillar_physical.get("applicable"))

        vis_s = float(pillar_visual["score"]) if vis_ok else None
        aud_s = float(pillar_audio["score"]) if aud_ok else None
        phy_s = float(pillar_physical["score"]) if phy_ok else None

        # Heuristic Triage Priority Index [0.0, 1.0] (uncalibrated instrument summary for prioritization)
        if vis_s is not None and aud_s is not None and phy_s is not None:
            weighted_base = 0.52 * vis_s + 0.28 * aud_s + 0.20 * phy_s
            lead_ai = max(vis_s, aud_s)
            composite = _clamp01(max(weighted_base, 0.76 * lead_ai + 0.24 * weighted_base))
        elif vis_s is not None and phy_s is not None:
            weighted_base = 0.74 * vis_s + 0.26 * phy_s
            composite = _clamp01(max(weighted_base, 0.82 * vis_s + 0.18 * phy_s))
        elif aud_s is not None and phy_s is not None:
            weighted_base = 0.72 * aud_s + 0.28 * phy_s
            composite = _clamp01(max(weighted_base, 0.82 * aud_s + 0.18 * phy_s))
        elif vis_s is not None:
            composite = vis_s
        elif phy_s is not None:
            composite = _clamp01(0.85 * phy_s)
        else:
            composite = 0.0

        archetype_code, archetype, archetype_detail = self._classify_manipulation_archetype(
            pillar_visual=pillar_visual,
            pillar_audio=pillar_audio,
            pillar_physical=pillar_physical,
            provenance=provenance,
            composite=composite,
        )

        # Intra-modality vs. Orthogonal-modality Corroboration Analysis
        vis_eval_cnt = int(pillar_visual.get("evaluated_count", 0) or 0)
        vis_high_cnt = len(pillar_visual.get("high_detectors", []))
        vis_elev_cnt = len(pillar_visual.get("elevated_detectors", []))
        vis_peak_spec = float(pillar_visual.get("peak_specialist_score", 0.0) or 0.0) if vis_ok else 0.0

        aud_high = aud_s is not None and aud_s >= HIGH_THRESHOLD
        aud_strong = aud_s is not None and aud_s >= STRONG_SINGLE_SPECIALIST_THRESHOLD
        phy_corroborated = phy_s is not None and phy_s >= MEDIUM_THRESHOLD

        # Corroboration conditions for proposing AUTHENTICATION_NEGATIVE:
        #   1. Cross-modal corroboration: (Visual elevated/high + Audio high) OR (Visual high + Physical elevated)
        #   2. Multi-specialist visual consensus: >= 2 visual specialists simultaneously high
        #   3. Orthogonal stream high-confidence trigger:
        #        - Acoustic stream strongly synthetic (aud_s >= 0.82 across speech segments), OR
        #        - Single-eligible visual specialist (e.g., faceless AIGC scene where only CommFor can run) >= 0.82, OR
        #        - Explicit IPTC/C2PA `trainedAlgorithmicMedia` / `SynthID` header declaration + elevated signal.
        #   Conversely, if >= 2 visual detectors evaluated the same frames and ONLY 1 visual detector is
        #   moderately high (< 0.85) while all other visual detectors AND audio AND physical are low, we
        #   hold at INDICATIONS_NOTED to guard against single-model false positives!
        uncorroborated_single_visual = (
            vis_eval_cnt >= 2
            and vis_high_cnt == 1
            and vis_elev_cnt == 1
            and vis_peak_spec < 0.86
            and not aud_high
            and not phy_corroborated
        )

        strong_corroborated_manipulation = (
            (vis_high_cnt >= 2)
            or (vis_high_cnt >= 1 and (aud_high or phy_corroborated))
            or (aud_high and (vis_elev_cnt >= 1 or phy_corroborated))
            or aud_strong
            or (vis_eval_cnt == 1 and vis_peak_spec >= STRONG_SINGLE_SPECIALIST_THRESHOLD and not quality.get("severe_pose_caveat"))
            or (provenance.get("has_explicit_ai_declaration") and composite >= MEDIUM_THRESHOLD)
        )

        only_physical_elevated = (
            (vis_s is not None and vis_s < 0.25)
            and (aud_s is None or aud_s < 0.25)
            and (phy_s is not None and phy_s >= MEDIUM_THRESHOLD)
        )

        if m4_error:
            determination_code = "INCONCLUSIVE"
            banner_severity = "medium"
            determination_title = (
                "Inconclusive — Neural Specialist Execution Interrupted (Partial Examination)"
            )
            swgde_conclusion = (
                f"Automated examination could not complete the neural specialist stage due to a runtime error "
                f"({m4_error}). Because physical signal measurements alone cannot reliably disambiguate modern "
                "neural synthesis from benign lossy compression, the proposed determination is rendered Inconclusive "
                "pending full pipeline re-execution and human examiner review."
            )
            enfsi_evaluation = (
                "Due to incomplete neural modality execution, the available physical observations do not provide "
                "sufficient discriminating power between Proposition H1 and Proposition H2."
            )
        elif not m4_enabled and phy_s is not None and phy_s >= MEDIUM_THRESHOLD:
            determination_code = "INCONCLUSIVE"
            banner_severity = "medium"
            determination_title = (
                "Inconclusive — Physical Signal Irregularities Noted Without Neural Corroboration"
            )
            swgde_conclusion = (
                "Signal-level inspection identified spatial, spectral, or noise irregularities on the unedited media; "
                "however, because deep learning specialists (Module 4) were disabled by operator configuration, "
                "manipulation cannot be reliably distinguished from heavy lossy compression or transcoding. "
                "The proposed determination is therefore Inconclusive within the restricted scope."
            )
            enfsi_evaluation = (
                "Within the ENFSI evaluative framework, physical signal anomalies alone do not discriminate "
                "reliably between Proposition H1 and Proposition H2 when neural detectors are omitted."
            )
        elif strong_corroborated_manipulation and not uncorroborated_single_visual and composite >= HIGH_THRESHOLD:
            determination_code = "AUTHENTICATION_NEGATIVE"
            banner_severity = "high"
            determination_title = (
                "Proposed Determination: Anomalies Consistent with Manipulation or Synthetic Generation"
            )
            swgde_conclusion = (
                "Automated multi-layer analysis across container headers, unwarped physical signals, and specialist "
                "neural architectures identified substantive technical anomalies in one or more media streams that are "
                "inconsistent with an unaltered bona-fide capture. Subject to human examiner verification, the findings "
                "support the assessment that the exhibit contains manipulated or synthetically generated content."
            )
            enfsi_evaluation = (
                "Evaluated against competing propositions, the observed forensic indicators are substantially more "
                "compatible with Proposition H1 (synthetic or manipulated content in at least one stream) than with "
                "Proposition H2 (unaltered capture under standard compression)."
            )
        elif (
            composite >= 0.46
            or uncorroborated_single_visual
            or provenance.get("has_explicit_ai_declaration")
            or (vis_high_cnt == 1 and quality.get("severe_pose_caveat"))
        ):
            determination_code = "INDICATIONS_NOTED"
            banner_severity = "medium"
            determination_title = (
                "Proposed Determination: Indications of Potential Manipulation Noted (Qualified — Requires Corroboration)"
            )
            swgde_conclusion = (
                "Automated inspection detected localized or single-channel anomalies suggestive of potential digital "
                "manipulation or synthetic synthesis; however, intra-modality corroboration across independent detectors "
                "is partial or moderated by sample framing/quality constraints. Independent examiner review on the highest "
                "available quality source is recommended before reaching a definitive conclusion."
            )
            enfsi_evaluation = (
                "The forensic observations provide qualified, preliminary support toward Proposition H1 relative to "
                "Proposition H2, tempered by cross-detector divergence or sample conditioning caveats."
            )
        elif composite >= 0.30 or only_physical_elevated or (
            quality.get("total_faces_extracted", 0) == 0 and not vis_ok
        ):
            determination_code = "INCONCLUSIVE"
            banner_severity = "medium"
            determination_title = (
                "Proposed Determination: Inconclusive — Borderline Signals or Compression / Framing Ambiguity"
            )
            swgde_conclusion = (
                "Physical and neural inspections yielded borderline or non-convergent indicators that can plausibly arise "
                "from benign lossy re-encoding, illumination shifts, or subject framing geometry. In accordance with SWGDE "
                "authentication principles, available automated measurements are insufficient to support either manipulation "
                "or unaltered authenticity."
            )
            enfsi_evaluation = (
                "The observed indicators do not meaningfully discriminate between Proposition H1 and Proposition H2 "
                "within current compression and framing tolerances."
            )
        else:
            determination_code = "NO_MANIPULATION_DETECTED"
            banner_severity = "low"
            determination_title = (
                "Proposed Determination: No Evidence of Manipulation Detected (Within Methodological Limits)"
            )
            swgde_conclusion = (
                "Automated examination across cryptographic integrity, unwarped pixel/frequency consistency, and active "
                "neural specialists identified no substantive indicators of face-swapping, synthetic scene generation, or "
                "vocal spoofing. Informed by SWGDE 18-I-001 / 23-V-001 guidelines, it is unlikely the questioned media has "
                "been manipulated or digitally synthesized; however, because it is scientifically impossible to prove a "
                "universal negative, this assessment remains bounded by sample compression and methodological sensitivity."
            )
            enfsi_evaluation = (
                "The absence of detected spatial, spectral, temporal, or acoustic spoofing artifacts aligns with "
                "Proposition H2 (bona-fide capture under standard encoding) rather than Proposition H1, within the "
                "sensitivity limits of the applied toolkit."
            )

        basis_bullets = self._build_basis_bullets(
            pillar_visual=pillar_visual,
            pillar_audio=pillar_audio,
            pillar_physical=pillar_physical,
            provenance=provenance,
            archetype=archetype,
        )
        limitations = self._build_limitations_and_alternatives(
            provenance=provenance,
            quality=quality,
            m4_enabled=m4_enabled,
            m4_error=m4_error,
            uncorroborated_single_visual=uncorroborated_single_visual,
        )

        return {
            "determination_code": determination_code,
            "determination_title": determination_title,
            "banner_severity": banner_severity,
            "composite_risk_index": round(composite, 4),
            "archetype_code": archetype_code,
            "suspected_archetype": archetype,
            "archetype_explanation": archetype_detail,
            "uncorroborated_single_visual": uncorroborated_single_visual,
            "swgde_qualified_conclusion": swgde_conclusion,
            "enfsi_proposition_evaluation": enfsi_evaluation,
            "basis_for_opinion": basis_bullets,
            "limitations_and_alternatives": limitations,
        }

    def _classify_manipulation_archetype(
        self,
        pillar_visual: Dict[str, Any],
        pillar_audio: Dict[str, Any],
        pillar_physical: Dict[str, Any],
        provenance: Dict[str, Any],
        composite: float,
    ) -> Tuple[str, str, str]:
        det_map = {
            d["detector_id"]: d.get("representative_score")
            for d in (pillar_visual.get("detectors") or [])
            if d.get("evaluated") and d.get("representative_score") is not None
        }
        peak_map = {
            d["detector_id"]: d.get("max_score")
            for d in (pillar_visual.get("detectors") or [])
            if d.get("evaluated") and d.get("max_score") is not None
        }
        gend_s = det_map.get("gend")
        sbi_s = det_map.get("sbi")
        comm_s = det_map.get("commfor")
        comm_peak = peak_map.get("commfor")
        aud_s = pillar_audio.get("score") if pillar_audio.get("applicable") else None
        phy_s = pillar_physical.get("score") if pillar_physical.get("applicable") else None

        face_swap_strong = (
            (sbi_s is not None and sbi_s >= 0.55) or (gend_s is not None and gend_s >= 0.60)
        )
        scene_aigc_strong = (comm_s is not None and comm_s >= 0.60) or (
            comm_peak is not None and comm_peak >= 0.70 and aud_s is not None and aud_s >= 0.65
        )
        audio_spoof_strong = aud_s is not None and aud_s >= 0.60

        if scene_aigc_strong and audio_spoof_strong:
            return (
                "MULTIMODAL_AIGC_AV",
                "Multimodal Synthetic Media (Generative Imagery + Synthetic Speech)",
                "Both whole-frame Vision Transformer representations and vocal anti-spoofing graph attention "
                "flagged elevated anomaly levels across sampled frames and speech windows, characteristic of "
                "end-to-end audio-visual generative pipelines.",
            )
        if face_swap_strong and audio_spoof_strong:
            return (
                "COMBINED_FACESWAP_VOICE",
                "Combined Facial Manipulation & Synthetic Speech Anomaly",
                "Face-centric manipulation specialists and speech anti-spoofing concurrently detected synthetic "
                "signatures across both facial regions and the vocal track.",
            )
        if face_swap_strong and (comm_s is None or comm_s < 0.50):
            return (
                "LOCALIZED_FACE_MANIPULATION",
                "Localized Facial Manipulation / Face-Swap Signature",
                "Face-specific detectors (SBI / GenD) flagged localized facial blending or semantic anomalies while "
                "whole-frame scene representations did not exceed global synthesis thresholds.",
            )
        if scene_aigc_strong:
            return (
                "FULL_SCENE_AIGC",
                "Whole-Frame Synthetic Generation (Diffusion / AIGC Signature)",
                "Whole-frame Vision Transformer forensics (Community Forensics ViT) detected global generative texture "
                "or upsampling fingerprints across the scene.",
            )
        if audio_spoof_strong:
            return (
                "ACOUSTIC_SPEECH_SPOOFING",
                "Synthetic / Spoofed Speech Detected (Visual Stream Unflagged)",
                "Vocal spectro-temporal analysis flagged synthetic or cloned speech waveforms, whereas active visual "
                "detectors did not exceed manipulation thresholds on sampled keyframes (consistent with either audio "
                "track spoofing or visual generation outside active visual detector sensitivity).",
            )
        if provenance.get("has_explicit_ai_declaration"):
            return (
                "METADATA_DECLARED_AIGC",
                "Header-Declared Algorithmic Media (IPTC / C2PA / SynthID Assertion)",
                "Container metadata headers explicitly declare algorithmic or generative AI origin.",
            )
        if composite < 0.30:
            return (
                "BASELINE_CONSISTENT",
                "Baseline Consistent — No Substantive Manipulation Indicators",
                "Physical signal measurements and active neural specialists remained below anomaly thresholds across "
                "sampled frames and segments.",
            )
        if phy_s is not None and phy_s >= 0.40 and (not det_map or max(det_map.values()) < 0.35):
            return (
                "SIGNAL_COMPRESSION_ONLY",
                "Physical Signal Irregularity Without Neural Specialist Consensus",
                "High-frequency or pixel-grain variance was noted on raw frames without corroborating neural manipulation "
                "scores—commonly associated with lossy social-media transcoding, sharpening, or sensor noise.",
            )
        return (
            "AMBIGUOUS_PARTIAL",
            "Ambiguous / Partial Anomaly Pattern",
            "Mild or non-convergent deviations were recorded across active analytical modules without forming a "
            "corroborated manipulation signature.",
        )

    def _build_basis_bullets(
        self,
        pillar_visual: Dict[str, Any],
        pillar_audio: Dict[str, Any],
        pillar_physical: Dict[str, Any],
        provenance: Dict[str, Any],
        archetype: str,
    ) -> List[str]:
        bullets: List[str] = [f"Observed Forensic Pattern: {archetype}."]

        if pillar_visual.get("applicable"):
            det_parts = [
                f"{d['display_name']}: mean={d['mean_score']:.3f}, top30%={d['topk_score']:.3f}, peak={d['max_score']:.3f}"
                for d in pillar_visual.get("detectors", [])
                if d.get("evaluated")
            ]
            bullets.append(
                f"Visual Deep Learning Pillar (Index {pillar_visual['score']:.3f} — {pillar_visual['agreement_label']}): "
                + ("; ".join(det_parts) if det_parts else "No active visual scores.")
            )
        else:
            bullets.append(f"Visual Deep Learning Pillar: Not Applicable ({pillar_visual.get('reason')}).")

        if pillar_audio.get("applicable"):
            lip_txt = ""
            if pillar_audio.get("lip_sync_checked_frames", 0) > 0:
                lip_txt = (
                    f"; Lip-Activity vs. Speech Energy mismatches: "
                    f"{pillar_audio['lip_sync_mismatch_frames']}/{pillar_audio['lip_sync_checked_frames']} burst(s)"
                )
            bullets.append(
                f"Speech Anti-Spoofing & Audio-Visual Pillar (Index {pillar_audio['score']:.3f}): "
                f"mean={pillar_audio['mean_fake_probability']:.3f}, top30%={pillar_audio['topk_fake_probability']:.3f}, "
                f"peak={pillar_audio['max_fake_probability']:.3f} across {pillar_audio['segments_evaluated']} evaluated 5s speech segment(s){lip_txt}."
            )
        else:
            bullets.append(
                f"Speech Anti-Spoofing & Audio-Visual Pillar: Excluded cleanly as Not Applicable "
                f"({pillar_audio.get('na_badge', 'N/A')} — {pillar_audio.get('reason')})."
            )

        if pillar_physical.get("applicable"):
            elev = pillar_physical.get("elevated_channels") or []
            elev_txt = (
                f"Elevated physical channels: {', '.join(elev)}."
                if elev
                else "All applicable boundary, temporal, SRM noise, and 2D-FFT spectral metrics remained low."
            )
            bullets.append(
                f"Physical & Signal-Level Pillar (Index {pillar_physical['score']:.3f} on unwarped raw frames): {elev_txt}"
            )

        if provenance.get("provenance_flags"):
            bullets.append(f"Container & Metadata Provenance: {provenance['provenance_flags'][0]}")

        return bullets

    def _build_limitations_and_alternatives(
        self,
        provenance: Dict[str, Any],
        quality: Dict[str, Any],
        m4_enabled: bool,
        m4_error: Optional[str],
        uncorroborated_single_visual: bool,
    ) -> List[str]:
        items: List[str] = [
            "Heuristic Triage Index vs. Calibrated Likelihood Ratios (ENFSI / SWGDE Disclosure): Neural probabilities "
            "and the Toolkit Triage Priority Index [0.000–1.000] are uncalibrated decision-support metrics rather than "
            "population-calibrated Bayesian Likelihood Ratios (LR) with established court error-rate tables; final legal "
            "opinions require qualified human examiner review.",
        ]
        if uncorroborated_single_visual:
            items.append(
                "Single-Detector Visual Divergence Guard: Only one visual specialist exceeded the high-anomaly threshold "
                "while sibling visual detectors and physical checks remained low; determination was held at Indications Noted "
                "to mitigate single-architecture false positives."
            )
        for qc in quality.get("quality_caveats", []):
            items.append(f"Sample Geometry & Framing Constraint: {qc}")

        if provenance.get("has_transcode_or_editor_tags") or not provenance.get("has_camera_optics_tags"):
            items.append(
                "Alternative Compression Hypothesis (ISO/IEC 27042): Lossy platform transcoding (e.g., H.264/AAC social-media "
                "re-encoding or stripped EXIF headers) can both attenuate subtle synthesis traces and introduce benign "
                "quantization artifacts."
            )

        if m4_error:
            items.append(
                f"Incomplete Pipeline Execution Alert: Module 4 encountered a runtime error ({m4_error}); neural deepfake "
                "specialists were not completely evaluated."
            )
        elif not m4_enabled:
            items.append(
                "Scope Restriction Warning: Module 4 neural detectors were disabled by operator configuration; "
                "modern diffusion or neural face-swap manipulations without strong pixel-seam artifacts cannot be excluded."
            )

        items.append(
            "Tool Fitness & Historical Baseline Decommissioning (ISO/IEC 27042 Note): Legacy baselines "
            "Error Level Analysis (ela_analyzer.py) and F3-Net (f3net_detector.py) remain archived in the repository "
            "for comparative documentation only and are excluded from active scoring due to poor generalization on "
            "modern generative rendering and re-compressed web media."
        )
        return items

    def _rank_notable_frames(
        self,
        m2_manifest: Dict[str, Any],
        m3_manifest: Optional[Dict[str, Any]],
        m4_manifest: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        m2_frames = m2_manifest.get("frames_detail", []) or []
        m3_by_idx = {
            int(r.get("frame_index", i + 1)): r
            for i, r in enumerate((m3_manifest or {}).get("frames_detail", []) or [])
        }
        m4_by_idx = {
            int(r.get("frame_index", i + 1)): r
            for i, r in enumerate((m4_manifest or {}).get("frames_detail", []) or [])
        }

        ranked: List[Dict[str, Any]] = []
        for i, f2 in enumerate(m2_frames):
            f_idx = int(f2.get("frame_display_index", i + 1))
            f3 = m3_by_idx.get(f_idx, {})
            f4 = m4_by_idx.get(f_idx, {})

            s3 = float((f3.get("summary") or {}).get("combined_module3_score", 0.0) or 0.0)
            s4_raw = f4.get("ensemble_fake_probability")
            s4 = float(s4_raw) if (f4.get("evaluated") and s4_raw is not None) else None

            combined_rank = (0.72 * s4 + 0.28 * s3) if s4 is not None else s3

            det_scores: Dict[str, Optional[float]] = {}
            for det_id, det_rec in (f4.get("detectors") or {}).items():
                if det_rec.get("evaluated") and det_rec.get("fake_probability") is not None:
                    det_scores[det_id] = round(float(det_rec["fake_probability"]), 4)
                else:
                    det_scores[det_id] = None

            ranked.append(
                {
                    "frame_index": f_idx,
                    "frame_name": Path(f2.get("frame_path", f"frame_{f_idx:05d}.png")).name,
                    "frame_path": f2.get("frame_path"),
                    "annotated_frame_path": f2.get("annotated_frame_path"),
                    "faces_detected": int(f2.get("faces_detected", len(f2.get("faces", []) or []))),
                    "module3_score": round(s3, 4),
                    "module4_score": round(s4, 4) if s4 is not None else None,
                    "combined_rank_score": round(combined_rank, 4),
                    "severity": _severity_bucket(combined_rank),
                    "detector_scores": det_scores,
                }
            )

        ranked.sort(key=lambda item: item["combined_rank_score"], reverse=True)
        return ranked
