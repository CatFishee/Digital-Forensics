from __future__ import annotations

from typing import Any, Dict, List


class Module4ForensicTranslator:
    """
    Plain-English Forensic Translator for Module 4 (Deep Learning & Grad-CAM XAI).
    Supports specialist detectors (`gend`, `sbi`, `commfor`, `audio_spoof`, and extensible models).
    """

    @staticmethod
    def _friendly_level(severity: str) -> str:
        sev = str(severity).lower()
        if sev == "high":
            return "High Suspicion"
        if sev == "medium":
            return "Moderate Suspicion"
        return "Low Suspicion"

    @staticmethod
    def _pct(score: float) -> str:
        return f"{float(score) * 100:.0f}%"

    @staticmethod
    def _format_view_size(peak_face: Dict[str, Any], default_label: str = "input") -> str:
        inp_sz = peak_face.get("input_size")
        if isinstance(inp_sz, (list, tuple)) and len(inp_sz) >= 2:
            return f"{int(inp_sz[0])}x{int(inp_sz[1])}"
        return default_label

    def _interpret_audio_spoof_frame(
        self, display_name: str, frame_rec: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not frame_rec.get("evaluated"):
            na_reason = frame_rec.get("not_applicable_reason") or (
                "Not Applicable — No active speech audio stream was available in this media."
            )
            return {
                "headline": na_reason,
                "severity": "low",
                "findings": [
                    {
                        "title": "Speech Anti-Spoofing Status",
                        "severity": "info",
                        "detail": (
                            f"{display_name} requires a video containing audible speech. "
                            "Static images, videos without an audio track, and silent clips are excluded "
                            "cleanly so they do not skew visual deepfake scores."
                        ),
                    }
                ],
                "user_guidance": "Upload a video with audible speech to run Wav2Vec 2.0 voice anti-spoofing and lip-activity checks.",
            }

        score = float(frame_rec.get("fake_probability") or 0.0)
        sev = str(frame_rec.get("suspicion_level", "low")).lower()
        pct = self._pct(score)
        level = self._friendly_level(sev)
        seg = frame_rec.get("matched_segment") or {}
        audio_m = frame_rec.get("audio_metrics") or {}
        lip = frame_rec.get("lip_sync") or {}

        seg_tag = frame_rec.get("peak_face_id") or "Active Speech Segment"
        if sev == "high":
            headline = (
                f"{level} ({pct}) — {display_name} detected strong synthetic/cloned speech "
                f"signatures in {seg_tag}."
            )
        elif sev == "medium":
            headline = (
                f"{level} ({pct}) — {display_name} flagged moderate voice-synthesis or codec "
                f"anomalies in {seg_tag}."
            )
        else:
            headline = (
                f"{level} ({pct}) — {display_name} found vocal acoustic patterns in {seg_tag} "
                "consistent with bona-fide human speech."
            )

        findings: List[Dict[str, str]] = []
        n_eval = int(audio_m.get("segments_evaluated", 1) or 1)
        n_tot = int(audio_m.get("segments_total", n_eval) or n_eval)
        mean_a = float(audio_m.get("mean_audio_fake_probability", score))
        max_a = float(audio_m.get("max_audio_fake_probability", score))
        dur_s = float(audio_m.get("duration_sec", seg.get("duration_sec", 0.0)) or 0.0)

        findings.append(
            {
                "title": "Wav2Vec 2.0 XLS-R + Spectra-AASIST3 Speech Anti-Spoofing",
                "severity": "alert" if sev == "high" else ("warning" if sev == "medium" else "ok"),
                "detail": (
                    f"Analyzed {n_eval}/{n_tot} evenly spaced 16 kHz speech segment(s) across {dur_s:.1f}s "
                    f"(track average: {self._pct(mean_a)}, peak segment: {self._pct(max_a)}). "
                    "Combines 0.97 high-frequency pre-emphasis with Wav2Vec2-XLS-R-300M and Spectro-Temporal Graph "
                    "Attention (AASIST3) to catch neural vocoder, TTS, and diffusion speech artifacts."
                ),
            }
        )

        p_real = float(frame_rec.get("real_probability", 1.0 - score))
        logits = seg.get("logits") or {}
        fake_logit = logits.get("fake")
        findings.append(
            {
                "title": "Segment Confidence & Logit Margin",
                "severity": "alert" if score >= 0.65 else ("warning" if score >= 0.35 else "ok"),
                "detail": (
                    f"At {seg_tag}: P(Fake Speech) = {score * 100:.1f}% vs. P(Bona-fide) = {p_real * 100:.1f}%"
                    + (f" (raw spoof logit: {float(fake_logit):+.2f})." if fake_logit is not None else ".")
                ),
            }
        )

        if lip.get("applicable"):
            is_mismatch = bool(lip.get("mismatch_warning"))
            findings.append(
                {
                    "title": "Auxiliary Lip-Activity vs. Speech Energy Check",
                    "severity": "warning" if is_mismatch else "ok",
                    "detail": str(lip.get("detail") or "Compared 5-frame burst mouth motion against local 16 kHz speech energy."),
                }
            )
        elif lip:
            findings.append(
                {
                    "title": "Auxiliary Lip-Activity vs. Speech Energy Check",
                    "severity": "info",
                    "detail": str(
                        lip.get("detail")
                        or "No continuously tracked face burst at this timestamp for mouth-motion comparison."
                    ),
                }
            )

        guidance = (
            "How to read the Audio & Lip-Sync Timeline: The top chart plots Wav2Vec 2.0 P(Fake Speech) across up to "
            "6 evenly spaced 5s segments (Red >= 65%, Yellow 35-65%, Green < 35%). The bottom chart compares 16 kHz "
            "Speech Energy (blue curve) against Module 2 Burst Lip-Activity markers at each sampled frame."
        )
        return {
            "headline": headline,
            "severity": sev,
            "findings": findings,
            "user_guidance": guidance,
        }

    def interpret_detector_frame(
        self, detector_id: str, display_name: str, frame_rec: Dict[str, Any]
    ) -> Dict[str, Any]:
        if detector_id == "audio_spoof":
            return self._interpret_audio_spoof_frame(display_name, frame_rec)
        if not frame_rec.get("evaluated"):
            no_input_msg = (
                f"Not Evaluated — {display_name} found no detectable face in this frame."
                if detector_id in {"sbi", "gend"}
                else f"Not Evaluated — {display_name} had no valid frame input."
            )
            no_input_detail = (
                "Face-swap seam inspection requires at least one detected face crop from Module 2."
                if detector_id == "sbi"
                else (
                    "Face manipulation inspection requires at least one detected face crop from Module 2."
                    if detector_id == "gend"
                    else "No valid frame or face region from Module 2 could be evaluated."
                )
            )
            return {
                "headline": no_input_msg,
                "severity": "low",
                "findings": [
                    {
                        "title": "No Input Available",
                        "severity": "info",
                        "detail": no_input_detail,
                    }
                ],
                "user_guidance": "Inspect a frame containing a clear, unobstructed face from Module 2.",
            }

        score = float(frame_rec.get("fake_probability") or 0.0)
        sev = str(frame_rec.get("suspicion_level", "low")).lower()
        pct = self._pct(score)
        level = self._friendly_level(sev)
        faces = frame_rec.get("faces", []) or []
        peak_gid = frame_rec.get("peak_face_id") or "Full Frame"

        if detector_id == "gend":
            if sev == "high":
                headline = (
                    f"{level} ({pct}) — {display_name} detected strong face manipulation or "
                    f"synthetic facial cues on {peak_gid}."
                )
            elif sev == "medium":
                headline = (
                    f"{level} ({pct}) — {display_name} flagged moderate facial manipulation cues on {peak_gid}. "
                    "Inspect the Grad-CAM heatmap and cross-check with Module 3."
                )
            else:
                headline = (
                    f"{level} ({pct}) — {display_name} found facial features on {peak_gid} "
                    "consistent with authentic imagery."
                )
        elif detector_id == "sbi":
            if sev == "high":
                headline = (
                    f"{level} ({pct}) — {display_name} detected strong face-swap blending seam "
                    f"signatures on {peak_gid}."
                )
            elif sev == "medium":
                headline = (
                    f"{level} ({pct}) — {display_name} flagged moderate face-blending anomalies on {peak_gid}. "
                    "Inspect the Grad-CAM heatmap along the jawline/cheeks and cross-check with Module 3."
                )
            else:
                headline = (
                    f"{level} ({pct}) — {display_name} found natural facial boundary continuity on {peak_gid} "
                    "(no face-swap blending seam detected)."
                )
        else:
            if sev == "high":
                headline = (
                    f"{level} ({pct}) — {display_name} strongly flagged synthetic AI generation "
                    f"patterns on {peak_gid}."
                )
            elif sev == "medium":
                headline = (
                    f"{level} ({pct}) — {display_name} detected moderate AI-synthesis cues on {peak_gid}. "
                    "Inspect the Grad-CAM heatmap and cross-check with Module 3."
                )
            else:
                headline = (
                    f"{level} ({pct}) — {display_name} found the frame patterns consistent with real media."
                )

        findings: List[Dict[str, str]] = []

        # 1. Model-specific forensic check summary
        if detector_id == "gend":
            if sev in {"high", "medium"}:
                findings.append(
                    {
                        "title": "Generalizable Face Manipulation Check (GenD CLIP ViT-L/14)",
                        "severity": "alert" if sev == "high" else "warning",
                        "detail": (
                            "Evaluates a 224x224 upright-aligned 1.3x face crop via L2-normalized CLIP ViT-L/14 "
                            "visual representations to detect unseen deepfake generators, face swaps, and "
                            "localized partial facial edits (eyes, nose, mouth, or skin patches)."
                        ),
                    }
                )
            else:
                findings.append(
                    {
                        "title": "Generalizable Face Manipulation Check (GenD CLIP ViT-L/14)",
                        "severity": "ok",
                        "detail": (
                            "Evaluated the 224x224 upright-aligned 1.3x face crop via CLIP ViT-L/14 "
                            "representations without finding synthetic generation or localized partial-deepfake cues."
                        ),
                    }
                )
        elif detector_id == "sbi":
            if sev in {"high", "medium"}:
                findings.append(
                    {
                        "title": "Face-Swap Blending Seam Check (SBI EfficientNet-B4)",
                        "severity": "alert" if sev == "high" else "warning",
                        "detail": (
                            "Evaluates an unrotated 1.3x raw bounding-box crop (380x380) to expose composite "
                            "mask boundaries, skin-color/lighting transfer mismatches, and warp-interpolation "
                            "transitions between an inserted face core and the surrounding head/neck."
                        ),
                    }
                )
            else:
                findings.append(
                    {
                        "title": "Face-Swap Blending Seam Check (SBI EfficientNet-B4)",
                        "severity": "ok",
                        "detail": (
                            "Inspected the unrotated 380x380 1.3x face crop without finding mask-blending seams, "
                            "color-transfer steps, or geometric warp mismatches across the jawline, cheeks, or brow."
                        ),
                    }
                )
        elif detector_id == "commfor":
            if sev in {"high", "medium"}:
                findings.append(
                    {
                        "title": "Full-Frame AI Synthesis Check (Community Forensics ViT-S/16)",
                        "severity": "alert" if sev == "high" else "warning",
                        "detail": (
                            "Evaluates the uncropped whole frame (384x384) to detect generative noise residuals, "
                            "upsampling fingerprints, and global lighting/texture coherence typical of Diffusion or GAN models."
                        ),
                    }
                )
            else:
                findings.append(
                    {
                        "title": "Full-Frame AI Synthesis Check (Community Forensics ViT-S/16)",
                        "severity": "ok",
                        "detail": (
                            "Evaluated the uncropped 384x384 frame without finding global Diffusion or GAN "
                            "synthesis fingerprints across skin, hair, lighting, or background regions."
                        ),
                    }
                )

        # 2. Confidence & logit margin
        if faces:
            peak_face = max(faces, key=lambda x: float(x.get("fake_probability", 0.0)))
            p_fake = float(peak_face.get("fake_probability", score))
            p_real = float(peak_face.get("real_probability", 1.0 - p_fake))
            logits = peak_face.get("logits") or {}
            fake_logit = logits.get("fake")
            default_sz = (
                "380x380"
                if detector_id == "sbi"
                else ("224x224" if detector_id == "gend" else "384x384")
            )
            view_sz = self._format_view_size(peak_face, default_label=default_sz)

            if p_fake >= 0.85:
                if detector_id == "sbi":
                    reason_tail = " Distinct blending-boundary cues strongly outweigh natural facial transitions."
                elif detector_id == "gend":
                    reason_tail = " Distinct CLIP-space manipulation cues strongly outweigh authentic facial features."
                else:
                    reason_tail = " Strong generative indicators outweigh natural camera noise."
                margin_detail = (
                    f"Model confidence is decisive: P(Fake) = {p_fake * 100:.1f}% vs. P(Real) = {p_real * 100:.1f}%"
                    + (f" (raw fake logit: {float(fake_logit):+.2f})." if fake_logit is not None else ".")
                    + reason_tail
                )
                margin_sev = "alert"
            elif p_fake >= 0.65:
                if detector_id == "sbi":
                    hint_tail = "Check whether Grad-CAM hotspots trace the jawline, cheek perimeter, or nose/eye splice boundary."
                elif detector_id == "gend":
                    hint_tail = "Check whether Grad-CAM hotspots concentrate on altered facial sub-regions (eyes, mouth, skin boundaries)."
                else:
                    hint_tail = "Verify whether Grad-CAM hotspots match unnatural skin, hair, or background details."
                margin_detail = (
                    f"Model leans noticeably toward FAKE (P(Fake) = {p_fake * 100:.1f}% vs. P(Real) = {p_real * 100:.1f}%). "
                    + hint_tail
                )
                margin_sev = "warning"
            elif p_fake >= 0.35:
                margin_detail = (
                    f"Borderline confidence (P(Fake) = {p_fake * 100:.1f}% vs. P(Real) = {p_real * 100:.1f}%). "
                    "Heavy social-media compression, motion blur, or harsh lighting shadows can push scores into this gray zone."
                )
                margin_sev = "warning"
            elif p_fake <= 0.15:
                margin_detail = (
                    f"Model confidence is decisively REAL (P(Real) = {p_real * 100:.1f}% vs. P(Fake) = {p_fake * 100:.1f}%)"
                    + (f" (raw fake logit: {float(fake_logit):+.2f})." if fake_logit is not None else ".")
                )
                margin_sev = "ok"
            else:
                margin_detail = (
                    f"Model leans toward REAL (P(Real) = {p_real * 100:.1f}% vs. P(Fake) = {p_fake * 100:.1f}%), "
                    "with minor low-level anomalies remaining below the manipulation threshold."
                )
                margin_sev = "info"

            findings.append(
                {
                    "title": "Decision Confidence & Logit Margin",
                    "severity": margin_sev,
                    "detail": margin_detail,
                }
            )

            # 3. Grad-CAM spatial attention evidence
            xai = peak_face.get("xai_metrics") or {}
            max_act = float(xai.get("max_activation", 0.0))
            mean_act = float(xai.get("mean_activation", 0.0))
            high_area = float(xai.get("high_activation_area_ratio", 0.0))
            seam_ratio = float(xai.get("seam_focus_ratio", 0.0))

            if max_act > 0.0:
                if sev in {"high", "medium"}:
                    if detector_id == "sbi":
                        seam_clause = (
                            f" Perimeter-to-core focus ratio is {seam_ratio:.2f}x, emphasizing outer face-blending borders."
                            if seam_ratio >= 1.10
                            else " Attention concentrates on internal facial features (eyes, nose bridge, or mouth warp)."
                        )
                        area_note = (
                            f"Grad-CAM localized high-activation zones across {high_area * 100:.1f}% of the {view_sz} face crop "
                            f"at >60% intensity (peak: {max_act:.2f}, mean: {mean_act:.2f}).{seam_clause}"
                        )
                    elif high_area >= 0.20:
                        area_note = (
                            f"Suspect activations span broadly ({high_area * 100:.1f}% of the {view_sz} view at >60% intensity, "
                            f"mean: {mean_act:.2f}, peak: {max_act:.2f}), pointing to pervasive synthetic textures across the face/scene."
                        )
                    else:
                        area_note = (
                            f"Grad-CAM pinpointed concentrated high-activation hotspots ({high_area * 100:.1f}% of the {view_sz} view at >60% intensity, "
                            f"peak: {max_act:.2f}, mean: {mean_act:.2f}). Inspect the warm yellow/red regions (e.g., eyes, mouth, hairlines, or textured edges)."
                        )
                    xai_sev = "warning"
                else:
                    area_note = (
                        f"Activation relative to the FAKE class remains low-risk "
                        f"(mean: {mean_act:.2f}, >60% area: {high_area * 100:.1f}%), consistent with authentic pixel continuity."
                    )
                    xai_sev = "ok"

                findings.append(
                    {
                        "title": "Grad-CAM Spatial Attention Evidence",
                        "severity": xai_sev,
                        "detail": area_note,
                    }
                )

        # 4. Clipping / extreme pose warning
        unreliable_faces = [
            f.get("global_face_id", "Face")
            for f in faces
            if f.get("unreliable_pose_warning") or float(f.get("padded_ratio", 0.0)) > 0.15
        ]
        if unreliable_faces:
            findings.append(
                {
                    "title": "Edge-Clipped or Extreme Angle Face",
                    "severity": "warning",
                    "detail": (
                        f"Input crop(s) for {', '.join(unreliable_faces)} were partially outside the frame "
                        "or at an extreme angle, which can reduce reliability."
                    ),
                }
            )

        if len(faces) > 1:
            parts = [
                f"{f.get('global_face_id', 'Face')}: {self._pct(f['fake_probability'])}"
                for f in faces
            ]
            findings.append(
                {
                    "title": "Per-Face AI Scores" if detector_id in {"sbi", "gend"} else "Per-Region AI Scores",
                    "severity": "info",
                    "detail": ", ".join(parts),
                }
            )

        if detector_id == "gend":
            guidance = (
                "How to read GenD Grad-CAM: Warm yellow/red patches on the 224x224 aligned face crop show "
                "which facial regions (such as eyes, lips, skin patches, or jawlines) pushed the CLIP ViT-L/14 "
                "model toward FAKE. Compare these regions with Module 3's Pixel Grain and Frequency (2D-FFT) maps."
            )
        elif detector_id == "sbi":
            guidance = (
                "How to read SBI Grad-CAM: Warm yellow/red zones on the unrotated 380x380 face crop highlight "
                "where face-swap blending seams, skin-tone mismatches, or landmark warp boundaries pushed the model "
                "toward FAKE. Cross-check these hotspots with Module 3's Face Border & Color and Video Flicker tabs."
            )
        else:
            guidance = (
                "How to read Community Forensics Grad-CAM: Warm yellow/red zones across the 384x384 full frame "
                "highlight where global AI synthesis traces (skin smoothness, hair edges, or background artifacts) "
                "pushed the model toward FAKE. Compare these hotspots with Module 3's Pixel Grain and 2D-FFT results."
            )

        return {
            "headline": headline,
            "severity": sev,
            "findings": findings,
            "user_guidance": guidance,
        }

    def interpret_manifest(self, m4_manifest: Dict[str, Any]) -> Dict[str, Any]:
        exec_sum = m4_manifest.get("execution_summary", {}) or {}
        detectors_active = m4_manifest.get("detectors_executed", []) or []
        detectors_skipped = m4_manifest.get("detectors_skipped", []) or []
        frames = m4_manifest.get("frames_detail", []) or []
        det_summaries = m4_manifest.get("detector_summaries", {}) or {}

        if not detectors_active:
            if detectors_skipped:
                headline = "No Module 4 AI detectors could run (missing checkpoints or load error)."
                detail = ", ".join(
                    f"{d['detector_id']} ({d['reason']})" for d in detectors_skipped
                )
            else:
                headline = "No Module 4 AI detectors are currently registered/active."
                detail = (
                    "Register a detector in `src/module_4/runner.py` (`DETECTOR_REGISTRY`) "
                    "to enable deep learning inference and Grad-CAM."
                )
            return {
                "headline": headline,
                "severity": "low",
                "findings": [
                    {
                        "title": "Module 4 Status",
                        "severity": "info" if not detectors_skipped else "warning",
                        "detail": detail,
                    }
                ],
                "peak_frames": [],
                "multi_frame": len(frames) > 1,
            }

        overall_sev = str(exec_sum.get("overall_suspicion", "low")).lower()
        primary_score = float(
            exec_sum.get(
                "primary_module4_score",
                exec_sum.get("mean_module4_score", exec_sum.get("max_module4_score", 0.0)),
            )
        )
        max_score = float(exec_sum.get("max_module4_score", 0.0))
        mean_score = float(exec_sum.get("mean_module4_score", 0.0))
        level = self._friendly_level(overall_sev)
        primary_pct = self._pct(primary_score)
        peak_pct = self._pct(max_score)

        if overall_sev == "high":
            headline = (
                f"{level} ({primary_pct}) — Deep learning analysis detected strong AI-generated "
                "indicators in this media."
            )
        elif overall_sev == "medium":
            headline = (
                f"{level} ({primary_pct}) — Deep learning analysis flagged moderate suspicion. "
                "Review the Grad-CAM overlays and Module 3 signal clues together."
            )
        else:
            headline = (
                f"{level} ({primary_pct}) — Active deep learning detector scored this media as likely real."
            )

        findings: List[Dict[str, str]] = []
        eval_frames = [f for f in frames if f.get("evaluated")]
        if len(frames) > 1:
            findings.append(
                {
                    "title": "Frame Coverage",
                    "severity": "info",
                    "detail": (
                        f"Evaluated {len(eval_frames)}/{len(frames)} frames "
                        f"(video average: {self._pct(mean_score)}, highest single frame: {peak_pct})."
                    ),
                }
            )

        if len(detectors_active) == 1:
            only_id = detectors_active[0]
            ds = det_summaries.get(only_id, {})
            if ds.get("applicable") is False:
                na_note = ds.get("na_badge") or "Not Applicable"
                det_detail = f"{ds.get('display_name', only_id.upper())}: {na_note}."
            else:
                det_detail = (
                    f"Evaluated using {ds.get('display_name', only_id.upper())} "
                    f"({ds.get('paradigm', 'Deep Learning Forensics')})."
                )
            findings.append(
                {
                    "title": "Active Forensic Model",
                    "severity": "info",
                    "detail": det_detail,
                }
            )
        elif len(detectors_active) > 1:
            model_parts = []
            for d_id in detectors_active:
                ds = det_summaries.get(d_id, {})
                d_name = ds.get("display_name", d_id.upper())
                if ds.get("applicable") is False:
                    model_parts.append(f"{d_name} ({ds.get('na_badge') or 'N/A'})")
                    continue
                d_score = float(
                    ds.get("mean_fake_probability", 0.0)
                    if len(frames) > 1
                    else ds.get("max_fake_probability", 0.0)
                )
                model_parts.append(f"{d_name} ({self._pct(d_score)})")
            findings.append(
                {
                    "title": "Active Forensic Models",
                    "severity": "info",
                    "detail": "Evaluated using " + ", ".join(model_parts) + ".",
                }
            )

        if detectors_skipped:
            findings.append(
                {
                    "title": "Inactive Detectors",
                    "severity": "info",
                    "detail": "Skipped: "
                    + ", ".join(
                        f"{d['detector_id']} ({d['reason']})" for d in detectors_skipped
                    ),
                }
            )

        peak_frames: List[Dict[str, Any]] = []
        for det_id in detectors_active:
            ds = det_summaries.get(det_id, {})
            det_frames = [
                fr
                for fr in frames
                if fr.get("detectors", {}).get(det_id, {}).get("evaluated")
            ]
            if det_frames:
                best_fr = max(
                    det_frames,
                    key=lambda fr: float(
                        fr["detectors"][det_id]["fake_probability"] or 0.0
                    ),
                )
                peak_frames.append(
                    {
                        "label": ds.get("display_name", det_id.upper()),
                        "frame_index": best_fr["frame_index"],
                        "score": float(best_fr["detectors"][det_id]["fake_probability"]),
                        "severity": str(
                            best_fr["detectors"][det_id]["suspicion_level"]
                        ).lower(),
                        "applicable": True,
                    }
                )

        return {
            "headline": headline,
            "severity": overall_sev,
            "findings": findings,
            "peak_frames": peak_frames,
            "multi_frame": len(frames) > 1,
        }
