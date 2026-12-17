from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from .dossier_builder import build_forensic_dossier
from .fusion_engine import MultimodalFusionEngine, reverify_evidence_hashes
from .i18n import get_template_labels, localize_dossier
from .report_renderer import export_forensic_package, render_forensic_html


def run_module5_fusion(
    m2_manifest: Dict[str, Any],
    m3_manifest: Optional[Dict[str, Any]] = None,
    m4_manifest: Optional[Dict[str, Any]] = None,
    source_path: Optional[str] = None,
    baseline_hashes: Optional[Dict[str, Any]] = None,
    raw_metadata: Optional[Dict[str, Any]] = None,
    m4_error: Optional[str] = None,
) -> Dict[str, Any]:
    """Run lightweight multimodal decision fusion across Modules 1–4 for live Dashboard display."""
    resolved_source = source_path or (m2_manifest.get("forensics_metadata") or {}).get("source_path")
    engine = MultimodalFusionEngine()
    return engine.evaluate(
        source_path=resolved_source,
        baseline_hashes=baseline_hashes,
        raw_metadata=raw_metadata,
        m2_manifest=m2_manifest,
        m3_manifest=m3_manifest,
        m4_manifest=m4_manifest,
        m4_error=m4_error,
    )


def generate_forensic_report_package(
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
    output_dir: Optional[str] = None,
    m4_error: Optional[str] = None,
    language: str = "en",
) -> Dict[str, Any]:
    """Build the 9-section forensic dossier and export PDF + HTML + JSON artifacts (in EN or VI)."""
    dossier = build_forensic_dossier(
        m2_manifest=m2_manifest,
        m3_manifest=m3_manifest,
        m4_manifest=m4_manifest,
        source_path=source_path,
        original_filename=original_filename,
        baseline_hashes=baseline_hashes,
        raw_metadata=raw_metadata,
        applied_settings=applied_settings,
        admin_metadata=admin_metadata,
        fusion_result=fusion_result,
        m4_error=m4_error,
    )

    if output_dir is None:
        case_root = (m2_manifest.get("artifacts_directory") or {}).get("root")
        if case_root:
            target_dir = Path(case_root) / "module5"
        else:
            case_id = (m2_manifest.get("forensics_metadata") or {}).get("case_id", "case")
            target_dir = Path("data/processed") / str(case_id) / "module5"
    else:
        target_dir = Path(output_dir)

    export_info = export_forensic_package(
        dossier=dossier,
        output_dir=str(target_dir),
        language=language,
    )
    return {
        "dossier": dossier,
        "export": export_info,
    }


__all__ = [
    "MultimodalFusionEngine",
    "reverify_evidence_hashes",
    "build_forensic_dossier",
    "localize_dossier",
    "get_template_labels",
    "render_forensic_html",
    "export_forensic_package",
    "run_module5_fusion",
    "generate_forensic_report_package",
]
