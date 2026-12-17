from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .i18n import get_template_labels, localize_dossier


TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
DEFAULT_TEMPLATE_NAME = "forensic_report.html"


def render_forensic_html(dossier: Dict[str, Any], language: str = "en") -> str:
    """Render the self-contained A4 Forensic Analysis Report HTML string in English or Vietnamese."""
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template(DEFAULT_TEMPLATE_NAME)
    localized_dossier = localize_dossier(dossier, language=language)
    labels = get_template_labels(language=language)
    return template.render(dossier=localized_dossier, labels=labels)


def _try_weasyprint_pdf(html_content: str, pdf_path: Path) -> tuple[bool, str]:
    """
    Tier 1 PDF renderer: WeasyPrint (declared in requirements.txt).
    Requires external GTK3/Pango shared libraries on Windows; works out-of-the-box on Linux.
    """
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            import weasyprint  # type: ignore

            weasyprint.HTML(string=html_content).write_pdf(str(pdf_path))
        if pdf_path.exists() and pdf_path.stat().st_size > 512:
            return True, f"WeasyPrint {getattr(weasyprint, '__version__', '')}".strip()
        return False, "WeasyPrint produced an empty output file."
    except Exception as exc:
        return False, f"WeasyPrint unavailable ({exc})"


def _find_chromium_browser() -> Optional[str]:
    """Locate native Microsoft Edge, Google Chrome, or Brave binary for headless PDF printing."""
    candidates: List[str] = []
    for cmd in ("msedge", "chrome", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(cmd)
        if found:
            candidates.append(found)

    program_files = [
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("LOCALAPPDATA", ""),
    ]
    rel_paths = [
        r"Microsoft\Edge\Application\msedge.exe",
        r"Google\Chrome\Application\chrome.exe",
        r"BraveSoftware\Brave-Browser\Application\brave.exe",
    ]
    for base in program_files:
        if not base:
            continue
        for rel in rel_paths:
            full = os.path.join(base, rel)
            if os.path.isfile(full):
                candidates.append(full)

    return candidates[0] if candidates else None


def _try_chromium_headless_pdf(html_path: Path, pdf_path: Path) -> tuple[bool, str]:
    """
    Tier 2 PDF renderer: Native Windows/Desktop Chromium Headless print-to-PDF.
    Uses an isolated temporary `--user-data-dir` so printing succeeds reliably even when
    Microsoft Edge or Google Chrome is already open on the desktop.
    """
    browser_exe = _find_chromium_browser()
    if not browser_exe:
        return False, "No Chromium-based browser (Edge/Chrome) found on host."

    html_uri = html_path.resolve().as_uri()
    pdf_abs = str(pdf_path.resolve())

    for headless_flag in ("--headless=new", "--headless"):
        with tempfile.TemporaryDirectory(prefix="df_pdf_profile_") as tmp_profile:
            cmd = [
                browser_exe,
                headless_flag,
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--allow-file-access-from-files",
                "--no-pdf-header-footer",
                f"--user-data-dir={tmp_profile}",
                f"--print-to-pdf={pdf_abs}",
                html_uri,
            ]
            try:
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=45,
                    check=False,
                    creationflags=creationflags,
                )
                if pdf_path.exists() and pdf_path.stat().st_size > 1024:
                    browser_name = Path(browser_exe).stem
                    return True, f"Chromium Headless ({browser_name})"
            except Exception:
                continue

    return False, f"Chromium headless PDF print did not complete ({browser_exe})."


def export_forensic_package(
    dossier: Dict[str, Any],
    output_dir: str,
    filename_stem: Optional[str] = None,
    language: str = "en",
) -> Dict[str, Any]:
    """
    Persist the complete Module 5 Forensic Dossier package to disk:
      1. `module5_forensic_dossier.json` (canonical machine-verifiable audit record)
      2. `<stem>_<LANG>.html` (standalone print-ready A4 HTML report with inline Base64 exhibits)
      3. `<stem>_<LANG>.pdf` (compiled A4 PDF via WeasyPrint or native Edge/Chrome Headless)
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    lang_tag = "VI" if str(language).lower().startswith("vi") else "EN"
    report_id = dossier.get("report_header", {}).get("report_id", "DFR_REPORT")
    safe_stem = filename_stem or f"Forensic_Report_{report_id}_{lang_tag}"

    json_path = out_root / f"module5_forensic_dossier_{report_id}.json"
    html_path = out_root / f"{safe_stem}.html"
    pdf_path = out_root / f"{safe_stem}.pdf"

    # Strip Base64 blobs from the JSON audit manifest so JSON remains lightweight and readable
    dossier_for_json = json.loads(json.dumps(dossier))
    for ex in dossier_for_json.get("visual_exhibits", []) or []:
        for panel in ex.get("panels", []) or []:
            if "data_uri" in panel:
                panel["data_uri"] = "<embedded_in_html_and_pdf>"

    json_path.write_text(
        json.dumps(dossier_for_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    html_content = render_forensic_html(dossier, language=language)
    html_path.write_text(html_content, encoding="utf-8")

    if pdf_path.exists():
        try:
            pdf_path.unlink()
        except Exception:
            pass

    pdf_ok, engine_msg = _try_weasyprint_pdf(html_content, pdf_path)
    if not pdf_ok:
        pdf_ok, chrome_msg = _try_chromium_headless_pdf(html_path, pdf_path)
        engine_used = chrome_msg if pdf_ok else f"Unavailable ({engine_msg}; {chrome_msg})"
    else:
        engine_used = engine_msg

    return {
        "report_id": report_id,
        "language": lang_tag,
        "output_dir": str(out_root.resolve()),
        "json_path": str(json_path.resolve()),
        "html_path": str(html_path.resolve()),
        "pdf_path": str(pdf_path.resolve()) if pdf_ok and pdf_path.exists() else None,
        "pdf_available": bool(pdf_ok and pdf_path.exists()),
        "pdf_engine": engine_used,
    }
