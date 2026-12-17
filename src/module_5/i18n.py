from __future__ import annotations

import copy
from typing import Any, Dict


TEMPLATE_LABELS: Dict[str, Dict[str, str]] = {
    "en": {
        "html_lang": "en",
        "doc_title_prefix": "Automated Forensic Analysis Report",
        "report_main_title": "AUTOMATED MULTIMEDIA FORENSIC ANALYSIS REPORT",
        "report_subtitle": (
            "Decision-Support Dossier — Structure Informed by SWGDE (18-I-001 / 23-V-001), "
            "ENFSI (BPM-DI-003), and ISO/IEC 27037 & 27042"
        ),
        "dossier_id_label": "Analysis Report ID",
        "exec_kicker": "Proposed Automated Determination (Decision-Support — Subject to Human Examiner Review)",
        "chip_triage_label": "Heuristic Triage Index",
        "chip_triage_sub": "Scale 0.000–1.000 (Uncalibrated)",
        "chip_visual_label": "Visual Deep Learning",
        "chip_audio_label": "Audio & Lip-Sync",
        "chip_audio_windows": "speech window(s)",
        "chip_audio_excluded": "Excluded from denominator",
        "chip_physical_label": "Physical Signal (Raw)",
        "chip_physical_sub": "Unwarped Boundary / SRM / FFT",
        "sec1_title": "1. Administrative Information & Examination Scope",
        "lbl_case_ref": "Case / Request Reference",
        "lbl_session_id": "Internal Session ID",
        "lbl_req_auth": "Requesting Party / Context",
        "lbl_examiner": "Assigned Examiner / Unit",
        "lbl_timestamp": "Report Generation Timestamp",
        "lbl_scope": "Mandate & Examination Scope",
        "lbl_notes": "Examiner Bench Notes",
        "sec2_title": "2. Evidence Inventory & Two-Point Chain-of-Custody Integrity (ISO/IEC 27037:2012)",
        "lbl_filename": "Submitted Exhibit Filename",
        "lbl_filesize": "Exact Byte Size",
        "lbl_ingest_md5": "Ingestion Baseline MD5",
        "lbl_ingest_sha": "Ingestion Baseline SHA-256",
        "lbl_reverify_sha": "Reporting Re-Verification SHA-256",
        "lbl_integrity_status": "Bitstream Integrity Status",
        "lbl_ingested_at": "Ingested",
        "lbl_reverified_at": "Re-verified",
        "sec3_title": "3. Container Structure & Metadata Provenance (Module 1)",
        "th_tag": "Container / Header Tag",
        "th_val": "Observed Value",
        "sec4_title": "4. Methodology, Locked Parameters & Sample Quality Audit (Module 2)",
        "lbl_workstation": "Workstation & Runtime",
        "lbl_locked_cfg": "Locked ROI & Sampling Config",
        "lbl_sample_rel": "Sample & Pose Reliability",
        "lbl_tool_val": "Tool Validation Note (ISO 27042)",
        "sec5_title": "5. Physical & Signal-Level Forensic Observations (Module 3 — Unwarped Frames)",
        "sec5_sub": (
            "Factual instrument measurements computed strictly on unedited raw keyframes and "
            "consecutive 5-frame bursts (no affine resampling)."
        ),
        "th_phy_name": "Physical Forensic Analyzer",
        "th_status": "Status",
        "th_mean": "Mean",
        "th_topk": "Top-30%",
        "th_peak": "Peak",
        "th_tier": "Signal Tier",
        "txt_evaluated": "Evaluated",
        "txt_not_applicable": "Not Applicable",
        "sec6_title": "6. Specialist Neural & Acoustic Anti-Spoofing Observations (Module 4 & XAI)",
        "sec6_disabled": "Module 4 Deep Learning framework was not active for this run.",
        "sec6_sub_prefix": "Execution Mode",
        "sec6_sub_note": "Values below represent uncalibrated instrument anomaly scores P(Fake) in [0, 1] (not Likelihood Ratios).",
        "th_det": "Specialist Detector",
        "th_paradigm": "Forensic Paradigm & Native Input",
        "th_frame": "Frame",
        "th_keyframe": "Keyframe File",
        "th_faces": "Faces",
        "th_m3": "Module 3 (Raw)",
        "th_m4": "Module 4 (AI Mean)",
        "th_priority": "Triage Priority",
        "sec7_title": "7. Key Visual & Explainable AI (Grad-CAM / Spectral / Timeline) Exhibits",
        "sec8_title": "8. Multimodal Evaluative Synthesis & Methodological Limitations (ENFSI / SWGDE)",
        "lbl_props_header": "Competing Propositions Examined (ENFSI Evaluative Framework):",
        "lbl_eval_weight": "Evaluative Assessment:",
        "lbl_basis_header": "Basis for Automated Assessment (Cross-Modal Observations):",
        "lbl_limits_header": "Methodological Limitations & Alternative Hypotheses (ISO/IEC 27042 / SWGDE):",
        "sec9_title": "9. Proposed Authentication Conclusion & Human Examiner Review Sign-Off",
        "lbl_proposed_op": "Proposed Automated Determination",
        "sign_examiner_role": "Examining Forensic Analyst (Human Review & Adoption)",
        "sign_reviewer_role": "Independent Technical Peer Reviewer (SWGDE QA)",
        "sign_reviewer_line1": "Reviewer Name & Signature: ___________________________",
        "sign_reviewer_line2": "Review Date / Verification Status: ____________________",
        "footer_audit_dir": "Local Audit Directory (Internal Reference)",
    },
    "vi": {
        "html_lang": "vi",
        "doc_title_prefix": "Báo cáo Phân tích Giám định Pháp y Đa phương tiện",
        "report_main_title": "BÁO CÁO PHÂN TÍCH PHÁP Y ĐA PHƯƠNG TIỆN TỰ ĐỘNG",
        "report_subtitle": (
            "Hồ sơ Hỗ trợ Ra quyết định — Cấu trúc tham chiếu theo chuẩn SWGDE (18-I-001 / 23-V-001), "
            "ENFSI (BPM-DI-003) và ISO/IEC 27037 & 27042"
        ),
        "dossier_id_label": "Mã Hồ sơ Phân tích",
        "exec_kicker": "Nhận định Đề xuất Tự động (Hỗ trợ Quyết định — Cần Giám định viên Con người Phê duyệt)",
        "chip_triage_label": "Chỉ số Ưu tiên Sàng lọc",
        "chip_triage_sub": "Thang 0.000–1.000 (Chưa hiệu chuẩn LR)",
        "chip_visual_label": "Học sâu Hình ảnh (Visual AI)",
        "chip_audio_label": "Âm thanh & Khẩu hình",
        "chip_audio_windows": "đoạn thoại 5s",
        "chip_audio_excluded": "Loại khỏi mẫu số (Không áp dụng)",
        "chip_physical_label": "Tín hiệu Vật lý (Ảnh thô)",
        "chip_physical_sub": "Biên mặt / Nhiễu SRM / Phổ 2D-FFT",
        "sec1_title": "1. Thông tin Hành chính & Phạm vi Giám định",
        "lbl_case_ref": "Mã Vụ việc / Yêu cầu",
        "lbl_session_id": "Mã phiên nội bộ",
        "lbl_req_auth": "Đơn vị Yêu cầu / Ngữ cảnh",
        "lbl_examiner": "Giám định viên / Đơn vị Thực hiện",
        "lbl_timestamp": "Thời điểm Lập Báo cáo",
        "lbl_scope": "Mục tiêu & Phạm vi Phân tích",
        "lbl_notes": "Ghi chú của Giám định viên",
        "sec2_title": "2. Tiếp nhận Tang vật & Kiểm chứng Mã băm Chuỗi Bảo quản 2 Thời điểm (ISO/IEC 27037:2012)",
        "lbl_filename": "Tên Tệp Tang vật Gốc",
        "lbl_filesize": "Dung lượng Chính xác",
        "lbl_ingest_md5": "Mã băm MD5 Lúc Tiếp nhận (Baseline)",
        "lbl_ingest_sha": "Mã băm SHA-256 Lúc Tiếp nhận (Baseline)",
        "lbl_reverify_sha": "Mã băm SHA-256 Tái kiểm chứng Lúc Xuất Hồ sơ",
        "lbl_integrity_status": "Trạng thái Toàn vẹn Dòng Bit",
        "lbl_ingested_at": "Tiếp nhận lúc",
        "lbl_reverified_at": "Đối chiếu lại lúc",
        "sec3_title": "3. Cấu trúc Container & Nguồn gốc Siêu dữ liệu (Module 1)",
        "th_tag": "Trường Container / EXIF",
        "th_val": "Giá trị Ghi nhận",
        "sec4_title": "4. Phương pháp luận, Cấu hình Đã Khóa & Kiểm định Chất lượng Mẫu (Module 2)",
        "lbl_workstation": "Môi trường Máy trạm & Runtime",
        "lbl_locked_cfg": "Cấu hình Khóa ROI & Lấy mẫu",
        "lbl_sample_rel": "Chất lượng Mẫu & Độ tin cậy Góc mặt",
        "lbl_tool_val": "Ghi chú Kiểm định Công cụ (ISO 27042)",
        "sec5_title": "5. Kết quả Đo đạc Tín hiệu Vật lý trên Khung hình Thô (Module 3)",
        "sec5_sub": (
            "Số liệu đo lường khách quan thực hiện trực tiếp trên khung hình gốc chưa biến đổi "
            "và chuỗi 5 khung hình liên tiếp (không qua nội suy xoay/kéo giãn)."
        ),
        "th_phy_name": "Bộ Phân tích Vật lý / Tín hiệu",
        "th_status": "Trạng thái",
        "th_mean": "Trung bình",
        "th_topk": "Top-30%",
        "th_peak": "Đỉnh (Peak)",
        "th_tier": "Mức Tín hiệu",
        "txt_evaluated": "Đã đo",
        "txt_not_applicable": "Không áp dụng",
        "sec6_title": "6. Kết quả Mô hình Học sâu Chuyên biệt & Chống Giả mạo Giọng nói (Module 4 & XAI)",
        "sec6_disabled": "Khung Học sâu Module 4 không hoạt động trong phiên kiểm tra này.",
        "sec6_sub_prefix": "Chế độ Thực thi",
        "sec6_sub_note": "Các điểm số dưới đây là điểm bất thường đầu ra của mô hình P(Fake) thuộc [0, 1] (chưa hiệu chuẩn Tỷ số Hợp lý LR).",
        "th_det": "Mô hình Chuyên biệt",
        "th_paradigm": "Trường phái Pháp y & Đầu vào Gốc",
        "th_frame": "Frame",
        "th_keyframe": "Tệp Khung hình",
        "th_faces": "Số mặt",
        "th_m3": "Module 3 (Vật lý)",
        "th_m4": "Module 4 (TB AI)",
        "th_priority": "Độ ưu tiên Sàng lọc",
        "sec7_title": "7. Phụ lục Minh chứng Hình ảnh & Giải thích AI (Grad-CAM / Phổ tần số / Biểu đồ Âm thanh)",
        "sec8_title": "8. Tổng hợp Lập luận Đa phương thức & Giới hạn Phương pháp (ENFSI / SWGDE)",
        "lbl_props_header": "Hai Giả thuyết Đối lập Được Xem xét (Khung Đánh giá ENFSI):",
        "lbl_eval_weight": "Nhận định Đối chiếu Giả thuyết:",
        "lbl_basis_header": "Cơ sở Dữ kiện Kỹ thuật (Quan sát Liên phương thức):",
        "lbl_limits_header": "Giới hạn Phương pháp luận & Kịch bản Giải thích Thay thế (ISO/IEC 27042 / SWGDE):",
        "sec9_title": "9. Kết luận Xác thực Đề xuất & Khung Phê duyệt của Giám định viên",
        "lbl_proposed_op": "Kết luận Đề xuất từ Hệ thống",
        "sign_examiner_role": "Giám định viên Pháp y Phụ trách (Xem xét & Phê duyệt)",
        "sign_reviewer_role": "Người Rà soát Kỹ thuật Độc lập (SWGDE Peer Review)",
        "sign_reviewer_line1": "Họ tên & Chữ ký Người rà soát: _______________________",
        "sign_reviewer_line2": "Ngày rà soát / Trạng thái xác nhận: ___________________",
        "footer_audit_dir": "Thư mục Lưu trữ Kiểm toán Nội bộ",
    },
}


_VI_DETERMINATIONS: Dict[str, Dict[str, str]] = {
    "AUTHENTICATION_NEGATIVE": {
        "title": "Nhận định Đề xuất: Phát hiện Dấu hiệu Bất thường Tương thích với Can thiệp hoặc Tổng hợp Nhân tạo (AI)",
        "conclusion": (
            "Phân tích tự động đa tầng trên cấu trúc container, tín hiệu vật lý khung hình thô và các mạng nơ-ron "
            "chuyên biệt đã ghi nhận các bất thường kỹ thuật rõ rệt trên ít nhất một luồng dữ liệu, không tương thích "
            "với một bản ghi gốc tự nhiên chưa qua chỉnh sửa. Đề xuất trình giám định viên xem xét kết luận tư liệu "
            "chứa nội dung đã bị can thiệp cắt ghép hoặc tổng hợp nhân tạo."
        ),
        "enfsi": (
            "Khi đối chiếu giữa hai giả thuyết đối lập, các dấu hiệu pháp y ghi nhận được tương thích mạnh hơn hẳn "
            "với Giả thuyết H1 (có sự can thiệp hoặc tổng hợp AI trên ít nhất một luồng hình/tiếng) so với Giả thuyết H2 "
            "(bản ghi tự nhiên chỉ qua nén tiêu chuẩn)."
        ),
    },
    "INDICATIONS_NOTED": {
        "title": "Nhận định Đề xuất: Ghi nhận Dấu hiệu Nghi vấn Cục bộ (Cần Giám định viên Kiểm chứng Bổ sung)",
        "conclusion": (
            "Hệ thống phát hiện dấu hiệu bất thường cục bộ hoặc chỉ xuất hiện trên một nhánh mô hình đơn lẻ; tuy nhiên "
            "sự đồng thuận chéo giữa các bộ phát hiện trong cùng kênh còn hạn chế hoặc bị ảnh hưởng bởi góc mặt/chất lượng "
            "mẫu. Khuyến nghị giám định viên rà soát thủ công trên tệp nguồn chất lượng cao nhất trước khi kết luận."
        ),
        "enfsi": (
            "Các quan sát bước đầu nghiêng có điều kiện về Giả thuyết H1 so với Giả thuyết H2, nhưng bị giới hạn bởi "
            "sự phân kỳ giữa các mô hình hoặc điều kiện khung hình."
        ),
    },
    "INCONCLUSIVE": {
        "title": "Nhận định Đề xuất: Chưa Đủ Cơ sở Kết luận — Tín hiệu Giáp ranh hoặc Nhiễu Nén / Giới hạn Phạm vi",
        "conclusion": (
            "Các phép đo vật lý và học sâu trả về chỉ số ở vùng giáp ranh, chưa hội tụ hoặc thiếu nhánh kiểm chứng thần kinh "
            "(những biến thiên này cũng có thể sinh ra từ quá trình nén mất mát qua mạng xã hội, ánh sáng yếu hoặc góc quay). "
            "Theo nguyên tắc xác thực của SWGDE, dữ kiện kỹ thuật hiện có chưa đủ cơ sở để khẳng định tư liệu bị giả mạo "
            "hay nguyên bản."
        ),
        "enfsi": (
            "Các dữ kiện thu được không đủ khả năng phân biệt có ý nghĩa giữa Giả thuyết H1 và Giả thuyết H2 trong "
            "ngưỡng dung sai nén và chất lượng mẫu hiện tại."
        ),
    },
    "NO_MANIPULATION_DETECTED": {
        "title": "Nhận định Đề xuất: Không Phát hiện Bằng chứng Can thiệp hay Tổng hợp AI (Trong Giới hạn Phương pháp)",
        "conclusion": (
            "Quá trình kiểm tra toàn vẹn mã băm, tính nhất quán điểm ảnh/tần số trên ảnh thô và các mô hình học sâu "
            "đang kích hoạt không phát hiện dấu hiệu đáng kể của ghép mặt, sinh cảnh AI hay giả mạo giọng nói. "
            "Theo chuẩn SWGDE 18-I-001 / 23-V-001, ít có khả năng tư liệu đã bị chỉnh sửa hoặc tổng hợp số; tuy nhiên, "
            "do về mặt khoa học không thể chứng minh tuyệt đối một mệnh đề phủ định, kết quả này luôn gắn với giới hạn "
            "độ phân giải, mức độ nén và độ nhạy của các công cụ áp dụng."
        ),
        "enfsi": (
            "Việc không xuất hiện các nhiễu giả không gian, phổ tần số, nhấp nháy thời gian hay bất thường âm học "
            "phù hợp với Giả thuyết H2 (ghi nhận tự nhiên qua nén chuẩn) hơn là Giả thuyết H1, trong phạm vi độ nhạy của bộ công cụ."
        ),
    },
}


_VI_ARCHETYPES: Dict[str, tuple[str, str]] = {
    "MULTIMODAL_AIGC_AV": (
        "Tư liệu Tổng hợp Đa phương thức (Hình ảnh AI + Giọng nói Tổng hợp AI)",
        "Cả mô hình Vision Transformer toàn khung cảnh lẫn mạng chú ý đồ thị chống giả mạo giọng nói đều ghi nhận "
        "mức bất thường cao, đặc trưng của các hệ thống sinh video kèm tiếng nói bằng AI (Text-to-Video / Audio-Visual Diffusion).",
    ),
    "COMBINED_FACESWAP_VOICE": (
        "Can thiệp Khuôn mặt Kết hợp Giả mạo Giọng nói",
        "Các mô hình chuyên biệt vùng mặt và mô hình kiểm tra âm học cùng lúc phát hiện dấu hiệu nhân tạo trên cả khuôn mặt lẫn luồng thoại.",
    ),
    "LOCALIZED_FACE_MANIPULATION": (
        "Can thiệp Khuôn mặt Cục bộ / Dấu hiệu Ghép mặt (Face-Swap)",
        "Các mô hình chuyên vùng mặt (SBI / GenD) phát hiện dấu vết hòa trộn ranh giới hoặc bất thường ngữ nghĩa vùng mặt, "
        "trong khi cấu trúc khung cảnh nền xung quanh không vượt ngưỡng sinh toàn cảnh.",
    ),
    "FULL_SCENE_AIGC": (
        "Tổng hợp Hình ảnh Toàn khung bằng AI (Diffusion / AIGC)",
        "Mô hình Vision Transformer toàn khung (Community Forensics ViT) phát hiện dấu vân tay kết cấu sinh ảnh nhân tạo trên phạm vi toàn cảnh.",
    ),
    "ACOUSTIC_SPEECH_SPOOFING": (
        "Phát hiện Giọng nói Tổng hợp / Giả mạo Âm học (Luồng Hình ảnh Không Bị Gắn cờ)",
        "Phân tích phổ - thời gian âm học phát hiện sóng âm thoại tổng hợp hoặc nhái giọng AI, trong khi các mô hình hình ảnh "
        "hiện kích hoạt không vượt ngưỡng bất thường trên các khung hình lấy mẫu (phù hợp với kịch bản lồng tiếng giả hoặc hình ảnh nằm ngoài độ nhạy của bộ dò hình hiện tại).",
    ),
    "METADATA_DECLARED_AIGC": (
        "Tư liệu Khai báo Nguồn gốc AI trong Header (IPTC / C2PA / SynthID)",
        "Siêu dữ liệu bên trong tệp chứa nhãn khai báo trực tiếp rằng tư liệu được tạo bởi thuật toán AI tạo sinh.",
    ),
    "BASELINE_CONSISTENT": (
        "Nhất quán với Mẫu Tự nhiên — Không Ghi nhận Dấu hiệu Can thiệp Đáng kể",
        "Các phép đo tín hiệu vật lý và toàn bộ mô hình học sâu đang kích hoạt đều nằm dưới ngưỡng bất thường.",
    ),
    "SIGNAL_COMPRESSION_ONLY": (
        "Biến thiên Tín hiệu Vật lý Đơn lẻ (Không Có Đồng thuận từ Mô hình Học sâu)",
        "Ghi nhận dao động tần số cao hoặc hạt nhiễu trên khung hình thô nhưng các mô hình AI đều ở mức thấp — thường gặp ở video/ảnh bị nén lại qua mạng xã hội hoặc lọc làm nét.",
    ),
    "AMBIGUOUS_PARTIAL": (
        "Mẫu Biến thiên Giáp ranh / Chưa Hội tụ",
        "Ghi nhận sai lệch nhẹ hoặc phân tán giữa các mô-đun nhưng chưa tạo thành mẫu hình giả mạo rõ ràng.",
    ),
}


_VI_PHYSICAL_CHANNELS: Dict[str, str] = {
    "boundary": "Hòa trộn Viền Khuôn mặt & Lệch màu Da/Cổ (Lab)",
    "temporal": "Nhấp nháy Kết cấu & Rung Mốc mặt qua Chuỗi 5 Frame",
    "noise": "Tính Nhất quán Hạt Nhiễu Cảm biến (Bộ lọc SRM 5x5)",
    "fft": "Phổ Tần số 2D-FFT & Độ suy giảm Tự nhiên 1/f",
}


_VI_AGREEMENTS: Dict[str, str] = {
    "NOT_EVALUATED": "Chưa Đánh giá",
    "NO_ELIGIBLE_ROI": "Không có ROI Hợp lệ",
    "SINGLE_SPECIALIST": "1 Mô hình Hình ảnh Hợp lệ",
    "CONSENSUS_HIGH": "Đồng thuận Đa mô hình (Bất thường Cao)",
    "CONSENSUS_LOW": "Đồng thuận Đa mô hình (Bất thường Thấp)",
    "DOMAIN_DIVERGENCE": "Phân kỳ Chuyên môn (Giả mạo Cục bộ theo Miền)",
    "PARTIAL_AGREEMENT": "Đồng thuận Một phần",
}


_VI_CUSTODY_STATUS: Dict[str, str] = {
    "VERIFIED_MATCH": "KHỚP TOÀN VẸN 2 THỜI ĐIỂM (Mã băm Lúc nạp == Mã băm Hiện tại)",
    "SINGLE_POINT_MATCH": "KHỚP MÃ BĂM PHIÊN HIỆN TẠI",
    "HASH_MISMATCH_ALERT": "CẢNH BÁO SAI LỆCH MÃ BĂM (Tệp đã bị thay đổi!)",
    "SOURCE_UNAVAILABLE": "CHƯA KIỂM CHỨNG (Không tìm thấy đường dẫn tệp)",
    "COMPUTED_AT_REPORTING": "THIẾT LẬP MÃ BĂM TẠI THỜI ĐIỂM LẬP BÁO CÁO",
}


def get_template_labels(language: str = "en") -> Dict[str, str]:
    lang_key = "vi" if str(language).lower().startswith("vi") else "en"
    return TEMPLATE_LABELS[lang_key]


def localize_dossier(dossier: Dict[str, Any], language: str = "en") -> Dict[str, Any]:
    """
    Return a localized copy of `dossier` for HTML/PDF rendering without mutating
    the canonical English forensic audit structure.
    """
    if not str(language).lower().startswith("vi"):
        return dossier

    d = copy.deepcopy(dossier)
    hdr = d.get("report_header", {})
    if hdr.get("examiner_name", "").startswith("Unassigned (Automated"):
        hdr["examiner_name"] = "Chưa chỉ định (Sàng lọc Tự động — Chờ Giám định viên Ký duyệt)"
    if hdr.get("requesting_authority") in {"Internal Investigative / Academic Examination", "Forensic Authentication Review"}:
        hdr["requesting_authority"] = "Kiểm định Xác thực Pháp y Số / Đồ án Học thuật"
    if hdr.get("examination_scope", "").startswith("Authenticate digital multimedia"):
        hdr["examination_scope"] = (
            "Kiểm tra tính toàn vẹn của tư liệu đa phương tiện và đánh giá các dấu hiệu kỹ thuật của ghép mặt (Face-Swap), "
            "tổng hợp hình ảnh/video toàn cảnh bằng AI (AIGC) hoặc giả mạo giọng nói (Voice Spoofing)."
        )

    # Custody status
    custody = d.get("evidence_item", {}).get("chain_of_custody", {})
    c_code = custody.get("status_code", "")
    if c_code in _VI_CUSTODY_STATUS:
        custody["status_label"] = _VI_CUSTODY_STATUS[c_code]

    # Metadata provenance flags
    meta = d.get("evidence_item", {}).get("metadata_provenance", {})
    vi_meta_flags = []
    if not meta.get("exiftool_available") and meta.get("selected_attributes"):
        vi_meta_flags.append(
            "Thuộc tính container/stream được trích xuất bằng bộ dò FFmpeg/Pillow tích hợp sẵn (máy trạm không cài ExifTool rời)."
        )
    if meta.get("has_explicit_ai_declaration"):
        vi_meta_flags.append(
            f"Phát hiện nhãn khai báo nội dung sinh bởi AI trực tiếp trong header tệp: {', '.join(meta.get('found_ai_declarations', []))}."
        )
    elif meta.get("has_c2pa_manifest"):
        vi_meta_flags.append(
            "Phát hiện container chứng thực nguồn gốc C2PA / JUMBF (cần kiểm tra chữ ký chi tiết vì cả máy ảnh thật có C2PA lẫn công cụ chỉnh sửa đều có thể gắn chuẩn này)."
        )
    if meta.get("has_transcode_or_editor_tags"):
        vi_meta_flags.append(
            f"Phát hiện dấu vết phần mềm đóng gói/chuyển mã ({', '.join(meta.get('found_editors', []))}); tệp là bản xuất/nén lại thay vì luồng thô trực tiếp từ cảm biến."
        )
    if not meta.get("has_camera_optics_tags"):
        vi_meta_flags.append(
            "Không có thẻ thông số quang học máy ảnh (Make/Model/Lens/ISO) trong container (thường gặp ở cả tệp do AI sinh ra lẫn video/ảnh tải qua mạng xã hội đã bị tước EXIF)."
        )
    else:
        vi_meta_flags.append(
            "Có thẻ thông tin thiết bị ghi hình quang học trong EXIF; lưu ý rằng thẻ EXIF có thể bị sửa đổi nên luôn cần đối chiếu với tín hiệu vật lý và AI."
        )
    if vi_meta_flags:
        meta["provenance_flags"] = vi_meta_flags

    # Decommissioned baselines notice
    env = d.get("methodology_and_environment", {})
    env["decommissioned_baselines_notice"] = (
        "Theo nguyên tắc kiểm định độ phù hợp công cụ (ISO/IEC 27042), hai phương pháp cơ sở lịch sử là Error Level Analysis "
        "(src/module_3/ela_analyzer.py) và F3-Net (src/module_4/f3net_detector.py) chỉ được lưu trữ tách biệt để đối chiếu "
        "báo cáo học thuật và đã được loại khỏi luồng chấm điểm chính thức do kém hiệu quả trước AI tạo sinh hiện đại."
    )

    # Physical channels
    phy_p = d.get("module3_findings", {}).get("pillar", {})
    for ch in phy_p.get("channels", []) or []:
        cid = ch.get("channel_id", "")
        if cid in _VI_PHYSICAL_CHANNELS:
            ch["name"] = _VI_PHYSICAL_CHANNELS[cid]

    # Visual agreement label
    vis_p = d.get("module4_findings", {}).get("visual_pillar", {})
    ag_code = vis_p.get("agreement_code", "")
    if ag_code in _VI_AGREEMENTS:
        vis_p["agreement_label"] = _VI_AGREEMENTS[ag_code]

    # Evaluative synthesis
    synth = d.get("evaluative_synthesis", {})
    synth["propositions"] = {
        "H1": (
            "Giả thuyết H1 (Can thiệp / Tổng hợp AI): Một hoặc nhiều luồng hình ảnh/âm thanh của tư liệu chứa nội dung "
            "được tổng hợp nhân tạo, ghép mặt, chỉnh sửa cục bộ hoặc nhái giọng bằng AI."
        ),
        "H2": (
            "Giả thuyết H2 (Ghi nhận Tự nhiên): Tư liệu là bản ghi camera/micro gốc, chỉ trải qua quá trình thu nhận "
            "và mã hóa nén mất mát tiêu chuẩn."
        ),
    }

    out = synth.get("outcome", {})
    det_code = out.get("determination_code", "")
    if det_code in _VI_DETERMINATIONS:
        out["determination_title"] = _VI_DETERMINATIONS[det_code]["title"]
        out["swgde_qualified_conclusion"] = _VI_DETERMINATIONS[det_code]["conclusion"]
        out["enfsi_proposition_evaluation"] = _VI_DETERMINATIONS[det_code]["enfsi"]

    arch_code = out.get("archetype_code", "")
    if arch_code in _VI_ARCHETYPES:
        out["suspected_archetype"], out["archetype_explanation"] = _VI_ARCHETYPES[arch_code]

    # Rebuild readable Vietnamese Basis & Limitations cleanly from structured metrics
    aud_p = d.get("module4_findings", {}).get("audio_pillar", {})
    vi_basis = [
        f"Mẫu đặc trưng pháp y ghi nhận: {out.get('suspected_archetype', '')} — {out.get('archetype_explanation', '')}"
    ]
    if vis_p.get("applicable"):
        parts = [
            f"{x['display_name']}: TB={x['mean_score']:.3f}, Top30%={x['topk_score']:.3f}, Đỉnh={x['max_score']:.3f}"
            for x in (vis_p.get("detectors") or [])
            if x.get("evaluated")
        ]
        vi_basis.append(
            f"Trụ cột Học sâu Hình ảnh (Chỉ số {vis_p['score']:.3f} — {vis_p.get('agreement_label', '')}): "
            + "; ".join(parts)
        )
    else:
        vi_basis.append("Trụ cột Học sâu Hình ảnh: Không áp dụng / Chưa được đánh giá trong phiên này.")

    if aud_p.get("applicable"):
        vi_basis.append(
            f"Trụ cột Chống Giả mạo Giọng nói & Khẩu hình (Chỉ số {aud_p['score']:.3f}): "
            f"TB={aud_p['mean_fake_probability']:.3f}, Top30%={aud_p['topk_fake_probability']:.3f}, "
            f"Đỉnh={aud_p['max_fake_probability']:.3f} trên {aud_p['segments_evaluated']} đoạn thoại 5s "
            f"(lệch khẩu hình: {aud_p['lip_sync_mismatch_frames']}/{aud_p['lip_sync_checked_frames']} cụm frame)."
        )
    else:
        vi_basis.append(
            f"Trụ cột Âm thanh & Khẩu hình: Loại khỏi mẫu số do Không áp dụng ({aud_p.get('na_badge', 'N/A')})."
        )

    if phy_p.get("applicable"):
        vi_basis.append(
            f"Trụ cột Tín hiệu Vật lý Khung hình Thô (Chỉ số {phy_p['score']:.3f}): "
            f"Điểm Module 3 TB={phy_p['mean_module3_score']:.3f}, Đỉnh={phy_p['max_module3_score']:.3f}."
        )
    out["basis_for_opinion"] = vi_basis

    sq = env.get("sample_quality", {})
    vi_limits = [
        "Công bố Bản chất Chỉ số Sàng lọc (Chuẩn ENFSI / SWGDE): Các xác suất mạng nơ-ron và Chỉ số Ưu tiên Sàng lọc "
        "[0.000–1.000] là thông số hỗ trợ quyết định chưa qua hiệu chuẩn Tỷ số Hợp lý (Bayesian LR) trên quần thể đối chứng; "
        "kết luận pháp lý cuối cùng cần có sự xem xét và phê duyệt của giám định viên con người.",
    ]
    if out.get("uncorroborated_single_visual"):
        vi_limits.append(
            "Chốt chặn Phân kỳ Đơn mô hình Hình ảnh: Chỉ có 1 mô hình hình ảnh vượt ngưỡng cao trong khi các mô hình hình ảnh "
            "cùng kênh và tín hiệu vật lý đều thấp; hệ thống giữ mức Ghi nhận Nghi vấn Cục bộ để phòng ngừa báo động giả đơn lẻ."
        )
    if sq.get("unreliable_face_instances", 0) > 0:
        vi_limits.append(
            f"Giới hạn Góc mặt & Cắt biên: Có {sq['unreliable_face_instances']} vùng mặt bị cắt sát mép khung hình hoặc góc nghiêng lớn "
            f"(tỷ lệ đệm biên tối đa {sq['max_padded_ratio'] * 100:.1f}%); trọng số của SBI và Viền mặt đã được giảm tương ứng."
        )
    if sq.get("total_faces_extracted", 0) == 0:
        vi_limits.append(
            "Giới hạn Không phát hiện Khuôn mặt: Không có khuôn mặt nào vượt qua kiểm tra hình học 5 mốc mặt; các bộ dò chuyên mặt "
            "(SBI, GenD, Viền mặt, Nhấp nháy mặt) không áp dụng, đánh giá hình ảnh dựa trên mô hình toàn cảnh."
        )
    vi_limits.append(
        "Giả thuyết Nén Mất mát Thay thế (ISO/IEC 27042): Việc nén lại qua các nền tảng mạng xã hội (H.264/AAC, tước bỏ EXIF) "
        "có thể vừa làm mờ các dấu vết tổng hợp vi mô, vừa sinh ra nhiễu khối lượng tử hóa lành tính."
    )
    vi_limits.append(env["decommissioned_baselines_notice"])
    out["limitations_and_alternatives"] = vi_limits

    # Exhibit headings
    for idx_e, ex in enumerate(d.get("visual_exhibits", []) or [], start=1):
        ex["exhibit_id"] = f"Minh chứng E-{idx_e}"
        if ex.get("wide"):
            ex["heading"] = "Biểu đồ Dòng thời gian Chống Giả mạo Giọng nói & Hoạt động Khẩu hình"
        else:
            ex["heading"] = ex.get("heading", "").replace(
                "Multi-Layer Visual & XAI Inspection",
                "Đối chiếu Hình ảnh Khung hình Gốc, Tín hiệu Vật lý & Bản đồ nhiệt Grad-CAM",
            )

    return d
