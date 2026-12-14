from .audio_spoof_detector import AudioSpoofDetector
from .base import BaseModule4Detector, CropSpec, compute_suspicion_level
from .community_vit import CommunityForensicsDetector
from .forensic_translator import Module4ForensicTranslator
from .gend_detector import GenDDetector
from .sbi_detector import SBIDetector
from .runner import (
    DETECTOR_REGISTRY,
    get_required_crop_specs,
    list_available_detectors,
    register_detector,
    run_module4,
)
from .weight_store import (
    MODEL_REGISTRY,
    ensure_hf_model_dir,
    ensure_model_weights,
    find_existing_hf_model,
    find_existing_weights,
    get_cache_dir,
    set_cache_dir,
)

__all__ = [
    "AudioSpoofDetector",
    "BaseModule4Detector",
    "CommunityForensicsDetector",
    "CropSpec",
    "GenDDetector",
    "Module4ForensicTranslator",
    "SBIDetector",
    "DETECTOR_REGISTRY",
    "MODEL_REGISTRY",
    "compute_suspicion_level",
    "ensure_hf_model_dir",
    "ensure_model_weights",
    "find_existing_hf_model",
    "find_existing_weights",
    "get_cache_dir",
    "get_required_crop_specs",
    "list_available_detectors",
    "register_detector",
    "run_module4",
    "set_cache_dir",
]
