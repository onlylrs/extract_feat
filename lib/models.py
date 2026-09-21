import importlib.util
import os
import sys
from pathlib import Path

from lib.dinov3 import build_dinov3_transform, load_dinov3_backbone, resolve_backbone


_REFERENCE_MODELS_PATH = Path(__file__).resolve().parent / "_reference_models.py"
_REFERENCE_MODULE_NAME = "lib._reference_models"
_REFERENCE_MODULE = None
_CARE_ROOT = Path("/jhcnas1/jh/nas2/CARE")
_DINOV3_BACKBONES = {
    "dinov3",
    "smartcyto_clip_vit_l16",
}


def _load_reference_models():
    global _REFERENCE_MODULE
    if _REFERENCE_MODULE is not None:
        return _REFERENCE_MODULE
    if not _REFERENCE_MODELS_PATH.exists():
        raise FileNotFoundError(f"Reference models module not found: {_REFERENCE_MODELS_PATH}")

    spec = importlib.util.spec_from_file_location(_REFERENCE_MODULE_NAME, _REFERENCE_MODELS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load reference models from {_REFERENCE_MODELS_PATH}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[_REFERENCE_MODULE_NAME] = module
    spec.loader.exec_module(module)
    _REFERENCE_MODULE = module
    return module


def load_backbone(model="resnet50_cus", ckpt_path=None):
    model_key = model.lower()
    if model_key in _DINOV3_BACKBONES:
        return load_dinov3_backbone(model_key, ckpt_path=ckpt_path)
    if model_key in {"dinov2", "ccs", "cytofm", "crown"}:
        os.environ.setdefault("XFORMERS_DISABLED", "1")
    if model_key == "ccs" and ckpt_path is None:
        ckpt_path = "/jhcnas6/Private/temp/X_Ckpts/ccs_ckpts/CCS_vitl_14.pth"
    elif model_key == "cytofm" and ckpt_path is None:
        ckpt_path = str(_CARE_ROOT / "SSL/superpod/vitl-16-cytofm.pth")
    return _load_reference_models().load_backbone(model=model, ckpt_path=ckpt_path)


def get_custom_transformer(model_name):
    model_key = model_name.lower()
    if model_key in _DINOV3_BACKBONES:
        resolve_backbone(model_key)
        return build_dinov3_transform()
    return _load_reference_models().get_custom_transformer(model_name)
