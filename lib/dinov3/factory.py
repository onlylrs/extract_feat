from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torchvision import transforms

from .model import DinoVisionTransformer, vit_base, vit_large


DINOV3_CKPT_DIR = Path("/jhcnas6/Private/temp/X_Ckpts/dinov3_ckpts")
SMARTCYTO_CKPT = Path(
    "/jhcnas6/Private/temp/X_Ckpts/smartcyto_ckpts/20260506/"
    "dinov3_vlp_backbone_exports/20260505_dinov3_native_vlp_qwen3_bs32/"
    "epoch_32_dinov3_backbone.pth"
)
DEFAULT_CHECKPOINTS = {
    "dinov3": DINOV3_CKPT_DIR / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    "smartcyto_clip_vit_l16": SMARTCYTO_CKPT,
}
DINOV3_VARIANT_CHECKPOINTS = {
    "vitb": DINOV3_CKPT_DIR / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
    "vitl": DINOV3_CKPT_DIR / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
}
FEATURE_DIMS = {"dinov3": 1024, "smartcyto_clip_vit_l16": 1024}

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    variant: str
    checkpoint: Path


def _checkpoint_variant(checkpoint: Path, *, smartcyto: bool) -> str:
    checkpoint_obj = _load_checkpoint(checkpoint)
    state_dict = _extract_state_dict(checkpoint_obj, smartcyto=smartcyto)
    patch_weight = state_dict.get("patch_embed.proj.weight")
    if patch_weight is None:
        raise ValueError(f"Cannot infer DINOv3 variant from checkpoint without patch_embed.proj.weight: {checkpoint}")
    embed_dim = int(patch_weight.shape[0])
    if embed_dim == 768:
        return "vitb"
    if embed_dim == 1024:
        return "vitl"
    raise ValueError(f"Unsupported DINOv3 embed_dim={embed_dim} in checkpoint: {checkpoint}")


def _load_checkpoint(checkpoint: Path):
    try:
        return torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError as exc:
        if "weights_only" not in str(exc):
            raise
        return torch.load(checkpoint, map_location="cpu")


def resolve_backbone(name: str, ckpt_path: str | Path | None = None) -> BackboneSpec:
    canonical = name.lower()
    if canonical not in DEFAULT_CHECKPOINTS:
        raise ValueError(f"Unsupported DINOv3 backbone: {name}")
    checkpoint = Path(ckpt_path) if ckpt_path is not None else DEFAULT_CHECKPOINTS[canonical]
    variant = _checkpoint_variant(checkpoint, smartcyto=canonical == "smartcyto_clip_vit_l16")
    return BackboneSpec(name=canonical, variant=variant, checkpoint=checkpoint)


def build_dinov3_transform(input_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Lambda(lambda image: image.convert("RGB")),
            transforms.Resize(input_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ]
    )


def _build_model(variant: str) -> DinoVisionTransformer:
    if variant == "vitb":
        return vit_base(img_size=224, patch_size=16)
    if variant == "vitl":
        return vit_large(img_size=224, patch_size=16)
    raise ValueError(f"Unsupported DINOv3 variant: {variant}")


def _extract_state_dict(checkpoint_obj, *, smartcyto: bool) -> dict[str, torch.Tensor]:
    if smartcyto:
        if not isinstance(checkpoint_obj, dict) or "teacher" not in checkpoint_obj:
            raise ValueError("SmartCyto checkpoint must be a dict with a 'teacher' state dict")
        source = checkpoint_obj["teacher"]
        if not isinstance(source, dict):
            raise ValueError("checkpoint['teacher'] must be a state dict")
        return {key[len("backbone.") :]: value for key, value in source.items() if key.startswith("backbone.")}
    if isinstance(checkpoint_obj, dict) and all(torch.is_tensor(value) for value in checkpoint_obj.values()):
        return checkpoint_obj
    if isinstance(checkpoint_obj, dict):
        for key in ("model", "state_dict", "teacher"):
            value = checkpoint_obj.get(key)
            if isinstance(value, dict):
                return value
    raise ValueError("Unsupported DINOv3 checkpoint format")


def _strict_load(model: torch.nn.Module, state_dict: dict[str, torch.Tensor], checkpoint: Path) -> None:
    model_state = model.state_dict()
    filtered = {key: value for key, value in state_dict.items() if key in model_state}
    missing = sorted(set(model_state) - set(filtered))
    unexpected = sorted(set(state_dict) - set(model_state) - {"mask_token"})
    mismatched = sorted(
        (key, tuple(value.shape), tuple(model_state[key].shape))
        for key, value in filtered.items()
        if hasattr(value, "shape") and value.shape != model_state[key].shape
    )
    if missing or unexpected or mismatched:
        raise RuntimeError(
            f"DINOv3 checkpoint does not match {checkpoint}: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}, mismatched={mismatched[:10]}"
        )
    loaded = model.load_state_dict(filtered, strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise RuntimeError(f"Strict load failed: {loaded}")


def load_dinov3_backbone(name: str, ckpt_path: str | Path | None = None, device: str | torch.device | None = None) -> torch.nn.Module:
    spec = resolve_backbone(name, ckpt_path=ckpt_path)
    if not spec.checkpoint.is_file():
        raise FileNotFoundError(f"DINOv3 checkpoint not found: {spec.checkpoint}")
    model = _build_model(spec.variant)
    checkpoint_obj = _load_checkpoint(spec.checkpoint)
    state_dict = _extract_state_dict(checkpoint_obj, smartcyto=spec.name == "smartcyto_clip_vit_l16")
    _strict_load(model, state_dict, spec.checkpoint)
    model.eval()
    if device is not None:
        model = model.to(device)
    return model
