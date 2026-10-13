import os
from pathlib import Path

import torch
from torchvision import transforms


DEFAULT_CROWN_CKPT = Path("/jhcnas6/Cytology/Private/temp/X_Ckpts/crown_ckpts/CROWN.pth")


def get_crown_model(device, ckpt_path=None):
    """Build CROWN's DINOv2 ViT-L/16 backbone and load its raw state dict."""
    # CROWN does not require xFormers for inference. Disabling it also makes the
    # SwiGLU parameter layout independent of whether xFormers is installed.
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    from .dinov2 import vision_transformer as vits

    checkpoint_path = Path(ckpt_path) if ckpt_path else DEFAULT_CROWN_CKPT
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"CROWN checkpoint not found: {checkpoint_path}")

    model = vits.vit_large(
        patch_size=16,
        img_size=224,
        init_values=1.0,
        block_chunks=4,
        ffn_layer="swiglufused",
    )
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"Expected a non-empty CROWN state dict in {checkpoint_path}")
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def get_crown_transform():
    """Official CROWN inference preprocessing."""
    return transforms.Compose(
        [
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ]
    )
