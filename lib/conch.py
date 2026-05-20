# pip install git+https://github.com/Mahmoodlab/CONCH.git

import os

import torch.nn as nn


CONCH_MODEL_NAME = 'conch_ViT-B-16'
CONCH_CHECKPOINT_PATH = "/jhcnas3/Pathology/code/PrePath/models/ckpts/conch.pth"


def _validate_conch_checkpoint(checkpoint_path):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"CONCH checkpoint not found: {checkpoint_path}")
    if not os.access(checkpoint_path, os.R_OK):
        raise PermissionError(f"CONCH checkpoint is not readable: {checkpoint_path}")


def _load_create_model_from_pretrained():
    try:
        from conch.open_clip_custom import create_model_from_pretrained
    except Exception as exc:
        raise ImportError(
            "CONCH dependency is unavailable. Install CONCH so 'conch.open_clip_custom' can be imported."
        ) from exc
    return create_model_from_pretrained


class ConchImageEncoder(nn.Module):
    def __init__(self, conch_model):
        super().__init__()
        self.conch_model = conch_model

    def forward(self, image):
        return self.conch_model.encode_image(image, proj_contrast=False, normalize=False)


def get_conch_model(device):
    _validate_conch_checkpoint(CONCH_CHECKPOINT_PATH)
    create_model_from_pretrained = _load_create_model_from_pretrained()
    model, _ = create_model_from_pretrained(
        CONCH_MODEL_NAME,
        CONCH_CHECKPOINT_PATH,
        device=device,
    )
    return ConchImageEncoder(model)


def get_conch_trans():
    _validate_conch_checkpoint(CONCH_CHECKPOINT_PATH)
    create_model_from_pretrained = _load_create_model_from_pretrained()
    _, preprocess = create_model_from_pretrained(
        CONCH_MODEL_NAME,
        CONCH_CHECKPOINT_PATH,
    )
    return preprocess
