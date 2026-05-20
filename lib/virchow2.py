# https://huggingface.co/paige-ai/Virchow
from contextlib import nullcontext

import timm
import torch
import torch.nn as nn
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.layers import SwiGLUPacked


def get_virchow_trans():
    model = timm.create_model(
        "hf-hub:paige-ai/Virchow2",
        pretrained="/jhcnas3/Pathology/code/PrePath/models/ckpts/",
        mlp_layer=SwiGLUPacked,
        act_layer=torch.nn.SiLU,
    )
    transforms = create_transform(
        **resolve_data_config(model.pretrained_cfg, model=model)
    )
    del model
    return transforms


class Virchow2FeatureExtractor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if image.is_cuda
            else nullcontext()
        )
        with torch.inference_mode(), autocast_context:
            output = self.model(image)

        class_token = output[:, 0]
        patch_tokens = output[:, 5:]
        embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)
        return embedding


def get_virchow_model(device):
    model = timm.create_model(
        "hf-hub:paige-ai/Virchow2",
        pretrained=True,
        mlp_layer=SwiGLUPacked,
        act_layer=torch.nn.SiLU,
    ).to(device)
    model.eval()
    return Virchow2FeatureExtractor(model)
