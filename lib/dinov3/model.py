from __future__ import annotations

import math
from functools import partial
from typing import Callable, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _cat_keep_shapes(x_list: list[Tensor]) -> tuple[Tensor, list[torch.Size], list[int]]:
    shapes = [x.shape for x in x_list]
    num_tokens = [x.select(dim=-1, index=0).numel() for x in x_list]
    return torch.cat([x.flatten(0, -2) for x in x_list]), shapes, num_tokens


def _uncat_with_shapes(flattened: Tensor, shapes: list[torch.Size], num_tokens: list[int]) -> list[Tensor]:
    pieces = torch.split_with_sizes(flattened, num_tokens, dim=0)
    adjusted = [shape[:-1] + torch.Size([flattened.shape[-1]]) for shape in shapes]
    return [piece.reshape(shape) for piece, shape in zip(pieces, adjusted)]


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 16, embed_dim: int = 768) -> None:
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)
        height, width = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x.reshape(-1, height, width, self.embed_dim)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(dim))
        self.init_values = init_values

    def reset_parameters(self) -> None:
        nn.init.constant_(self.gamma, self.init_values)

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        nn.init.constant_(self.weight, 1)

    def forward(self, x: Tensor) -> Tensor:
        output = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return output.type_as(x) * self.weight


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)

    def forward_list(self, x_list: list[Tensor]) -> list[Tensor]:
        flat, shapes, num_tokens = _cat_keep_shapes(x_list)
        return _uncat_with_shapes(self.forward(flat), shapes, num_tokens)


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer: Callable[..., nn.Module] | None = None,
        drop: float = 0.0,
        bias: bool = True,
        align_to: int = 8,
    ) -> None:
        super().__init__()
        del act_layer, drop
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        hidden = int(hidden_features * 2 / 3)
        hidden = hidden + (-hidden % align_to)
        self.w1 = nn.Linear(in_features, hidden, bias=bias)
        self.w2 = nn.Linear(in_features, hidden, bias=bias)
        self.w3 = nn.Linear(hidden, out_features, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

    def forward_list(self, x_list: list[Tensor]) -> list[Tensor]:
        flat, shapes, num_tokens = _cat_keep_shapes(x_list)
        return _uncat_with_shapes(self.forward(flat), shapes, num_tokens)


class RopePositionEmbedding(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        normalize_coords: Literal["min", "max", "separate"] = "separate",
        shift_coords: float | None = None,
        jitter_coords: float | None = None,
        rescale_coords: float | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        assert embed_dim % (4 * num_heads) == 0
        both_periods = min_period is not None and max_period is not None
        if (base is None and not both_periods) or (base is not None and both_periods):
            raise ValueError("Either base or min_period+max_period must be provided")
        head_dim = embed_dim // num_heads
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = head_dim
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords
        self.dtype = dtype
        self.register_buffer("periods", torch.empty(head_dim // 4, dtype=dtype), persistent=True)
        self._init_weights()

    def forward(self, *, H: int, W: int) -> tuple[Tensor, Tensor]:
        dtype = self.dtype
        kwargs = {"device": self.periods.device, "dtype": dtype}
        if self.normalize_coords == "max":
            max_hw = max(H, W)
            coords_h = torch.arange(0.5, H, **kwargs) / max_hw
            coords_w = torch.arange(0.5, W, **kwargs) / max_hw
        elif self.normalize_coords == "min":
            min_hw = min(H, W)
            coords_h = torch.arange(0.5, H, **kwargs) / min_hw
            coords_w = torch.arange(0.5, W, **kwargs) / min_hw
        elif self.normalize_coords == "separate":
            coords_h = torch.arange(0.5, H, **kwargs) / H
            coords_w = torch.arange(0.5, W, **kwargs) / W
        else:
            raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1).flatten(0, 1)
        coords = 2.0 * coords - 1.0
        if self.training and self.shift_coords is not None:
            coords += torch.empty(2, **kwargs).uniform_(-self.shift_coords, self.shift_coords)[None, :]
        if self.training and self.jitter_coords is not None:
            limit = np.log(self.jitter_coords)
            coords *= torch.empty(2, **kwargs).uniform_(-limit, limit).exp()[None, :]
        if self.training and self.rescale_coords is not None:
            limit = np.log(self.rescale_coords)
            coords *= torch.empty(1, **kwargs).uniform_(-limit, limit).exp()
        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2).tile(2)
        return torch.sin(angles), torch.cos(angles)

    def _init_weights(self) -> None:
        dtype = self.dtype
        device = self.periods.device
        if self.base is not None:
            periods = self.base ** (2 * torch.arange(self.D_head // 4, device=device, dtype=dtype) / (self.D_head // 2))
        else:
            base = self.max_period / self.min_period
            exponents = torch.linspace(0, 1, self.D_head // 4, device=device, dtype=dtype)
            periods = (base**exponents) / base * self.max_period
        self.periods.data = periods


def _rope_rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    return (x * cos) + (_rope_rotate_half(x) * sin)


class LinearKMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.bias is not None:
            self.register_buffer("bias_mask", torch.full_like(self.bias, fill_value=math.nan))

    def forward(self, input: Tensor) -> Tensor:
        masked_bias = self.bias * self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        return F.linear(input, self.weight, masked_bias)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        mask_k_bias: bool = False,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        linear_cls = LinearKMaskedBias if mask_k_bias else nn.Linear
        self.qkv = linear_cls(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(0.0)

    def apply_rope(self, q: Tensor, k: Tensor, rope: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        q_dtype = q.dtype
        k_dtype = k.dtype
        sin, cos = rope
        q = q.to(dtype=sin.dtype)
        k = k.to(dtype=sin.dtype)
        prefix = q.shape[-2] - sin.shape[-2]
        assert prefix >= 0
        q = torch.cat((q[:, :, :prefix, :], _rope_apply(q[:, :, prefix:, :], sin, cos)), dim=-2)
        k = torch.cat((k[:, :, :prefix, :], _rope_apply(k[:, :, prefix:, :], sin, cos)), dim=-2)
        return q.to(dtype=q_dtype), k.to(dtype=k_dtype)

    def compute_attention(self, qkv: Tensor, rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
        batch, token_count, _ = qkv.shape
        channels = self.qkv.in_features
        qkv = qkv.reshape(batch, token_count, 3, self.num_heads, channels // self.num_heads)
        q, k, v = torch.unbind(qkv, 2)
        q, k, v = [tensor.transpose(1, 2) for tensor in (q, k, v)]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = F.scaled_dot_product_attention(q, k, v)
        return x.transpose(1, 2).reshape(batch, token_count, channels)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
        x = self.compute_attention(self.qkv(x), rope=rope)
        return self.proj_drop(self.proj(x))

    def forward_list(self, x_list: list[Tensor], rope_list: list[tuple[Tensor, Tensor] | None]) -> list[Tensor]:
        flat, shapes, num_tokens = _cat_keep_shapes(x_list)
        qkv_list = _uncat_with_shapes(self.qkv(flat), shapes, num_tokens)
        outputs = [self.compute_attention(qkv, rope=rope) for qkv, rope in zip(qkv_list, rope_list)]
        flat, shapes, num_tokens = _cat_keep_shapes(outputs)
        return _uncat_with_shapes(self.proj(flat), shapes, num_tokens)


class SelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
        norm_layer: Callable[..., nn.Module] = nn.LayerNorm,
        ffn_layer: Callable[..., nn.Module] = Mlp,
        init_values: float | None = 1e-5,
        mask_k_bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = SelfAttention(dim, num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias, mask_k_bias=mask_k_bias)
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = ffn_layer(
            in_features=dim,
            hidden_features=int(dim * ffn_ratio),
            act_layer=nn.GELU,
            drop=0.0,
            bias=ffn_bias,
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()

    def forward(self, x_or_x_list, rope_or_rope_list=None):
        if isinstance(x_or_x_list, Tensor):
            x_list = [x_or_x_list]
            rope_list = [rope_or_rope_list]
            return self._forward_list(x_list, rope_list)[0]
        if rope_or_rope_list is None:
            rope_or_rope_list = [None for _ in x_or_x_list]
        return self._forward_list(x_or_x_list, rope_or_rope_list)

    def _forward_list(self, x_list: list[Tensor], rope_list: list[tuple[Tensor, Tensor] | None]) -> list[Tensor]:
        outputs = []
        for x, rope in zip(x_list, rope_list):
            x_attn = x + self.ls1(self.attn(self.norm1(x), rope=rope))
            outputs.append(x_attn + self.ls2(self.mlp(self.norm2(x_attn))))
        return outputs


_NORM_LAYERS = {
    "layernorm": partial(nn.LayerNorm, eps=1e-6),
    "layernormbf16": partial(nn.LayerNorm, eps=1e-5),
    "rmsnorm": RMSNorm,
}
_FFN_LAYERS = {
    "mlp": Mlp,
    "swiglu": SwiGLUFFN,
    "swiglu32": partial(SwiGLUFFN, align_to=32),
    "swiglu64": partial(SwiGLUFFN, align_to=64),
    "swiglu128": partial(SwiGLUFFN, align_to=128),
}
_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class DinoVisionTransformer(nn.Module):
    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        ffn_ratio: float = 4.0,
        qkv_bias: bool = True,
        ffn_bias: bool = True,
        proj_bias: bool = True,
        n_storage_tokens: int = 4,
        layerscale_init: float | None = 1e-5,
        mask_k_bias: bool = True,
        norm_layer: str = "layernorm",
        ffn_layer: str = "mlp",
        pos_embed_rope_dtype: str = "bf16",
    ) -> None:
        super().__init__()
        norm_cls = _NORM_LAYERS[norm_layer]
        ffn_cls = _FFN_LAYERS[ffn_layer]
        self.num_features = self.embed_dim = embed_dim
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.n_storage_tokens = n_storage_tokens
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.storage_tokens = nn.Parameter(torch.empty(1, n_storage_tokens, embed_dim))
        self.rope_embed = RopePositionEmbedding(
            embed_dim=embed_dim,
            num_heads=num_heads,
            base=100.0,
            normalize_coords="separate",
            dtype=_DTYPES[pos_embed_rope_dtype],
        )
        self.blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    ffn_ratio=ffn_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    norm_layer=norm_cls,
                    ffn_layer=ffn_cls,
                    init_values=layerscale_init,
                    mask_k_bias=mask_k_bias,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_cls(embed_dim)
        self.cls_norm = None
        self.local_cls_norm = None
        self.untie_cls_and_patch_norms = False
        self.untie_global_and_local_cls_norm = False
        self.head = nn.Identity()
        self.mask_token = nn.Parameter(torch.empty(1, embed_dim))

    def prepare_tokens_with_masks(self, x: Tensor, masks=None) -> tuple[Tensor, tuple[int, int]]:
        x = self.patch_embed(x)
        batch, height, width, _ = x.shape
        x = x.flatten(1, 2)
        if masks is not None:
            x = torch.where(masks.unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
            cls_token = self.cls_token
        else:
            cls_token = self.cls_token + 0 * self.mask_token
        x = torch.cat(
            [
                cls_token.expand(batch, -1, -1),
                self.storage_tokens.expand(batch, -1, -1),
                x,
            ],
            dim=1,
        )
        return x, (height, width)

    def forward_features_list(self, x_list: list[Tensor], masks_list: list[Tensor | None]):
        xs = []
        grids = []
        for image, mask in zip(x_list, masks_list):
            tokens, grid = self.prepare_tokens_with_masks(image, mask)
            xs.append(tokens)
            grids.append(grid)
        for block in self.blocks:
            ropes = [self.rope_embed(H=height, W=width) if self.rope_embed is not None else None for height, width in grids]
            xs = block(xs, ropes)
        outputs = []
        for x, masks in zip(xs, masks_list):
            x_norm = self.norm(x)
            x_norm_cls_reg = x_norm[:, : self.n_storage_tokens + 1]
            x_norm_patch = x_norm[:, self.n_storage_tokens + 1 :]
            outputs.append(
                {
                    "x_norm_clstoken": x_norm_cls_reg[:, 0],
                    "x_storage_tokens": x_norm_cls_reg[:, 1:],
                    "x_norm_patchtokens": x_norm_patch,
                    "x_prenorm": x,
                    "masks": masks,
                }
            )
        return outputs

    def forward_features(self, x: Tensor | list[Tensor], masks: Tensor | None = None):
        if isinstance(x, Tensor):
            return self.forward_features_list([x], [masks])[0]
        return self.forward_features_list(x, masks)

    def forward(self, x: Tensor, is_training: bool = False, **kwargs):
        features = self.forward_features(x, **kwargs)
        if is_training:
            return features
        return self.head(features["x_norm_clstoken"])


def vit_base(**kwargs) -> DinoVisionTransformer:
    return DinoVisionTransformer(embed_dim=768, depth=12, num_heads=12, ffn_ratio=4, **kwargs)


def vit_large(**kwargs) -> DinoVisionTransformer:
    return DinoVisionTransformer(embed_dim=1024, depth=24, num_heads=16, ffn_ratio=4, **kwargs)
