from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ClusterOutput:
    tokens: torch.Tensor
    labels: torch.Tensor


def _initial_centers(normalized: torch.Tensor, cluster_k: int) -> torch.Tensor:
    token_count = normalized.shape[1]
    indices = torch.linspace(0, token_count - 1, min(cluster_k, token_count), device=normalized.device).round().long()
    return normalized[:, indices].clone()


def cluster_patch_tokens_torch(
    patch_tokens: torch.Tensor,
    *,
    token_grid_size: tuple[int, int],
    cluster_k: int,
    iterations: int,
) -> ClusterOutput:
    if patch_tokens.ndim != 3:
        raise ValueError(f"patch_tokens must have shape [B, T, D], got {tuple(patch_tokens.shape)}")
    batch, token_count, channels = patch_tokens.shape
    if token_count != token_grid_size[0] * token_grid_size[1]:
        raise ValueError("token_grid_size does not match patch token count")
    effective_k = min(cluster_k, token_count)
    normalized = torch.nn.functional.normalize(patch_tokens.float(), p=2, dim=2)
    centers = _initial_centers(normalized, effective_k)
    labels = torch.zeros(batch, token_count, dtype=torch.long, device=patch_tokens.device)
    for _ in range(max(int(iterations), 1)):
        similarities = torch.bmm(normalized, centers.transpose(1, 2))
        labels = similarities.argmax(dim=2)
        updated = centers.clone()
        for cluster in range(effective_k):
            mask = labels == cluster
            denom = mask.sum(dim=1).clamp(min=1).view(batch, 1)
            updated[:, cluster] = (normalized * mask.unsqueeze(2)).sum(dim=1) / denom
        centers = torch.nn.functional.normalize(updated, p=2, dim=2)

    pooled = torch.zeros(batch, cluster_k, channels, dtype=patch_tokens.dtype, device=patch_tokens.device)
    for cluster in range(effective_k):
        mask = labels == cluster
        denom = mask.sum(dim=1).clamp(min=1).to(patch_tokens.dtype).view(batch, 1)
        pooled[:, cluster] = (patch_tokens * mask.unsqueeze(2)).sum(dim=1) / denom
    return ClusterOutput(tokens=pooled, labels=labels)
