from __future__ import annotations

from typing import Any, Callable

import torch
from torch.utils.data import DataLoader

from lib.datasets import StreamingPatchDataset, collate_readable_patches, sorted_patch_files
from lib.extraction.token_ops import cluster_patch_tokens_torch


CLUSTER_CAPABLE_BACKBONES = {"dinov3", "smartcyto_clip_vit_l16"}
CLUSTER_FEATURE_SCHEMA = "dinov3_cls_cluster_tokens_v1"


def _infer_token_grid_size(token_count: int) -> tuple[int, int]:
    grid = int(token_count ** 0.5)
    if grid * grid != token_count:
        raise ValueError(f"Patch token count {token_count} is not a perfect square; cannot infer grid")
    return grid, grid


def _split_forward_features(output: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(output, dict):
        raise ValueError("DINOv3 cluster mode requires a dict output from model.forward_features()")
    cls_tokens = output.get("x_norm_clstoken")
    patch_tokens = output.get("x_norm_patchtokens")
    if cls_tokens is None:
        raise ValueError("forward_features output missing 'x_norm_clstoken'")
    if patch_tokens is None:
        raise ValueError("forward_features output missing 'x_norm_patchtokens'")
    return cls_tokens, patch_tokens


def extract_sample_cluster_features_streaming(
    sample_path: str,
    transform: Callable,
    model: torch.nn.Module,
    batch_size: int,
    device: torch.device,
    *,
    backbone_name: str,
    cluster_k: int = 4,
    cluster_iterations: int = 8,
    min_instances: int = 50,
    num_workers: int = 4,
    prefetch_factor: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    patch_files = sorted_patch_files(sample_path)
    if len(patch_files) < min_instances:
        raise ValueError(f"min_instances not reached: {len(patch_files)} < {min_instances}")

    dataset = StreamingPatchDataset(patch_files, transform=transform)
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_readable_patches,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)

    cls_chunks: list[torch.Tensor] = []
    cluster_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    read_failures: list[tuple[str, str]] = []
    valid_instances = 0
    token_grid_size: tuple[int, int] | None = None

    for tensors, failures in loader:
        read_failures.extend(failures)
        if not tensors:
            continue

        batch = torch.stack(tensors).to(device, non_blocking=device.type == "cuda")
        with torch.inference_mode():
            output = model.forward_features(batch)
        cls_tokens, patch_tokens = _split_forward_features(output)
        if token_grid_size is None:
            token_grid_size = _infer_token_grid_size(int(patch_tokens.shape[1]))

        clusters = cluster_patch_tokens_torch(
            patch_tokens,
            token_grid_size=token_grid_size,
            cluster_k=cluster_k,
            iterations=cluster_iterations,
        )
        cls_chunks.append(cls_tokens.cpu())
        cluster_chunks.append(clusters.tokens.cpu())
        label_chunks.append(clusters.labels.to(torch.uint8).cpu())
        valid_instances += len(tensors)

    if valid_instances < min_instances:
        raise ValueError(f"min_instances not reached: {valid_instances} < {min_instances}")

    payload = {
        "cls_tokens": torch.cat(cls_chunks, dim=0),
        "cluster_tokens": torch.cat(cluster_chunks, dim=0),
        "cluster_labels": torch.cat(label_chunks, dim=0),
        "metadata": {
            "feature_schema": CLUSTER_FEATURE_SCHEMA,
            "backbone": backbone_name,
            "cluster_k": cluster_k,
            "cluster_iterations": cluster_iterations,
            "token_grid_size": token_grid_size,
            "valid_instances": valid_instances,
        },
    }
    stats = {
        "candidate_instances": len(patch_files),
        "valid_instances": valid_instances,
        "missing_files": 0,
        "read_failures": len(read_failures),
        "streaming": 1,
        "num_workers": num_workers,
        "feature_mode": "cls_cluster",
    }
    if read_failures:
        stats["first_read_failure"] = read_failures[0][0]
    return payload, stats
