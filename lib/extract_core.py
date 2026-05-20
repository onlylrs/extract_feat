from pathlib import Path
import os

import torch
from torch.utils.data import DataLoader

from lib.datasets import StreamingPatchDataset, sorted_patch_files
from lib.manifest import build_output_path, parse_manifest_line


def extract_sample_features(tensors, model, batch_size, device):
    outputs = []
    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[start : start + batch_size]).to(device)
        with torch.inference_mode():
            feats = model(batch)
        outputs.append(feats.cpu())
    return torch.cat(outputs, dim=0)


def extract_sample_features_streaming(
    sample_path,
    transform,
    model,
    batch_size,
    device,
    min_instances=50,
    num_workers=4,
    prefetch_factor=2,
):
    patch_files = sorted_patch_files(sample_path)
    if len(patch_files) < min_instances:
        raise ValueError(f"min_instances not reached: {len(patch_files)} < {min_instances}")

    dataset = StreamingPatchDataset(patch_files, transform=transform)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)

    outputs = []
    for batch in loader:
        batch = batch.to(device, non_blocking=device.type == "cuda")
        with torch.inference_mode():
            outputs.append(model(batch).cpu())

    stats = {
        "candidate_instances": len(patch_files),
        "valid_instances": len(patch_files),
        "missing_files": 0,
        "read_failures": 0,
        "streaming": 1,
        "num_workers": num_workers,
    }
    return torch.cat(outputs, dim=0), stats


def save_sample_features(features, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(features, tmp_path)
    os.replace(tmp_path, output_path)


def run_manifest_extraction(
    infer_set,
    dataset_name,
    output_folder,
    model,
    transform,
    batch_size,
    device,
    dataset_map,
    patch_root=None,
    rank=0,
    world_size=1,
    num_workers=4,
    prefetch_factor=2,
    streaming=True,
    log_fn=print,
):
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    dataset_cls = dataset_map[dataset_name]
    expect_json = getattr(dataset_cls, "expect_json", dataset_name == "json")
    dataset = dataset_cls(transform=transform)

    with open(infer_set, "r", encoding="utf-8") as handle:
        lines = [line for line in handle.readlines() if line.strip()]

    planned = []
    skipped_existing = 0
    for line_index, line in enumerate(lines):
        if line_index % world_size != rank:
            continue
        slide_id, normalized_path = parse_manifest_line(line, patch_root=patch_root, expect_json=expect_json)
        output_path = build_output_path(output_folder, slide_id)
        if Path(output_path).exists():
            skipped_existing += 1
            log_fn(f"[SKIP_EXISTING] {slide_id}: output exists at {output_path}")
            continue
        planned.append((slide_id, normalized_path, output_path))

    total_samples = len(lines)
    failed_samples = 0
    completed_samples = 0
    log_fn(
        f"[PLAN] total_samples={total_samples} rank={rank} world_size={world_size} "
        f"pending_samples={len(planned)} skipped_existing={skipped_existing}"
    )

    for index, (slide_id, normalized_path, output_path) in enumerate(planned, start=1):
        log_fn(f"[PROGRESS] {index}/{len(planned)} sample={slide_id}")
        try:
            if streaming and dataset_name == "patch":
                features, stats = extract_sample_features_streaming(
                    sample_path=normalized_path,
                    transform=transform,
                    model=model,
                    batch_size=batch_size,
                    device=device,
                    min_instances=getattr(dataset, "min_instances", 50),
                    num_workers=num_workers,
                    prefetch_factor=prefetch_factor,
                )
            elif hasattr(dataset, "load_instances_with_stats"):
                tensors, stats = dataset.load_instances_with_stats(normalized_path)
                features = extract_sample_features(
                    tensors=tensors,
                    model=model,
                    batch_size=batch_size,
                    device=device,
                )
            else:
                tensors = dataset.load_instances(normalized_path)
                stats = {"valid_instances": len(tensors)}
                features = extract_sample_features(
                    tensors=tensors,
                    model=model,
                    batch_size=batch_size,
                    device=device,
                )
        except ValueError as exc:
            failed_samples += 1
            log_fn(f"[SKIP] {slide_id}: {exc}")
            continue
        except Exception as exc:
            failed_samples += 1
            log_fn(f"[ERROR] {slide_id}: {type(exc).__name__}: {exc}")
            continue

        save_sample_features(features, output_path)
        completed_samples += 1
        stats_parts = " ".join(f"{key}={value}" for key, value in sorted(stats.items()))
        log_fn(f"[DONE] {slide_id}: {stats_parts} output={output_path}")

    log_fn(
        f"[SUMMARY] total_samples={total_samples} completed_samples={completed_samples} "
        f"failed_samples={failed_samples} skipped_existing={skipped_existing}"
    )
