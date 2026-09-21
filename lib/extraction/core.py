from pathlib import Path
import os

import torch
from torch.utils.data import DataLoader

from lib.datasets import StreamingPatchDataset, collate_readable_patches, sorted_patch_files
from lib.extraction.cluster import CLUSTER_CAPABLE_BACKBONES, extract_sample_cluster_features_streaming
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
        "collate_fn": collate_readable_patches,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)

    outputs = []
    read_failures = []
    valid_instances = 0
    for tensors, failures in loader:
        read_failures.extend(failures)
        if not tensors:
            continue

        batch = torch.stack(tensors).to(device, non_blocking=device.type == "cuda")
        with torch.inference_mode():
            outputs.append(model(batch).cpu())
        valid_instances += len(tensors)

    if valid_instances < min_instances:
        raise ValueError(f"min_instances not reached: {valid_instances} < {min_instances}")

    stats = {
        "candidate_instances": len(patch_files),
        "valid_instances": valid_instances,
        "missing_files": 0,
        "read_failures": len(read_failures),
        "streaming": 1,
        "num_workers": num_workers,
    }
    if read_failures:
        stats["first_read_failure"] = read_failures[0][0]
    return torch.cat(outputs, dim=0), stats


def _validate_output_mode(output_mode):
    if not isinstance(output_mode, int) or not 0 <= output_mode <= 0o777:
        raise ValueError(f"output_mode must be an integer between 0o000 and 0o777, got {output_mode!r}")


def chmod_output_tree(output_folder, output_mode=0o777):
    """Apply output_mode to an output directory and every non-symlink below it."""
    _validate_output_mode(output_mode)
    output_folder = Path(output_folder)
    if not output_folder.exists():
        return

    if not output_folder.is_symlink():
        output_folder.chmod(output_mode)
    for root, directories, files in os.walk(output_folder, followlinks=False):
        for name in directories + files:
            path = Path(root) / name
            if not path.is_symlink():
                path.chmod(output_mode)


def save_sample_features(features, output_path, output_mode=0o777):
    _validate_output_mode(output_mode)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.chmod(output_mode)
    tmp_path = output_path.with_name(f"{output_path.name}.tmp.{os.getpid()}")
    try:
        torch.save(features, tmp_path)
        os.replace(tmp_path, output_path)
        output_path.chmod(output_mode)
    except Exception:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _cast_feature_object(features, save_dtype):
    if save_dtype == "float32":
        return features
    if save_dtype != "float16":
        raise ValueError(f"Unsupported save_dtype: {save_dtype}")
    if torch.is_tensor(features):
        return features.to(torch.float16) if features.is_floating_point() else features
    if isinstance(features, dict):
        return {
            key: value.to(torch.float16) if torch.is_tensor(value) and value.is_floating_point() else value
            for key, value in features.items()
        }
    return features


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
    feature_mode="cls",
    backbone_name=None,
    cluster_k=4,
    cluster_iterations=8,
    min_instances=None,
    save_dtype="float32",
    output_mode=0o777,
):
    _validate_output_mode(output_mode)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    output_folder.chmod(output_mode)
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    dataset_cls = dataset_map[dataset_name]
    expect_json = getattr(dataset_cls, "expect_json", dataset_name == "json")
    dataset = dataset_cls(transform=transform)
    effective_min_instances = min_instances if min_instances is not None else getattr(dataset, "min_instances", 50)

    cluster_mode_active = feature_mode == "cls_cluster"
    if cluster_mode_active and backbone_name not in CLUSTER_CAPABLE_BACKBONES:
        log_fn(
            f"[CONFIG] feature_mode=cls_cluster ignored for backbone={backbone_name}; "
            f"only {sorted(CLUSTER_CAPABLE_BACKBONES)} support cluster tokens. Falling back to feature_mode=cls"
        )
        cluster_mode_active = False
    if cluster_mode_active and (dataset_name != "patch" or not streaming):
        log_fn(
            f"[CONFIG] feature_mode=cls_cluster requires dataset=patch and streaming loader; "
            f"got dataset={dataset_name} streaming={streaming}. Falling back to feature_mode=cls"
        )
        cluster_mode_active = False

    with open(infer_set, "r", encoding="utf-8") as handle:
        lines = [line for line in handle.readlines() if line.strip()]

    planned = []
    skipped_existing = 0
    skipped_duplicate = 0
    seen_output_paths = set()
    for line_index, line in enumerate(lines):
        if line_index % world_size != rank:
            continue
        slide_id, normalized_path = parse_manifest_line(line, patch_root=patch_root, expect_json=expect_json)
        output_path = build_output_path(output_folder, slide_id)
        if Path(output_path).exists():
            skipped_existing += 1
            log_fn(f"[SKIP_EXISTING] {slide_id}: output exists at {output_path}")
            continue
        output_key = str(output_path)
        if output_key in seen_output_paths:
            skipped_duplicate += 1
            log_fn(f"[SKIP_DUPLICATE] {slide_id}: duplicate output path {output_path}")
            continue
        seen_output_paths.add(output_key)
        planned.append((slide_id, normalized_path, output_path))

    total_samples = len(lines)
    failed_samples = 0
    completed_samples = 0
    log_fn(
        f"[PLAN] total_samples={total_samples} rank={rank} world_size={world_size} "
        f"pending_samples={len(planned)} skipped_existing={skipped_existing} "
        f"skipped_duplicate={skipped_duplicate}"
    )

    for index, (slide_id, normalized_path, output_path) in enumerate(planned, start=1):
        log_fn(f"[PROGRESS] {index}/{len(planned)} sample={slide_id}")
        try:
            if cluster_mode_active:
                features, stats = extract_sample_cluster_features_streaming(
                    sample_path=normalized_path,
                    transform=transform,
                    model=model,
                    batch_size=batch_size,
                    device=device,
                    backbone_name=backbone_name,
                    cluster_k=cluster_k,
                    cluster_iterations=cluster_iterations,
                    min_instances=effective_min_instances,
                    num_workers=num_workers,
                    prefetch_factor=prefetch_factor,
                )
            elif streaming and dataset_name == "patch":
                features, stats = extract_sample_features_streaming(
                    sample_path=normalized_path,
                    transform=transform,
                    model=model,
                    batch_size=batch_size,
                    device=device,
                    min_instances=effective_min_instances,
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

        save_sample_features(
            _cast_feature_object(features, save_dtype),
            output_path,
            output_mode=output_mode,
        )
        completed_samples += 1
        stats_parts = " ".join(f"{key}={value}" for key, value in sorted(stats.items()))
        log_fn(f"[DONE] {slide_id}: {stats_parts} output={output_path}")

    log_fn(
        f"[SUMMARY] total_samples={total_samples} completed_samples={completed_samples} "
        f"failed_samples={failed_samples} skipped_existing={skipped_existing} "
        f"skipped_duplicate={skipped_duplicate}"
    )
    chmod_output_tree(output_folder, output_mode)
