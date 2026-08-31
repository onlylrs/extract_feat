import json
from collections import defaultdict
from pathlib import Path
import random

from PIL import Image
from torch.utils.data import Dataset

from lib.tar_patches import PatchEntryReader, discover_patch_entries


class WSIPatchDataset:
    expect_json = False

    def __init__(self, transform, min_instances=50):
        self.transform = transform
        self.min_instances = min_instances

    def load_instances(self, slide_path):
        outputs, _ = self.load_instances_with_stats(slide_path)
        return outputs

    def load_instances_with_stats(self, slide_path):
        outputs = []
        stats = {
            "valid_instances": 0,
            "read_failures": 0,
            "missing_files": 0,
            "candidate_instances": 0,
        }
        entries = discover_patch_entries(slide_path)
        reader = PatchEntryReader()
        try:
            for entry in entries:
                stats["candidate_instances"] += 1
                try:
                    outputs.append(self.transform(reader.read(entry)))
                except Exception:
                    stats["read_failures"] += 1
                    continue
        finally:
            reader.close()

        stats["valid_instances"] = len(outputs)
        if len(outputs) < self.min_instances:
            raise ValueError(f"min_instances not reached: {len(outputs)} < {self.min_instances}")
        return outputs, stats


class StreamingPatchDataset(Dataset):
    """Patch dataset that preserves sorted filename order while loading lazily."""

    def __init__(self, patch_entries, transform):
        self.patch_entries = list(patch_entries)
        self.transform = transform
        self.reader = PatchEntryReader()

    def __len__(self):
        return len(self.patch_entries)

    def __getitem__(self, index):
        entry = self.patch_entries[index]
        try:
            return self.transform(self.reader.read(entry)), str(entry), None
        except Exception as exc:
            return None, str(entry), f"{type(exc).__name__}: {exc}"


def sorted_patch_files(slide_path):
    """Backward-compatible alias returning loose files or TAR member references."""
    return discover_patch_entries(slide_path)


def collate_readable_patches(batch):
    tensors = []
    failures = []
    for tensor, path, error in batch:
        if error is None:
            tensors.append(tensor)
        else:
            failures.append((path, error))
    return tensors, failures


class WSIJsonInstanceDataset:
    expect_json = True

    def __init__(
        self,
        transform,
        min_instances=50,
        top_k_per_label=100,
        score_threshold=0.2,
        patch_root_template="/jhcnas6/Private/{center}/patches/{json_stem}",
        fallback_min_instances=50,
        fallback_max_instances=300,
    ):
        self.transform = transform
        self.min_instances = min_instances
        self.top_k_per_label = top_k_per_label
        self.score_threshold = score_threshold
        self.patch_root_template = patch_root_template
        self.fallback_min_instances = fallback_min_instances
        self.fallback_max_instances = fallback_max_instances

    def load_instances(self, json_path):
        outputs, _ = self.load_instances_with_stats(json_path)
        return outputs

    def load_instances_with_stats(self, json_path):
        with open(json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)

        stats = {
            "valid_instances": 0,
            "selected_instances": 0,
            "read_failures": 0,
            "missing_files": 0,
            "candidate_instances": 0,
            "fallback_used": 0,
        }
        grouped = defaultdict(list)
        for record in payload:
            image_path = record["file_name"]
            labels = record["label"]
            scores = record["score"]
            bboxes = record["bbox"]
            for label, score, bbox in zip(labels, scores, bboxes):
                if float(score) < self.score_threshold:
                    continue
                grouped[int(label)].append((float(score), image_path, bbox))

        outputs = []
        for label in sorted(grouped):
            candidates = sorted(grouped[label], key=lambda item: item[0], reverse=True)
            for _, image_path, bbox in candidates[: self.top_k_per_label]:
                stats["candidate_instances"] += 1
                stats["selected_instances"] += 1
                image_file = Path(image_path)
                if not image_file.exists():
                    stats["missing_files"] += 1
                    continue
                try:
                    with Image.open(image_path) as image:
                        rgb_image = image.convert("RGB")
                        x, y, w, h = [int(v) for v in bbox]
                        cropped = rgb_image.crop((x, y, x + w, y + h))
                        outputs.append(self.transform(cropped))
                except Exception:
                    stats["read_failures"] += 1
                    continue

        if stats["selected_instances"] == 0:
            outputs = self._load_patch_fallback_instances(json_path)
            if not outputs:
                raise ValueError("no patch fallback available")
            stats["fallback_used"] = 1

        stats["valid_instances"] = len(outputs)
        if stats["selected_instances"] > 0 and len(outputs) == 0:
            raise ValueError("selected instances became unreadable or missing")
        return outputs, stats

    def _load_patch_fallback_instances(self, json_path):
        json_file = Path(json_path)
        center = self._infer_center(json_file)
        patch_dir = Path(self.patch_root_template.format(center=center, json_stem=json_file.stem))
        if not patch_dir.exists():
            return []

        patch_entries = discover_patch_entries(patch_dir)
        if not patch_entries:
            return []

        sample_count = random.randint(self.fallback_min_instances, self.fallback_max_instances)
        if len(patch_entries) >= sample_count:
            chosen = random.sample(patch_entries, k=sample_count)
        else:
            chosen = [random.choice(patch_entries) for _ in range(sample_count)]

        outputs = []
        reader = PatchEntryReader()
        try:
            for patch_entry in chosen:
                try:
                    rgb_image = reader.read(patch_entry)
                    width, height = rgb_image.size
                    crop_w = random.randint(max(1, width // 4), width)
                    crop_h = random.randint(max(1, height // 4), height)
                    x = random.randint(0, max(0, width - crop_w))
                    y = random.randint(0, max(0, height - crop_h))
                    cropped = rgb_image.crop((x, y, x + crop_w, y + crop_h))
                    outputs.append(self.transform(cropped))
                except Exception:
                    continue
        finally:
            reader.close()
        return outputs

    def _infer_center(self, json_file):
        data_json_center = "/jhcnas1/jh/jh/Hcyto/data_json_center/"
        path_text = str(json_file)
        if data_json_center in path_text:
            return Path(path_text).stem
        return json_file.stem.split("-")[0]


# Backward-compatible aliases for existing selectors.
Cervix_WSI_MIL = WSIPatchDataset
Cervix_WSI_MIL_JSON = WSIJsonInstanceDataset
