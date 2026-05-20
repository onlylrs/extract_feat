import argparse
import os

import torch

from lib.datasets import Cervix_WSI_MIL, Cervix_WSI_MIL_JSON, WSIJsonInstanceDataset, WSIPatchDataset
from lib.extract_core import run_manifest_extraction
from lib.models import get_custom_transformer, load_backbone


BACKBONES = [
    "resnet50",
    "gpfm",
    "dinov2",
    "uni",
    "uni2",
    "conch",
    "mstar",
    "virchow",
    "virchow2",
    "h-optimus-0",
    "h-optimus-1",
    "ccs",
    "cytofm",
    "dinov3",
    "smartcyto_clip_vit_l16",
]

DATASET_MAP = {
    "patch": WSIPatchDataset,
    "json": WSIJsonInstanceDataset,
    "Cervix_WSI_MIL": Cervix_WSI_MIL,
    "Cervix_WSI_MIL_JSON": Cervix_WSI_MIL_JSON,
}


def parse_args():
    parser = argparse.ArgumentParser(description="WSI patch feature extraction")
    parser.add_argument("--backbone_model", required=True, choices=BACKBONES)
    parser.add_argument("--output_folder", required=True)
    parser.add_argument("--infer_set", required=True, help="Text file with one patch directory or JSON path per line")
    parser.add_argument("--dataset", default="patch", choices=sorted(DATASET_MAP))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--ckpt", default=None, help="Optional checkpoint path override")
    parser.add_argument("--patch_root", default=None, help="Root used for relative patch entries")
    parser.add_argument("--num_workers", type=int, default=4, help="Patch DataLoader workers for patch manifests")
    parser.add_argument("--prefetch_factor", type=int, default=2, help="DataLoader prefetch factor when workers > 0")
    parser.add_argument("--legacy_loading", action="store_true", help="Use the previous eager patch loading path")
    return parser.parse_args()


def _distributed_context():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return local_rank, rank, world_size


def main(args=None):
    args = parse_args() if args is None else args
    local_rank, rank, world_size = _distributed_context()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.output_folder, exist_ok=True)
    model = load_backbone(model=args.backbone_model, ckpt_path=args.ckpt).to(device).eval()
    transform = get_custom_transformer(args.backbone_model)

    run_manifest_extraction(
        infer_set=args.infer_set,
        dataset_name=args.dataset,
        output_folder=args.output_folder,
        model=model,
        transform=transform,
        batch_size=args.batch_size,
        device=device,
        dataset_map=DATASET_MAP,
        patch_root=args.patch_root,
        rank=rank,
        world_size=world_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        streaming=not args.legacy_loading,
    )


if __name__ == "__main__":
    main()
