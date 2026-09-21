# Usage

Single GPU(default)

```bash
CUDA_VISIBLE_DEVICES=0 ./run_extract.sh \
  --backbone_model <model name> \
  --ckpt /path/to/ckpt.pth \
  --infer_set /path/to/input.txt \
  --output_folder /path/to/out \
```

Multi-GPU
```bash
CUDA_VISIBLE_DEVICES=0,1 ./run_extract.sh \
  --multigpu 2 \
  --backbone_model <model name> \
  --ckpt /path/to/ckpt.pth \
  --infer_set /path/to/input.txt \
  --output_folder /path/to/out
```

Example input.txt:
```bash
"/jhcnas6/Private/SYS1/patches/N2 001510#12_18"
"/jhcnas6/Private/SYS1/patches/N2 Z03789#7_8"
"/jhcnas6/Private/SYS1/patches/N2 ZZ1570#7_33"
```
（引号可有可无）

每行目录既可以包含普通 JPEG/PNG patch，也可以包含
`shard-000000.tar` 形式的 TAR 分片；程序会自动识别。检测到 TAR 后只读取分片成员，
不会重复读取同目录下的 `preview/` 样本。

If input.txt is relative path, add `--patch_root`. Example:

input.txt:
```bash
N2 001510#12_18
Z03789#7_8
ZZ1570#7_33
```

then 
```bash
CUDA_VISIBLE_DEVICES=0 ./run_extract.sh \
  --patch_root /jhcnas6/Private/SYS1/patches \
  --backbone_model <model name> \
  --ckpt /path/to/ckpt.pth \
  --infer_set /path/to/input.txt \
  --output_folder /path/to/out \
```


Other configs see `parse_args()` in `extract_features.py`.

Generated output directories and files are recursively set to permission mode `777` by default.
Use `--output_mode 775` (or change `DEFAULT_OUTPUT_MODE` in `extract_features.py`) to adjust it.

POH SmartCyto backbone：

```bash
CUDA_VISIBLE_DEVICES=0 ./run_extract.sh \
  --backbone_model smartcyto_clip_vit_l16 \
  --infer_set generated_splits/poh/poh_infer.txt \
  --output_folder /jhcnas6/Private/POH/feat/smartcyto_clip_vit_l16
```

CROWN backbone（默认权重路径为
`/jhcnas6/Private/temp/X_Ckpts/crono_ckpts/CROWN.pth`）：

```bash
CUDA_VISIBLE_DEVICES=0 ./run_extract.sh \
  --backbone_model crown \
  --infer_set /path/to/input.txt \
  --output_folder /path/to/out
```

也可以用 `--ckpt /path/to/CROWN.pth` 覆盖默认权重路径。
