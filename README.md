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
未压缩的 `*.tar` 分片（如 `shard-000000.tar` 或 `ABN0000047_0001.tar`）；程序会自动识别。
检测到 TAR 后只读取分片成员，不会重复读取同目录下的 `preview/`、`sample/` 样本。
如果 `index.json` 的 `patches` 列表指定了 `shard`，只读取索引引用的分片，避免重复读取旧分片。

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
`/jhcnas6/Cytology/Private/temp/X_Ckpts/crown_ckpts/CROWN.pth`）：

```bash
CUDA_VISIBLE_DEVICES=0 ./run_extract.sh \
  --backbone_model crown \
  --infer_set /path/to/input.txt \
  --output_folder /path/to/out
```

也可以用 `--ckpt /path/to/CROWN.pth` 覆盖默认权重路径。
