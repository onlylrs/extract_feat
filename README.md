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