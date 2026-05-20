#!/usr/bin/env bash
set -euo pipefail

gpus=1
infer_set=""
args=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --multigpu)
      gpus="$2"
      shift 2
      ;;
    --infer_set)
      infer_set="$2"
      args+=("$1" "$2")
      shift 2
      ;;
    *)
      args+=("$1")
      shift
      ;;
  esac
done

if [ -z "$infer_set" ]; then
  echo "missing required --infer_set" >&2
  exit 2
fi

log_dir="logs"
mkdir -p "$log_dir"
infer_name="$(basename "$infer_set")"
infer_name="${infer_name%.*}"
log_tmp="$log_dir/${infer_name}_launching.log"

if [ "$gpus" -le 1 ]; then
  nohup bash -c 'echo "PID=$$"; exec "$@"' bash python3 extract_features.py "${args[@]}" > "$log_tmp" 2>&1 &
else
  nohup bash -c 'echo "PID=$$"; exec "$@"' bash torchrun --standalone --nproc_per_node "$gpus" extract_features.py "${args[@]}" > "$log_tmp" 2>&1 &
fi

pid="$!"
log="$log_dir/${infer_name}_${pid}.log"
mv "$log_tmp" "$log"
echo "started pid=$pid"
echo "log=$log"
