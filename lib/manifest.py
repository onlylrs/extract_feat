from pathlib import Path


def _strip_wrapping_quotes(value: str) -> str:
    raw = value.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {'"', "'"}:
        return raw[1:-1]
    return raw


def parse_manifest_line(line, patch_root=None, expect_json=False):
    raw = _strip_wrapping_quotes(line)
    if not raw:
        raise ValueError("empty manifest line")

    normalized_path = Path(raw)
    if not normalized_path.is_absolute() and not expect_json:
        if patch_root is None:
            raise ValueError("patch_root is required for relative patch entries")
        normalized_path = Path(_strip_wrapping_quotes(str(patch_root))) / normalized_path

    slide_id = normalized_path.stem if expect_json else normalized_path.name
    return slide_id, str(normalized_path)


def build_output_path(output_dir, slide_id):
    return Path(output_dir) / f"{slide_id}.pt"
