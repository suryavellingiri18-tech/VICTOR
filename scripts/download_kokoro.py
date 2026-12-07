"""Download official Kokoro v1.0 ONNX weights and voices into models/kokoro/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request

_RELEASE_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
_MODEL_FILES = {
    "int8": ("kokoro-v1.0.int8.onnx", f"{_RELEASE_BASE}/kokoro-v1.0.int8.onnx"),
    "fp32": ("kokoro-v1.0.onnx", f"{_RELEASE_BASE}/kokoro-v1.0.onnx"),
}
_VOICES_FILE = ("voices-v1.0.bin", f"{_RELEASE_BASE}/voices-v1.0.bin")


def _download_file(url: str, dest: Path, *, force: bool = False) -> Path:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[download_kokoro] Using existing {dest} ({dest.stat().st_size:,} bytes)")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "VICTOR-Downloader/1.0"})
    print(f"[download_kokoro] Downloading {dest.name} from {url} ...")

    bytes_read = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_fh:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out_fh.write(chunk)
            bytes_read += len(chunk)
            if total > 0 and bytes_read % (8 * 1024 * 1024) < len(chunk):
                pct = (bytes_read / total) * 100.0
                print(f"  {dest.name}: {pct:.0f}% ({bytes_read // (1024 * 1024)} MB / {total // (1024 * 1024)} MB)")

    if bytes_read <= 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded empty file from {url}")

    tmp_path.replace(dest)
    print(f"[download_kokoro] Saved {dest} ({bytes_read:,} bytes)")
    return dest


def download_kokoro_models(
    target_dir: str | Path = "models/kokoro",
    *,
    variant: str = "int8",
    force: bool = False,
) -> tuple[Path, Path]:
    """Download the requested Kokoro ONNX model variant and voices-v1.0.bin."""
    if variant not in _MODEL_FILES:
        raise ValueError(f"Unsupported variant {variant!r}; choose 'int8' or 'fp32'.")
    out_dir = Path(target_dir)
    model_name, model_url = _MODEL_FILES[variant]
    voices_name, voices_url = _VOICES_FILE
    model_path = _download_file(model_url, out_dir / model_name, force=force)
    voices_path = _download_file(voices_url, out_dir / voices_name, force=force)
    return model_path, voices_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download Kokoro v1.0 ONNX TTS models.")
    parser.add_argument(
        "--dir",
        default="models/kokoro",
        help="Destination directory (default: models/kokoro).",
    )
    variant_group = parser.add_mutually_exclusive_group()
    variant_group.add_argument(
        "--int8",
        dest="variant",
        action="store_const",
        const="int8",
        help="Download quantized kokoro-v1.0.int8.onnx (~92 MB, default, fast on CPU).",
    )
    variant_group.add_argument(
        "--fp32",
        dest="variant",
        action="store_const",
        const="fp32",
        help="Download full kokoro-v1.0.onnx (~325 MB).",
    )
    parser.set_defaults(variant="int8")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args(argv)
    download_kokoro_models(args.dir, variant=args.variant, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
