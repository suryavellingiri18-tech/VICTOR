"""Deterministic CPU-only Photo & Raster Image Editing Engine (Stage 7B-3, 0 MB VRAM)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from core.media._io import atomic_write_bytes, ensure_safe_existing_input

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tiff"})
_EXT_TO_PIL_FORMAT: dict[str, str] = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tiff": "TIFF",
}


def _load_pil():
    from PIL import Image, ImageEnhance, ImageOps

    return Image, ImageEnhance, ImageOps


def _flatten_rgba_to_white(img):
    Image, _, _ = _load_pil()
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return bg
    return img.convert("RGB") if img.mode != "RGB" else img


def _encode_and_write_image(img, output_path: str | Path, *, target_format: str | None = None) -> tuple[Path, str]:
    out = Path(output_path)
    fmt = (target_format or _EXT_TO_PIL_FORMAT.get(out.suffix.lower()) or "PNG").strip().upper()
    if fmt == "JPG":
        fmt = "JPEG"
    if fmt not in {"PNG", "JPEG", "WEBP", "BMP", "TIFF"}:
        raise ValueError(f"Unsupported image output format '{fmt}'. Use PNG, JPEG, or WEBP.")

    to_save = _flatten_rgba_to_white(img) if fmt == "JPEG" else img
    buf = io.BytesIO()
    save_kwargs: dict[str, Any] = {}
    if fmt in {"JPEG", "WEBP"}:
        save_kwargs["quality"] = 92
    to_save.save(buf, format=fmt, **save_kwargs)
    saved = atomic_write_bytes(out, buf.getvalue())
    return saved, fmt


def inspect_image(input_path: str | Path) -> dict[str, Any]:
    """Read-only inspection of image dimensions, format, mode, and file size."""
    Image, _, _ = _load_pil()
    src = ensure_safe_existing_input(input_path)
    with Image.open(src) as img:
        width, height = img.size
        return {
            "ok": True,
            "media_type": "image",
            "path": str(src),
            "width": int(width),
            "height": int(height),
            "format": str(img.format or src.suffix.lstrip(".").upper()),
            "mode": str(img.mode),
            "animated": bool(getattr(img, "is_animated", False)),
            "size_bytes": src.stat().st_size,
            "message": f"{src.name}: {width}x{height} {img.format or src.suffix.lstrip('.').upper()} ({src.stat().st_size} B).",
        }


def resize_image(
    input_path: str | Path,
    output_path: str | Path,
    *,
    width: int | None = None,
    height: int | None = None,
    keep_aspect: bool = True,
) -> dict[str, Any]:
    """Deterministically resize an image with LANCZOS resampling and atomic save."""
    Image, _, _ = _load_pil()
    src = ensure_safe_existing_input(input_path)
    if width is None and height is None:
        raise ValueError("Specify at least one of 'width' or 'height'.")

    with Image.open(src) as img:
        orig_w, orig_h = img.size
        target_w = int(width) if width is not None else None
        target_h = int(height) if height is not None else None
        if target_w is not None and not (1 <= target_w <= 16384):
            raise ValueError("Width must be between 1 and 16384 pixels.")
        if target_h is not None and not (1 <= target_h <= 16384):
            raise ValueError("Height must be between 1 and 16384 pixels.")

        if target_w is not None and target_h is None:
            target_h = max(1, round(orig_h * (target_w / max(1, orig_w))))
        elif target_h is not None and target_w is None:
            target_w = max(1, round(orig_w * (target_h / max(1, orig_h))))
        elif keep_aspect and target_w is not None and target_h is not None:
            scale = min(target_w / max(1, orig_w), target_h / max(1, orig_h))
            target_w = max(1, round(orig_w * scale))
            target_h = max(1, round(orig_h * scale))

        resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        saved, fmt = _encode_and_write_image(resized, output_path)
        return {
            "ok": True,
            "operation": "resize",
            "input_path": str(src),
            "output_path": str(saved),
            "width": target_w,
            "height": target_h,
            "format": fmt,
            "size_bytes": saved.stat().st_size,
            "message": f"Resized {src.name} to {target_w}x{target_h} -> {saved.name}.",
        }


def crop_image(
    input_path: str | Path,
    output_path: str | Path,
    *,
    left: int,
    top: int,
    right: int,
    bottom: int,
) -> dict[str, Any]:
    """Crop an image to validated pixel bounds [left, top, right, bottom]."""
    Image, _, _ = _load_pil()
    src = ensure_safe_existing_input(input_path)
    l_px, t_px, r_px, b_px = int(left), int(top), int(right), int(bottom)
    with Image.open(src) as img:
        orig_w, orig_h = img.size
        if not (0 <= l_px < r_px <= orig_w and 0 <= t_px < b_px <= orig_h):
            raise ValueError(
                f"Invalid crop box ({l_px}, {t_px}, {r_px}, {b_px}) for image size {orig_w}x{orig_h}."
            )
        cropped = img.crop((l_px, t_px, r_px, b_px))
        saved, fmt = _encode_and_write_image(cropped, output_path)
        w, h = cropped.size
        return {
            "ok": True,
            "operation": "crop",
            "input_path": str(src),
            "output_path": str(saved),
            "width": w,
            "height": h,
            "format": fmt,
            "size_bytes": saved.stat().st_size,
            "message": f"Cropped {src.name} to {w}x{h} -> {saved.name}.",
        }


def convert_image(
    input_path: str | Path,
    output_path: str | Path,
    *,
    target_format: str | None = None,
) -> dict[str, Any]:
    """Convert an image cleanly between PNG, JPEG, and WEBP with atomic write."""
    Image, _, _ = _load_pil()
    src = ensure_safe_existing_input(input_path)
    with Image.open(src) as img:
        saved, fmt = _encode_and_write_image(img, output_path, target_format=target_format)
        w, h = img.size
        return {
            "ok": True,
            "operation": "convert",
            "input_path": str(src),
            "output_path": str(saved),
            "width": w,
            "height": h,
            "format": fmt,
            "size_bytes": saved.stat().st_size,
            "message": f"Converted {src.name} to {fmt} -> {saved.name}.",
        }


def adjust_image(
    input_path: str | Path,
    output_path: str | Path,
    *,
    brightness: float = 1.0,
    contrast: float = 1.0,
    grayscale: bool = False,
) -> dict[str, Any]:
    """Adjust brightness, contrast, or grayscale deterministically."""
    Image, ImageEnhance, ImageOps = _load_pil()
    src = ensure_safe_existing_input(input_path)
    b_val = max(0.05, min(4.0, float(brightness)))
    c_val = max(0.05, min(4.0, float(contrast)))
    with Image.open(src) as img:
        out_img = img.copy()
        if grayscale:
            out_img = ImageOps.grayscale(out_img)
        if abs(b_val - 1.0) > 1e-4:
            out_img = ImageEnhance.Brightness(out_img).enhance(b_val)
        if abs(c_val - 1.0) > 1e-4:
            out_img = ImageEnhance.Contrast(out_img).enhance(c_val)
        saved, fmt = _encode_and_write_image(out_img, output_path)
        w, h = out_img.size
        return {
            "ok": True,
            "operation": "adjust",
            "input_path": str(src),
            "output_path": str(saved),
            "width": w,
            "height": h,
            "format": fmt,
            "size_bytes": saved.stat().st_size,
            "message": f"Adjusted {src.name} -> {saved.name}.",
        }


def remove_background_simple(
    input_path: str | Path,
    output_path: str | Path,
    *,
    bg_color: tuple[int, int, int] | None = None,
    tolerance: int = 30,
) -> dict[str, Any]:
    """Remove a uniform solid background color into RGBA transparency (0 MB VRAM)."""
    Image, _, _ = _load_pil()
    src = ensure_safe_existing_input(input_path)
    tol = max(0, min(200, int(tolerance)))
    tol_sq = tol * tol

    with Image.open(src) as img:
        rgba = img.convert("RGBA")
        w, h = rgba.size
        pixels = list(rgba.get_flattened_data() if hasattr(rgba, "get_flattened_data") else rgba.getdata())
        ref = tuple(int(c) for c in bg_color[:3]) if bg_color is not None else pixels[0][:3]
        new_pixels = []
        removed = 0
        for r, g, b, a in pixels:
            dist_sq = (r - ref[0]) ** 2 + (g - ref[1]) ** 2 + (b - ref[2]) ** 2
            if dist_sq <= tol_sq:
                new_pixels.append((r, g, b, 0))
                removed += 1
            else:
                new_pixels.append((r, g, b, a))
        out_img = Image.new("RGBA", (w, h))
        out_img.putdata(new_pixels)
        saved, _ = _encode_and_write_image(out_img, output_path, target_format="PNG")
        return {
            "ok": True,
            "operation": "remove_background",
            "input_path": str(src),
            "output_path": str(saved),
            "width": w,
            "height": h,
            "transparent_pixels": removed,
            "format": "PNG",
            "size_bytes": saved.stat().st_size,
            "message": f"Removed solid background on {src.name} -> {saved.name}.",
        }
