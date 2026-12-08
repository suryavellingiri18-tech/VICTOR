"""Deterministic Vector Craft & SVG Sanitizer Engine (Stage 7B-3, 0 MB VRAM)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable
import xml.etree.ElementTree as ET

from core.media._io import atomic_write_bytes, ensure_safe_existing_input

_SCRIPT_BLOCK_RE = re.compile(r"<\s*(?:script|foreignObject|iframe|object|embed)\b[^>]*>.*?<\s*/\s*(?:script|foreignObject|iframe|object|embed)\s*>", re.IGNORECASE | re.DOTALL)
_SELF_CLOSING_DANGEROUS_RE = re.compile(r"<\s*(?:script|foreignObject|iframe|object|embed)\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_EVENT_ATTR_RE = re.compile(r"""\s+on[a-zA-Z0-9_-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.IGNORECASE)
_EXTERNAL_MEDIA_TAG_RE = re.compile(
    r"""<\s*(?:image|use)\b[^>]*(?:href|xlink:href)\s*=\s*(?:"(?:https?:|//|javascript:|vbscript:|data:text/html)[^"]*"|'(?:https?:|//|javascript:|vbscript:|data:text/html)[^']*')[^>]*>(?:.*?<\s*/\s*(?:image|use)\s*>)?""",
    re.IGNORECASE | re.DOTALL,
)
_DANGEROUS_URI_RE = re.compile(r"(?:javascript|vbscript)\s*:|data\s*:\s*text/html|expression\s*\(", re.IGNORECASE)


def sanitize_svg_text(svg_text: str) -> str:
    """Strip active script tags, event handlers, javascript: URIs, and external image/use refs from SVG."""
    text = str(svg_text or "").strip()
    if not text:
        return ""

    # Pre-strip obvious active tags/handlers/external refs cleanly before XML pass
    cleaned = _SCRIPT_BLOCK_RE.sub("", text)
    cleaned = _SELF_CLOSING_DANGEROUS_RE.sub("", cleaned)
    cleaned = _EXTERNAL_MEDIA_TAG_RE.sub("", cleaned)
    cleaned = _EVENT_ATTR_RE.sub("", cleaned)

    try:
        root = ET.fromstring(cleaned)
    except ET.ParseError:
        return _DANGEROUS_URI_RE.sub("blocked:", cleaned)

    def _local_name(tag: str) -> str:
        return tag.split("}", 1)[-1].lower() if isinstance(tag, str) else ""

    def _clean_elem(elem: ET.Element) -> None:
        # Clean attributes on elem
        for attr_key in list(elem.attrib.keys()):
            local_k = _local_name(attr_key)
            val = str(elem.attrib.get(attr_key) or "")
            if local_k.startswith("on"):
                del elem.attrib[attr_key]
                continue
            if local_k in {"href", "src"} or "href" in local_k or local_k == "style":
                if _DANGEROUS_URI_RE.search(val):
                    del elem.attrib[attr_key]

        # Filter dangerous child elements recursively
        kept_children: list[ET.Element] = []
        for child in list(elem):
            cname = _local_name(child.tag)
            if cname in {"script", "foreignobject", "iframe", "object", "embed"}:
                continue
            if cname in {"image", "use"}:
                href_vals = [
                    str(v).strip()
                    for k, v in child.attrib.items()
                    if _local_name(k) in {"href", "src"} or "href" in _local_name(k)
                ]
                if any(
                    re.match(r"^(?:https?:|//|javascript:|vbscript:|data:text/html)", hv, re.IGNORECASE)
                    for hv in href_vals
                ):
                    continue
            _clean_elem(child)
            kept_children.append(child)
        elem[:] = kept_children

    _clean_elem(root)
    if _local_name(root.tag) == "svg" and "xmlns" not in root.attrib:
        root.set("xmlns", "http://www.w3.org/2000/svg")
    # Remove XML namespace prefixes injected by ElementTree like ns0: when serializing SVG
    for el in root.iter():
        if isinstance(el.tag, str) and el.tag.startswith("{http://www.w3.org/2000/svg}"):
            el.tag = el.tag.split("}", 1)[1]
    serialized = ET.tostring(root, encoding="unicode")
    serialized = _DANGEROUS_URI_RE.sub("blocked:", serialized)
    return serialized


def _fallback_pillow_svg(img, *, color_mode: str = "color", max_dim: int = 96) -> tuple[str, int, int]:
    """Convert a raster Pillow image into deterministic quantized horizontal scanline SVG rects."""
    from PIL import Image

    orig_w, orig_h = img.size
    scale = min(1.0, max_dim / max(1, max(orig_w, orig_h)))
    grid_w = max(1, round(orig_w * scale))
    grid_h = max(1, round(orig_h * scale))
    small = img.resize((grid_w, grid_h), Image.Resampling.BILINEAR)

    if str(color_mode or "").strip().lower() in {"bw", "binary", "mono", "monochrome"}:
        gray = small.convert("L")
        quant = gray.point(lambda p: 0 if p < 128 else 255).convert("RGB")
    else:
        quant = small.convert("RGB").quantize(colors=10).convert("RGB")

    px = quant.load()
    rects: list[str] = []
    for y in range(grid_h):
        x = 0
        while x < grid_w:
            rgb = px[x, y]
            run_end = x + 1
            while run_end < grid_w and px[run_end, y] == rgb:
                run_end += 1
            # Skip pure white background spans so transparent-flattened backgrounds stay clean
            if rgb != (255, 255, 255):
                fill = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
                rects.append(f'<rect x="{x}" y="{y}" width="{run_end - x}" height="1" fill="{fill}" />')
            x = run_end

    body = "\n  ".join(rects)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {grid_w} {grid_h}" '
        f'width="{orig_w}" height="{orig_h}" shape-rendering="crispEdges">\n'
        f"  {body}\n"
        f"</svg>\n"
    )
    return svg, orig_w, orig_h


def vectorize_image_to_svg(
    input_path: str | Path,
    output_path: str | Path,
    *,
    color_mode: str = "color",
    svgo_path: str | Path | None = None,
    run_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Vectorize a raster image into a sanitized SVG, compositing RGBA transparency onto white."""
    from PIL import Image

    src = ensure_safe_existing_input(input_path)
    out = Path(output_path)
    if out.suffix.lower() != ".svg":
        raise ValueError("Vectorized output path must use a .svg extension.")

    with Image.open(src) as img:
        orig_w, orig_h = img.size
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            composited = Image.new("RGB", rgba.size, (255, 255, 255))
            composited.paste(rgba, mask=rgba.split()[3])
        else:
            composited = img.convert("RGB")

        backend = "pillow_scanline"
        raw_svg = ""
        try:
            import vtracer  # type: ignore

            with tempfile.TemporaryDirectory(prefix="victor_vt_") as tmp_dir:
                tmp_png = Path(tmp_dir) / "input.png"
                tmp_svg = Path(tmp_dir) / "out.svg"
                composited.save(tmp_png, format="PNG")
                mode = "binary" if str(color_mode or "").lower() in {"bw", "binary", "mono"} else "color"
                vtracer.convert_image_to_svg_py(str(tmp_png), str(tmp_svg), colormode=mode)
                raw_svg = tmp_svg.read_text(encoding="utf-8", errors="replace")
                backend = "vtracer"
        except Exception:
            raw_svg, orig_w, orig_h = _fallback_pillow_svg(composited, color_mode=color_mode)

    sanitized_svg = sanitize_svg_text(raw_svg)

    # Optional svgo optimization when available on PATH (always shell=False)
    svgo_bin = str(svgo_path) if svgo_path else shutil.which("svgo")
    svgo_applied = False
    if svgo_bin:
        runner = run_fn or subprocess.run
        with tempfile.TemporaryDirectory(prefix="victor_svgo_") as tmp_dir:
            in_svg = Path(tmp_dir) / "in.svg"
            out_svg = Path(tmp_dir) / "opt.svg"
            in_svg.write_text(sanitized_svg, encoding="utf-8")
            proc = runner(
                [svgo_bin, "--input", str(in_svg), "--output", str(out_svg)],
                shell=False,
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
            )
            if getattr(proc, "returncode", 1) == 0 and out_svg.is_file():
                sanitized_svg = sanitize_svg_text(out_svg.read_text(encoding="utf-8", errors="replace"))
                svgo_applied = True

    saved = atomic_write_bytes(out, sanitized_svg.encode("utf-8"))
    return {
        "ok": True,
        "operation": "vectorize",
        "backend": backend,
        "svgo_applied": svgo_applied,
        "input_path": str(src),
        "output_path": str(saved),
        "width": int(orig_w),
        "height": int(orig_h),
        "size_bytes": saved.stat().st_size,
        "message": f"Vectorized {src.name} ({backend}) -> {saved.name}.",
    }
