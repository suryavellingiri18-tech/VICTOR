"""Deterministic Vector Craft & SVG Sanitizer Engine (Stage 7B-3, 0 MB VRAM)."""

from __future__ import annotations

import html
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Callable
import xml.etree.ElementTree as ET

from core.media._io import atomic_write_bytes, ensure_safe_existing_input, resolve_safe_executable

SAFE_EMPTY_SVG = '<svg xmlns="http://www.w3.org/2000/svg" />'

ALLOWED_SVG_ELEMENTS: frozenset[str] = frozenset(
    {
        "svg",
        "g",
        "defs",
        "path",
        "rect",
        "circle",
        "ellipse",
        "line",
        "polyline",
        "polygon",
        "text",
        "tspan",
        "lineargradient",
        "radialgradient",
        "stop",
        "clippath",
        "mask",
        "title",
        "desc",
    }
)

ALLOWED_SVG_ATTRS: frozenset[str] = frozenset(
    {
        "xmlns",
        "viewbox",
        "width",
        "height",
        "x",
        "y",
        "x1",
        "y1",
        "x2",
        "y2",
        "cx",
        "cy",
        "r",
        "rx",
        "ry",
        "d",
        "points",
        "transform",
        "fill",
        "fill-opacity",
        "fill-rule",
        "stroke",
        "stroke-width",
        "stroke-opacity",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-dasharray",
        "stroke-dashoffset",
        "opacity",
        "stop-color",
        "stop-opacity",
        "offset",
        "gradientunits",
        "gradienttransform",
        "shape-rendering",
        "text-anchor",
        "font-family",
        "font-size",
        "font-weight",
        "dx",
        "dy",
        "id",
        "class",
        "clip-rule",
        "clip-path",
        "mask",
        "style",
    }
)

_LOCAL_FRAGMENT_URL_RE = re.compile(r"^url\(#[-a-z0-9_]+\)$", re.IGNORECASE)
_DANGEROUS_SCHEMES = (
    "javascript:",
    "vbscript:",
    "data:text/html",
    "data:image/svg+xml",
    "http:",
    "https:",
    "@import",
    "expression(",
)


def _is_safe_svg_attr(local_key: str, raw_value: str) -> bool:
    if local_key not in ALLOWED_SVG_ATTRS:
        return False
    decoded = str(raw_value or "")
    for _ in range(3):
        nxt = html.unescape(decoded)
        if nxt == decoded:
            break
        decoded = nxt
    compact = re.sub(r"[\x00-\x20\x7f]+", "", decoded).lower()
    if any(bad in compact for bad in _DANGEROUS_SCHEMES) or "//" in compact:
        return False
    if "url(" in compact:
        if local_key in {"fill", "stroke", "clip-path", "mask"}:
            return bool(_LOCAL_FRAGMENT_URL_RE.fullmatch(compact))
        return False
    return True


def sanitize_svg_text(svg_text: str) -> str:
    """Strict element + attribute SVG allowlist serializer returning a safe placeholder on ParseError."""
    text = str(svg_text or "").strip()
    if not text:
        return SAFE_EMPTY_SVG

    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return SAFE_EMPTY_SVG

    def _local_name(tag: str) -> str:
        return tag.split("}", 1)[-1].lower() if isinstance(tag, str) else ""

    if _local_name(root.tag) != "svg":
        return SAFE_EMPTY_SVG

    def _clean_elem(elem: ET.Element) -> None:
        for attr_key in list(elem.attrib.keys()):
            local_k = _local_name(attr_key)
            if not _is_safe_svg_attr(local_k, str(elem.attrib.get(attr_key) or "")):
                del elem.attrib[attr_key]

        kept_children: list[ET.Element] = []
        for child in list(elem):
            cname = _local_name(child.tag)
            if cname in ALLOWED_SVG_ELEMENTS:
                _clean_elem(child)
                kept_children.append(child)
            elif cname == "a":
                # Strip anchor wrapper + href while preserving safe vector geometry children inside
                _clean_elem(child)
                kept_children.extend(list(child))
            # All non-allowlisted elements (script, foreignObject, handler, listener, set, animate*, feImage, style, image, use) are dropped
        elem[:] = kept_children

    _clean_elem(root)
    if "xmlns" not in root.attrib:
        root.set("xmlns", "http://www.w3.org/2000/svg")
    for el in root.iter():
        if isinstance(el.tag, str) and el.tag.startswith("{http://www.w3.org/2000/svg}"):
            el.tag = el.tag.split("}", 1)[1]
    return ET.tostring(root, encoding="unicode")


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

    # Optional svgo optimization when available on PATH excluding cwd (always shell=False)
    svgo_bin = resolve_safe_executable("svgo", override=svgo_path)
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
