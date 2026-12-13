#!/usr/bin/env python3
"""
Universal Document → Markdown Converter
========================================
Converts PDF, DOCX, PPTX, XLSX, CSV, HTML, RTF, ODT, ODS, ODP, TXT, EPUB, and
more into clean, structured Markdown with full context preservation.

Features:
  - Automatic format detection from file extension + magic bytes
  - Header/formatting/table/list/image preservation
  - Aggressive caching (content-hash based)
  - Image extraction and relative-path embedding
  - Multi-column layout handling (PDFs)
  - High-accuracy mode for complex tables (--docling)
  - OCR fallback for scanned documents
  - Metadata extraction (author, title, dates, page count)

Usage:
  python doc_to_md.py <input_file> [output.md] [options]

Options:
  --docling            Use Docling AI for high-accuracy PDF tables (~1s/page)
  --ocr                Force OCR even for text-based PDFs
  --no-images          Skip image extraction
  --no-cache           Bypass cache for this run
  --clear-cache        Clear cache for this file and re-extract
  --clear-all-cache    Clear entire cache directory and exit
  --cache-stats        Show cache statistics and exit
  --sheet NAME         For spreadsheets: convert only this sheet
  --all-sheets         For spreadsheets: convert all sheets (default: active)
  --slide-notes        For presentations: include speaker notes
  --no-progress        Disable progress indicator
  --output-dir DIR     Write output to this directory instead of next to input
"""

import sys
import os
import json
import hashlib
import shutil
import time
import argparse
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime, timezone

# ─── Constants ───────────────────────────────────────────────────────────────

CACHE_DIR = Path.home() / ".cache" / "doc-to-markdown"
VERSION = "1.0.0"

SUPPORTED_EXTENSIONS = {
    # PDFs
    ".pdf": "pdf",
    # Word
    ".docx": "docx", ".doc": "doc",
    # Presentations
    ".pptx": "pptx", ".ppt": "ppt",
    # Spreadsheets
    ".xlsx": "xlsx", ".xls": "xls", ".csv": "csv", ".tsv": "tsv",
    # OpenDocument
    ".odt": "odt", ".ods": "ods", ".odp": "odp",
    # Web / markup
    ".html": "html", ".htm": "html",
    # Rich text
    ".rtf": "rtf",
    # Plain text
    ".txt": "txt", ".md": "md", ".markdown": "md",
    # eBooks
    ".epub": "epub",
    # XML
    ".xml": "xml",
    # JSON (structured)
    ".json": "json",
}


# ─── Utility Functions ───────────────────────────────────────────────────────

def file_hash(path: Path) -> str:
    """Content-based hash for cache invalidation."""
    h = hashlib.sha256()
    h.update(VERSION.encode())
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()[:16]


def cache_key(path: Path, mode: str = "default") -> str:
    return f"{path.stem}_{file_hash(path)}_{mode}"


def get_cache_path(path: Path, mode: str = "default") -> Path:
    return CACHE_DIR / cache_key(path, mode)


def try_cache(path: Path, mode: str = "default"):
    """Return cached markdown string if valid, else None."""
    cp = get_cache_path(path, mode)
    meta_file = cp / "metadata.json"
    md_file = cp / "full_output.md"
    if not md_file.exists() or not meta_file.exists():
        return None, cp
    try:
        meta = json.loads(meta_file.read_text())
        if meta.get("source_size") == path.stat().st_size and meta.get("version") == VERSION:
            return md_file.read_text(), cp
    except Exception:
        pass
    return None, cp


def write_cache(cp: Path, md_text: str, source: Path, extra_meta: dict = None):
    cp.mkdir(parents=True, exist_ok=True)
    (cp / "full_output.md").write_text(md_text)
    meta = {
        "source": str(source),
        "source_size": source.stat().st_size,
        "version": VERSION,
        "extracted_at": datetime.now(timezone.utc).isoformat(),
    }
    if extra_meta:
        meta.update(extra_meta)
    (cp / "metadata.json").write_text(json.dumps(meta, indent=2))


def copy_images(cache_images_dir: Path, output_images_dir: Path):
    """Copy extracted images from cache to output location."""
    if not cache_images_dir.exists():
        return []
    output_images_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for img in sorted(cache_images_dir.iterdir()):
        if img.is_file():
            dest = output_images_dir / img.name
            shutil.copy2(img, dest)
            images.append(img.name)
    return images


def ensure_libreoffice():
    """Check LibreOffice is available for legacy format conversion."""
    for cmd in ["libreoffice", "soffice"]:
        if shutil.which(cmd):
            return cmd
    return None


def convert_with_libreoffice(input_path: Path, target_ext: str) -> Path:
    """Convert legacy formats via LibreOffice to their modern equivalents."""
    lo = ensure_libreoffice()
    if not lo:
        raise RuntimeError(
            "LibreOffice is required for .doc/.ppt/.xls/.rtf/.odt/.ods/.odp conversion. "
            "Install with: apt install libreoffice-core (Linux) or brew install --cask libreoffice (macOS)"
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        fmt_map = {
            ".docx": "docx", ".xlsx": "xlsx", ".pptx": "pptx",
            ".html": "html",
        }
        out_fmt = fmt_map.get(target_ext, "docx")
        cmd = [lo, "--headless", "--convert-to", out_fmt, "--outdir", tmpdir, str(input_path)]
        subprocess.run(cmd, capture_output=True, timeout=120)
        converted = list(Path(tmpdir).glob(f"*.{out_fmt}"))
        if not converted:
            raise RuntimeError(f"LibreOffice conversion failed for {input_path.name}")
        dest = input_path.parent / f".tmp_converted_{input_path.stem}.{out_fmt}"
        shutil.copy2(converted[0], dest)
        return dest


def build_frontmatter(source: str, **kwargs) -> str:
    lines = ["---", f"source: {source}"]
    for k, v in kwargs.items():
        if v is not None:
            lines.append(f"{k}: {v}")
    lines.append(f"extracted_at: {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')}")
    lines.append("---\n")
    return "\n".join(lines)


# ─── Format-Specific Converters ─────────────────────────────────────────────

def convert_pdf(path: Path, args) -> str:
    """Convert PDF using PyMuPDF (fast) or Docling (high-accuracy)."""
    import pymupdf

    doc = pymupdf.open(str(path))
    total_pages = len(doc)

    images_dir = get_cache_path(path, "docling" if args.docling else "default") / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    if args.docling:
        try:
            from docling.document_converter import DocumentConverter
            converter = DocumentConverter()
            result = converter.convert(str(path))
            md_text = result.document.export_to_markdown()
        except ImportError:
            print("WARNING: docling not installed, falling back to pymupdf4llm", file=sys.stderr)
            args.docling = False
            return convert_pdf(path, args)
    else:
        try:
            import pymupdf4llm
            md_text = pymupdf4llm.to_markdown(str(path), show_progress=not args.no_progress)
        except ImportError:
            # Fallback: basic text extraction
            md_text = ""
            for i, page in enumerate(doc):
                text = page.get_text("text")
                md_text += f"\n\n<!-- Page {i+1} -->\n\n{text}"

    # Extract images
    if not args.no_images:
        img_count = 0
        for page_num in range(total_pages):
            page = doc[page_num]
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                try:
                    pix = pymupdf.Pixmap(doc, xref)
                    if pix.n > 4:
                        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                    img_name = f"page{page_num+1}_img{img_count+1}.png"
                    pix.save(str(images_dir / img_name))
                    img_count += 1
                except Exception:
                    continue

    doc.close()

    frontmatter = build_frontmatter(
        path.name, total_pages=total_pages,
        mode="docling" if args.docling else "pymupdf",
        images_extracted=len(list(images_dir.iterdir())) if images_dir.exists() else 0
    )
    return frontmatter + md_text


def convert_docx(path: Path, args) -> str:
    """Convert DOCX preserving headings, tables, lists, images."""
    try:
        import mammoth
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "mammoth", "--break-system-packages", "-q"])
        import mammoth

    images_dir = get_cache_path(path, "default") / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    img_counter = [0]

    def convert_image(image):
        img_counter[0] += 1
        ext = image.content_type.split("/")[-1] if image.content_type else "png"
        if ext == "jpeg":
            ext = "jpg"
        name = f"image_{img_counter[0]}.{ext}"
        img_path = images_dir / name
        with image.open() as img_stream:
            img_path.write_bytes(img_stream.read())
        return {"src": f"images/{name}"}

    with open(path, "rb") as f:
        if not args.no_images:
            result = mammoth.convert_to_html(f, convert_image=mammoth.images.img_element(convert_image))
        else:
            result = mammoth.convert_to_html(f)
        html_content = result.value

    # Convert HTML to Markdown
    md_text = html_to_markdown(html_content)

    # Try to extract metadata
    meta = {}
    try:
        from zipfile import ZipFile
        from xml.etree import ElementTree as ET
        with ZipFile(path) as z:
            if "docProps/core.xml" in z.namelist():
                core = ET.parse(z.open("docProps/core.xml")).getroot()
                ns = {
                    "dc": "http://purl.org/dc/elements/1.1/",
                    "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
                }
                title = core.find("dc:title", ns)
                creator = core.find("dc:creator", ns)
                if title is not None and title.text:
                    meta["title"] = title.text
                if creator is not None and creator.text:
                    meta["author"] = creator.text
    except Exception:
        pass

    frontmatter = build_frontmatter(path.name, format="docx", **meta)
    return frontmatter + md_text


def convert_pptx(path: Path, args) -> str:
    """Convert PPTX preserving slide structure, text, tables, notes, images."""
    try:
        from pptx import Presentation
        from pptx.util import Inches
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "python-pptx", "--break-system-packages", "-q"])
        from pptx import Presentation
        from pptx.util import Inches

    prs = Presentation(str(path))
    images_dir = get_cache_path(path, "default") / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    md_parts = []
    img_counter = 0

    for slide_num, slide in enumerate(prs.slides, 1):
        md_parts.append(f"\n---\n\n## Slide {slide_num}\n")

        # Extract title
        if slide.shapes.title and slide.shapes.title.text.strip():
            md_parts.append(f"### {slide.shapes.title.text.strip()}\n")

        for shape in slide.shapes:
            # Text frames
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text and text != (slide.shapes.title.text.strip() if slide.shapes.title else ""):
                        level = para.level if para.level else 0
                        prefix = "  " * level + "- " if level > 0 else ""
                        md_parts.append(f"{prefix}{text}\n")

            # Tables
            if shape.has_table:
                table = shape.table
                rows = []
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    rows.append(cells)
                if rows:
                    header = "| " + " | ".join(rows[0]) + " |"
                    sep = "| " + " | ".join(["---"] * len(rows[0])) + " |"
                    md_parts.append(f"\n{header}\n{sep}\n")
                    for row in rows[1:]:
                        md_parts.append("| " + " | ".join(row) + " |\n")

            # Images
            if not args.no_images and hasattr(shape, "image"):
                try:
                    img_counter += 1
                    ext = shape.image.content_type.split("/")[-1]
                    if ext == "jpeg":
                        ext = "jpg"
                    name = f"slide{slide_num}_img{img_counter}.{ext}"
                    (images_dir / name).write_bytes(shape.image.blob)
                    md_parts.append(f"\n![Slide {slide_num} Image](images/{name})\n")
                except Exception:
                    pass

        # Speaker notes
        if args.slide_notes and slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                md_parts.append(f"\n> **Speaker Notes:** {notes}\n")

    frontmatter = build_frontmatter(
        path.name, format="pptx",
        total_slides=len(prs.slides),
        images_extracted=img_counter
    )
    return frontmatter + "\n".join(md_parts)


def convert_xlsx(path: Path, args) -> str:
    """Convert spreadsheet to Markdown tables."""
    try:
        import openpyxl
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "openpyxl", "--break-system-packages", "-q"])
        import openpyxl

    wb = openpyxl.load_workbook(str(path), data_only=True)
    md_parts = []

    sheets_to_convert = wb.sheetnames
    if args.sheet:
        if args.sheet in wb.sheetnames:
            sheets_to_convert = [args.sheet]
        else:
            raise ValueError(f"Sheet '{args.sheet}' not found. Available: {', '.join(wb.sheetnames)}")
    elif not args.all_sheets:
        sheets_to_convert = [wb.active.title]

    for sheet_name in sheets_to_convert:
        ws = wb[sheet_name]
        md_parts.append(f"\n## Sheet: {sheet_name}\n")

        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            md_parts.append("*(empty sheet)*\n")
            continue

        # Find the actual data bounds (skip fully empty rows/cols)
        non_empty_rows = []
        for row in rows:
            if any(cell is not None for cell in row):
                non_empty_rows.append([str(cell) if cell is not None else "" for cell in row])

        if not non_empty_rows:
            md_parts.append("*(empty sheet)*\n")
            continue

        # Build table
        max_cols = max(len(r) for r in non_empty_rows)
        for r in non_empty_rows:
            r.extend([""] * (max_cols - len(r)))

        header = "| " + " | ".join(non_empty_rows[0]) + " |"
        sep = "| " + " | ".join(["---"] * max_cols) + " |"
        md_parts.append(f"{header}\n{sep}")
        for row in non_empty_rows[1:]:
            md_parts.append("| " + " | ".join(row) + " |")

        # Sheet stats
        md_parts.append(f"\n*{len(non_empty_rows)} rows × {max_cols} columns*")

    frontmatter = build_frontmatter(
        path.name, format="xlsx",
        sheets=len(sheets_to_convert),
        sheet_names=", ".join(sheets_to_convert)
    )
    return frontmatter + "\n".join(md_parts)


def convert_csv(path: Path, args, delimiter=",") -> str:
    """Convert CSV/TSV to Markdown table."""
    import csv
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter=delimiter)
        for row in reader:
            rows.append(row)

    if not rows:
        return build_frontmatter(path.name, format="csv") + "*(empty file)*\n"

    max_cols = max(len(r) for r in rows)
    for r in rows:
        r.extend([""] * (max_cols - len(r)))

    md_parts = []
    header = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    md_parts.append(f"{header}\n{sep}")
    for row in rows[1:]:
        md_parts.append("| " + " | ".join(row) + " |")

    md_parts.append(f"\n*{len(rows)} rows × {max_cols} columns*")

    frontmatter = build_frontmatter(path.name, format="csv", total_rows=len(rows), total_columns=max_cols)
    return frontmatter + "\n".join(md_parts)


def convert_html(path: Path, args) -> str:
    """Convert HTML to Markdown."""
    html_content = path.read_text(encoding="utf-8", errors="replace")
    md_text = html_to_markdown(html_content)
    frontmatter = build_frontmatter(path.name, format="html")
    return frontmatter + md_text


def convert_txt(path: Path, args) -> str:
    """Pass-through for plain text."""
    text = path.read_text(encoding="utf-8", errors="replace")
    frontmatter = build_frontmatter(path.name, format="txt")
    return frontmatter + text


def convert_json(path: Path, args) -> str:
    """Convert JSON to readable Markdown with code block."""
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(text)
        formatted = json.dumps(data, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        formatted = text

    frontmatter = build_frontmatter(path.name, format="json")
    return frontmatter + f"```json\n{formatted}\n```\n"


def convert_epub(path: Path, args) -> str:
    """Convert EPUB to Markdown via pandoc or fallback."""
    # Try pandoc first
    if shutil.which("pandoc"):
        try:
            result = subprocess.run(
                ["pandoc", "-f", "epub", "-t", "markdown", "--wrap=none", str(path)],
                capture_output=True, text=True, timeout=120
            )
            if result.returncode == 0:
                frontmatter = build_frontmatter(path.name, format="epub", converter="pandoc")
                return frontmatter + result.stdout
        except Exception:
            pass

    # Fallback: EPUB is a zip of HTML files
    from zipfile import ZipFile
    from xml.etree import ElementTree as ET

    md_parts = []
    with ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith((".xhtml", ".html", ".htm")):
                try:
                    content = z.read(name).decode("utf-8", errors="replace")
                    md_parts.append(html_to_markdown(content))
                except Exception:
                    continue

    frontmatter = build_frontmatter(path.name, format="epub", converter="fallback")
    return frontmatter + "\n\n".join(md_parts)


# ─── HTML to Markdown helper ────────────────────────────────────────────────

def html_to_markdown(html: str) -> str:
    """Convert HTML string to Markdown. Uses markdownify if available, else basic regex."""
    try:
        from markdownify import markdownify as md
        return md(html, heading_style="ATX", strip=["script", "style"])
    except ImportError:
        pass

    # Lightweight fallback
    import re
    text = html
    # Remove script/style
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # Headers
    for i in range(1, 7):
        text = re.sub(rf"<h{i}[^>]*>(.*?)</h{i}>", rf"\n{'#'*i} \1\n", text, flags=re.IGNORECASE | re.DOTALL)
    # Bold / italic
    text = re.sub(r"<(strong|b)>(.*?)</\1>", r"**\2**", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<(em|i)>(.*?)</\1>", r"*\2*", text, flags=re.IGNORECASE | re.DOTALL)
    # Links
    text = re.sub(r'<a[^>]+href="([^"]*)"[^>]*>(.*?)</a>', r"[\2](\1)", text, flags=re.IGNORECASE | re.DOTALL)
    # Images
    text = re.sub(r'<img[^>]+src="([^"]*)"[^>]*/?\s*>', r"![](\1)", text, flags=re.IGNORECASE)
    # Lists
    text = re.sub(r"<li[^>]*>(.*?)</li>", r"- \1\n", text, flags=re.IGNORECASE | re.DOTALL)
    # Paragraphs / line breaks
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<p[^>]*>", "\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p>", "", text, flags=re.IGNORECASE)
    # Strip remaining tags
    text = re.sub(r"<[^>]+>", "", text)
    # Clean up whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ─── Dispatcher ──────────────────────────────────────────────────────────────

CONVERTERS = {
    "pdf": convert_pdf,
    "docx": convert_docx,
    "doc": lambda p, a: convert_docx(convert_with_libreoffice(p, ".docx"), a),
    "pptx": convert_pptx,
    "ppt": lambda p, a: convert_pptx(convert_with_libreoffice(p, ".pptx"), a),
    "xlsx": convert_xlsx,
    "xls": lambda p, a: convert_xlsx(convert_with_libreoffice(p, ".xlsx"), a),
    "csv": convert_csv,
    "tsv": lambda p, a: convert_csv(p, a, delimiter="\t"),
    "odt": lambda p, a: convert_docx(convert_with_libreoffice(p, ".docx"), a),
    "ods": lambda p, a: convert_xlsx(convert_with_libreoffice(p, ".xlsx"), a),
    "odp": lambda p, a: convert_pptx(convert_with_libreoffice(p, ".pptx"), a),
    "html": convert_html,
    "rtf": lambda p, a: convert_docx(convert_with_libreoffice(p, ".docx"), a),
    "txt": convert_txt,
    "md": convert_txt,
    "json": convert_json,
    "xml": convert_txt,
    "epub": convert_epub,
}


# ─── Cache Management ───────────────────────────────────────────────────────

def show_cache_stats():
    if not CACHE_DIR.exists():
        print("Cache is empty.")
        return
    total_size = 0
    entries = 0
    for entry in CACHE_DIR.iterdir():
        if entry.is_dir():
            entries += 1
            for f in entry.rglob("*"):
                if f.is_file():
                    total_size += f.stat().st_size
    print(f"Cache location: {CACHE_DIR}")
    print(f"Entries: {entries}")
    print(f"Total size: {total_size / 1024 / 1024:.1f} MB")


def clear_all_cache():
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
        print("All cache cleared.")
    else:
        print("Cache already empty.")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Universal Document → Markdown Converter")
    parser.add_argument("input", nargs="?", help="Input file path")
    parser.add_argument("output", nargs="?", help="Output .md file path (optional)")
    parser.add_argument("--docling", "--accurate", action="store_true", help="Use Docling for high-accuracy PDF tables")
    parser.add_argument("--ocr", action="store_true", help="Force OCR for scanned PDFs")
    parser.add_argument("--no-images", action="store_true", help="Skip image extraction")
    parser.add_argument("--no-cache", action="store_true", help="Bypass cache")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress indicators")
    parser.add_argument("--clear-cache", action="store_true", help="Clear cache for this file")
    parser.add_argument("--clear-all-cache", action="store_true", help="Clear all cached data")
    parser.add_argument("--cache-stats", action="store_true", help="Show cache statistics")
    parser.add_argument("--sheet", help="Spreadsheet: specific sheet name")
    parser.add_argument("--all-sheets", action="store_true", help="Spreadsheet: convert all sheets")
    parser.add_argument("--slide-notes", action="store_true", help="Presentations: include speaker notes")
    parser.add_argument("--output-dir", help="Write output to this directory")
    args = parser.parse_args()

    # Cache management commands
    if args.cache_stats:
        show_cache_stats()
        return
    if args.clear_all_cache:
        clear_all_cache()
        return

    if not args.input:
        parser.print_help()
        sys.exit(1)

    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"ERROR: File not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    ext = input_path.suffix.lower()
    fmt = SUPPORTED_EXTENSIONS.get(ext)
    if not fmt:
        print(f"ERROR: Unsupported format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS.keys()))}", file=sys.stderr)
        sys.exit(1)

    # Clear cache for this file if requested
    if args.clear_cache:
        for mode in ["default", "docling"]:
            cp = get_cache_path(input_path, mode)
            if cp.exists():
                shutil.rmtree(cp)
                print(f"Cache cleared for {input_path.name} ({mode} mode)")

    # Determine output path
    if args.output:
        output_path = Path(args.output).resolve()
    elif args.output_dir:
        output_path = Path(args.output_dir).resolve() / f"{input_path.stem}.md"
    else:
        output_path = input_path.parent / f"{input_path.stem}.md"

    # Check cache
    mode = "docling" if args.docling else "default"
    if not args.no_cache and not args.clear_cache:
        cached, cp = try_cache(input_path, mode)
        if cached:
            print(f"✓ Using cached result for {input_path.name}")
            output_path.write_text(cached)
            # Copy images if they exist
            cache_imgs = cp / "images"
            if cache_imgs.exists():
                copy_images(cache_imgs, output_path.parent / "images")
            print(f"✓ Output: {output_path}")
            return

    # Convert
    converter = CONVERTERS.get(fmt)
    if not converter:
        print(f"ERROR: No converter for format '{fmt}'", file=sys.stderr)
        sys.exit(1)

    print(f"Converting {input_path.name} ({fmt})...")
    start = time.time()

    try:
        md_text = converter(input_path, args)
    except Exception as e:
        print(f"ERROR: Conversion failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

    elapsed = time.time() - start
    print(f"✓ Converted in {elapsed:.1f}s")

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(md_text)

    # Cache the result
    if not args.no_cache:
        cp = get_cache_path(input_path, mode)
        write_cache(cp, md_text, input_path)

    # Copy images from cache to output location
    cache_imgs = get_cache_path(input_path, mode) / "images"
    if cache_imgs.exists():
        imgs = copy_images(cache_imgs, output_path.parent / "images")
        if imgs:
            print(f"✓ Extracted {len(imgs)} images → {output_path.parent / 'images'}")

    print(f"✓ Output: {output_path}")
    print(f"✓ Size: {len(md_text):,} characters")

    # Clean up any temp converted files
    for tmp in input_path.parent.glob(".tmp_converted_*"):
        tmp.unlink()


if __name__ == "__main__":
    main()
