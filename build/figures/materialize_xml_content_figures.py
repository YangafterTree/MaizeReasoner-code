#!/usr/bin/env python3
"""Materialize XML-only Elsevier figure assets into content/figure folders.

This complements the MinerU-derived figure pipeline for papers whose effective
content source is XML rather than PDF. It reads Elsevier full-text XML and
standard figure images from:

    papers/<paper_id>/elsevier_fulltext_assets/

It writes filtered audit artifacts to:

    papers/<paper_id>/figurefiltered_xml/

and writes the unified downstream figure layout to:

    papers/<paper_id>/content/figure/<paper_id>P0001/

The filter is intentionally conservative. Captioned XML figures are kept unless
the image cannot be read or is a duplicate. Captionless images are rejected when
they look like tiny fragments, logos, or elongated decorative strips.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

try:
    from PIL import Image, ImageOps
except Exception as exc:  # pragma: no cover
    raise SystemExit("Pillow is required. Install with: pip install pillow") from exc


Image.MAX_IMAGE_PIXELS = None
IMAGE_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
PAPER_ID_RE = re.compile(r"^A[0-9]{12}$")
REF_RE = re.compile(r"^(?P<paper>A[0-9]{12})_(?P<ref>.+?)_standard\.[A-Za-z0-9]+$")


@dataclass
class XmlFigureInfo:
    xml_id: str = ""
    label: str = ""
    caption: str = ""
    ref: str = ""


@dataclass
class TextBlock:
    idx: int
    section: str
    text: str
    xml_id: str = ""
    referenced_figure_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_idx": self.idx,
            "section": self.section,
            "xml_id": self.xml_id,
            "referenced_figure_ids": self.referenced_figure_ids,
            "text": self.text,
        }


@dataclass
class Candidate:
    paper_id: str
    ref: str
    src_path: Path
    label: str = ""
    caption: str = ""
    xml_figure_id: str = ""
    source_order: int = 0
    width: int = 0
    height: int = 0
    file_size: int = 0
    sha256: str = ""
    ahash: int | None = None
    keep: bool = True
    reject_reason: str = ""
    flags: list[str] = field(default_factory=list)
    filtered_file: str = ""

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def has_caption(self) -> bool:
        return bool(clean_text(" ".join([self.label, self.caption])))

    @property
    def academic_score(self) -> float:
        score = 0.0
        if self.caption.strip():
            score += 1000.0
        if self.label.strip():
            score += 100.0
        score += min(self.area / 2000.0, 300.0)
        score -= self.source_order * 0.001
        return score


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def clean_text(text: str) -> str:
    text = text.replace("\u0000", " ")
    return re.sub(r"\s+", " ", text).strip()


def local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    if ":" in tag:
        return tag.rsplit(":", 1)[1]
    return tag


def text_content(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    parts: list[str] = []
    for value in elem.itertext():
        value = clean_text(value)
        if value:
            parts.append(value)
    return clean_text(" ".join(parts))


def attr_local(elem: ET.Element, name: str) -> str:
    for key, value in elem.attrib.items():
        if local_name(key) == name:
            return value
    return ""


def first_child_text(elem: ET.Element, child_name: str) -> str:
    for child in list(elem):
        if local_name(child.tag) == child_name:
            return text_content(child)
    return ""


def iter_desc(elem: ET.Element, wanted: str) -> Iterable[ET.Element]:
    for child in elem.iter():
        if local_name(child.tag) == wanted:
            yield child


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as img:
        img = img.convert("L").resize((hash_size, hash_size), IMAGE_RESAMPLE)
        pixels = list(img.tobytes())
    avg = sum(pixels) / len(pixels)
    bits = 0
    for pixel in pixels:
        bits = (bits << 1) | int(pixel >= avg)
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def read_dimensions(path: Path) -> tuple[int, int]:
    with Image.open(path) as img:
        return img.size


def convert_to_png(src: Path, dst: Path, *, optimize: bool, compress_level: int) -> tuple[int, int]:
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode == "CMYK":
            img = img.convert("RGB")
        elif img.mode == "P":
            img = img.convert("RGBA")
        elif img.mode not in {"1", "L", "LA", "RGB", "RGBA", "I", "I;16"}:
            img = img.convert("RGBA")
        width, height = img.size
        img.save(dst, format="PNG", optimize=optimize, compress_level=compress_level)
        return width, height


def parse_ref_from_filename(path: Path, paper_id: str) -> str:
    match = REF_RE.match(path.name)
    if match and match.group("paper") == paper_id:
        return match.group("ref")
    stem = path.stem
    prefix = f"{paper_id}_"
    suffix = "_standard"
    if stem.startswith(prefix) and stem.endswith(suffix):
        return stem[len(prefix) : -len(suffix)]
    return stem


def natural_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"([0-9]+)", value)]


def parse_xml(xml_path: Path) -> tuple[dict[str, Any], dict[str, XmlFigureInfo], list[XmlFigureInfo], list[TextBlock]]:
    root = ET.parse(xml_path).getroot()
    front_matter = {"title": "", "abstract": "", "keywords": ""}

    for elem in root.iter():
        name = local_name(elem.tag)
        if not front_matter["title"] and name == "title":
            text = text_content(elem)
            if len(text) >= 10:
                front_matter["title"] = text[:2000]
        if not front_matter["abstract"] and name == "abstract":
            front_matter["abstract"] = text_content(elem)[:5000]

    keywords: list[str] = []
    for elem in root.iter():
        name = local_name(elem.tag)
        if name in {"keyword", "keyword-text"}:
            text = text_content(elem)
            if text and text not in keywords:
                keywords.append(text)
    front_matter["keywords"] = "; ".join(keywords[:40])[:2000]

    figures_by_ref: dict[str, XmlFigureInfo] = {}
    figure_list: list[XmlFigureInfo] = []
    for elem in root.iter():
        if local_name(elem.tag) != "figure":
            continue
        info = XmlFigureInfo(xml_id=attr_local(elem, "id"))
        info.label = first_child_text(elem, "label")
        for child in list(elem):
            if local_name(child.tag) == "caption":
                info.caption = text_content(child)
                break
        for link in iter_desc(elem, "link"):
            href = attr_local(link, "href")
            if href:
                info.ref = href.rstrip("/").split("/")[-1]
                break
        figure_list.append(info)
        if info.ref:
            figures_by_ref[info.ref] = info

    blocks: list[TextBlock] = []
    current_section = ""
    idx = 0
    for elem in root.iter():
        name = local_name(elem.tag)
        if name in {"section-title", "title"}:
            text = text_content(elem)
            if 0 < len(text) <= 200:
                current_section = text
            continue
        if name not in {"para", "simple-para"}:
            continue
        text = text_content(elem)
        if len(text) < 20:
            continue
        refs: list[str] = []
        for child in elem.iter():
            refid = attr_local(child, "refid")
            if refid:
                refs.append(refid)
        blocks.append(
            TextBlock(
                idx=idx,
                section=current_section,
                text=text[:3000],
                xml_id=attr_local(elem, "id"),
                referenced_figure_ids=sorted(set(refs)),
            )
        )
        idx += 1
    return front_matter, figures_by_ref, figure_list, blocks


def find_referencing_blocks(blocks: list[TextBlock], info: XmlFigureInfo, limit: int = 8) -> list[TextBlock]:
    needles = [x for x in [info.xml_id, info.label] if x]
    out: list[TextBlock] = []
    for block in blocks:
        ref_match = info.xml_id and info.xml_id in block.referenced_figure_ids
        text_match = any(needle and needle.lower() in block.text.lower() for needle in needles if len(needle) >= 3)
        if ref_match or text_match:
            out.append(block)
            if len(out) >= limit:
                break
    return out


def char_limited_blocks(blocks: list[TextBlock], max_chars: int) -> list[TextBlock]:
    out: list[TextBlock] = []
    used = 0
    for block in blocks:
        if used >= max_chars:
            break
        text_len = len(block.text)
        if out and used + text_len > max_chars:
            break
        out.append(block)
        used += text_len
    return out


def reject_reason(c: Candidate, args: argparse.Namespace) -> str:
    min_side = min(c.width, c.height)
    max_side = max(c.width, c.height)
    if c.has_caption:
        return ""
    text_lower = " ".join([c.label, c.caption, c.ref]).lower()
    if "logo" in text_lower or "publisher" in text_lower:
        return "logo_or_publisher_mark"
    if min_side < args.min_dim or c.area < args.min_area:
        return "tiny_fragment_without_caption"
    if max_side < args.logo_max_side or c.area < args.logo_max_area:
        return "logo_like_without_caption"
    if min_side > 0 and max_side / min_side >= args.fragment_aspect_ratio:
        return "elongated_fragment_without_caption"
    return ""


def deduplicate(candidates: list[Candidate], args: argparse.Namespace) -> None:
    by_sha: dict[str, list[Candidate]] = {}
    for c in candidates:
        if c.keep:
            by_sha.setdefault(c.sha256, []).append(c)
    for group in by_sha.values():
        if len(group) <= 1:
            continue
        winner = max(group, key=lambda item: item.academic_score)
        for c in group:
            if c is not winner:
                c.keep = False
                c.reject_reason = f"duplicate_exact_of_ref_{winner.ref}"

    accepted: list[Candidate] = []
    for c in sorted([x for x in candidates if x.keep], key=lambda item: item.academic_score, reverse=True):
        duplicate_of: Candidate | None = None
        for a in accepted:
            if c.ahash is None or a.ahash is None:
                continue
            if hamming(c.ahash, a.ahash) > args.phash_hamming:
                continue
            if c.area <= 0 or a.area <= 0:
                continue
            ratio = c.area / a.area
            if args.phash_area_ratio_min <= ratio <= args.phash_area_ratio_max:
                duplicate_of = a
                break
        if duplicate_of:
            c.keep = False
            c.reject_reason = f"duplicate_visual_of_ref_{duplicate_of.ref}"
        else:
            accepted.append(c)


def output_record(c: Candidate) -> dict[str, Any]:
    return {
        "paper_id": c.paper_id,
        "source": "elsevier_xml_standard_figure",
        "source_ref": c.ref,
        "source_xml_figure_id": c.xml_figure_id,
        "label": c.label,
        "caption": c.caption,
        "source_img_path": str(c.src_path),
        "filtered_file": c.filtered_file,
        "width": c.width,
        "height": c.height,
        "file_size": c.file_size,
        "sha256": c.sha256,
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="ascii")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "paper_id",
        "source_ref",
        "source_xml_figure_id",
        "label",
        "filtered_file",
        "source_img_path",
        "width",
        "height",
        "file_size",
        "sha256",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def render_context_markdown(context: dict[str, Any]) -> str:
    front = context.get("front_matter") or {}
    lines = [
        f"# {context['figure_id']} VLM input context",
        "",
        "## Image file",
        "",
        str(context.get("image_file") or ""),
        "",
        "## Basic metadata",
        "",
        f"- paper_id: {context.get('paper_id')}",
        f"- figure_id: {context.get('figure_id')}",
        f"- source: {context.get('source')}",
        f"- source_ref: {context.get('source_ref')}",
        f"- source_xml_figure_id: {context.get('source_xml_figure_id')}",
        f"- label: {context.get('label') or '(empty)'}",
        "",
        "## Caption",
        "",
        context.get("caption") or "(empty)",
        "",
        "## Paper front matter",
        "",
        f"### Title\n\n{front.get('title') or '(empty)'}",
        "",
        f"### Keywords\n\n{front.get('keywords') or '(empty)'}",
        "",
        f"### Abstract\n\n{front.get('abstract') or '(empty)'}",
        "",
        "## Referencing text",
        "",
    ]
    refs = context.get("referencing_text") or []
    if refs:
        for block in refs:
            lines.append(f"- [{block.get('source_idx')}; section={block.get('section') or ''}] {block.get('text')}")
    else:
        lines.append("(empty)")
    lines.extend(["", "## Body text excerpt", ""])
    body = context.get("body_text_excerpt") or []
    if body:
        for block in body:
            lines.append(f"- [{block.get('source_idx')}; section={block.get('section') or ''}] {block.get('text')}")
    else:
        lines.append("(empty)")
    return "\n".join(lines).rstrip() + "\n"


def make_context(
    paper_id: str,
    figure_id: str,
    final_fig_dir: Path,
    candidate: Candidate,
    front_matter: dict[str, Any],
    blocks: list[TextBlock],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], str]:
    info = XmlFigureInfo(xml_id=candidate.xml_figure_id, label=candidate.label, caption=candidate.caption, ref=candidate.ref)
    ref_blocks = find_referencing_blocks(blocks, info, args.referencing_blocks)
    body_excerpt = char_limited_blocks(blocks, args.body_excerpt_chars)
    image_file = final_fig_dir / f"{figure_id}.png"
    context = {
        "paper_id": paper_id,
        "figure_id": figure_id,
        "image_file": str(image_file),
        "source": "elsevier_xml_standard_figure",
        "source_metadata_file": str(final_fig_dir / "source_metadata.json"),
        "source_ref": candidate.ref,
        "source_xml_figure_id": candidate.xml_figure_id,
        "label": candidate.label,
        "caption": candidate.caption,
        "mineru_figure_content": "",
        "front_matter": front_matter,
        "referencing_text": [block.to_dict() for block in ref_blocks],
        "body_text_excerpt": [block.to_dict() for block in body_excerpt],
        "vlm_input_policy": {
            "send_image_file_with_this_context": True,
            "preferred_order": [
                "image_file",
                "caption",
                "front_matter.title",
                "front_matter.abstract",
                "referencing_text",
                "body_text_excerpt",
            ],
            "note": "Use context only as auxiliary text. Do not treat context text as visual evidence.",
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return context, render_context_markdown(context)


def list_image_files(asset_dir: Path, paper_id: str) -> list[Path]:
    figures_dir = asset_dir / "figures_standard"
    paths: list[Path] = []
    if figures_dir.is_dir():
        paths.extend(figures_dir.glob(f"{paper_id}_*_standard.*"))
    paths.extend(asset_dir.glob(f"{paper_id}_*_standard.*"))
    unique = {path.resolve(): path for path in paths}
    return sorted(unique.values(), key=lambda path: natural_key(parse_ref_from_filename(path, paper_id)))


def build_candidates(paper_dir: Path, args: argparse.Namespace) -> tuple[list[Candidate], dict[str, Any], list[TextBlock], list[dict[str, Any]]]:
    paper_id = paper_dir.name
    asset_dir = paper_dir / "elsevier_fulltext_assets"
    xml_path = asset_dir / f"{paper_id}_elsevier_fulltext.xml"
    problems: list[dict[str, Any]] = []
    if not xml_path.is_file():
        return [], {}, [], [{"paper_id": paper_id, "reason": "missing_xml", "path": str(xml_path)}]
    try:
        front_matter, figures_by_ref, figure_list, blocks = parse_xml(xml_path)
    except Exception as exc:
        return [], {}, [], [{"paper_id": paper_id, "reason": "xml_parse_error", "error": str(exc), "path": str(xml_path)}]

    ordered_infos = [info for info in figure_list if info.ref]
    order_by_ref = {info.ref: idx for idx, info in enumerate(ordered_infos)}
    image_files = list_image_files(asset_dir, paper_id)
    candidates: list[Candidate] = []
    for order, image_path in enumerate(image_files):
        ref = parse_ref_from_filename(image_path, paper_id)
        info = figures_by_ref.get(ref)
        if info is None and order < len(ordered_infos):
            info = ordered_infos[order]
        if info is None:
            info = XmlFigureInfo(ref=ref)
        try:
            width, height = read_dimensions(image_path)
            candidate = Candidate(
                paper_id=paper_id,
                ref=ref,
                src_path=image_path.resolve(),
                label=clean_text(info.label),
                caption=clean_text(info.caption),
                xml_figure_id=clean_text(info.xml_id),
                source_order=order_by_ref.get(ref, order),
                width=width,
                height=height,
                file_size=image_path.stat().st_size,
                sha256=file_sha256(image_path),
                ahash=average_hash(image_path),
            )
        except Exception as exc:
            problems.append(
                {
                    "paper_id": paper_id,
                    "ref": ref,
                    "reason": "image_read_error",
                    "path": str(image_path),
                    "error": str(exc),
                }
            )
            continue
        reason = reject_reason(candidate, args)
        if reason:
            candidate.keep = False
            candidate.reject_reason = reason
        candidates.append(candidate)
    deduplicate(candidates, args)
    return candidates, front_matter, blocks, problems


def should_process_paper(row: dict[str, str], paper_dir: Path, args: argparse.Namespace) -> bool:
    if args.paper_id and row.get("paper_id") not in args.paper_id:
        return False
    if args.xml_only_from_catalog:
        if row.get("effective_content_source") != "XML":
            return False
        if row.get("is_xml_only") not in {"True", "true", "1", "yes", "YES"}:
            return False
    if not args.replace and (paper_dir / args.content_name / args.figure_name).exists():
        return False
    return True


def read_catalog_rows(args: argparse.Namespace) -> list[dict[str, str]]:
    if args.catalog_csv and args.catalog_csv.is_file():
        with args.catalog_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    rows: list[dict[str, str]] = []
    papers_dir = args.database_root / "papers"
    for paper_dir in sorted(papers_dir.iterdir(), key=lambda path: path.name):
        if paper_dir.is_dir() and PAPER_ID_RE.fullmatch(paper_dir.name):
            rows.append({"paper_id": paper_dir.name, "effective_content_source": "", "is_xml_only": ""})
    return rows


def materialize_paper(row: dict[str, str], args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    paper_id = row.get("paper_id") or ""
    paper_dir = args.database_root / "papers" / paper_id
    summary: dict[str, Any] = {
        "paper_id": paper_id,
        "status": "started",
        "candidate_count": 0,
        "kept_count": 0,
        "rejected_count": 0,
        "created_figures": 0,
        "problem_count": 0,
        "dry_run": not args.execute,
    }
    if not PAPER_ID_RE.fullmatch(paper_id) or not paper_dir.is_dir():
        summary["status"] = "invalid_or_missing_paper_dir"
        summary["elapsed_sec"] = round(time.time() - started, 3)
        return summary
    if not should_process_paper(row, paper_dir, args):
        summary["status"] = "skipped"
        summary["elapsed_sec"] = round(time.time() - started, 3)
        return summary

    candidates, front_matter, blocks, problems = build_candidates(paper_dir, args)
    kept = sorted([c for c in candidates if c.keep], key=lambda c: (c.source_order, natural_key(c.ref)))
    rejected = [c for c in candidates if not c.keep]
    for seq, c in enumerate(kept, start=1):
        c.filtered_file = f"xmlfig{seq:03d}_{c.ref}_{c.sha256[:12]}{c.src_path.suffix.lower() or '.jpg'}"

    summary.update(
        {
            "candidate_count": len(candidates),
            "kept_count": len(kept),
            "rejected_count": len(rejected),
            "problem_count": len(problems),
        }
    )

    if not args.execute:
        summary["status"] = "dry_run"
        summary["created_figures"] = len(kept)
        summary["elapsed_sec"] = round(time.time() - started, 3)
        return summary

    filtered_dir = paper_dir / args.filtered_name
    content_dir = paper_dir / args.content_name
    figure_dir = content_dir / args.figure_name
    if figure_dir.exists() and not args.replace:
        summary["status"] = "exists_skipped"
        summary["elapsed_sec"] = round(time.time() - started, 3)
        return summary
    if figure_dir.exists() and args.replace:
        shutil.rmtree(figure_dir)
    if filtered_dir.exists() and args.replace:
        shutil.rmtree(filtered_dir)
    filtered_dir.mkdir(parents=True, exist_ok=True)

    kept_records = [output_record(c) for c in kept]
    rejection_records = []
    for c in rejected:
        record = output_record(c)
        record["reject_reason"] = c.reject_reason
        rejection_records.append(record)
    for c in kept:
        dst = filtered_dir / c.filtered_file
        if dst.exists():
            dst.unlink()
        shutil.copy2(c.src_path, dst)
    write_jsonl(filtered_dir / "manifest.jsonl", kept_records)
    write_csv(filtered_dir / "manifest.csv", kept_records)
    write_jsonl(filtered_dir / "rejections.jsonl", rejection_records)
    write_jsonl(filtered_dir / "problems.jsonl", problems)
    write_json(
        filtered_dir / "_SUCCESS.json",
        {
            **summary,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "output_dir": str(filtered_dir),
            "filter_params": {
                "min_dim": args.min_dim,
                "min_area": args.min_area,
                "logo_max_side": args.logo_max_side,
                "logo_max_area": args.logo_max_area,
                "fragment_aspect_ratio": args.fragment_aspect_ratio,
                "phash_hamming": args.phash_hamming,
            },
        },
    )

    tmp_dir = content_dir / f".{args.figure_name}.tmp.{os.getpid()}.{paper_id}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    materialize_problems: list[dict[str, Any]] = []
    try:
        for seq, c in enumerate(kept, start=1):
            figure_id = f"{paper_id}P{seq:04d}"
            fig_dir = tmp_dir / figure_id
            final_fig_dir = figure_dir / figure_id
            fig_dir.mkdir(parents=True, exist_ok=True)
            src_img = filtered_dir / c.filtered_file
            dst_img = fig_dir / f"{figure_id}.png"
            try:
                width, height = convert_to_png(
                    src_img,
                    dst_img,
                    optimize=args.png_optimize,
                    compress_level=args.png_compress_level,
                )
                record = output_record(c)
                record.update(
                    {
                        "figure_id": figure_id,
                        "figure_folder": str(final_fig_dir.relative_to(content_dir)),
                        "png_file": f"{figure_id}.png",
                        "png_width": width,
                        "png_height": height,
                        "png_size": dst_img.stat().st_size,
                        "explanation_file": f"{figure_id}_image_explanation.txt",
                        "source_filtered_path": str(src_img),
                    }
                )
                (fig_dir / f"{figure_id}_image_explanation.txt").write_text("", encoding="ascii")
                write_json(fig_dir / "source_metadata.json", record)
                context, markdown = make_context(paper_id, figure_id, final_fig_dir, c, front_matter, blocks, args)
                write_json(fig_dir / f"{figure_id}_vlm_input_context.json", context)
                (fig_dir / f"{figure_id}_vlm_input_context.md").write_text(markdown, encoding="utf-8")
                manifest_rows.append(record)
            except Exception as exc:
                materialize_problems.append(
                    {
                        "paper_id": paper_id,
                        "figure_id": figure_id,
                        "source_ref": c.ref,
                        "error": str(exc),
                    }
                )
                if fig_dir.exists() and not args.keep_problem_folders:
                    shutil.rmtree(fig_dir)
        write_jsonl(tmp_dir / "manifest.jsonl", manifest_rows)
        write_jsonl(tmp_dir / "problems.jsonl", materialize_problems)
        write_json(
            tmp_dir / "_SUCCESS.json",
            {
                "paper_id": paper_id,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source": "elsevier_xml_standard_figure",
                "source_dir": str(filtered_dir),
                "output_dir": str(figure_dir),
                "source_figures": len(kept),
                "created_figures": len(manifest_rows),
                "problem_count": len(materialize_problems),
                "folder_rule": "<paper_id>P0001",
                "image_file_rule": "<figure_id>.png",
                "explanation_file_rule": "<figure_id>_image_explanation.txt",
                "context_file_rule": "<figure_id>_vlm_input_context.json",
            },
        )
        if figure_dir.exists():
            shutil.rmtree(figure_dir)
        tmp_dir.rename(figure_dir)
        summary["status"] = "done" if not materialize_problems else "done_with_problems"
        summary["created_figures"] = len(manifest_rows)
        summary["problem_count"] = int(summary["problem_count"]) + len(materialize_problems)
        summary["elapsed_sec"] = round(time.time() - started, 3)
        return summary
    except Exception as exc:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        summary["status"] = "failed"
        summary["error"] = str(exc)
        summary["elapsed_sec"] = round(time.time() - started, 3)
        return summary


def build_paper_rows(args: argparse.Namespace) -> list[dict[str, str]]:
    rows = read_catalog_rows(args)
    selected: list[dict[str, str]] = []
    papers_dir = args.database_root / "papers"
    for row in rows:
        paper_id = row.get("paper_id") or ""
        paper_dir = papers_dir / paper_id
        if should_process_paper(row, paper_dir, args):
            selected.append(row)
        if args.limit and len(selected) >= args.limit:
            break
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, required=True)
    parser.add_argument("--catalog-csv", type=Path, default=None)
    parser.add_argument("--audit-dir", type=Path, default=None)
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--xml-only-from-catalog", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--filtered-name", default="figurefiltered_xml")
    parser.add_argument("--content-name", default="content")
    parser.add_argument("--figure-name", default="figure")
    parser.add_argument("--min-dim", type=int, default=80)
    parser.add_argument("--min-area", type=int, default=12000)
    parser.add_argument("--logo-max-side", type=int, default=260)
    parser.add_argument("--logo-max-area", type=int, default=45000)
    parser.add_argument("--fragment-aspect-ratio", type=float, default=10.0)
    parser.add_argument("--phash-hamming", type=int, default=3)
    parser.add_argument("--phash-area-ratio-min", type=float, default=0.85)
    parser.add_argument("--phash-area-ratio-max", type=float, default=1.18)
    parser.add_argument("--png-optimize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--png-compress-level", type=int, default=6)
    parser.add_argument("--referencing-blocks", type=int, default=8)
    parser.add_argument("--body-excerpt-chars", type=int, default=5000)
    parser.add_argument("--keep-problem-folders", action="store_true")
    args = parser.parse_args(argv)

    args.database_root = args.database_root.resolve()
    if args.catalog_csv is None:
        args.catalog_csv = args.database_root / "admitted_articles.csv"
    else:
        args.catalog_csv = args.catalog_csv.resolve()
    if args.audit_dir is None:
        args.audit_dir = (
            args.database_root.parent
            / "runs"
            / "xml_figure_completion"
            / utc_stamp()
        )
    else:
        args.audit_dir = args.audit_dir.resolve()
    args.audit_dir.mkdir(parents=True, exist_ok=True)

    selected_rows = build_paper_rows(args)
    totals: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "database_root": str(args.database_root),
        "catalog_csv": str(args.catalog_csv),
        "audit_dir": str(args.audit_dir),
        "papers_selected": len(selected_rows),
        "papers_processed": 0,
        "done": 0,
        "done_with_problems": 0,
        "skipped": 0,
        "failed": 0,
        "candidate_count": 0,
        "kept_count": 0,
        "rejected_count": 0,
        "created_figures": 0,
        "problem_count": 0,
        "dry_run": not args.execute,
        "status_counts": {},
    }

    summaries: list[dict[str, Any]] = []
    workers = max(1, int(args.workers))
    if workers == 1:
        iterator = (materialize_paper(row, args) for row in selected_rows)
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = [executor.submit(materialize_paper, row, args) for row in selected_rows]
        iterator = (future.result() for future in as_completed(futures))

    try:
        for idx, summary in enumerate(iterator, start=1):
            summaries.append(summary)
            status = str(summary.get("status") or "unknown")
            totals["papers_processed"] += 1
            totals["status_counts"][status] = totals["status_counts"].get(status, 0) + 1
            if status == "done":
                totals["done"] += 1
            elif status == "done_with_problems":
                totals["done_with_problems"] += 1
            elif "skipped" in status:
                totals["skipped"] += 1
            elif status not in {"dry_run"}:
                totals["failed"] += 1
            for key in ("candidate_count", "kept_count", "rejected_count", "created_figures", "problem_count"):
                totals[key] += int(summary.get(key) or 0)
            if idx % 50 == 0 or idx == len(selected_rows):
                print(json.dumps(totals, ensure_ascii=True, sort_keys=True), flush=True)
    finally:
        if workers != 1:
            executor.shutdown(wait=True, cancel_futures=False)

    summaries.sort(key=lambda row: str(row.get("paper_id") or ""))
    write_jsonl(args.audit_dir / "paper_summaries.jsonl", summaries)
    write_json(args.audit_dir / "summary.json", totals)
    print(json.dumps(totals, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if totals["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
