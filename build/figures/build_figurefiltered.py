#!/usr/bin/env python3
"""Build per-paper filtered figure folders from MinerU normalized outputs.

For each paper folder, this script reads MinerU's normalized content list,
keeps academically meaningful image/chart/table assets, and writes the kept
images to:

    papers/<paper_id>/figurefiltered/

The filter is intentionally conservative:
- table/chart items are kept unless they are tiny and have no extracted text;
- image items are removed only when they look like logos, decorative fragments,
  very small fragments, or duplicates;
- exact and near-duplicate images are collapsed per paper.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:
    from PIL import Image
except Exception as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "Pillow is required. Install Pillow from requirements.txt."
    ) from exc


ACADEMIC_TYPES = {"image", "chart", "table"}
CAPTION_KEYS = (
    "image_caption",
    "chart_caption",
    "table_caption",
    "caption",
    "title",
)
FOOTNOTE_KEYS = ("image_footnote", "chart_footnote", "table_footnote", "footnote")
CONTENT_KEYS = ("content", "table_body", "text")
IMAGE_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


@dataclass
class Candidate:
    idx: int
    paper_id: str
    paper_dir: Path
    norm_dir: Path
    item_type: str
    src_rel: str
    src_path: Path
    page_idx: int | None = None
    bbox: list[float] | None = None
    sub_type: str = ""
    width: int = 0
    height: int = 0
    file_size: int = 0
    sha256: str = ""
    ahash: int | None = None
    caption_text: str = ""
    extracted_text: str = ""
    footnote_text: str = ""
    keep: bool = True
    reject_reason: str = ""
    flags: list[str] = field(default_factory=list)
    output_name: str = ""

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def has_text(self) -> bool:
        return bool(self.caption_text.strip() or self.extracted_text.strip() or self.footnote_text.strip())

    @property
    def is_table_or_chart(self) -> bool:
        return self.item_type in {"table", "chart"}

    @property
    def academic_score(self) -> float:
        score = 0.0
        if self.caption_text.strip():
            score += 1000
        if self.extracted_text.strip():
            score += 500
        if self.footnote_text.strip():
            score += 150
        if self.item_type == "table":
            score += 450
        elif self.item_type == "chart":
            score += 400
        elif self.item_type == "image":
            score += 100
        score += min(self.area / 2000.0, 300.0)
        if self.page_idx is not None:
            score -= min(self.page_idx, 10) * 0.2
        return score


def flatten_text(value: Any) -> list[str]:
    """Return readable strings from MinerU fields that may be nested/list-like."""
    out: list[str] = []
    if value is None:
        return out
    if isinstance(value, str):
        value = value.strip()
        if value:
            out.append(value)
    elif isinstance(value, (int, float)):
        out.append(str(value))
    elif isinstance(value, list):
        for item in value:
            out.extend(flatten_text(item))
    elif isinstance(value, dict):
        for item in value.values():
            out.extend(flatten_text(item))
    else:
        text = str(value).strip()
        if text:
            out.append(text)
    return out


def text_from_keys(item: dict[str, Any], keys: Iterable[str], max_chars: int = 6000) -> str:
    parts: list[str] = []
    for key in keys:
        parts.extend(flatten_text(item.get(key)))
    text = " ".join(part for part in parts if part).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "..."
    return text


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def bbox_size(bbox: list[float] | None) -> tuple[float, float, float]:
    if not bbox or len(bbox) < 4:
        return 0.0, 0.0, 0.0
    x0, y0, x1, y1 = [float(x) for x in bbox[:4]]
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)
    return w, h, w * h


def looks_like_logo_or_fragment(c: Candidate, args: argparse.Namespace) -> tuple[bool, str]:
    """Conservative rejection rules for non-academic small/decorative images."""
    min_side = min(c.width, c.height)
    max_side = max(c.width, c.height)
    bbox_w, bbox_h, bbox_area_value = bbox_size(c.bbox)
    tiny_pixels = min_side < args.min_dim or c.area < args.min_area
    tiny_bbox = bool(c.bbox) and (
        min(bbox_w, bbox_h) < args.min_bbox_dim or bbox_area_value < args.min_bbox_area
    )
    text_lower = " ".join([c.caption_text, c.extracted_text, c.footnote_text, c.sub_type]).lower()
    explicit_logo = "logo" in text_lower or "publisher" in text_lower

    if c.is_table_or_chart:
        # Keep academically meaningful tables/charts even if visually small.
        if c.has_text:
            return False, ""
        if tiny_pixels and tiny_bbox:
            return True, "tiny_table_or_chart_without_text"
        return False, ""

    if c.has_text:
        # A captioned natural image can be physically small due to MinerU crop,
        # but still be a valid figure panel.
        return False, ""

    if explicit_logo:
        return True, "logo_or_publisher_mark"

    if tiny_pixels or tiny_bbox:
        return True, "tiny_fragment_without_caption"

    # First-page small marks are commonly journal logos, graphical fragments,
    # icons, or title-page decorations.
    if c.page_idx == 0 and (max_side < args.logo_max_side or c.area < args.logo_max_area):
        return True, "first_page_logo_like_without_caption"

    # Very elongated caption-less strips are usually line fragments or rules.
    if min_side > 0 and max_side / min_side >= args.fragment_aspect_ratio:
        return True, "elongated_fragment_without_caption"

    return False, ""


def load_content_list(norm_dir: Path) -> tuple[Path | None, list[dict[str, Any]]]:
    for name in ("content_list.json", "content_list_v2.json"):
        path = norm_dir / name
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return path, []
            if isinstance(data, list):
                return path, [x for x in data if isinstance(x, dict)]
            return path, []
    return None, []


def build_candidates(paper_dir: Path, args: argparse.Namespace) -> tuple[Path | None, list[Candidate], list[dict[str, Any]]]:
    paper_id = paper_dir.name
    norm_dir = paper_dir / "mineru_result" / "normalized"
    content_path, items = load_content_list(norm_dir)
    problems: list[dict[str, Any]] = []
    candidates: list[Candidate] = []
    if not content_path:
        return None, [], [{"paper_id": paper_id, "reason": "missing_content_list"}]

    for idx, item in enumerate(items):
        item_type = str(item.get("type", "")).lower().strip()
        img_rel = item.get("img_path")
        if item_type not in ACADEMIC_TYPES or not img_rel:
            continue
        src_path = (norm_dir / str(img_rel)).resolve()
        if not src_path.exists():
            problems.append({"paper_id": paper_id, "idx": idx, "reason": "missing_image", "img_path": img_rel})
            continue
        try:
            width, height = read_dimensions(src_path)
            c = Candidate(
                idx=idx,
                paper_id=paper_id,
                paper_dir=paper_dir,
                norm_dir=norm_dir,
                item_type=item_type,
                src_rel=str(img_rel),
                src_path=src_path,
                page_idx=item.get("page_idx"),
                bbox=item.get("bbox") if isinstance(item.get("bbox"), list) else None,
                sub_type=str(item.get("sub_type") or ""),
                width=width,
                height=height,
                file_size=src_path.stat().st_size,
                sha256=file_sha256(src_path),
                ahash=average_hash(src_path),
                caption_text=text_from_keys(item, CAPTION_KEYS),
                extracted_text=text_from_keys(item, CONTENT_KEYS),
                footnote_text=text_from_keys(item, FOOTNOTE_KEYS),
            )
        except Exception as exc:
            problems.append(
                {"paper_id": paper_id, "idx": idx, "reason": "image_read_error", "img_path": img_rel, "error": str(exc)}
            )
            continue
        reject, reason = looks_like_logo_or_fragment(c, args)
        if reject:
            c.keep = False
            c.reject_reason = reason
        candidates.append(c)
    return content_path, candidates, problems


def deduplicate(candidates: list[Candidate], args: argparse.Namespace) -> None:
    kept = [c for c in candidates if c.keep]

    # Exact duplicate collapse.
    by_sha: dict[str, list[Candidate]] = {}
    for c in kept:
        by_sha.setdefault(c.sha256, []).append(c)
    for group in by_sha.values():
        if len(group) <= 1:
            continue
        winner = max(group, key=lambda x: x.academic_score)
        for c in group:
            if c is not winner:
                c.keep = False
                c.reject_reason = f"duplicate_exact_of_idx_{winner.idx}"

    # Strict perceptual duplicate collapse. Keep this conservative to avoid
    # merging distinct figure panels with similar backgrounds.
    survivors = sorted([c for c in candidates if c.keep], key=lambda x: x.academic_score, reverse=True)
    accepted: list[Candidate] = []
    for c in survivors:
        duplicate_of: Candidate | None = None
        for a in accepted:
            if c.ahash is None or a.ahash is None:
                continue
            if hamming(c.ahash, a.ahash) > args.phash_hamming:
                continue
            if c.area <= 0 or a.area <= 0:
                continue
            ratio = c.area / a.area
            same_kind = c.item_type == a.item_type or (not c.has_text and not a.has_text)
            if args.phash_area_ratio_min <= ratio <= args.phash_area_ratio_max and same_kind:
                duplicate_of = a
                break
        if duplicate_of:
            c.keep = False
            c.reject_reason = f"duplicate_visual_of_idx_{duplicate_of.idx}"
        else:
            accepted.append(c)


def output_record(c: Candidate) -> dict[str, Any]:
    return {
        "paper_id": c.paper_id,
        "source_idx": c.idx,
        "type": c.item_type,
        "sub_type": c.sub_type,
        "page_idx": c.page_idx,
        "bbox": c.bbox,
        "source_img_path": c.src_rel,
        "filtered_file": c.output_name,
        "width": c.width,
        "height": c.height,
        "file_size": c.file_size,
        "sha256": c.sha256,
        "caption": c.caption_text,
        "content": c.extracted_text,
        "footnote": c.footnote_text,
    }


def rejection_record(c: Candidate) -> dict[str, Any]:
    record = output_record(c)
    record["reject_reason"] = c.reject_reason
    return record


def reason_category(reason: str) -> str:
    if reason.startswith("duplicate_exact"):
        return "duplicate_exact"
    if reason.startswith("duplicate_visual"):
        return "duplicate_visual"
    return reason or "unknown"


def copy_or_link(src: Path, dst: Path, mode: str) -> None:
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    elif mode == "symlink":
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    else:  # pragma: no cover - argparse guards this
        raise ValueError(mode)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "paper_id",
        "source_idx",
        "type",
        "sub_type",
        "page_idx",
        "filtered_file",
        "source_img_path",
        "width",
        "height",
        "file_size",
        "sha256",
        "caption",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def process_paper(paper_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    paper_id = paper_dir.name
    content_path, candidates, problems = build_candidates(paper_dir, args)
    deduplicate(candidates, args)

    kept = [c for c in candidates if c.keep]
    rejected = [c for c in candidates if not c.keep]
    kept.sort(key=lambda c: ((c.page_idx if c.page_idx is not None else 10**9), c.idx))

    for seq, c in enumerate(kept, start=1):
        ext = c.src_path.suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}:
            ext = ".jpg"
        page = c.page_idx if c.page_idx is not None else -1
        c.output_name = f"fig{seq:03d}_p{page:03d}_{c.item_type}_{c.sha256[:12]}{ext}"

    summary = {
        "paper_id": paper_id,
        "content_list": str(content_path) if content_path else None,
        "candidate_count": len(candidates),
        "kept_count": len(kept),
        "rejected_count": len(rejected),
        "problem_count": len(problems),
        "dry_run": not args.execute,
        "elapsed_sec": round(time.time() - started, 3),
    }

    if args.execute:
        out_dir = paper_dir / args.output_name
        if out_dir.exists() and args.replace:
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        kept_records = [output_record(c) for c in kept]
        rejection_records = [rejection_record(c) for c in rejected]
        for c in kept:
            dst = out_dir / c.output_name
            if dst.exists():
                dst.unlink()
            copy_or_link(c.src_path, dst, args.copy_mode)

        write_jsonl(out_dir / "manifest.jsonl", kept_records)
        write_csv(out_dir / "manifest.csv", kept_records)
        write_jsonl(out_dir / "rejections.jsonl", rejection_records)
        write_jsonl(out_dir / "problems.jsonl", problems)
        success = dict(summary)
        success.update(
            {
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "output_dir": str(out_dir),
                "copy_mode": args.copy_mode,
                "filter_params": {
                    "min_dim": args.min_dim,
                    "min_area": args.min_area,
                    "min_bbox_dim": args.min_bbox_dim,
                    "min_bbox_area": args.min_bbox_area,
                    "logo_max_side": args.logo_max_side,
                    "logo_max_area": args.logo_max_area,
                    "fragment_aspect_ratio": args.fragment_aspect_ratio,
                    "phash_hamming": args.phash_hamming,
                },
            }
        )
        (out_dir / "_SUCCESS.json").write_text(json.dumps(success, ensure_ascii=False, indent=2), encoding="utf-8")

    reason_counts: dict[str, int] = {}
    for c in rejected:
        category = reason_category(c.reject_reason)
        reason_counts[category] = reason_counts.get(category, 0) + 1
    summary["reject_reasons"] = reason_counts
    return summary


def iter_paper_dirs(args: argparse.Namespace) -> list[Path]:
    papers_dir = args.papers_dir or (args.database_root / "papers")
    if args.paper_id:
        dirs = [papers_dir / pid for pid in args.paper_id]
    else:
        dirs = [p for p in sorted(papers_dir.iterdir()) if p.is_dir()]
    if args.only_with_mineru:
        dirs = [p for p in dirs if (p / "mineru_result" / "normalized").exists()]
    if args.limit:
        dirs = dirs[: args.limit]
    return dirs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, required=True, help="maizeKG_database root")
    parser.add_argument("--papers-dir", type=Path, default=None, help="Override papers directory")
    parser.add_argument("--output-name", default="figurefiltered", help="Per-paper output directory name")
    parser.add_argument("--paper-id", action="append", help="Process only this paper id; can repeat")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of paper folders")
    parser.add_argument("--workers", type=int, default=8, help="Parallel paper workers")
    parser.add_argument("--execute", action="store_true", help="Actually write figurefiltered folders")
    parser.add_argument("--replace", action="store_true", help="Replace existing figurefiltered folder per processed paper")
    parser.add_argument("--copy-mode", choices=("copy", "hardlink", "symlink"), default="copy")
    parser.add_argument("--only-with-mineru", action="store_true", default=True)

    parser.add_argument("--min-dim", type=int, default=80, help="Reject captionless images below this min side")
    parser.add_argument("--min-area", type=int, default=12000, help="Reject captionless images below this pixel area")
    parser.add_argument("--min-bbox-dim", type=float, default=55, help="Reject captionless items below this bbox side")
    parser.add_argument("--min-bbox-area", type=float, default=3500, help="Reject captionless items below this bbox area")
    parser.add_argument("--logo-max-side", type=int, default=260, help="First-page captionless image max side for logo-like rejection")
    parser.add_argument("--logo-max-area", type=int, default=45000, help="First-page captionless image max area for logo-like rejection")
    parser.add_argument("--fragment-aspect-ratio", type=float, default=10.0, help="Reject captionless elongated fragments")
    parser.add_argument("--phash-hamming", type=int, default=3, help="Strict aHash Hamming cutoff for visual duplicates")
    parser.add_argument("--phash-area-ratio-min", type=float, default=0.85)
    parser.add_argument("--phash-area-ratio-max", type=float, default=1.18)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.database_root = args.database_root.resolve()
    if args.papers_dir:
        args.papers_dir = args.papers_dir.resolve()
    paper_dirs = iter_paper_dirs(args)
    if not paper_dirs:
        print(json.dumps({"papers": 0, "message": "no paper folders selected"}, ensure_ascii=False))
        return 0

    totals = {
        "papers_selected": len(paper_dirs),
        "papers_processed": 0,
        "candidates": 0,
        "kept": 0,
        "rejected": 0,
        "problems": 0,
        "dry_run": not args.execute,
        "output_name": args.output_name,
    }
    reason_totals: dict[str, int] = {}

    workers = max(1, int(args.workers))
    if workers == 1:
        iterator = (process_paper(p, args) for p in paper_dirs)
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = [executor.submit(process_paper, p, args) for p in paper_dirs]
        iterator = (f.result() for f in as_completed(futures))

    try:
        for i, summary in enumerate(iterator, start=1):
            totals["papers_processed"] += 1
            totals["candidates"] += int(summary["candidate_count"])
            totals["kept"] += int(summary["kept_count"])
            totals["rejected"] += int(summary["rejected_count"])
            totals["problems"] += int(summary["problem_count"])
            for reason, count in summary.get("reject_reasons", {}).items():
                reason_totals[reason] = reason_totals.get(reason, 0) + int(count)
            if i % 100 == 0 or i == len(paper_dirs):
                snapshot = dict(totals)
                snapshot["reject_reasons"] = reason_totals
                print(json.dumps(snapshot, ensure_ascii=False), flush=True)
    finally:
        if workers != 1:
            executor.shutdown(wait=True, cancel_futures=False)

    totals["reject_reasons"] = reason_totals
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
