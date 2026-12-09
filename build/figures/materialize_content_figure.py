#!/usr/bin/env python3
"""Materialize maizeKG content/figure folders from figurefiltered outputs.

Per docs/maizeKG.docx section 2.2 and the final folder-format example:

    papers/<paper_id>/content/figure/<paper_id>P0001/
        <paper_id>P0001.png
        <paper_id>P0001_image_explanation.txt

The image explanation file is intentionally created empty unless a future
figure_extraction stage fills it. Source traceability is written to
source_metadata.json and the paper-level manifest.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from PIL import Image, ImageOps
except Exception as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "Pillow is required. Install Pillow from requirements.txt."
    ) from exc

Image.MAX_IMAGE_PIXELS = None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def has_nonempty_explanation(figure_dir: Path) -> bool:
    if not figure_dir.exists():
        return False
    for fig_folder in figure_dir.iterdir():
        if not fig_folder.is_dir():
            continue
        for txt in fig_folder.glob("*image_explanation*.txt"):
            try:
                if txt.stat().st_size > 0:
                    return True
            except OSError:
                continue
    return False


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


def candidate_paper_dirs(args: argparse.Namespace) -> list[Path]:
    papers_dir = args.papers_dir or (args.database_root / "papers")
    if args.paper_id:
        return [papers_dir / pid for pid in args.paper_id]
    dirs = []
    for p in sorted(papers_dir.iterdir()):
        if not p.is_dir():
            continue
        manifest = p / args.figurefiltered_name / "manifest.jsonl"
        if manifest.exists():
            dirs.append(p)
            if args.limit and len(dirs) >= args.limit:
                break
    return dirs


def process_paper(paper_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    paper_id = paper_dir.name
    src_dir = paper_dir / args.figurefiltered_name
    src_manifest = src_dir / "manifest.jsonl"
    content_dir = paper_dir / args.content_name
    figure_dir = content_dir / args.figure_name

    summary: dict[str, Any] = {
        "paper_id": paper_id,
        "status": "started",
        "source_manifest": str(src_manifest),
        "output_dir": str(figure_dir),
        "created_figures": 0,
        "errors": 0,
        "dry_run": not args.execute,
    }

    if not src_manifest.exists():
        summary["status"] = "missing_figurefiltered_manifest"
        return summary

    if figure_dir.exists() and not args.replace:
        summary["status"] = "exists_skipped"
        return summary

    if figure_dir.exists() and args.replace and not args.force and has_nonempty_explanation(figure_dir):
        summary["status"] = "skipped_existing_nonempty_explanations"
        return summary

    try:
        rows = read_jsonl(src_manifest)
    except Exception as exc:
        summary["status"] = "manifest_read_error"
        summary["error"] = str(exc)
        summary["errors"] = 1
        return summary

    rows = [r for r in rows if r.get("filtered_file")]
    rows.sort(key=lambda r: (r.get("page_idx") if r.get("page_idx") is not None else 10**9, r.get("source_idx", 10**9)))
    summary["source_figures"] = len(rows)

    if not args.execute:
        summary["status"] = "dry_run"
        summary["created_figures"] = len(rows)
        summary["elapsed_sec"] = round(time.time() - started, 3)
        return summary

    tmp_dir = content_dir / f".{args.figure_name}.tmp.{os.getpid()}.{paper_id}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    manifest_out: list[dict[str, Any]] = []
    problems: list[dict[str, Any]] = []
    try:
        for i, row in enumerate(rows, start=1):
            fig_id = f"{paper_id}P{i:04d}"
            fig_folder = tmp_dir / fig_id
            fig_folder.mkdir(parents=True, exist_ok=True)
            src_img = src_dir / str(row["filtered_file"])
            dst_img = fig_folder / f"{fig_id}.png"
            explain_file = fig_folder / f"{fig_id}_image_explanation.txt"
            metadata_file = fig_folder / "source_metadata.json"
            record = dict(row)
            record.update(
                {
                    "figure_id": fig_id,
                    "figure_folder": str(fig_folder.relative_to(content_dir)),
                    "png_file": f"{fig_id}.png",
                    "explanation_file": f"{fig_id}_image_explanation.txt",
                    "source_filtered_path": str(src_img),
                }
            )
            try:
                if not src_img.exists():
                    raise FileNotFoundError(str(src_img))
                width, height = convert_to_png(
                    src_img,
                    dst_img,
                    optimize=args.png_optimize,
                    compress_level=args.png_compress_level,
                )
                record["png_width"] = width
                record["png_height"] = height
                record["png_size"] = dst_img.stat().st_size
                explain_file.write_text("", encoding="utf-8")
                metadata_file.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
                manifest_out.append(record)
            except Exception as exc:
                problem = {
                    "paper_id": paper_id,
                    "figure_id": fig_id,
                    "source_filtered_file": row.get("filtered_file"),
                    "error": str(exc),
                }
                problems.append(problem)
                if not args.keep_problem_folders and fig_folder.exists():
                    shutil.rmtree(fig_folder)

        write_jsonl(tmp_dir / "manifest.jsonl", manifest_out)
        write_jsonl(tmp_dir / "problems.jsonl", problems)
        success = {
            "paper_id": paper_id,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source_dir": str(src_dir),
            "output_dir": str(figure_dir),
            "source_figures": len(rows),
            "created_figures": len(manifest_out),
            "problem_count": len(problems),
            "folder_rule": "<paper_id>P0001",
            "image_file_rule": "<figure_id>.png",
            "explanation_file_rule": "<figure_id>_image_explanation.txt",
        }
        (tmp_dir / "_SUCCESS.json").write_text(json.dumps(success, ensure_ascii=False, indent=2), encoding="utf-8")

        if figure_dir.exists():
            shutil.rmtree(figure_dir)
        tmp_dir.rename(figure_dir)
        summary["status"] = "done" if not problems else "done_with_problems"
        summary["created_figures"] = len(manifest_out)
        summary["errors"] = len(problems)
        summary["elapsed_sec"] = round(time.time() - started, 3)
        return summary
    except Exception as exc:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        summary["status"] = "failed"
        summary["error"] = str(exc)
        summary["errors"] = 1
        summary["elapsed_sec"] = round(time.time() - started, 3)
        return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, required=True)
    parser.add_argument("--papers-dir", type=Path, default=None)
    parser.add_argument("--figurefiltered-name", default="figurefiltered")
    parser.add_argument("--content-name", default="content")
    parser.add_argument("--figure-name", default="figure")
    parser.add_argument("--paper-id", action="append")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--replace", action="store_true", help="Replace only content/figure, not other content files")
    parser.add_argument("--force", action="store_true", help="Allow replacing existing non-empty explanation files")
    parser.add_argument("--png-optimize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--png-compress-level", type=int, default=6)
    parser.add_argument("--keep-problem-folders", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.database_root = args.database_root.resolve()
    if args.papers_dir:
        args.papers_dir = args.papers_dir.resolve()
    papers = candidate_paper_dirs(args)

    totals = {
        "papers_selected": len(papers),
        "papers_processed": 0,
        "done": 0,
        "skipped": 0,
        "failed": 0,
        "created_figures": 0,
        "errors": 0,
        "dry_run": not args.execute,
    }
    status_counts: dict[str, int] = {}

    workers = max(1, args.workers)
    if workers == 1:
        iterator = (process_paper(p, args) for p in papers)
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = [executor.submit(process_paper, p, args) for p in papers]
        iterator = (f.result() for f in as_completed(futures))

    try:
        for i, summary in enumerate(iterator, start=1):
            status = str(summary.get("status", "unknown"))
            status_counts[status] = status_counts.get(status, 0) + 1
            totals["papers_processed"] += 1
            totals["created_figures"] += int(summary.get("created_figures") or 0)
            totals["errors"] += int(summary.get("errors") or 0)
            if status in {"done", "done_with_problems", "dry_run"}:
                totals["done"] += 1
            elif "skipped" in status or status.startswith("missing"):
                totals["skipped"] += 1
            else:
                totals["failed"] += 1

            if i % 50 == 0 or i == len(papers):
                snapshot = dict(totals)
                snapshot["status_counts"] = status_counts
                print(json.dumps(snapshot, ensure_ascii=False), flush=True)
    finally:
        if workers != 1:
            executor.shutdown(wait=True, cancel_futures=False)

    totals["status_counts"] = status_counts
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    return 0 if totals["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
