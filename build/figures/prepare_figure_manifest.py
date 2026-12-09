#!/usr/bin/env python3
"""Build a production manifest for Qwen3.5 single-pass figure extraction."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PAPER_ID_RE = re.compile(r"^A[0-9]{12}$")
FIGURE_ID_RE = re.compile(r"^A[0-9]{12}P[0-9]{4}$")
DEFAULT_RESULT_SUFFIX = "_qwen35_397b_single_pass_observation.json"
DEFAULT_PROVENANCE_SUFFIX = "_qwen35_397b_single_pass_provenance.json"
DEFAULT_COMMIT_SUFFIX = "_qwen35_397b_single_pass_commit.json"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_excluded_figures(paths: list[Path]) -> set[str]:
    excluded: set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            figure_id = str(row.get("figure_id") or "")
            if FIGURE_ID_RE.fullmatch(figure_id):
                excluded.add(figure_id)
    return excluded


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="ascii")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in rows),
        encoding="ascii",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def official_complete(figure_dir: Path, figure_id: str, args: argparse.Namespace) -> bool:
    return (
        (figure_dir / f"{figure_id}{args.result_suffix}").is_file()
        and (figure_dir / f"{figure_id}{args.provenance_suffix}").is_file()
        and (figure_dir / f"{figure_id}{args.commit_suffix}").is_file()
    )


def find_image(figure_dir: Path, figure_id: str, row: dict[str, Any]) -> Path | None:
    candidates: list[Path] = []
    value = row.get("image_path") or row.get("image_file")
    if value:
        candidates.append(Path(str(value)))
    for suffix in (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"):
        candidates.append(figure_dir / f"{figure_id}{suffix}")
    for candidate in candidates:
        if not candidate.is_absolute():
            candidate = figure_dir / candidate
        if candidate.is_file():
            return candidate.resolve()
    return None


def build_records(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    database_root = args.database_root.resolve()
    papers_root = database_root / "papers"
    excluded_figures = read_excluded_figures(args.exclude_manifest)
    records: list[dict[str, Any]] = []
    selected_papers: list[dict[str, Any]] = []
    counters = {
        "paper_folders_seen": 0,
        "paper_folders_with_manifest": 0,
        "papers_selected": 0,
        "figures_seen": 0,
        "figures_selected": 0,
        "figures_skipped_official_complete": 0,
        "figures_skipped_missing_image": 0,
        "figures_skipped_invalid_id": 0,
        "figures_skipped_excluded_manifest": 0,
    }

    for paper_dir in sorted(papers_root.iterdir(), key=lambda path: path.name):
        if not paper_dir.is_dir():
            continue
        paper_id = paper_dir.name
        counters["paper_folders_seen"] += 1
        if not PAPER_ID_RE.fullmatch(paper_id):
            continue
        figure_root = paper_dir / "content" / "figure"
        manifest_path = figure_root / "manifest.jsonl"
        if not manifest_path.is_file():
            continue
        counters["paper_folders_with_manifest"] += 1
        paper_records: list[dict[str, Any]] = []
        try:
            figure_rows = read_jsonl(manifest_path)
        except Exception:
            continue
        for row in figure_rows:
            counters["figures_seen"] += 1
            figure_id = str(row.get("figure_id") or "")
            if not FIGURE_ID_RE.fullmatch(figure_id) or not figure_id.startswith(f"{paper_id}P"):
                counters["figures_skipped_invalid_id"] += 1
                continue
            if figure_id in excluded_figures:
                counters["figures_skipped_excluded_manifest"] += 1
                continue
            figure_dir = figure_root / figure_id
            if official_complete(figure_dir, figure_id, args):
                counters["figures_skipped_official_complete"] += 1
                continue
            image_path = find_image(figure_dir, figure_id, row)
            if image_path is None:
                counters["figures_skipped_missing_image"] += 1
                continue
            context_path = figure_dir / f"{figure_id}_vlm_input_context.json"
            paper_records.append(
                {
                    "paper_id": paper_id,
                    "figure_id": figure_id,
                    "image_path": str(image_path),
                    "image_sha256": None if args.skip_hash else sha256_file(image_path),
                    "context_path": str(context_path.resolve()) if context_path.is_file() else None,
                    "context_sha256": None if args.skip_hash else (sha256_file(context_path) if context_path.is_file() else None),
                    "destination_figure_dir": str(figure_dir.resolve()),
                }
            )
        if not paper_records:
            continue
        if args.max_papers and len(selected_papers) >= args.max_papers:
            break
        if args.target_figures and records and len(records) + len(paper_records) > args.target_figures:
            break
        records.extend(paper_records)
        selected_papers.append({"paper_id": paper_id, "figure_count": len(paper_records)})
        counters["papers_selected"] += 1
        counters["figures_selected"] += len(paper_records)
        if args.target_figures and len(records) >= args.target_figures:
            break

    summary = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "database_root": str(database_root),
        "target_figures": args.target_figures,
        "max_papers": args.max_papers,
        "result_suffix": args.result_suffix,
        "provenance_suffix": args.provenance_suffix,
        "commit_suffix": args.commit_suffix,
        "skip_hash": args.skip_hash,
        "exclude_manifest": [str(path) for path in args.exclude_manifest],
        "excluded_figure_count": len(excluded_figures),
        "counters": counters,
        "selected_papers_preview": selected_papers[:50],
    }
    return records, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--target-figures", type=int, default=0)
    parser.add_argument("--max-papers", type=int, default=0)
    parser.add_argument("--result-suffix", default=DEFAULT_RESULT_SUFFIX)
    parser.add_argument("--provenance-suffix", default=DEFAULT_PROVENANCE_SUFFIX)
    parser.add_argument("--commit-suffix", default=DEFAULT_COMMIT_SUFFIX)
    parser.add_argument("--skip-hash", action="store_true")
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    args = parser.parse_args()
    records, summary = build_records(args)
    write_jsonl(args.output_manifest, records)
    write_json(args.output_summary, summary | {"manifest": str(args.output_manifest), "record_count": len(records)})
    print(json.dumps(summary | {"manifest": str(args.output_manifest), "record_count": len(records)}, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
