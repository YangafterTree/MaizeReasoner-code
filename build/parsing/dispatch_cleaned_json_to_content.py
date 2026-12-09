#!/usr/bin/env python3
"""Dispatch cleaned DeepSeek JSON outputs into per-paper content folders."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "normalized_papers"
)
DEFAULT_PAPERS_DIR = (
    PROJECT_ROOT / "paper_database/papers"
)
PAPER_ID_RE = re.compile(r"^A\d{12}$")
TEXT_FILES = {
    "title": "title.txt",
    "abstract": "abstract.txt",
    "keywords": "keywords.txt",
    "full_text": "full_text.txt",
}
REFERENCE_FIELDNAMES = (
    "original_reference_id",
    "mapped_paper_id",
    "reference_title",
    "raw_citation_statement",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--papers-dir", type=Path, default=DEFAULT_PAPERS_DIR)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--check-only", action="store_true")
    return parser.parse_args()


def assert_safe_project_path(path: Path, project_root: Path = PROJECT_ROOT) -> Path:
    resolved = path.resolve()
    project = project_root.resolve()
    if project != resolved and project not in resolved.parents:
        raise ValueError(f"path is outside project root: {resolved}")
    return resolved


def load_document(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    paper_id = str(document.get("paper_id", ""))
    if not PAPER_ID_RE.fullmatch(paper_id):
        raise ValueError(f"invalid paper_id in {path}: {paper_id}")
    return document


def sentence_line(item: dict[str, Any]) -> str:
    sentence_id = str(item.get("sentence_id", "")).strip()
    text = str(item.get("text", "")).strip()
    if not sentence_id:
        raise ValueError("missing sentence_id")
    return f"[{sentence_id}] {text}".rstrip()


def write_text_file(path: Path, items: list[dict[str, Any]]) -> None:
    lines = [sentence_line(item) for item in items]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def full_reference_id(paper_id: str, reference: dict[str, Any], index: int) -> str:
    local_id = str(reference.get("original_reference_id", "")).strip()
    match = re.fullmatch(r"R(\d{4,})", local_id)
    suffix = match.group(1) if match else f"{index:04d}"
    return f"{paper_id}R{int(suffix):04d}"


def reference_row(
    paper_id: str, reference: dict[str, Any], index: int
) -> dict[str, str]:
    return {
        "original_reference_id": full_reference_id(paper_id, reference, index),
        "mapped_paper_id": str(reference.get("mapped_paper_id", "") or ""),
        "reference_title": str(reference.get("reference_title", "") or ""),
        "raw_citation_statement": str(reference.get("raw_citation_statement", "") or ""),
    }


def write_reference_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REFERENCE_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def clear_known_reference_entries(references_dir: Path) -> None:
    for child in references_dir.iterdir():
        if child.is_dir() and re.fullmatch(r"A\d{12}R\d{4,}", child.name):
            shutil.rmtree(child)


def dispatch_one(document_path: Path, papers_dir: Path, check_only: bool) -> dict[str, int | str]:
    document = load_document(document_path)
    paper_id = document["paper_id"]
    paper_dir = papers_dir / paper_id
    if not paper_dir.is_dir():
        raise FileNotFoundError(f"paper directory not found: {paper_dir}")
    content_dir = paper_dir / "content"
    text_dir = content_dir / "text"
    references_dir = content_dir / "references"

    text_counts = {
        key: len(document.get(key, []))
        for key in ("title", "abstract", "keywords", "full_text")
    }
    reference_count = len(document.get("references", []))
    if check_only:
        return {
            "paper_id": paper_id,
            "title": text_counts["title"],
            "abstract": text_counts["abstract"],
            "keywords": text_counts["keywords"],
            "full_text": text_counts["full_text"],
            "references": reference_count,
        }

    text_dir.mkdir(parents=True, exist_ok=True)
    references_dir.mkdir(parents=True, exist_ok=True)

    for key, file_name in TEXT_FILES.items():
        items = document.get(key, [])
        if not isinstance(items, list):
            raise ValueError(f"{paper_id}: {key} is not a list")
        write_text_file(text_dir / file_name, items)

    references = document.get("references", [])
    if not isinstance(references, list):
        raise ValueError(f"{paper_id}: references is not a list")
    rows = [
        reference_row(paper_id, reference, index)
        for index, reference in enumerate(references, start=1)
    ]
    write_reference_csv(references_dir / "reference_mapping_list.csv", rows)
    mapped_rows = [row for row in rows if row["mapped_paper_id"]]
    write_reference_csv(references_dir / "mapped_references.csv", mapped_rows)
    unmapped_rows = [row for row in rows if not row["mapped_paper_id"]]
    write_reference_csv(references_dir / "unmapped_references.csv", unmapped_rows)

    clear_known_reference_entries(references_dir)
    for row in rows:
        item_dir = references_dir / row["original_reference_id"]
        item_dir.mkdir(exist_ok=True)
        (item_dir / "reference_title.txt").write_text(
            row["reference_title"] + ("\n" if row["reference_title"] else ""),
            encoding="utf-8",
        )
        (item_dir / "raw_citation_statement.txt").write_text(
            row["raw_citation_statement"]
            + ("\n" if row["raw_citation_statement"] else ""),
            encoding="utf-8",
        )

    return {
        "paper_id": paper_id,
        "title": text_counts["title"],
        "abstract": text_counts["abstract"],
        "keywords": text_counts["keywords"],
        "full_text": text_counts["full_text"],
        "references": reference_count,
    }


def main() -> int:
    args = parse_args()
    output_dir = assert_safe_project_path(args.output_dir)
    papers_dir = assert_safe_project_path(args.papers_dir)
    document_paths = sorted(output_dir.glob("A*.txt"))
    if args.limit:
        document_paths = document_paths[: args.limit]
    if not document_paths:
        raise SystemExit(f"no DS JSON text files found in {output_dir}")

    totals = {
        "papers": 0,
        "title": 0,
        "abstract": 0,
        "keywords": 0,
        "full_text": 0,
        "references": 0,
    }
    for document_path in document_paths:
        result = dispatch_one(document_path, papers_dir, args.check_only)
        totals["papers"] += 1
        for key in ("title", "abstract", "keywords", "full_text", "references"):
            totals[key] += int(result[key])
    print(json.dumps(totals, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
