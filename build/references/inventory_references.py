#!/usr/bin/env python3
"""Build the full paper-title and reference-title inventory."""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import time
import os
from pathlib import Path


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_DATABASE_ROOT = (
    PROJECT_ROOT / "paper_database"
)
DEFAULT_RUN_ROOT = (
    PROJECT_ROOT / "runs/reference_mapping"
)
PAPER_RE = re.compile(r"^A\d{12}$")
SENTENCE_PREFIX_RE = re.compile(r"^\[A\d{12}L\d{4}\]\s*")
TAG_RE = re.compile(r"<[^>]+>")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, default=DEFAULT_DATABASE_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    return parser.parse_args()


def clean_title(value: str) -> str:
    value = html.unescape(value or "")
    value = TAG_RE.sub(" ", value)
    value = SENTENCE_PREFIX_RE.sub("", value)
    value = value.replace("\ufeff", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip(" .;\t\r\n")


def normalize_title(value: str) -> str:
    value = clean_title(value).lower()
    value = value.replace("zea mays l", "zea mays")
    value = value.replace("corn", "maize")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value).split())


def main() -> int:
    args = parse_args()
    database_root = args.database_root.resolve()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    catalog = database_root / "database_catalog.csv"
    papers_root = database_root / "papers"
    if not catalog.is_file():
        raise FileNotFoundError(catalog)
    if not papers_root.is_dir():
        raise FileNotFoundError(papers_root)

    paper_rows: list[dict[str, str]] = []
    with catalog.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            paper_id = (row.get("paper_id") or "").strip()
            title = clean_title(row.get("title") or "")
            if not PAPER_RE.fullmatch(paper_id) or not title:
                continue
            paper_rows.append(
                {
                    "paper_id": paper_id,
                    "title": title,
                    "normalized_title": normalize_title(title),
                    "doi": (row.get("doi") or "").strip(),
                    "journal": (row.get("journal") or "").strip(),
                    "publication_year": (row.get("publication_year") or "").strip(),
                }
            )

    reference_count = 0
    reference_with_title_count = 0
    current_mapped_count = 0
    missing_reference_csv_count = 0
    papers_with_reference_csv_count = 0
    reference_path = run_root / "reference_titles.jsonl"
    with reference_path.open("w", encoding="utf-8") as output:
        for paper in paper_rows:
            paper_id = paper["paper_id"]
            refs_csv = papers_root / paper_id / "content" / "references" / "reference_mapping_list.csv"
            if not refs_csv.is_file():
                missing_reference_csv_count += 1
                continue
            papers_with_reference_csv_count += 1
            with refs_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    reference_count += 1
                    reference_id = (row.get("original_reference_id") or "").strip()
                    title = clean_title(row.get("reference_title") or "")
                    mapped_paper_id = (row.get("mapped_paper_id") or "").strip()
                    if mapped_paper_id:
                        current_mapped_count += 1
                    if not reference_id or not title:
                        continue
                    reference_with_title_count += 1
                    output.write(
                        json.dumps(
                            {
                                "citing_paper_id": paper_id,
                                "reference_id": reference_id,
                                "reference_title": title,
                                "normalized_reference_title": normalize_title(title),
                                "raw_citation_statement": (
                                    row.get("raw_citation_statement") or ""
                                ).strip(),
                                "current_mapped_paper_id": mapped_paper_id,
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        + "\n"
                    )

    with (run_root / "paper_titles.jsonl").open("w", encoding="utf-8") as output:
        for row in paper_rows:
            output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "created_unix_time": time.time(),
        "database_root": str(database_root),
        "paper_title_count": len(paper_rows),
        "papers_with_reference_csv_count": papers_with_reference_csv_count,
        "missing_reference_csv_count": missing_reference_csv_count,
        "reference_count": reference_count,
        "reference_with_title_count": reference_with_title_count,
        "current_mapped_count": current_mapped_count,
        "paper_titles_path": str(run_root / "paper_titles.jsonl"),
        "reference_titles_path": str(reference_path),
    }
    (run_root / "inventory_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
