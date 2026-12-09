#!/usr/bin/env python3
"""Dispatch DeepSeek mapping results back to reference CSV files."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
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
REFERENCE_RE = re.compile(r"^(A\d{12})R\d{4}$")
FIELDNAMES = [
    "original_reference_id",
    "mapped_paper_id",
    "reference_title",
    "raw_citation_statement",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, default=DEFAULT_DATABASE_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--write-reference-files", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_results(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("decision") != "mapped":
                continue
            if row.get("issues"):
                continue
            reference_id = str(row.get("reference_id") or "").strip()
            mapped_paper_id = str(row.get("mapped_paper_id") or "").strip()
            match = REFERENCE_RE.fullmatch(reference_id)
            if not match or not PAPER_RE.fullmatch(mapped_paper_id):
                continue
            mapping[reference_id] = mapped_paper_id
    return mapping


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {field: (row.get(field) or "") for field in FIELDNAMES}
            for row in csv.DictReader(handle)
        ]


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    database_root = args.database_root.resolve()
    run_root = args.run_root.resolve()
    results_path = args.results or (run_root / "deepseek_mapping_results.jsonl")
    mappings = load_results(results_path)
    by_paper: dict[str, dict[str, str]] = defaultdict(dict)
    for reference_id, mapped_paper_id in mappings.items():
        by_paper[REFERENCE_RE.fullmatch(reference_id).group(1)][reference_id] = mapped_paper_id

    papers_root = database_root / "papers"
    updated_papers = 0
    updated_references = 0
    for paper_id, paper_mappings in sorted(by_paper.items()):
        refs_root = papers_root / paper_id / "content" / "references"
        mapping_csv = refs_root / "reference_mapping_list.csv"
        if not mapping_csv.is_file():
            continue
        rows = read_rows(mapping_csv)
        changed = False
        for row in rows:
            reference_id = row["original_reference_id"]
            if reference_id in paper_mappings and row["mapped_paper_id"] != paper_mappings[reference_id]:
                row["mapped_paper_id"] = paper_mappings[reference_id]
                changed = True
                updated_references += 1
        if not changed:
            continue
        updated_papers += 1
        if args.dry_run:
            continue
        write_rows(mapping_csv, rows)
        write_rows(refs_root / "mapped_references.csv", [row for row in rows if row["mapped_paper_id"]])
        write_rows(refs_root / "unmapped_references.csv", [row for row in rows if not row["mapped_paper_id"]])
        if args.write_reference_files:
            for row in rows:
                ref_dir = refs_root / row["original_reference_id"]
                if ref_dir.is_dir():
                    (ref_dir / "mapped_paper_id.txt").write_text(
                        row["mapped_paper_id"] + ("\n" if row["mapped_paper_id"] else ""),
                        encoding="utf-8",
                    )

    summary = {
        "database_root": str(database_root),
        "results": str(results_path),
        "mapped_result_count": len(mappings),
        "updated_papers": updated_papers,
        "updated_references": updated_references,
        "dry_run": args.dry_run,
        "write_reference_files": args.write_reference_files,
    }
    (run_root / "dispatch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
