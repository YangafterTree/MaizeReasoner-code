"""Assign stable IDs and index local PDFs for graph construction."""
from __future__ import annotations
import argparse
import csv
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PAPER_ID_RE = re.compile(r"^A(?P<year>\d{4})(?P<sequence>\d{8})$")


MAPPING_FIELDS = [
    "record_key",
    "paper_id",
    "publication_year",
    "first_seen_utc",
]


def clean_text(value: Any) -> str:
    return " ".join(str(value or "").replace("\x00", " ").split())


def get_key(row: dict[str, str]) -> str:
    return (
        clean_text(row.get("record_key"))
        or clean_text(row.get("doi"))
        or clean_text(row.get("openalex_id"))
    )


def publication_year(row: dict[str, str]) -> str:
    value = clean_text(row.get("publication_date"))
    match = re.match(r"^(\d{4})", value)
    if match:
        return match.group(1)
    return "0000"


def openalex_short_id(value: str) -> str:
    match = re.search(r"\bW\d+\b", clean_text(value), flags=re.I)
    return match.group(0).upper() if match else ""


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def atomic_write_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fields: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def load_mapping(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    mapping: dict[str, dict[str, str]] = {}
    used_ids: set[str] = set()
    for row in read_csv(path):
        key = get_key(row)
        paper_id = clean_text(row.get("paper_id"))
        if not key or not PAPER_ID_RE.fullmatch(paper_id):
            raise ValueError(f"Invalid row in ID mapping: {row}")
        if paper_id in used_ids:
            raise ValueError(f"Duplicate paper_id in ID mapping: {paper_id}")
        used_ids.add(paper_id)
        mapping[key] = row
    return mapping


def assign_stable_ids(
    included_rows: list[dict[str, str]],
    mapping_path: Path,
) -> dict[str, dict[str, str]]:
    mapping = load_mapping(mapping_path)
    max_sequence: dict[str, int] = defaultdict(int)
    for item in mapping.values():
        match = PAPER_ID_RE.fullmatch(clean_text(item.get("paper_id")))
        assert match is not None
        year = match.group("year")
        max_sequence[year] = max(
            max_sequence[year],
            int(match.group("sequence")),
        )

    unseen = [row for row in included_rows if get_key(row) not in mapping]
    unseen.sort(
        key=lambda row: (
            publication_year(row),
            clean_text(row.get("publication_date")),
            openalex_short_id(row.get("openalex_id", "")),
            clean_text(row.get("doi")),
            get_key(row),
        )
    )

    now = datetime.now(timezone.utc).isoformat()
    for row in unseen:
        key = get_key(row)
        year = publication_year(row)
        max_sequence[year] += 1
        mapping[key] = {
            "record_key": key,
            "paper_id": f"A{year}{max_sequence[year]:08d}",
            "publication_year": year,
            "first_seen_utc": now,
        }

    mapping_rows = sorted(
        mapping.values(),
        key=lambda row: clean_text(row.get("paper_id")),
    )
    atomic_write_csv(mapping_path, mapping_rows, MAPPING_FIELDS)
    return mapping


def main():
    parser = argparse.ArgumentParser(description="Index local PDFs using a bibliographic CSV.")
    parser.add_argument("--included-csv", "--manifest", type=Path, default=Path("inputs/papers.csv"))
    parser.add_argument("--database-root", type=Path, default=Path("paper_database"))
    args = parser.parse_args()
    manifest = args.included_csv.resolve(strict=True)
    rows = read_csv(manifest)
    if not rows:
        parser.error(f"No paper records in {manifest}")
    seen_paths = set()
    for number, row in enumerate(rows, 2):
        value = (row.get("pdf_path") or "").strip()
        if not value or re.match(r"^[a-z]+://", value, re.I):
            parser.error(f"{manifest} row {number} requires a local pdf_path")
        pdf = (manifest.parent / value).resolve()
        if not pdf.is_file():
            parser.error(f"Missing local PDF on row {number}: {pdf}")
        with pdf.open("rb") as handle:
            if b"%PDF-" not in handle.read(1024):
                parser.error(f"Invalid local PDF on row {number}: {pdf}")
        if pdf in seen_paths or not (row.get("title") or "").strip():
            parser.error(f"Duplicate PDF or missing title on row {number}: {pdf}")
        seen_paths.add(pdf)
        row["original_pdf"] = str(pdf)
        row["record_key"] = get_key(row) or value
    keys = [row["record_key"] for row in rows]
    if len(set(keys)) != len(keys):
        parser.error("Each paper must have a distinct record_key or DOI")
    db = args.database_root
    mapping = assign_stable_ids(rows, db / "paper_id_mapping.csv")
    for row in rows:
        paper_id = mapping[row["record_key"]]["paper_id"]
        row["paper_id"] = paper_id
        row["publication_year"] = publication_year(row)
        row["paper_directory"] = f"papers/{paper_id}"
        (db / row["paper_directory"]).mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    for name in ("admitted_articles.csv", "database_catalog.csv"):
        atomic_write_csv(db / name, rows, fields)
    print(f"Cataloged {len(rows)} local PDFs in {db}")


if __name__ == "__main__":
    main()
