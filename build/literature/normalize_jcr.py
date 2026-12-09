#!/usr/bin/env python3
"""
Normalize the supplied 2026 JCR workbook into an English Q1 journal CSV.

The default zero-based column positions match the supplied workbook:
0 rank, 1 title, 2 abbreviation, 3 ISSN, 4 eISSN, 5 publisher,
6 categories, 7 JIF, 8 overall quartile, 9 JIF percentile,
10 JIF rank, 29 Gold OA percentage, 30 citable-item percentage,
31 category quartile details, 32 data year.

The parser reads the XLSX ZIP/XML directly, which is efficient for large files
and does not depend on localized header names.
"""

from __future__ import annotations

from pathlib import Path
import sys

import argparse
import csv
import re
import zipfile
import xml.etree.ElementTree as ET
from typing import Any


DEFAULT_COLUMNS = {
    "rank": 0,
    "journal_title": 1,
    "journal_abbreviation": 2,
    "issn": 3,
    "eissn": 4,
    "publisher": 5,
    "categories": 6,
    "jif": 7,
    "overall_quartile": 8,
    "jif_percentile": 9,
    "jif_rank": 10,
    "gold_oa_percent": 29,
    "citable_items_percent": 30,
    "category_quartile_details": 31,
    "data_year": 32,
}


def column_index(cell_reference: str) -> int:
    match = re.match(r"([A-Z]+)", cell_reference)
    if not match:
        raise ValueError(f"Invalid cell reference: {cell_reference}")
    value = 0
    for character in match.group(1):
        value = value * 26 + ord(character) - 64
    return value - 1


def shared_strings(archive: zipfile.ZipFile) -> list[str]:
    values: list[str] = []
    with archive.open("xl/sharedStrings.xml") as stream:
        for _, element in ET.iterparse(stream, events=("end",)):
            if element.tag.endswith("}si"):
                text = "".join(
                    node.text or ""
                    for node in element.iter()
                    if node.tag.endswith("}t")
                )
                values.append(text)
                element.clear()
    return values


def sheet_rows(path: Path):
    with zipfile.ZipFile(path) as archive:
        strings = shared_strings(archive)
        with archive.open("xl/worksheets/sheet1.xml") as stream:
            for _, row_element in ET.iterparse(stream, events=("end",)):
                if not row_element.tag.endswith("}row"):
                    continue
                row: dict[int, Any] = {}
                for cell in row_element:
                    if not cell.tag.endswith("}c"):
                        continue
                    index = column_index(cell.attrib.get("r", "A1"))
                    cell_type = cell.attrib.get("t")
                    value = None
                    for child in cell:
                        if child.tag.endswith("}v"):
                            value = child.text
                            break
                        if child.tag.endswith("}is"):
                            value = "".join(
                                node.text or ""
                                for node in child.iter()
                                if node.tag.endswith("}t")
                            )
                            break
                    if cell_type == "s" and value is not None:
                        value = strings[int(value)]
                    row[index] = value
                yield row
                row_element.clear()


def number(value: Any) -> float | None:
    try:
        if value is None or str(value).strip() in {"", "-", "--", "N/A"}:
            return None
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def normalize_issn(value: Any) -> str:
    return re.sub(r"[^0-9X]", "", str(value or "").upper())


def is_q1(overall_quartile: Any, details: Any) -> bool:
    overall = str(overall_quartile or "").strip().upper()
    detail_text = str(details or "").upper()
    return overall == "Q1" or bool(
        re.search(r":Q1(?:\s|$)", detail_text)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize the supplied 2026 JCR workbook to an English Q1 CSV."
    )
    parser.add_argument("input_xlsx")
    parser.add_argument(
        "--output",
        default="literature/jcr_2026_q1_master.csv",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input_xlsx)
    output_path = Path(args.output)
    rows = sheet_rows(input_path)

    try:
        next(rows)
    except StopIteration:
        raise RuntimeError("The workbook contains no rows.")

    headers = [
        "rank_by_jif",
        "journal_title",
        "journal_abbreviation",
        "issn",
        "eissn",
        "issn_normalized",
        "eissn_normalized",
        "publisher",
        "categories",
        "jif",
        "if_gt_10",
        "if_gt_15",
        "overall_jcr_quartile",
        "jif_percentile",
        "jif_rank",
        "category_quartile_details",
        "gold_oa_percent",
        "citable_items_percent",
        "data_year",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    q1_count = 0
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)

        for row in rows:
            c = DEFAULT_COLUMNS
            overall = row.get(c["overall_quartile"])
            details = row.get(c["category_quartile_details"])
            if not is_q1(overall, details):
                continue

            jif = number(row.get(c["jif"]))
            rank = number(row.get(c["rank"]))
            data_year = number(row.get(c["data_year"]))
            issn = str(row.get(c["issn"]) or "")
            eissn = str(row.get(c["eissn"]) or "")

            writer.writerow(
                [
                    int(rank) if rank is not None else "",
                    row.get(c["journal_title"]) or "",
                    row.get(c["journal_abbreviation"]) or "",
                    issn,
                    eissn,
                    normalize_issn(issn),
                    normalize_issn(eissn),
                    row.get(c["publisher"]) or "",
                    row.get(c["categories"]) or "",
                    jif if jif is not None else "",
                    bool(jif is not None and jif > 10),
                    bool(jif is not None and jif > 15),
                    overall or "",
                    number(row.get(c["jif_percentile"])) or "",
                    row.get(c["jif_rank"]) or "",
                    details or "",
                    number(row.get(c["gold_oa_percent"])) or "",
                    number(row.get(c["citable_items_percent"])) or "",
                    int(data_year) if data_year is not None else "",
                ]
            )
            q1_count += 1

    print(f"Wrote {q1_count:,} Q1 journals to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
