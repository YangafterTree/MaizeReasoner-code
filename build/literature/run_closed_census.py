#!/usr/bin/env python3
"""Build an auditable closed-access living-maize JCR-Q1 census.

The mechanical scope classifier and JCR matching rules are imported from the
existing OA census so the biological scope stays identical.  Access eligibility
is changed from an allowed OA status to OpenAlex ``open_access.is_oa == False``.
Two Q1 queues are emitted for the existing DeepSeek reviewer: mechanically
included records and unresolved ambiguous records.
"""

from __future__ import annotations

from pathlib import Path
import sys

import argparse
import csv
import json
from collections import Counter
from typing import Any

from run_census import (
    END_DATE,
    START_DATE,
    best_oa_url,
    classify_scope,
    load_decisions,
    load_jcr,
    normalize_journal,
    normalize_text,
    reconstruct_abstract,
    source_metadata,
    work_key,
)


METHOD_VERSION = "closed-1.0.0"


def best_landing_url(work: dict[str, Any]) -> str:
    locations: list[dict[str, Any]] = []
    primary = work.get("primary_location")
    if isinstance(primary, dict):
        locations.append(primary)
    for location in work.get("locations") or []:
        if isinstance(location, dict):
            locations.append(location)
    for location in locations:
        value = location.get("landing_page_url") or location.get("pdf_url")
        if value:
            return str(value)
    doi = str(work.get("doi") or "")
    return doi


def atomic_write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fields: list[str],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def record_sort_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("publication_date") or ""), str(
        row.get("record_key") or ""
    )


def raw_state_status(raw_path: Path) -> tuple[Path, bool | None]:
    state_path = raw_path.with_suffix(raw_path.suffix + ".state.json")
    if not state_path.exists():
        return state_path, None
    state = json.loads(state_path.read_text(encoding="utf-8"))
    return state_path, bool(state.get("completed"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a closed-access living-maize JCR-Q1 census and "
            "DeepSeek review queues."
        )
    )
    parser.add_argument(
        "--raw-jsonl",
        default="literature/openalex_closed_raw.jsonl",
    )
    parser.add_argument(
        "--jcr-csv",
        default="literature/jcr_2026_q1_master.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="literature/screening_closed",
    )
    parser.add_argument("--decisions", default="")
    parser.add_argument("--start-date", default=START_DATE)
    parser.add_argument("--end-date", default=END_DATE)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow census generation when the local metadata export is incomplete.",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict[str, Any]:
    raw_path = Path(args.raw_jsonl)
    jcr_path = Path(args.jcr_csv)
    output_dir = Path(args.output_dir)

    if not raw_path.is_file():
        raise FileNotFoundError(f"Closed raw JSONL not found: {raw_path}")
    if not jcr_path.is_file():
        raise FileNotFoundError(f"JCR CSV not found: {jcr_path}")

    state_path, raw_completed = raw_state_status(raw_path)
    if raw_completed is False and not args.allow_partial:
        raise RuntimeError(
            f"The local metadata export is incomplete according to {state_path}. "
            "Supply the complete local export or pass --allow-partial to use this subset."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    q1_issns, q1_titles = load_jcr(jcr_path)
    decisions = load_decisions(
        Path(args.decisions) if args.decisions else None
    )

    records_by_key: dict[str, dict[str, Any]] = {}
    raw_lines = 0
    duplicate_records = 0

    with raw_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw_lines += 1
            try:
                work = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on line {line_number} of {raw_path}: {exc}"
                ) from exc

            title = str(work.get("title") or work.get("display_name") or "")
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
            journal, issns = source_metadata(work)
            open_access = work.get("open_access") or {}
            is_oa = open_access.get("is_oa")
            oa_status = normalize_text(open_access.get("oa_status"))
            access_class = (
                "CLOSED"
                if is_oa is False
                else "OA"
                if is_oa is True
                else "UNKNOWN"
            )
            scope_auto, scope_reason = classify_scope(title, abstract)

            record: dict[str, Any] = {
                "openalex_id": work.get("id") or "",
                "doi": str(work.get("doi") or "").replace(
                    "https://doi.org/", ""
                ),
                "title": title,
                "abstract": abstract,
                "publication_date": work.get("publication_date") or "",
                "work_type": work.get("type") or "",
                "language": work.get("language") or "",
                "journal": journal,
                "issns": ";".join(sorted(issns)),
                "is_oa": is_oa,
                "oa_status": oa_status,
                "access_class": access_class,
                "landing_page_url": best_landing_url(work),
                "oa_url": best_oa_url(work),
                "scope_auto": scope_auto,
                "scope_reason": scope_reason,
            }
            record["record_key"] = work_key(record)

            decision = decisions.get(record["record_key"])
            if decision:
                record["scope_final"] = decision[0]
                record["review_note"] = decision[1]
            else:
                record["scope_final"] = scope_auto
                record["review_note"] = ""

            date_value = str(record["publication_date"])
            record["date_ok"] = (
                len(date_value) == 10
                and args.start_date <= date_value <= args.end_date
            )
            record["type_ok"] = record["work_type"] == "article"
            record["closed_ok"] = is_oa is False

            journal_key = normalize_journal(journal)
            jcr_match_type = ""
            if issns & q1_issns:
                jcr_match_type = "ISSN"
            elif journal_key and journal_key in q1_titles:
                jcr_match_type = "JOURNAL_TITLE"

            record["jcr_q1_match"] = bool(jcr_match_type)
            record["jcr_match_type"] = jcr_match_type
            record["source_identifier_ok"] = bool(issns or journal_key)
            record["metadata_resolved"] = bool(
                record["date_ok"]
                and record["type_ok"]
                and record["closed_ok"]
                and record["source_identifier_ok"]
            )

            key = record["record_key"]
            if key in records_by_key:
                duplicate_records += 1
            else:
                records_by_key[key] = record

    records = sorted(records_by_key.values(), key=record_sort_key)
    included = [
        row
        for row in records
        if row["scope_final"] == "INCLUDED"
        and row["jcr_q1_match"]
        and row["metadata_resolved"]
    ]
    ambiguous_all = [
        row for row in records if row["scope_final"] == "AMBIGUOUS"
    ]
    ambiguous_q1 = [
        row
        for row in ambiguous_all
        if row["jcr_q1_match"] and row["metadata_resolved"]
    ]
    excluded = [
        row for row in records if row["scope_final"] == "EXCLUDED"
    ]
    metadata_unresolved = [
        row
        for row in records
        if row["scope_final"] in {"INCLUDED", "AMBIGUOUS"}
        and not row["metadata_resolved"]
    ]
    included_not_q1 = [
        row
        for row in records
        if row["scope_final"] == "INCLUDED"
        and row["metadata_resolved"]
        and not row["jcr_q1_match"]
    ]
    access_not_closed = [row for row in records if not row["closed_ok"]]

    fields = [
        "record_key",
        "openalex_id",
        "doi",
        "title",
        "abstract",
        "publication_date",
        "work_type",
        "language",
        "journal",
        "issns",
        "is_oa",
        "oa_status",
        "access_class",
        "landing_page_url",
        "oa_url",
        "scope_auto",
        "scope_reason",
        "scope_final",
        "review_note",
        "date_ok",
        "type_ok",
        "closed_ok",
        "source_identifier_ok",
        "metadata_resolved",
        "jcr_q1_match",
        "jcr_match_type",
    ]

    atomic_write_csv(output_dir / "all_candidates_audit.csv", records, fields)
    atomic_write_csv(
        output_dir / "included_closed_jcr_q1.csv", included, fields
    )
    atomic_write_csv(
        output_dir / "mechanical_included_q1_for_review.csv",
        included,
        fields,
    )
    atomic_write_csv(
        output_dir / "ambiguous_q1_for_review.csv",
        ambiguous_q1,
        fields,
    )
    atomic_write_csv(
        output_dir / "ambiguous_scope.csv", ambiguous_all, fields
    )
    atomic_write_csv(output_dir / "excluded_scope.csv", excluded, fields)
    atomic_write_csv(
        output_dir / "metadata_unresolved.csv",
        metadata_unresolved,
        fields,
    )
    atomic_write_csv(
        output_dir / "included_not_jcr_q1.csv",
        included_not_q1,
        fields,
    )
    atomic_write_csv(
        output_dir / "access_not_closed.csv", access_not_closed, fields
    )

    review_fields = [
        "record_key",
        "openalex_id",
        "doi",
        "title",
        "abstract",
        "journal",
        "publication_date",
        "jcr_match_type",
        "scope_auto",
        "scope_reason",
        "final_scope_decision",
        "review_note",
    ]
    review_rows = [
        {
            **row,
            "final_scope_decision": "",
            "review_note": "",
        }
        for row in ambiguous_q1
    ]
    atomic_write_csv(
        output_dir / "scope_review_template.csv",
        review_rows,
        review_fields,
    )

    yearly = Counter(
        str(row["publication_date"])[:4] for row in included
    )
    atomic_write_csv(
        output_dir / "yearly_counts.csv",
        [
            {"year": year, "count": yearly[year]}
            for year in sorted(yearly)
        ],
        ["year", "count"],
    )

    summary = {
        "method_version": METHOD_VERSION,
        "access_scope": "closed",
        "date_start_inclusive": args.start_date,
        "date_end_inclusive": args.end_date,
        "bibliographic_source": "OpenAlex API",
        "raw_jsonl": str(raw_path),
        "raw_state_present": state_path.exists(),
        "raw_download_completed": raw_completed,
        "raw_lines": raw_lines,
        "candidate_records_after_deduplication": len(records),
        "duplicate_records_removed": duplicate_records,
        "closed_access_confirmed": sum(row["closed_ok"] for row in records),
        "access_not_closed": len(access_not_closed),
        "mechanical_included_jcr_q1": len(included),
        "ambiguous_jcr_q1_for_review": len(ambiguous_q1),
        "ambiguous_scope_all_journals": len(ambiguous_all),
        "metadata_unresolved": len(metadata_unresolved),
        "metadata_unresolved_reason_counts": {
            "date_not_in_range_or_missing": sum(
                not row["date_ok"] for row in metadata_unresolved
            ),
            "not_article": sum(
                not row["type_ok"] for row in metadata_unresolved
            ),
            "access_not_confirmed_closed": sum(
                not row["closed_ok"] for row in metadata_unresolved
            ),
            "source_identifier_missing": sum(
                not row["source_identifier_ok"]
                for row in metadata_unresolved
            ),
        },
        "included_not_jcr_q1": len(included_not_q1),
        "excluded_scope": len(excluded),
        "deepseek_review_input_records": len(included) + len(ambiguous_q1),
        "ready_for_deepseek": True,
        "complete_census_requires_metadata_resolution": bool(
            metadata_unresolved
        ),
        "warning": (
            "This is a mechanical census, not the final included count. "
            "Review both Q1 queues with DeepSeek and merge the results."
        ),
    }
    atomic_write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    args = parse_args()
    try:
        run(args)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
