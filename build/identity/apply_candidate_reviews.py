#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import prepare_library_reviews as prep  # noqa: E402


DEFAULT_WORK = ROOT / "paper_database/entities/_work/library_review"


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def candidate_map(input_path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    for payload in read_jsonl(input_path):
        re_id = payload["real_entity"]["real_entity_id"]
        for candidate in payload["candidates"]:
            out[(re_id, candidate["candidate_id"])] = candidate
    return out


def by_re_library(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["real_entity_id"], row["library_entity_id"]): row for row in rows}


def parse_guess(raw_path: Path, input_path: Path, candidate_rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], set[str], set[str]]:
    cid_map = candidate_map(input_path)
    row_map = by_re_library(candidate_rows)
    accepted = []
    rejected = []
    failed = []
    accepted_re = set()
    reviewed_re = set()
    for response in read_jsonl(raw_path):
        request_id = response.get("request_id", "")
        re_id = request_id.rsplit("_", 1)[-1]
        if not response.get("ok"):
            failed.append({"real_entity_id": re_id, "request_id": request_id, "error": response.get("error", "retry_exhausted")})
            continue
        reviewed_re.add(re_id)
        parsed = response.get("parsed") or {}
        for item in parsed.get("accepted", []):
            cid = item.get("candidate_id", "")
            candidate = cid_map.get((re_id, cid), {})
            library_id = candidate.get("library_entity_id", "")
            row = dict(row_map.get((re_id, library_id), {"real_entity_id": re_id, "library_entity_id": library_id}))
            row["ds_decision"] = "accepted"
            row["ds_confidence"] = item.get("confidence", "")
            row["ds_reason"] = item.get("reason", "")
            accepted.append(row)
            accepted_re.add(re_id)
        for item in parsed.get("rejected", []):
            cid = item.get("candidate_id", "")
            candidate = cid_map.get((re_id, cid), {})
            library_id = candidate.get("library_entity_id", "")
            row = dict(row_map.get((re_id, library_id), {"real_entity_id": re_id, "library_entity_id": library_id}))
            row["ds_decision"] = "rejected"
            row["ds_reason"] = item.get("reason", "")
            rejected.append(row)
    return accepted, rejected, failed, accepted_re, reviewed_re


def process_label(label: str, work_dir: Path) -> dict:
    label_dir = work_dir / label
    guess_rows = prep.read_tsv(label_dir / "guess_candidates_for_ds.tsv")
    fallback_rows = prep.read_tsv(label_dir / "fallback_candidates_for_ds.tsv")
    raw_path = label_dir / "guess_review_raw_responses.jsonl"
    input_path = label_dir / "guess_review_input.jsonl"
    accepted, rejected, failed, accepted_re, reviewed_re = parse_guess(raw_path, input_path, guess_rows)
    failed_re = {row["real_entity_id"] for row in failed}
    guess_re = {row["real_entity_id"] for row in guess_rows}
    no_accept_re = guess_re - accepted_re

    adjusted = []
    for row in fallback_rows:
        if row["real_entity_id"] not in accepted_re:
            adjusted.append(row)
    existing_pairs = {(row["real_entity_id"], row["library_entity_id"]) for row in adjusted}
    for row in guess_rows:
        if row["real_entity_id"] in no_accept_re:
            key = (row["real_entity_id"], row["library_entity_id"])
            if key in existing_pairs:
                continue
            downgraded = dict(row)
            downgraded["source_layer"] = f"fallback_from_{row.get('source_layer', 'guess')}"
            downgraded["confidence_level"] = "very_low"
            downgraded["confidence_score"] = ""
            adjusted.append(downgraded)
            existing_pairs.add(key)
    adjusted = prep.merge_candidates(adjusted)

    fields = list(guess_rows[0].keys()) if guess_rows else ["real_entity_id", "library_entity_id", "match_evidence"]
    for extra in ("ds_decision", "ds_confidence", "ds_reason"):
        if extra not in fields:
            fields.append(extra)
    prep.write_tsv(label_dir / "guess_reviewed_accepted_mapping.tsv", accepted, fields)
    prep.write_tsv(label_dir / "guess_reviewed_rejected_mapping.tsv", rejected, fields)
    prep.write_tsv(label_dir / "guess_failed_to_fallback.tsv", failed, ["real_entity_id", "request_id", "error"])
    with (label_dir / "fallback_candidates_for_ds.tsv").open(encoding="utf-8", newline="") as stream:
        fallback_fields = csv.DictReader(stream, delimiter="\t").fieldnames
    prep.write_tsv(label_dir / "fallback_candidates_after_guess_review.tsv", adjusted,
                   list(adjusted[0]) if adjusted else fallback_fields)

    re_info = prep.load_re_info()
    library_info = prep.load_library(label)
    fallback_request_count = prep.build_ds_input(
        label_dir / "fallback_review_input_after_guess.jsonl",
        label,
        adjusted,
        re_info,
        library_info,
        "fallback_possibility_review",
    )
    return {
        "label": label,
        "guess_re_count": len(guess_re),
        "guess_reviewed_re_count": len(reviewed_re),
        "guess_accepted_re_count": len(accepted_re),
        "guess_accepted_row_count": len(accepted),
        "guess_rejected_row_count": len(rejected),
        "guess_failed_re_count": len(failed_re),
        "guess_no_accepted_re_count": len(no_accept_re),
        "fallback_rows_before": len(fallback_rows),
        "fallback_rows_after_guess_review": len(adjusted),
        "fallback_request_count_after_guess_review": fallback_request_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK))
    args = parser.parse_args()
    work_dir = Path(args.work_dir)
    summary = {
        "created_at": now_utc(),
        "stage": "apply_candidate_reviews",
        "gene": process_label("gene", work_dir),
        "protein": process_label("protein", work_dir),
    }
    (work_dir / "stage2_guess_review_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
