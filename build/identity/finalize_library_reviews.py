#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


def by_pair(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(row["real_entity_id"], row["library_entity_id"]): row for row in rows}


def parse_fallback(raw_path: Path, input_path: Path, candidate_rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], set[str], set[str]]:
    cid_map = candidate_map(input_path)
    row_map = by_pair(candidate_rows)
    possible = []
    impossible = []
    failed = []
    possible_re = set()
    reviewed_re = set()
    for response in read_jsonl(raw_path):
        request_id = response.get("request_id", "")
        re_id = request_id.rsplit("_", 1)[-1]
        if not response.get("ok"):
            failed.append({"real_entity_id": re_id, "request_id": request_id, "error": response.get("error", "retry_exhausted")})
            continue
        reviewed_re.add(re_id)
        parsed = response.get("parsed") or {}
        for key_name, target, decision in (("possible", possible, "possible"), ("impossible", impossible, "impossible")):
            for item in parsed.get(key_name, []):
                cid = item.get("candidate_id", "")
                candidate = cid_map.get((re_id, cid), {})
                library_id = candidate.get("library_entity_id", "")
                row = dict(row_map.get((re_id, library_id), {"real_entity_id": re_id, "library_entity_id": library_id}))
                row["ds_decision"] = decision
                row["ds_confidence"] = item.get("confidence", "")
                row["ds_reason"] = item.get("reason", "")
                target.append(row)
                if decision == "possible":
                    possible_re.add(re_id)
    return possible, impossible, failed, possible_re, reviewed_re


def process_label(label: str, work_dir: Path) -> dict:
    label_dir = work_dir / label
    precise = prep.read_tsv(label_dir / "final_precise_mapping.tsv")
    guess = prep.read_tsv(label_dir / "guess_reviewed_accepted_mapping.tsv") if (label_dir / "guess_reviewed_accepted_mapping.tsv").exists() else []
    fallback_candidates = prep.read_tsv(label_dir / "fallback_candidates_after_guess_review.tsv")
    raw_path = label_dir / "fallback_review_raw_responses.jsonl"
    input_path = label_dir / "fallback_review_input_after_guess.jsonl"
    possible, impossible, failed, possible_re, reviewed_re = parse_fallback(raw_path, input_path, fallback_candidates)
    fallback_re = {row["real_entity_id"] for row in fallback_candidates}
    failed_re = {row["real_entity_id"] for row in failed}
    no_possible_re = sorted(fallback_re - possible_re)

    fields = list(fallback_candidates[0].keys()) if fallback_candidates else ["real_entity_id", "library_entity_id", "match_evidence"]
    for extra in ("ds_decision", "ds_confidence", "ds_reason"):
        if extra not in fields:
            fields.append(extra)
    prep.write_tsv(label_dir / "fallback_reviewed_possible_mapping.tsv", possible, fields)
    prep.write_tsv(label_dir / "fallback_reviewed_impossible_mapping.tsv", impossible, fields)
    prep.write_tsv(label_dir / "fallback_failed_review.tsv", failed, ["real_entity_id", "request_id", "error"])
    prep.write_tsv(label_dir / "fallback_no_possible_candidate.tsv", [{"real_entity_id": re_id} for re_id in no_possible_re], ["real_entity_id"])
    prep.write_tsv(label_dir / "final_guess_mapping.tsv", guess, list(guess[0].keys()) if guess else ["real_entity_id", "library_entity_id"])
    prep.write_tsv(label_dir / "final_fallback_mapping.tsv", possible, fields)
    return {
        "label": label,
        "final_precise_re_count": len({row["real_entity_id"] for row in precise}),
        "final_precise_row_count": len(precise),
        "final_guess_re_count": len({row["real_entity_id"] for row in guess}),
        "final_guess_row_count": len(guess),
        "fallback_review_candidate_re_count": len(fallback_re),
        "fallback_reviewed_re_count": len(reviewed_re),
        "fallback_possible_re_count": len(possible_re),
        "fallback_possible_row_count": len(possible),
        "fallback_impossible_row_count": len(impossible),
        "fallback_failed_re_count": len(failed_re),
        "fallback_no_possible_re_count": len(no_possible_re),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK))
    args = parser.parse_args()
    work_dir = Path(args.work_dir)
    summary = {
        "created_at": now_utc(),
        "stage": "finalize_three_stage_review",
        "gene": process_label("gene", work_dir),
        "protein": process_label("protein", work_dir),
    }
    (work_dir / "final_mapping_review_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
