#!/usr/bin/env python3
"""Build batched DeepSeek inputs for reference mapping."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_RUN_ROOT = (
    PROJECT_ROOT / "runs/reference_mapping"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--candidate-pool", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument("--max-citation-chars", type=int, default=600)
    return parser.parse_args()


def trim_record(row: dict[str, Any], max_candidates: int, max_citation_chars: int) -> dict[str, Any]:
    candidates = row.get("candidates") or []
    return {
        "citing_paper_id": row["citing_paper_id"],
        "reference_id": row["reference_id"],
        "reference_title": row["reference_title"],
        "raw_citation_statement": str(row.get("raw_citation_statement") or "")[
            :max_citation_chars
        ],
        "retrieval_category": row.get("retrieval_category", ""),
        "best_score": row.get("best_score", candidates[0].get("score") if candidates else 0),
        "candidates": [
            {
                "rank": candidate["rank"],
                "score": candidate["score"],
                "paper_id": candidate["paper_id"],
                "title": candidate["title"],
                "publication_year": candidate.get("publication_year", ""),
                "doi": candidate.get("doi", ""),
                "journal": candidate.get("journal", ""),
                "exact_title_match": candidate.get("exact_title_match", False),
            }
            for candidate in candidates[:max_candidates]
        ],
    }


def main() -> int:
    args = parse_args()
    run_root = args.run_root.resolve()
    candidate_pool = args.candidate_pool or (run_root / "qwen_candidate_pool.jsonl")
    output = args.output or (run_root / "deepseek_batches.jsonl")
    rows = [
        trim_record(json.loads(line), args.max_candidates, args.max_citation_chars)
        for line in candidate_pool.open("r", encoding="utf-8-sig")
        if line.strip()
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    batch_count = 0
    with output.open("w", encoding="utf-8") as handle:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            batch_count += 1
            handle.write(
                json.dumps(
                    {
                        "batch_id": f"B{batch_count:08d}",
                        "references": batch,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    summary = {
        "candidate_pool": str(candidate_pool),
        "output": str(output),
        "candidate_reference_count": len(rows),
        "batch_count": batch_count,
        "batch_size": args.batch_size,
        "max_candidates": args.max_candidates,
        "max_citation_chars": args.max_citation_chars,
    }
    (run_root / "deepseek_batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
