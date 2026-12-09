#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_DIR = ROOT / "paper_database/entities/_work/library_name_matches"

csv.field_size_limit(sys.maxsize)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def collapse_file(input_path: Path, output_path: Path) -> dict:
    evidence_by_pair: dict[tuple[str, str], list[str]] = defaultdict(list)
    seen_by_pair: dict[tuple[str, str], set[str]] = defaultdict(set)
    input_rows = 0
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            input_rows += 1
            key = (row["real_entity_id"], row["library_entity_id"])
            evidence = row["match_evidence"]
            if evidence not in seen_by_pair[key]:
                seen_by_pair[key].add(evidence)
                evidence_by_pair[key].append(evidence)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["real_entity_id", "library_entity_id", "match_evidence"], delimiter="\t")
        writer.writeheader()
        for (real_entity_id, library_entity_id), evidences in sorted(evidence_by_pair.items()):
            writer.writerow(
                {
                    "real_entity_id": real_entity_id,
                    "library_entity_id": library_entity_id,
                    "match_evidence": " | ".join(evidences),
                }
            )
    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "input_row_count": input_rows,
        "collapsed_row_count": len(evidence_by_pair),
        "matched_re_entity_count": len({key[0] for key in evidence_by_pair}),
        "matched_library_entity_count": len({key[1] for key in evidence_by_pair}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default=str(DEFAULT_DIR))
    args = parser.parse_args()
    work_dir = Path(args.work_dir)
    specs = [
        "re_gene_library_precise_mapping.tsv",
        "re_protein_library_precise_mapping.tsv",
        "re_gene_library_fuzzy_candidates.tsv",
        "re_protein_library_fuzzy_candidates.tsv",
    ]
    summary = {"created_at": now_utc(), "files": []}
    for name in specs:
        input_path = work_dir / name
        output_path = work_dir / name.replace(".tsv", "_collapsed.tsv")
        summary["files"].append(collapse_file(input_path, output_path))
    (work_dir / "collapsed_mapping_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
