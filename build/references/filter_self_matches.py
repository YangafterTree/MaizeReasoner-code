#!/usr/bin/env python3
"""Suppress self-mappings before dispatch."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_RUN_ROOT = (
    PROJECT_ROOT / "runs/reference_mapping"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_root = args.run_root.resolve()
    source = args.input or (run_root / "deepseek_mapping_results_final.jsonl")
    output = args.output or (run_root / "deepseek_mapping_results_final_no_self.jsonl")
    audit = args.audit or (run_root / "self_mappings_suppressed.jsonl")
    counts = {"rows": 0, "mapped": 0, "unmapped": 0, "suppressed_self_mappings": 0}
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8-sig") as input_handle, output.open(
        "w", encoding="utf-8"
    ) as output_handle, audit.open("w", encoding="utf-8") as audit_handle:
        for line in input_handle:
            if not line.strip():
                continue
            row = json.loads(line)
            counts["rows"] += 1
            if (
                row.get("decision") == "mapped"
                and row.get("citing_paper_id")
                and row.get("citing_paper_id") == row.get("mapped_paper_id")
            ):
                audit_handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                row = dict(row)
                row["decision"] = "unmapped"
                row["mapped_paper_id"] = ""
                row["confidence"] = "high"
                row["reason"] = (
                    "Suppressed before dispatch because the candidate paper is the citing "
                    "paper itself; self-reference mappings are treated as reference parsing noise."
                )
                row["issues"] = []
                row["self_mapping_suppressed"] = True
                counts["suppressed_self_mappings"] += 1
            if row.get("decision") == "mapped":
                counts["mapped"] += 1
            elif row.get("decision") == "unmapped":
                counts["unmapped"] += 1
            output_handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "input": str(source),
        "output": str(output),
        "audit": str(audit),
        **counts,
    }
    (run_root / "self_mapping_filter_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
