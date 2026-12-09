#!/usr/bin/env python3
"""Consolidate DeepSeek mapping results, preferring successful retries."""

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
    parser.add_argument("--base", type=Path)
    parser.add_argument("--retry", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def is_success(row: dict[str, Any]) -> bool:
    return row.get("decision") in {"mapped", "unmapped"} and not row.get("issues")


def main() -> int:
    args = parse_args()
    run_root = args.run_root.resolve()
    base = args.base or (run_root / "deepseek_mapping_results.jsonl")
    retry = args.retry or (run_root / "deepseek_mapping_results_retry.jsonl")
    output = args.output or (run_root / "deepseek_mapping_results_consolidated.jsonl")
    rows: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for path in [base, retry]:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                reference_id = str(row.get("reference_id") or "")
                if not reference_id:
                    continue
                if reference_id not in rows:
                    rows[reference_id] = row
                    order.append(reference_id)
                    continue
                if is_success(row) or not is_success(rows[reference_id]):
                    rows[reference_id] = row
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"mapped": 0, "unmapped": 0, "error": 0, "issue_rows": 0}
    with output.open("w", encoding="utf-8") as handle:
        for reference_id in order:
            row = rows[reference_id]
            decision = row.get("decision")
            if decision in counts:
                counts[decision] += 1
            counts["issue_rows"] += bool(row.get("issues"))
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = {
        "base": str(base),
        "retry": str(retry),
        "output": str(output),
        "reference_count": len(order),
        **counts,
        "error_rate": round(counts["error"] / max(len(order), 1), 6),
    }
    (run_root / "deepseek_consolidated_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True))
    return 2 if counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
