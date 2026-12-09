"""Combine included screening records and accepted scope reviews by article key."""
import argparse
from pathlib import Path
from catalog import atomic_write_csv, get_key, read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--included", action="append", type=Path,
                        help="Included screening or review CSV. Repeat for each selected source.")
    parser.add_argument("--output", type=Path, default=Path("inputs/admitted.csv"))
    args = parser.parse_args()
    sources = args.included or [Path("literature/screening/included_oa_jcr_q1.csv"),
                                Path("literature/screening/review/llm_included.csv")]
    combined = {}
    for source in sources:
        for row in read_csv(source):
            key = get_key(row)
            if not key:
                raise ValueError(f"Missing article identity in {source}")
            if key not in combined:
                combined[key] = row.copy()
            else:
                combined[key].update({k: v for k, v in row.items() if v})
    if not combined:
        raise ValueError("No included articles")
    rows = list(combined.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    atomic_write_csv(args.output, rows, fields)


if __name__ == "__main__":
    main()
