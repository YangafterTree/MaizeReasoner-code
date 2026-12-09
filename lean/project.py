"""Project native KG records into a new source-bound MaizeLean package."""
import argparse
import json
from pathlib import Path
import sys

from grounding.domain import Fault, digest
from grounding.sources import import_kg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kg-root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=100, help="Maximum number of relation items (1 to 1000)")
    parser.add_argument("--output", type=Path, required=True, help="New package file")
    args = parser.parse_args()
    try:
        package = import_kg(args.kg_root, args.limit)
        data = (json.dumps(package, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
        with args.output.open("xb") as handle:
            handle.write(data)
        print(json.dumps({"package_sha256": digest(package), "records": len(package["facts"])}))
        return 0
    except Fault as exc:
        print(json.dumps(exc.as_dict()), file=sys.stderr)
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
        print(str(exc), file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
