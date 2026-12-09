"""Build a SQLite identifier and text index from the native KG layer indexes."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile

LAYERS = {
    "article": ("Article/article_index.jsonl", "article_id"),
    "point": ("Point/point_index.jsonl", "point_id"),
    "entity": ("Entity/entity_index.jsonl", "entity_id"),
    "linkage": ("Linkage/linkage_index.jsonl", "relation_id"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kg", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", nargs="+", choices=LAYERS, default=list(LAYERS))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "index.sqlite"
        with closing(sqlite3.connect(staging)) as db, db:
            db.execute("CREATE TABLE records (id TEXT PRIMARY KEY, layer TEXT NOT NULL, label TEXT NOT NULL, source TEXT NOT NULL)")
            db.execute("CREATE VIRTUAL TABLE search USING fts5(id UNINDEXED, label)")
            for layer in args.layers:
                relative, field = LAYERS[layer]
                root = args.kg.resolve()
                with (root / relative).open(encoding="utf-8-sig") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        record_id = row[field]
                        if layer == "article":
                            path = (root / "Article" / row["meta_path"]).resolve()
                            path.relative_to(root / "Article")
                            meta = json.loads(path.read_text(encoding="utf-8"))
                            words = [meta.get("title"), meta.get("doi")]
                        elif layer == "entity":
                            words = [row["entity_name"], *row.get("aliases", [])]
                        elif layer == "point":
                            words = [row["point_brief"]]
                        else:
                            words = [row["active_entity_name"], row["biological_polarity"], row["passive_entity_name"]]
                        label = " ".join(x for x in words if x)
                        db.execute("INSERT INTO records VALUES (?,?,?,?)", (record_id, layer, label, relative))
                        db.execute("INSERT INTO search VALUES (?,?)", (record_id, label))
            count = db.execute("SELECT count(*) FROM records").fetchone()[0]
        os.replace(staging, args.output)
    print(f"Indexed {count} records in {args.output}")


if __name__ == "__main__":
    main()
