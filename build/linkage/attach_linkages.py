#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
KG = ROOT / "KG"
WORK = ROOT / "runs/linkages"
RUN = WORK / "attachments"

LINKAGE_INDEX = KG / "Linkage/linkage_index.jsonl"
ARTICLE_INDEX = KG / "Article/article_index.jsonl"
POINT_INDEX = KG / "Point/point_index.jsonl"
ENTITY_INDEX = KG / "Entity/entity_index.jsonl"


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def write_json(path: Path, record: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            yield json.loads(line)


def append_state(state_path: Path, payload: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def compact_summary(record: dict[str, Any]) -> dict[str, str]:
    return {
        "linkage_id": record["relation_id"],
        "active_entity_id": record["active_entity_id"],
        "active_entity_name": record.get("active_entity_name") or "",
        "passive_entity_id": record["passive_entity_id"],
        "passive_entity_name": record.get("passive_entity_name") or "",
        "biological_polarity": record["biological_polarity"],
    }


def connect_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def build_sqlite_index(db_path: Path, force: bool, state_path: Path) -> None:
    if db_path.exists() and not force:
        return
    if db_path.exists():
        db_path.unlink()
    conn = connect_db(db_path)
    cur = conn.cursor()
    cur.execute("CREATE TABLE linkage(relation_id TEXT PRIMARY KEY, item TEXT NOT NULL)")
    cur.execute("CREATE TABLE article_map(article_id TEXT NOT NULL, relation_id TEXT NOT NULL)")
    cur.execute("CREATE TABLE point_map(point_id TEXT NOT NULL, relation_id TEXT NOT NULL)")
    cur.execute("CREATE TABLE entity_map(entity_id TEXT NOT NULL, direction TEXT NOT NULL, relation_id TEXT NOT NULL)")
    linkage_batch = []
    article_batch = []
    point_batch = []
    entity_batch = []
    relation_count = 0
    article_rows = 0
    point_rows = 0
    entity_rows = 0
    started = time.time()
    for record in iter_jsonl(LINKAGE_INDEX):
        relation_count += 1
        relation_id = record["relation_id"]
        summary = compact_summary(record)
        linkage_batch.append((relation_id, json.dumps(summary, ensure_ascii=False, separators=(",", ":"))))
        for article_id in record.get("article_ids") or []:
            article_batch.append((article_id, relation_id))
            article_rows += 1
        seen_points = set()
        for item in record.get("relation_items") or []:
            point_id = item.get("point_id")
            if point_id and point_id not in seen_points:
                point_batch.append((point_id, relation_id))
                seen_points.add(point_id)
                point_rows += 1
        active_entity_id = record.get("active_entity_id")
        passive_entity_id = record.get("passive_entity_id")
        if active_entity_id:
            entity_batch.append((active_entity_id, "downstream", relation_id))
            entity_rows += 1
        if passive_entity_id:
            entity_batch.append((passive_entity_id, "upstream", relation_id))
            entity_rows += 1
        if relation_count % 50000 == 0:
            cur.executemany("INSERT INTO linkage VALUES (?,?)", linkage_batch)
            cur.executemany("INSERT INTO article_map VALUES (?,?)", article_batch)
            cur.executemany("INSERT INTO point_map VALUES (?,?)", point_batch)
            cur.executemany("INSERT INTO entity_map VALUES (?,?,?)", entity_batch)
            conn.commit()
            linkage_batch.clear()
            article_batch.clear()
            point_batch.clear()
            entity_batch.clear()
            append_state(
                state_path,
                {
                    "stage": "build_sqlite_index",
                    "status": "running",
                    "created_at": now_utc(),
                    "relation_count": relation_count,
                    "article_map_rows": article_rows,
                    "point_map_rows": point_rows,
                    "entity_map_rows": entity_rows,
                    "elapsed_seconds": round(time.time() - started, 2),
                },
            )
    if linkage_batch:
        cur.executemany("INSERT INTO linkage VALUES (?,?)", linkage_batch)
        cur.executemany("INSERT INTO article_map VALUES (?,?)", article_batch)
        cur.executemany("INSERT INTO point_map VALUES (?,?)", point_batch)
        cur.executemany("INSERT INTO entity_map VALUES (?,?,?)", entity_batch)
        conn.commit()
    cur.execute("CREATE INDEX article_map_id_idx ON article_map(article_id, relation_id)")
    cur.execute("CREATE INDEX point_map_id_idx ON point_map(point_id, relation_id)")
    cur.execute("CREATE INDEX entity_map_id_idx ON entity_map(entity_id, direction, relation_id)")
    conn.commit()
    conn.close()
    append_state(
        state_path,
        {
            "stage": "build_sqlite_index",
            "status": "complete",
            "created_at": now_utc(),
            "relation_count": relation_count,
            "article_map_rows": article_rows,
            "point_map_rows": point_rows,
            "entity_map_rows": entity_rows,
            "elapsed_seconds": round(time.time() - started, 2),
        },
    )


def fetch_linkages(conn: sqlite3.Connection, table: str, id_field: str, object_id: str, direction: str | None = None) -> list[dict[str, str]]:
    if table == "entity_map":
        rows = conn.execute(
            """
            SELECT l.item
            FROM entity_map m
            JOIN linkage l ON l.relation_id = m.relation_id
            WHERE m.entity_id = ? AND m.direction = ?
            ORDER BY m.relation_id
            """,
            (object_id, direction),
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT l.item
            FROM {table} m
            JOIN linkage l ON l.relation_id = m.relation_id
            WHERE m.{id_field} = ?
            ORDER BY m.relation_id
            """,
            (object_id,),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]


def backfill_articles(conn: sqlite3.Connection, state_path: Path) -> dict[str, Any]:
    started = time.time()
    count = 0
    linkages_total = 0
    with ARTICLE_INDEX.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            article_id = row["article_id"]
            linkages = fetch_linkages(conn, "article_map", "article_id", article_id)
            relations_path = KG / "Article" / row["relations_path"]
            record = read_json(relations_path)
            record["linkages"] = linkages
            write_json(relations_path, record)
            count += 1
            linkages_total += len(linkages)
            if count % 1000 == 0:
                append_state(
                    state_path,
                    {
                        "stage": "backfill_articles",
                        "status": "running",
                        "created_at": now_utc(),
                        "articles_done": count,
                        "linkages_total": linkages_total,
                        "elapsed_seconds": round(time.time() - started, 2),
                    },
                )
    summary = {
        "stage": "backfill_articles",
        "status": "complete",
        "articles_done": count,
        "linkages_total": linkages_total,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    append_state(state_path, summary)
    return summary


def backfill_points(conn: sqlite3.Connection, state_path: Path) -> dict[str, Any]:
    started = time.time()
    count = 0
    linkages_total = 0
    with POINT_INDEX.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            point_id = row["point_id"]
            linkages = fetch_linkages(conn, "point_map", "point_id", point_id)
            point_path = KG / "Point" / row["point_path"]
            record = read_json(point_path)
            record["linkages"] = linkages
            write_json(point_path, record)
            count += 1
            linkages_total += len(linkages)
            if count % 10000 == 0:
                append_state(
                    state_path,
                    {
                        "stage": "backfill_points",
                        "status": "running",
                        "created_at": now_utc(),
                        "points_done": count,
                        "linkages_total": linkages_total,
                        "elapsed_seconds": round(time.time() - started, 2),
                    },
                )
    summary = {
        "stage": "backfill_points",
        "status": "complete",
        "points_done": count,
        "linkages_total": linkages_total,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    append_state(state_path, summary)
    return summary


def backfill_entities(conn: sqlite3.Connection, state_path: Path) -> dict[str, Any]:
    started = time.time()
    count = 0
    upstream_total = 0
    downstream_total = 0
    tmp_index = ENTITY_INDEX.with_suffix(".jsonl.tmp")
    with ENTITY_INDEX.open("r", encoding="utf-8", errors="replace") as inp, tmp_index.open("w", encoding="utf-8") as out:
        for line in inp:
            if not line.strip():
                continue
            row = json.loads(line)
            entity_id = row["entity_id"]
            upstream = fetch_linkages(conn, "entity_map", "entity_id", entity_id, "upstream")
            downstream = fetch_linkages(conn, "entity_map", "entity_id", entity_id, "downstream")
            row["upstream_linkages"] = upstream
            row["downstream_linkages"] = downstream
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            entity_path = KG / "Entity" / entity_id / "entity.json"
            if entity_path.exists():
                record = read_json(entity_path)
                record["upstream_linkages"] = upstream
                record["downstream_linkages"] = downstream
                write_json(entity_path, record)
            count += 1
            upstream_total += len(upstream)
            downstream_total += len(downstream)
            if count % 10000 == 0:
                append_state(
                    state_path,
                    {
                        "stage": "backfill_entities",
                        "status": "running",
                        "created_at": now_utc(),
                        "entities_done": count,
                        "upstream_linkages_total": upstream_total,
                        "downstream_linkages_total": downstream_total,
                        "elapsed_seconds": round(time.time() - started, 2),
                    },
                )
    os.replace(tmp_index, ENTITY_INDEX)
    summary = {
        "stage": "backfill_entities",
        "status": "complete",
        "entities_done": count,
        "upstream_linkages_total": upstream_total,
        "downstream_linkages_total": downstream_total,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    append_state(state_path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-rebuild-index", action="store_true")
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--skip-articles", action="store_true")
    parser.add_argument("--skip-points", action="store_true")
    parser.add_argument("--skip-entities", action="store_true")
    args = parser.parse_args()

    RUN.mkdir(parents=True, exist_ok=True)
    state_path = RUN / "backfill_state.json"
    summary_path = RUN / "backfill_summary.json"
    db_path = RUN / "linkage_backfill.sqlite"
    started = time.time()

    if not args.skip_index:
        build_sqlite_index(db_path, args.force_rebuild_index, state_path)
    if not db_path.exists():
        raise SystemExit(f"Missing SQLite index: {db_path}")

    conn = connect_db(db_path)
    summaries: list[dict[str, Any]] = []
    if not args.skip_articles:
        summaries.append(backfill_articles(conn, state_path))
    if not args.skip_points:
        summaries.append(backfill_points(conn, state_path))
    if not args.skip_entities:
        summaries.append(backfill_entities(conn, state_path))
    conn.close()

    final = {
        "created_at": now_utc(),
        "status": "complete",
        "elapsed_seconds": round(time.time() - started, 2),
        "sqlite_index": str(db_path),
        "stages": summaries,
        "fields": {
            "article_relations": "linkages",
            "point_file": "linkages",
            "entity_file_and_index": ["upstream_linkages", "downstream_linkages"],
        },
    }
    summary_path.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(final, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
