#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
KG_DIR = ROOT / "KG"
POINT_DIR = KG_DIR / "Point"
ARTICLE_DIR = KG_DIR / "Article"
ENTITY_INDEX = KG_DIR / "Entity/entity_index.jsonl"
POINT_INDEX = POINT_DIR / "point_index.jsonl"
ARTICLE_INDEX = ARTICLE_DIR / "article_index.jsonl"
AUDIT_DIR = ROOT / "KG_audit"
STAGE_DIR = ROOT / "runs/entity_attachment"

POINT_ENTITY_AUDIT = AUDIT_DIR / "point_entity_mapping.tsv"
ARTICLE_ENTITY_AUDIT = AUDIT_DIR / "article_entity_mapping.tsv"
ARTICLE_POINT_ENTITY_AUDIT = AUDIT_DIR / "article_point_entity_mapping.tsv"
SUMMARY_OUT = STAGE_DIR / "point_article_entity_backfill_summary.json"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def load_point_to_article() -> dict[str, str]:
    out: dict[str, str] = {}
    with POINT_INDEX.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            out[row["point_id"]] = row["article_id"]
    return out


def load_article_ids() -> list[str]:
    ids: list[str] = []
    with ARTICLE_INDEX.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            ids.append(json.loads(line)["article_id"])
    return ids


def unique_sorted(values: list[str]) -> list[str]:
    return sorted(set(values))


def ordered_entity_items(entity_ids: list[str], entity_names: dict[str, str]) -> list[dict[str, str]]:
    return [{"entity_id": entity_id, "entity_name": entity_names.get(entity_id, "")} for entity_id in sorted(entity_ids)]


def main() -> None:
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    point_to_article = load_point_to_article()
    article_ids = load_article_ids()

    entity_names: dict[str, str] = {}
    point_to_entities: dict[str, list[str]] = defaultdict(list)
    article_to_entities: dict[str, list[str]] = defaultdict(list)
    article_entity_to_points: dict[tuple[str, str], list[str]] = defaultdict(list)
    stats: Counter[str] = Counter()

    with ENTITY_INDEX.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            entity_id = record["entity_id"]
            entity_names[entity_id] = record.get("entity_name", "")
            point_ids = as_list(record.get("point_ids"))
            article_ids_from_entity = as_list(record.get("article_ids"))

            for point_id in point_ids:
                point_to_entities[point_id].append(entity_id)
                article_id = point_to_article.get(point_id)
                if article_id:
                    article_to_entities[article_id].append(entity_id)
                    article_entity_to_points[(article_id, entity_id)].append(point_id)

            for article_id in article_ids_from_entity:
                article_to_entities[article_id].append(entity_id)

            stats["entities_seen"] += 1
            if point_ids:
                stats["entities_with_points"] += 1
            if article_ids_from_entity:
                stats["entities_with_articles"] += 1

    with POINT_ENTITY_AUDIT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["point_id", "entity_id"])
        writer.writeheader()
        for point_id in sorted(point_to_entities):
            for entity_id in sorted(set(point_to_entities[point_id])):
                writer.writerow({"point_id": point_id, "entity_id": entity_id})

    with ARTICLE_ENTITY_AUDIT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["article_id", "entity_id"])
        writer.writeheader()
        for article_id in sorted(article_to_entities):
            for entity_id in sorted(set(article_to_entities[article_id])):
                writer.writerow({"article_id": article_id, "entity_id": entity_id})

    with ARTICLE_POINT_ENTITY_AUDIT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["article_id", "point_id", "entity_id"])
        writer.writeheader()
        for (article_id, entity_id), point_ids in sorted(article_entity_to_points.items()):
            for point_id in sorted(set(point_ids)):
                writer.writerow({"article_id": article_id, "point_id": point_id, "entity_id": entity_id})

    point_files_written = 0
    points_with_entities = 0
    total_point_entity_links = 0
    for point_id in sorted(point_to_article):
        point_path = POINT_DIR / point_id / "point.json"
        if not point_path.exists():
            stats["missing_point_files"] += 1
            continue
        record = read_json(point_path)
        entity_ids = sorted(set(point_to_entities.get(point_id, [])))
        record["entities"] = ordered_entity_items(entity_ids, entity_names)
        write_json(point_path, record)
        point_files_written += 1
        if entity_ids:
            points_with_entities += 1
            total_point_entity_links += len(entity_ids)
        if point_files_written % 25000 == 0:
            progress = {
                "status": "running",
                "point_files_written": point_files_written,
                "points_with_entities": points_with_entities,
                "total_point_entity_links": total_point_entity_links,
            }
            SUMMARY_OUT.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    article_files_written = 0
    articles_with_entities = 0
    total_article_entity_links = 0
    total_article_point_entity_links = 0
    for article_id in sorted(article_ids):
        relations_path = ARTICLE_DIR / article_id / "relations.json"
        if not relations_path.exists():
            stats["missing_article_relation_files"] += 1
            continue
        record = read_json(relations_path)
        entity_ids = sorted(set(article_to_entities.get(article_id, [])))
        entities: list[dict[str, Any]] = []
        for entity_id in entity_ids:
            point_ids = unique_sorted(article_entity_to_points.get((article_id, entity_id), []))
            entities.append(
                {
                    "entity_id": entity_id,
                    "entity_name": entity_names.get(entity_id, ""),
                    "point_ids": point_ids,
                }
            )
            total_article_point_entity_links += len(point_ids)
        record["entities"] = entities
        write_json(relations_path, record)
        article_files_written += 1
        if entity_ids:
            articles_with_entities += 1
            total_article_entity_links += len(entity_ids)

    summary = {
        "status": "complete",
        "entities_seen": stats["entities_seen"],
        "entities_with_points": stats["entities_with_points"],
        "entities_with_articles": stats["entities_with_articles"],
        "point_files_written": point_files_written,
        "points_with_entities": points_with_entities,
        "total_point_entity_links": total_point_entity_links,
        "article_files_written": article_files_written,
        "articles_with_entities": articles_with_entities,
        "total_article_entity_links": total_article_entity_links,
        "total_article_point_entity_links": total_article_point_entity_links,
        "missing_point_files": stats["missing_point_files"],
        "missing_article_relation_files": stats["missing_article_relation_files"],
        "audit_files": {
            "point_entity_mapping": str(POINT_ENTITY_AUDIT),
            "article_entity_mapping": str(ARTICLE_ENTITY_AUDIT),
            "article_point_entity_mapping": str(ARTICLE_POINT_ENTITY_AUDIT),
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
