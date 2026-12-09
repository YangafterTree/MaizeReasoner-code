#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB = ROOT / "paper_database"
PAPERS = DB / "papers"

KG_ENTITY = ROOT / "KG/Entity"
KG_AUDIT = ROOT / "KG_audit"
WORK_DIR = ROOT / "runs/entity_transfer"

def generated_input(variable, generated, previous):
    if os.environ.get(variable):
        return Path(os.environ[variable])
    path = DB / "entities/_work" / generated
    return path if path.is_file() else DB / "entities/mappings" / previous


ME_INDEX = Path(os.environ.get("MAIZE_ME_INDEX", DB / "entities/ME/entity_index.tsv"))
ME_TO_RE = Path(os.environ.get("MAIZE_ME_TO_RE", DB / "entities/ME/source_mappings/re_to_me_mapping.tsv"))
RE_BASE_INDEX = generated_input("MAIZE_RE_BASE_INDEX", "source_entities/entity_index.tsv", "source_entities.tsv")
DIRECT_RE_INDEX = generated_input("MAIZE_DIRECT_RE_INDEX", "content_types/direct_re_index_type_filled_non_problem.tsv", "direct_entities.tsv")
REPAIR_ME_INDEX = generated_input("MAIZE_REPAIR_ME_INDEX", "content_types/repair_me/split_me_entity_index.tsv", "split_entities.tsv")

ARTICLE_MAPPING = KG_AUDIT / "article_id_mapping.tsv"
POINT_MAPPING = KG_AUDIT / "point_id_mapping.tsv"

MANIFEST_PATH = KG_ENTITY / "manifest.json"
ENTITY_INDEX_PATH = KG_ENTITY / "entity_index.jsonl"
SUMMARY_PATH = WORK_DIR / "entity_transfer_summary.json"
PROGRESS_PATH = WORK_DIR / "entity_transfer_progress.json"

INDEX_FILES = {
    "manifest.json",
    "entity_index.jsonl",
}

LEGACY_ID_RE = re.compile(
    r"(?:A\d{12}(?:K\d{4}E\d{4}|P\d{4}E\d{4}|K\d{4}|P\d{4}|L\d{4}|E\d{4})?"
    r"|ME\d{8}|RE\d{8}|s\d{2}TE\d{8}|s\d{2}c\d{8})"
)
ENTITY_DIR_RE = re.compile(r"^E\d{8}$")


def set_csv_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_line(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def split_id_list(value: str | None) -> list[str]:
    if not value:
        return []
    text = value.strip()
    if not text or text.lower() == "none":
        return []
    out = []
    for part in re.split(r"[;|]", text):
        item = part.strip()
        if item and item.lower() != "none":
            out.append(item)
    return unique_preserve(out)


def split_aliases(value: str | None) -> list[str]:
    if not value:
        return []
    text = value.strip()
    if not text:
        return []
    if "|" in text:
        parts = text.split("|")
    else:
        parts = re.split(r";\s+", text)
    return unique_preserve(scrub_text(x.strip()) for x in parts if x.strip())


def split_library_ids(value: str | None) -> list[str]:
    ids = split_id_list(value)
    return ids if ids else ["none"]


def unique_preserve(items) -> list[str]:
    seen = set()
    out = []
    for item in items:
        if item is None:
            continue
        value = str(item).strip()
        if not value:
            continue
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def scrub_text(value: str | None) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", LEGACY_ID_RE.sub("", str(value))).strip()


def normalize_optional(value: str | None) -> str:
    text = scrub_text(value)
    if not text or text.lower() in {"no", "none", "null", "na", "n/a"}:
        return "none"
    return text


def sort_kg_ids(values: set[str] | list[str]) -> list[str]:
    return sorted(values)


def safe_clean_entity_dir() -> None:
    KG_ENTITY.mkdir(parents=True, exist_ok=True)
    for child in KG_ENTITY.iterdir():
        if child.is_dir() and ENTITY_DIR_RE.fullmatch(child.name):
            shutil.rmtree(child)
        elif child.is_file() and child.name in INDEX_FILES:
            child.unlink()


def open_tsv(path: Path):
    return path.open("r", encoding="utf-8", errors="replace", newline="")


def iter_tsv(path: Path):
    with open_tsv(path) as f:
        yield from csv.DictReader(f, delimiter="\t")


def load_article_map() -> dict[str, str]:
    source_to_article = {}
    for row in iter_tsv(ARTICLE_MAPPING):
        source_to_article[row["source_paper_id"]] = row["article_id"]
    return source_to_article


def load_point_map() -> dict[str, tuple[str, str]]:
    source_to_point = {}
    for row in iter_tsv(POINT_MAPPING):
        source_to_point[row["source_point_id"]] = (row["point_id"], row["article_id"])
    return source_to_point


def build_source_entity_context(
    source_to_article: dict[str, str],
    source_to_point: dict[str, tuple[str, str]],
    limit_papers: int | None = None,
) -> tuple[dict[str, tuple[list[str], list[str]]], dict[str, int]]:
    mapping = {}
    stats = defaultdict(int)
    paper_items = sorted(source_to_article.items(), key=lambda x: x[1])
    if limit_papers is not None:
        paper_items = paper_items[:limit_papers]
    total = len(paper_items)
    for idx, (source_paper_id, article_id) in enumerate(paper_items, start=1):
        records_path = PAPERS / source_paper_id / "entity_mapping/entity_records.jsonl"
        if not records_path.exists():
            stats["missing_entity_records_files"] += 1
            continue
        with records_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    stats["bad_entity_record_json_lines"] += 1
                    continue
                source_entity_id = record.get("new_entity_id", "")
                if not source_entity_id:
                    stats["entity_records_without_new_id"] += 1
                    continue
                point_ids = set()
                article_ids = {article_id}
                for source_point_id in record.get("mapping_passage_points") or []:
                    hit = source_to_point.get(source_point_id)
                    if not hit:
                        stats["missing_source_point_links"] += 1
                        continue
                    point_id, point_article_id = hit
                    point_ids.add(point_id)
                    article_ids.add(point_article_id)
                mapping[source_entity_id] = (sort_kg_ids(point_ids), sort_kg_ids(article_ids))
                stats["source_entity_context_rows"] += 1
        if idx % 500 == 0 or idx == total:
            write_json(
                PROGRESS_PATH,
                {
                    "stage": "build_source_entity_context",
                    "papers_done": idx,
                    "papers_total": total,
                    "source_entity_context_rows": stats["source_entity_context_rows"],
                    "updated_at": now_iso(),
                },
            )
    return mapping, dict(stats)


def load_me_to_original_entities() -> tuple[dict[str, list[str]], dict[str, int]]:
    re_to_me = defaultdict(list)
    needed_re = set()
    for row in iter_tsv(ME_TO_RE):
        real_entity_id = row["real_entity_id"]
        me_entity_id = row["me_entity_id"]
        re_to_me[real_entity_id].append(me_entity_id)
        needed_re.add(real_entity_id)

    me_to_originals = defaultdict(list)
    stats = defaultdict(int)
    for row in iter_tsv(RE_BASE_INDEX):
        real_entity_id = row["real_entity_id"]
        if real_entity_id not in needed_re:
            continue
        originals = split_id_list(row.get("source_original_entity_ids"))
        if not originals:
            stats["me_source_re_without_originals"] += 1
        for me_entity_id in re_to_me[real_entity_id]:
            me_to_originals[me_entity_id].extend(originals)
            stats["me_re_links_used"] += 1

    for key, values in list(me_to_originals.items()):
        me_to_originals[key] = unique_preserve(values)
    return dict(me_to_originals), dict(stats)


def context_from_originals(
    original_ids: list[str],
    source_entity_context: dict[str, tuple[list[str], list[str]]],
    stats: defaultdict,
) -> tuple[list[str], list[str]]:
    point_ids = set()
    article_ids = set()
    for original_id in original_ids:
        context = source_entity_context.get(original_id)
        if context:
            points, articles = context
            point_ids.update(points)
            article_ids.update(articles)
        else:
            stats["missing_source_entity_context"] += 1
    return sort_kg_ids(point_ids), sort_kg_ids(article_ids)


def make_entity_payload(
    entity_id: str,
    row: dict,
    source_layer: str,
    original_ids: list[str],
    source_entity_context: dict[str, tuple[list[str], list[str]]],
    stats: defaultdict,
) -> dict:
    point_ids, article_ids = context_from_originals(
        original_ids,
        source_entity_context,
        stats,
    )
    if not article_ids:
        stats["entities_without_articles"] += 1
    if not point_ids:
        stats["entities_without_points"] += 1

    library_mapping = normalize_optional(row.get("library_mapping"))
    library_mapping_ids = split_library_ids(row.get("library_mapping_ids"))
    if source_layer == "direct_RE":
        library_mapping = "none"
        library_mapping_ids = ["none"]

    return {
        "entity_id": entity_id,
        "entity_name": scrub_text(row.get("entity_name")),
        "aliases": split_aliases(row.get("aliases")),
        "definition": scrub_text(row.get("definition")),
        "class_id": normalize_optional(row.get("class_id")),
        "class_name": normalize_optional(row.get("class_name")),
        "content_type": normalize_optional(row.get("content_type")),
        "special_type": normalize_optional(row.get("special_type")),
        "library_mapping": library_mapping,
        "library_mapping_ids": library_mapping_ids,
        "point_ids": point_ids,
        "article_ids": article_ids,
    }


def write_entity(entity: dict, index_f) -> bool:
    entity_dir = KG_ENTITY / entity["entity_id"]
    entity_dir.mkdir(parents=True, exist_ok=True)
    entity_text = json.dumps(entity, ensure_ascii=False, indent=2) + "\n"
    has_legacy_leak = bool(LEGACY_ID_RE.search(entity_text))
    (entity_dir / "entity.json").write_text(entity_text, encoding="utf-8")
    index_f.write(json_line(entity))
    return has_legacy_leak


def transfer_entities(limit: int | None, clean: bool, limit_papers: int | None) -> dict:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if clean:
        safe_clean_entity_dir()
    else:
        KG_ENTITY.mkdir(parents=True, exist_ok=True)

    source_to_article = load_article_map()
    source_to_point = load_point_map()
    source_entity_context, context_stats = build_source_entity_context(
        source_to_article,
        source_to_point,
        limit_papers=limit_papers,
    )
    me_to_originals, me_stats = load_me_to_original_entities()

    stats = defaultdict(int)
    stats.update(context_stats)
    stats.update(me_stats)

    entity_map_path = KG_AUDIT / "entity_id_mapping.tsv"
    source_map_path = KG_AUDIT / "entity_source_mapping.tsv"
    point_map_path = KG_AUDIT / "entity_point_mapping.tsv"
    article_map_path = KG_AUDIT / "entity_article_mapping.tsv"
    audit_path = KG_AUDIT / "entity_transfer_audit.tsv"

    start_time = time.time()
    entity_number = 0
    layer_counts = defaultdict(int)

    with (
        ENTITY_INDEX_PATH.open("w", encoding="utf-8") as index_f,
        entity_map_path.open("w", encoding="utf-8", newline="") as entity_map_f,
        source_map_path.open("w", encoding="utf-8", newline="") as source_map_f,
        point_map_path.open("w", encoding="utf-8", newline="") as point_map_f,
        article_map_path.open("w", encoding="utf-8", newline="") as article_map_f,
        audit_path.open("w", encoding="utf-8", newline="") as audit_f,
    ):
        entity_map_f.write("entity_id\tsource_layer\tsource_entity_id\n")
        source_map_f.write("entity_id\tsource_layer\tsource_entity_id\tsource_original_entity_id\n")
        point_map_f.write("entity_id\tpoint_id\n")
        article_map_f.write("entity_id\tarticle_id\n")
        audit_f.write(
            "entity_id\tsource_layer\tsource_entity_id\tsource_original_entity_count\tpoint_count\tarticle_count\tstatus\n"
        )

        def emit(row: dict, source_layer: str, source_entity_id: str, original_ids: list[str]) -> bool:
            nonlocal entity_number
            if limit is not None and entity_number >= limit:
                return False
            entity_number += 1
            entity_id = f"E{entity_number:08d}"
            original_ids_unique = unique_preserve(original_ids)
            entity = make_entity_payload(
                entity_id,
                row,
                source_layer,
                original_ids_unique,
                source_entity_context,
                stats,
            )
            has_legacy_leak = write_entity(entity, index_f)
            if has_legacy_leak:
                stats["entity_json_legacy_leak_count"] += 1
            status = "ok"
            if not entity["article_ids"]:
                status = "missing_article"
            entity_map_f.write(f"{entity_id}\t{source_layer}\t{source_entity_id}\n")
            for original_id in original_ids_unique:
                source_map_f.write(f"{entity_id}\t{source_layer}\t{source_entity_id}\t{original_id}\n")
            for point_id in entity["point_ids"]:
                point_map_f.write(f"{entity_id}\t{point_id}\n")
            for article_id in entity["article_ids"]:
                article_map_f.write(f"{entity_id}\t{article_id}\n")
            audit_f.write(
                f"{entity_id}\t{source_layer}\t{source_entity_id}\t{len(original_ids_unique)}\t"
                f"{len(entity['point_ids'])}\t{len(entity['article_ids'])}\t{status}\n"
            )
            layer_counts[source_layer] += 1
            if entity_number % 10000 == 0:
                elapsed = max(time.time() - start_time, 0.001)
                write_json(
                    PROGRESS_PATH,
                    {
                        "stage": "transfer_entities",
                        "entities_done": entity_number,
                        "entities_per_second": round(entity_number / elapsed, 2),
                        "layer_counts": dict(layer_counts),
                        "updated_at": now_iso(),
                    },
                )
            return True

        for row in iter_tsv(ME_INDEX):
            source_entity_id = row["me_entity_id"]
            if not emit(row, "ME", source_entity_id, me_to_originals.get(source_entity_id, [])):
                break

        if limit is None or entity_number < limit:
            for row in iter_tsv(DIRECT_RE_INDEX):
                source_entity_id = row["real_entity_id"]
                originals = split_id_list(row.get("source_original_entity_ids"))
                if not emit(row, "direct_RE", source_entity_id, originals):
                    break

        if limit is None or entity_number < limit:
            for row in iter_tsv(REPAIR_ME_INDEX):
                source_entity_id = row["me_entity_id"]
                originals = split_id_list(row.get("source_original_entity_ids"))
                if not emit(row, "repair_ME", source_entity_id, originals):
                    break

    elapsed = max(time.time() - start_time, 0.001)
    summary = {
        "created_at": now_iso(),
        "entity_count": entity_number,
        "limit": limit,
        "limit_papers": limit_papers,
        "layer_counts": dict(layer_counts),
        "entities_per_second": round(entity_number / elapsed, 2),
        "elapsed_seconds": round(elapsed, 2),
        "stats": dict(stats),
        "outputs": {
            "entity_dir": str(KG_ENTITY),
            "entity_index": str(ENTITY_INDEX_PATH),
            "manifest": str(MANIFEST_PATH),
            "entity_id_mapping": str(entity_map_path),
            "entity_source_mapping": str(source_map_path),
            "entity_point_mapping": str(point_map_path),
            "entity_article_mapping": str(article_map_path),
            "entity_transfer_audit": str(audit_path),
        },
    }
    write_json(MANIFEST_PATH, summary)
    write_json(SUMMARY_PATH, summary)
    write_json(PROGRESS_PATH, {**summary, "stage": "complete", "updated_at": now_iso()})
    return summary


def main() -> int:
    set_csv_limit()
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--limit-papers", type=int, default=None)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    summary = transfer_entities(limit=args.limit, clean=args.clean, limit_papers=args.limit_papers)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
