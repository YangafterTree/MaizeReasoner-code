#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
PAPERS_DIR = DB_DIR / "papers"
KG_DIR = ROOT / "KG"
AUDIT_DIR = ROOT / "KG_audit"
WORK_DIR = ROOT / "runs/linkages"
FULL_RUN_DIR = WORK_DIR / "full_run"

POINT_ID_MAP = AUDIT_DIR / "point_id_mapping.tsv"
ENTITY_SOURCE_MAP = AUDIT_DIR / "entity_source_mapping.tsv"
ENTITY_INDEX = KG_DIR / "Entity/entity_index.jsonl"
POINT_EVIDENCE_MAP = AUDIT_DIR / "point_evidence_mapping.tsv"

SOURCE_LOCAL_ENTITY_RE = re.compile(r"^A\d{12}[A-Z]\d{4}E\d{4}$")
SOURCE_PAPER_ENTITY_RE = re.compile(r"^A\d{12}E\d{4}$")
SOURCE_POINT_RE = re.compile(r"^A\d{12}K\d{4}$")


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace").strip()


def load_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def load_point_map() -> dict[str, tuple[str, str, str]]:
    mapping: dict[str, tuple[str, str, str]] = {}
    for row in load_tsv(POINT_ID_MAP):
        source_point_id = (row.get("source_point_id") or "").strip()
        point_id = (row.get("point_id") or "").strip()
        article_id = (row.get("article_id") or "").strip()
        source_paper_id = (row.get("source_paper_id") or "").strip()
        if source_point_id and point_id and article_id:
            mapping[source_point_id] = (point_id, article_id, source_paper_id)
    return mapping


def load_source_entity_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for row in load_tsv(ENTITY_SOURCE_MAP):
        source_id = (row.get("source_original_entity_id") or "").strip()
        entity_id = (row.get("entity_id") or "").strip()
        if source_id and entity_id and source_id not in mapping:
            mapping[source_id] = entity_id
    return mapping


def load_entity_names() -> dict[str, str]:
    names: dict[str, str] = {}
    with ENTITY_INDEX.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            entity_id = record.get("entity_id")
            if entity_id:
                names[entity_id] = record.get("entity_name") or ""
    return names


def load_point_evidence_map() -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    with POINT_EVIDENCE_MAP.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            point_id = (row.get("point_id") or "").strip()
            content_id = (row.get("content_id") or "").strip()
            if point_id and content_id:
                mapping.setdefault(point_id, []).append(content_id)
    return mapping


def load_excluded_point_ids(path: Path) -> set[str]:
    point_ids: set[str] = set()
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            point_id = str(payload.get("point_id") or payload.get("request_id") or "").strip()
            if point_id:
                point_ids.add(point_id)
    return point_ids


def load_included_source_point_ids(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    source_ids: list[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        sample = handle.readline()
        handle.seek(0)
        if "\t" in sample:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                source_id = (
                    row.get("source_point_id")
                    or row.get("passage_id")
                    or row.get("point_id")
                    or ""
                ).strip()
                if SOURCE_POINT_RE.fullmatch(source_id) and source_id not in seen:
                    seen.add(source_id)
                    source_ids.append(source_id)
        else:
            for line in handle:
                source_id = line.strip().split()[0] if line.strip() else ""
                if SOURCE_POINT_RE.fullmatch(source_id) and source_id not in seen:
                    seen.add(source_id)
                    source_ids.append(source_id)
    return source_ids


def load_paper_entity_map(paper_dir: Path, stats: Counter[str]) -> dict[str, str]:
    table_path = paper_dir / "entity_mapping/entity_mapping_table.tsv"
    mapping: dict[str, str] = {}
    if not table_path.exists():
        stats["missing_paper_entity_mapping_table"] += 1
        return mapping
    with table_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            old_id = (row.get("original_entity_id") or "").strip()
            new_id = (row.get("new_entity_id") or "").strip()
            if old_id and new_id and old_id not in mapping:
                mapping[old_id] = new_id
    return mapping


def resolve_source_entity(source_entity_id: str, paper_entity_map: dict[str, str], source_entity_map: dict[str, str]) -> tuple[str, str, str]:
    source_entity_id = (source_entity_id or "").strip()
    if SOURCE_PAPER_ENTITY_RE.fullmatch(source_entity_id):
        paper_entity_id = source_entity_id
    elif SOURCE_LOCAL_ENTITY_RE.fullmatch(source_entity_id):
        paper_entity_id = paper_entity_map.get(source_entity_id, "")
        if not paper_entity_id:
            return "", "", "missing_paper_entity_mapping"
    else:
        return "", "", "unsupported_source_entity_id"
    entity_id = source_entity_map.get(paper_entity_id, "")
    if not entity_id:
        return paper_entity_id, "", "missing_kg_entity_mapping"
    return paper_entity_id, entity_id, ""


def load_article_content(article_id: str, cache: dict[str, dict[str, dict[str, str]]]) -> dict[str, dict[str, str]]:
    if article_id in cache:
        return cache[article_id]
    path = KG_DIR / "Article" / article_id / "content.json"
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    rows: dict[str, dict[str, str]] = {}
    for item in data.get("content", []):
        content_id = item.get("content_id")
        if content_id:
            rows[content_id] = {
                "source": item.get("source_type") or "",
                "text": item.get("text") or "",
            }
    cache[article_id] = rows
    return rows


def load_point_record(point_id: str) -> dict[str, Any]:
    path = KG_DIR / "Point" / point_id / "point.json"
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def read_source_triple(triple_dir: Path) -> dict[str, str]:
    return {
        "source_triple_id": triple_dir.name,
        "source_active_entity_id": read_text(triple_dir / "active_entity_id.txt"),
        "active_entity": read_text(triple_dir / "active_entity_name.txt"),
        "relation": read_text(triple_dir / "relation.txt"),
        "source_passive_entity_id": read_text(triple_dir / "passive_entity_id.txt"),
        "passive_entity": read_text(triple_dir / "passive_entity_name.txt"),
    }


def parse_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def read_source_triples_from_raw_response(paper_dir: Path, source_point_id: str, triple_dirs: list[Path]) -> list[dict[str, str]]:
    raw_dir = paper_dir / "passage_points/.relation_extraction/raw_responses" / source_point_id
    if not raw_dir.is_dir():
        return []
    attempts = sorted(raw_dir.glob("attempt_*.json"))
    if not attempts:
        return []
    raw = json.loads(attempts[-1].read_text(encoding="utf-8", errors="replace"))
    parsed = parse_json_object(raw.get("content") or "")
    triples = parsed.get("triples")
    if not isinstance(triples, list):
        return []
    if len(triples) != len(triple_dirs):
        return []
    rows: list[dict[str, str]] = []
    for triple_dir, triple in zip(triple_dirs, triples):
        rows.append(
            {
                "source_triple_id": triple_dir.name,
                "source_active_entity_id": str(triple.get("active_entity_id") or "").strip(),
                "active_entity": "",
                "relation": str(triple.get("relation") or "").strip(),
                "source_passive_entity_id": str(triple.get("passive_entity_id") or "").strip(),
                "passive_entity": "",
            }
        )
    return rows


def normalize_relation(text: str) -> str:
    return " ".join((text or "").split())


def source_triples_match_files(raw_rows: list[dict[str, str]], file_rows: list[dict[str, str]]) -> bool:
    if len(raw_rows) != len(file_rows):
        return False
    for raw_row, file_row in zip(raw_rows, file_rows):
        if (raw_row.get("source_triple_id") or "") != (file_row.get("source_triple_id") or ""):
            return False
        if (raw_row.get("source_active_entity_id") or "") != (file_row.get("source_active_entity_id") or ""):
            return False
        if (raw_row.get("source_passive_entity_id") or "") != (file_row.get("source_passive_entity_id") or ""):
            return False
        if normalize_relation(raw_row.get("relation") or "") != normalize_relation(file_row.get("relation") or ""):
            return False
    return True


def build_references(point_record: dict[str, Any], article_content_cache: dict[str, dict[str, dict[str, str]]]) -> list[dict[str, str]]:
    article_id = point_record["article_id"]
    content_lookup = load_article_content(article_id, article_content_cache)
    refs: list[dict[str, str]] = []
    for content_id in point_record.get("evidence_content_ids", []):
        content = content_lookup.get(content_id)
        if not content:
            continue
        text = " ".join((content.get("text") or "").split())
        if not text:
            continue
        refs.append({"reference_id": content_id, "source": content.get("source") or "", "text": text})
    return refs


def build_references_from_content_ids(
    article_id: str,
    content_ids: list[str],
    article_content_cache: dict[str, dict[str, dict[str, str]]],
) -> list[dict[str, str]]:
    content_lookup = load_article_content(article_id, article_content_cache)
    refs: list[dict[str, str]] = []
    for content_id in content_ids:
        content = content_lookup.get(content_id)
        if not content:
            continue
        text = " ".join((content.get("text") or "").split())
        if text:
            refs.append({"reference_id": content_id, "source": content.get("source") or "", "text": text})
    return refs


def iter_success_source_points(limit_points: int = 0):
    yielded = 0
    for paper_dir in sorted(item for item in PAPERS_DIR.iterdir() if item.is_dir() and item.name.startswith("A")):
        status_dir = paper_dir / "passage_points/.relation_extraction/status"
        if not status_dir.is_dir():
            continue
        for status_path in sorted(status_dir.glob("*.json")):
            source_point_id = status_path.stem
            if not SOURCE_POINT_RE.fullmatch(source_point_id):
                continue
            try:
                status = json.loads(status_path.read_text(encoding="utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            point_dir = paper_dir / "passage_points" / source_point_id
            triples_dir = point_dir / "triples"
            status_triple_count = int(status.get("triple_count") or 0)
            has_triples = status_triple_count > 0
            if not has_triples and triples_dir.is_dir():
                try:
                    has_triples = any(item.is_dir() for item in triples_dir.iterdir())
                except OSError:
                    has_triples = False
            if has_triples and triples_dir.is_dir():
                yield source_point_id, paper_dir, triples_dir
                yielded += 1
                if limit_points > 0 and yielded >= limit_points:
                    return


def iter_included_success_source_points(source_point_ids: list[str], limit_points: int = 0):
    yielded = 0
    for source_point_id in source_point_ids:
        paper_id = source_point_id[:13]
        paper_dir = PAPERS_DIR / paper_id
        point_dir = paper_dir / "passage_points" / source_point_id
        triples_dir = point_dir / "triples"
        if not triples_dir.is_dir():
            continue
        try:
            has_triples = any(item.is_dir() for item in triples_dir.iterdir())
        except OSError:
            has_triples = False
        if not has_triples:
            continue
        yield source_point_id, paper_dir, triples_dir
        yielded += 1
        if limit_points > 0 and yielded >= limit_points:
            return


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(FULL_RUN_DIR))
    parser.add_argument("--input-name", default="full_inputs.jsonl")
    parser.add_argument("--mapping-name", default="full_input_triple_source_mapping.tsv")
    parser.add_argument("--summary-name", default="full_input_build_summary.json")
    parser.add_argument("--limit-points", type=int, default=0)
    parser.add_argument("--sample-every", type=int, default=5000)
    parser.add_argument("--use-kg-entity-names", action="store_true")
    parser.add_argument("--use-audit-evidence", action="store_true")
    parser.add_argument("--use-raw-responses", action="store_true")
    parser.add_argument("--exclude-input", default="", help="Existing polarity input JSONL whose point_id/request_id rows should be skipped.")
    parser.add_argument("--include-source-points", default="", help="Optional source point id list/TSV. When set, only these A...K... source points are considered.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_path = output_dir / args.input_name
    mapping_path = output_dir / args.mapping_name
    input_tmp_path = output_dir / f"{args.input_name}.tmp"
    mapping_tmp_path = output_dir / f"{args.mapping_name}.tmp"
    summary_path = output_dir / args.summary_name
    for tmp_path in [input_tmp_path, mapping_tmp_path]:
        if tmp_path.exists():
            tmp_path.unlink()

    point_map = load_point_map()
    source_entity_map = load_source_entity_map()
    entity_names = load_entity_names() if args.use_kg_entity_names else {}
    point_evidence_map = load_point_evidence_map() if args.use_audit_evidence else {}
    excluded_point_ids = load_excluded_point_ids(Path(args.exclude_input)) if args.exclude_input else set()
    article_content_cache: dict[str, dict[str, dict[str, str]]] = {}

    stats: Counter[str] = Counter()
    if args.include_source_points:
        included_source_point_ids = load_included_source_point_ids(Path(args.include_source_points))
        stats["included_source_point_ids"] = len(included_source_point_ids)
        point_rows = iter_included_success_source_points(included_source_point_ids, args.limit_points)
    else:
        point_rows = iter_success_source_points(args.limit_points)

    started = time.time()
    with input_tmp_path.open("w", encoding="utf-8") as input_handle, mapping_tmp_path.open(
        "w", encoding="utf-8", newline=""
    ) as mapping_handle:
        mapping_writer = csv.DictWriter(
            mapping_handle,
            delimiter="\t",
            fieldnames=[
                "input_triple_id",
                "point_id",
                "article_id",
                "source_paper_id",
                "source_point_id",
                "source_triple_id",
                "source_active_entity_id",
                "source_active_paper_entity_id",
                "active_entity_id",
                "source_passive_entity_id",
                "source_passive_paper_entity_id",
                "passive_entity_id",
            ],
        )
        mapping_writer.writeheader()

        current_paper_dir: Path | None = None
        paper_entity_map: dict[str, str] = {}

        for source_point_id, paper_dir, triples_dir in point_rows:
            stats["source_points_seen"] += 1
            if current_paper_dir != paper_dir:
                current_paper_dir = paper_dir
                paper_entity_map = load_paper_entity_map(paper_dir, stats)
            point_info = point_map.get(source_point_id)
            if not point_info:
                stats["skipped_missing_point_mapping"] += 1
                continue
            point_id, article_id, source_paper_id = point_info
            if point_id in excluded_point_ids:
                stats["skipped_excluded_point"] += 1
                continue
            try:
                if args.use_audit_evidence:
                    references = build_references_from_content_ids(article_id, point_evidence_map.get(point_id, []), article_content_cache)
                    point_text = " ".join(ref["text"] for ref in references)
                else:
                    point_record = load_point_record(point_id)
                    references = build_references(point_record, article_content_cache)
                    point_text = point_record.get("point_text") or ""
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                stats["skipped_unreadable_kg_point_or_article"] += 1
                continue
            if not references:
                stats["skipped_no_references"] += 1
                continue

            triples: list[dict[str, str]] = []
            triple_dirs = [entry for entry in sorted(triples_dir.iterdir()) if entry.is_dir()]
            file_source_triples: list[dict[str, str]] = []
            for triple_dir in triple_dirs:
                try:
                    file_source_triples.append(read_source_triple(triple_dir))
                except FileNotFoundError:
                    stats["skipped_missing_triple_file"] += 1
            source_triples = file_source_triples
            if args.use_raw_responses:
                try:
                    raw_source_triples = read_source_triples_from_raw_response(paper_dir, source_point_id, triple_dirs)
                    if raw_source_triples and source_triples_match_files(raw_source_triples, file_source_triples):
                        stats["source_points_raw_response_verified_against_files"] += 1
                    elif raw_source_triples:
                        stats["source_points_raw_response_mismatch_fell_back_to_files"] += 1
                    else:
                        stats["source_points_raw_response_unusable"] += 1
                except (FileNotFoundError, json.JSONDecodeError, KeyError, ValueError):
                    stats["source_points_raw_response_unusable"] += 1

            for local_index, source_triple in enumerate(source_triples, start=1):
                stats["source_triples_seen"] += 1
                active_paper_entity_id, active_entity_id, active_error = resolve_source_entity(
                    source_triple["source_active_entity_id"], paper_entity_map, source_entity_map
                )
                passive_paper_entity_id, passive_entity_id, passive_error = resolve_source_entity(
                    source_triple["source_passive_entity_id"], paper_entity_map, source_entity_map
                )
                if active_error or passive_error:
                    stats[f"skipped_entity_mapping_error:{active_error or 'ok'}:{passive_error or 'ok'}"] += 1
                    continue
                relation = " ".join(source_triple["relation"].split())
                if not relation:
                    stats["skipped_empty_relation"] += 1
                    continue
                input_triple_id = f"{point_id}T{local_index:04d}"
                active_name = entity_names.get(active_entity_id) or source_triple["active_entity"]
                passive_name = entity_names.get(passive_entity_id) or source_triple["passive_entity"]
                if not active_name or not passive_name:
                    stats["skipped_missing_entity_name"] += 1
                    continue
                triples.append(
                    {
                        "triple_id": input_triple_id,
                        "active_entity_id": active_entity_id,
                        "active_entity": active_name,
                        "relation": relation,
                        "passive_entity_id": passive_entity_id,
                        "passive_entity": passive_name,
                    }
                )
                mapping_writer.writerow(
                    {
                        "input_triple_id": input_triple_id,
                        "point_id": point_id,
                        "article_id": article_id,
                        "source_paper_id": source_paper_id,
                        "source_point_id": source_point_id,
                        "source_triple_id": source_triple["source_triple_id"],
                        "source_active_entity_id": source_triple["source_active_entity_id"],
                        "source_active_paper_entity_id": active_paper_entity_id,
                        "active_entity_id": active_entity_id,
                        "source_passive_entity_id": source_triple["source_passive_entity_id"],
                        "source_passive_paper_entity_id": passive_paper_entity_id,
                        "passive_entity_id": passive_entity_id,
                    }
                )
                stats["source_triples_resolved"] += 1

            if not triples:
                stats["skipped_no_resolved_triples"] += 1
                continue
            payload = {
                "request_id": point_id,
                "article_id": article_id,
                "paper_id": article_id,
                "point_id": point_id,
                "passage_point": point_text,
                "reference_sentences": references,
                "triples": triples,
            }
            payload["input_sha256"] = hashlib.sha256(
                json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            input_handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
            stats["input_points_written"] += 1
            stats["input_triples_written"] += len(triples)

            if args.sample_every > 0 and stats["input_points_written"] % args.sample_every == 0:
                interim = {
                    "status": "running",
                    "created_at": now_utc(),
                    "elapsed_seconds": round(time.time() - started, 2),
                    "input_tmp_path": str(input_tmp_path),
                    "mapping_tmp_path": str(mapping_tmp_path),
                    **dict(stats),
                }
                summary_path.write_text(json.dumps(interim, indent=2, ensure_ascii=False), encoding="utf-8")

    os.replace(input_tmp_path, input_path)
    os.replace(mapping_tmp_path, mapping_path)
    summary = {
        "status": "complete",
        "created_at": now_utc(),
        "elapsed_seconds": round(time.time() - started, 2),
        "input_path": str(input_path),
        "mapping_path": str(mapping_path),
        **dict(stats),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
