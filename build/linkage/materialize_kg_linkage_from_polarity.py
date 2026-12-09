#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
KG_DIR = ROOT / "KG"
LINKAGE_DIR = KG_DIR / "Linkage"
AUDIT_DIR = ROOT / "KG_audit"
WORK_DIR = ROOT / "runs/linkages"
FULL_RUN_DIR = WORK_DIR / "full_run"

ENTITY_INDEX = KG_DIR / "Entity/entity_index.jsonl"
POINT_INDEX = KG_DIR / "Point/point_index.jsonl"
ARTICLE_INDEX = KG_DIR / "Article/article_index.jsonl"

ALLOWED_POLARITIES = {"positive", "negative", "neutral", "no_positive", "no_negative", "no_neutral"}
WORD_SPLIT_RE = re.compile(r"\s*\|\s*|\s*;\s*")


@dataclass
class RelationItem:
    point_id: str
    article_id: str
    input_triple_id: str
    relation_words: list[str]
    condition: str
    description: str
    evidence_reference_ids: list[str]
    decision_reason: str


@dataclass
class RelationAggregate:
    article_ids: set[str] = field(default_factory=set)
    point_ids: set[str] = field(default_factory=set)
    relation_words: set[str] = field(default_factory=set)
    items: list[RelationItem] = field(default_factory=list)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_jsonl_latest(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        request_id = row.get("request_id")
        if request_id:
            latest[request_id] = row
    return latest


def load_input_lookup(path: Path) -> dict[str, dict[str, Any]]:
    return {row["request_id"]: row for row in load_jsonl(path)}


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


def clean_relation_words(value: str) -> list[str]:
    cleaned: list[str] = []
    for part in WORD_SPLIT_RE.split(value or ""):
        text = " ".join(part.strip().split())
        if text and text not in cleaned:
            cleaned.append(text)
    return cleaned


def normalize_condition(value: str) -> str:
    text = " ".join((value or "").split())
    if not text or text.lower() == "under no specific condition":
        return "none"
    return text


def deterministic_fix(correction: dict[str, Any], triple: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    relation = (triple.get("relation") or "").lower()
    active = (triple.get("active_entity") or "").lower()
    passive = (triple.get("passive_entity") or "").lower()
    condition = normalize_condition(correction.get("condition") or "")
    condition_l = condition.lower()
    if condition_l and condition_l != "none":
        if condition_l in {active, passive, relation}:
            correction["condition"] = "none"
            flags.append("condition_repeated_triple_component")
    if re.search(r"\binfects?\b|\binfection\b|\binfected\b", relation) and not re.search(
        r"pathogenic|disease|symptom|rot|lesion|chlorosis|damage|deformation", relation
    ):
        if correction.get("biological_polarity") != "neutral":
            correction["biological_polarity"] = "neutral"
            flags.append("infection_rule_to_neutral")
    if re.search(r"pathogenic|causes? disease|causes? symptoms?|rot|lesion|chlorosis|damage|deformation", relation):
        if correction.get("biological_polarity") != "negative":
            correction["biological_polarity"] = "negative"
            flags.append("disease_outcome_rule_to_negative")
    return flags


def safe_reset_outputs(run_dir: Path) -> None:
    LINKAGE_DIR.mkdir(parents=True, exist_ok=True)
    for path in [
        LINKAGE_DIR / "linkage_index.jsonl",
        LINKAGE_DIR / "linkage_manifest.json",
        AUDIT_DIR / "linkage_source_mapping.tsv",
        AUDIT_DIR / "linkage_unresolved.tsv",
        AUDIT_DIR / "point_linkage_mapping.tsv",
        AUDIT_DIR / "article_linkage_mapping.tsv",
        AUDIT_DIR / "linkage_reference_mapping.tsv",
        run_dir / "full_linkage_materialization_summary.json",
    ]:
        if path.exists():
            path.unlink()


def load_source_mapping(path: Path) -> dict[str, dict[str, str]]:
    mapping: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            mapping[row["input_triple_id"]] = row
    return mapping


def load_excluded_triple_ids(path: Path | None) -> set[str]:
    excluded: set[str] = set()
    if path is None or not path.exists():
        return excluded
    if path.suffix.lower() == ".tsv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                triple_id = row.get("triple_id") or row.get("input_triple_id")
                if triple_id:
                    excluded.add(triple_id)
    else:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                triple_id = row.get("triple_id") or row.get("input_triple_id")
                if triple_id:
                    excluded.add(triple_id)
    return excluded


def load_all_inputs(paths: list[Path]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        for request_id, payload in load_input_lookup(path).items():
            if request_id in rows:
                raise RuntimeError(f"Duplicate request_id across input streams: {request_id}")
            rows[request_id] = payload
    return rows


def load_all_results(paths: list[Path]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in paths:
        for request_id, result in load_jsonl_latest(path).items():
            if request_id in rows:
                raise RuntimeError(f"Duplicate request_id across result streams: {request_id}")
            rows[request_id] = result
    return rows


def load_all_source_mappings(paths: list[Path]) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for path in paths:
        for input_triple_id, mapping in load_source_mapping(path).items():
            if input_triple_id in rows:
                raise RuntimeError(f"Duplicate input_triple_id across source mapping streams: {input_triple_id}")
            rows[input_triple_id] = mapping
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", action="append", default=[])
    parser.add_argument("--results-path", action="append", default=[])
    parser.add_argument("--source-mapping-path", action="append", default=[])
    parser.add_argument("--exclude-triple-ids-path", default="")
    parser.add_argument("--keep-existing", action="store_true")
    args = parser.parse_args()

    input_paths = [Path(path) for path in args.input_path] or [FULL_RUN_DIR / "full_inputs.jsonl"]
    result_paths = [Path(path) for path in args.results_path] or [WORK_DIR / "outputs/full_kg_polarity_results.jsonl"]
    source_mapping_paths = [Path(path) for path in args.source_mapping_path] or [FULL_RUN_DIR / "full_input_triple_source_mapping.tsv"]
    if not (len(input_paths) == len(result_paths) == len(source_mapping_paths)):
        raise SystemExit("--input-path, --results-path, and --source-mapping-path must have the same repeat count")
    run_dir = input_paths[0].parent
    if not args.keep_existing:
        safe_reset_outputs(run_dir)

    started = time.time()
    inputs = load_all_inputs(input_paths)
    results = load_all_results(result_paths)
    source_mapping = load_all_source_mappings(source_mapping_paths)
    excluded_triple_ids = load_excluded_triple_ids(Path(args.exclude_triple_ids_path) if args.exclude_triple_ids_path else None)
    entity_names = load_entity_names()
    stats: Counter[str] = Counter()
    stats["excluded_triple_id_count"] = len(excluded_triple_ids)
    unresolved_rows: list[dict[str, str]] = []
    aggregates: dict[tuple[str, str, str], RelationAggregate] = {}

    for request_id, payload in inputs.items():
        stats["input_points_seen"] += 1
        result = results.get(request_id)
        if not result:
            stats["unresolved_missing_ds_result"] += 1
            continue
        if not result.get("ok"):
            stats["unresolved_failed_ds_result"] += 1
            unresolved_rows.append(
                {
                    "point_id": payload.get("point_id", ""),
                    "input_triple_id": "",
                    "reason": "failed_ds_result",
                    "detail": "|".join(result.get("validation_errors") or [result.get("error", "")]),
                }
            )
            continue
        input_triples = {triple["triple_id"]: triple for triple in payload.get("triples", [])}
        reference_ids = {ref["reference_id"] for ref in payload.get("reference_sentences", [])}
        corrections = result.get("parsed", {}).get("triple_corrections", [])
        for correction in corrections:
            stats["corrections_seen"] += 1
            triple_id = correction.get("triple_id")
            if triple_id in excluded_triple_ids:
                stats["excluded_indirect_evidence"] += 1
                unresolved_rows.append(
                    {
                        "point_id": payload.get("point_id", ""),
                        "input_triple_id": str(triple_id),
                        "reason": "excluded_indirect_evidence",
                        "detail": "repair pass marked this triple as indirect, closest-related, limited-support, or unsupported evidence",
                    }
                )
                continue
            triple = input_triples.get(triple_id)
            if not triple:
                stats["unresolved_unknown_input_triple"] += 1
                unresolved_rows.append(
                    {
                        "point_id": payload.get("point_id", ""),
                        "input_triple_id": str(triple_id),
                        "reason": "unknown_input_triple",
                        "detail": "",
                    }
                )
                continue
            flags = deterministic_fix(correction, triple)
            polarity = correction.get("biological_polarity")
            evidence_ids = correction.get("evidence_reference_ids")
            if polarity not in ALLOWED_POLARITIES:
                stats["unresolved_invalid_polarity"] += 1
                unresolved_rows.append(
                    {
                        "point_id": payload.get("point_id", ""),
                        "input_triple_id": str(triple_id),
                        "reason": "invalid_polarity",
                        "detail": str(polarity),
                    }
                )
                continue
            if not isinstance(evidence_ids, list) or not evidence_ids or any(ref not in reference_ids for ref in evidence_ids):
                stats["unresolved_invalid_evidence"] += 1
                unresolved_rows.append(
                    {
                        "point_id": payload.get("point_id", ""),
                        "input_triple_id": str(triple_id),
                        "reason": "invalid_evidence",
                        "detail": json.dumps(evidence_ids, ensure_ascii=False),
                    }
                )
                continue
            active_entity_id = triple.get("active_entity_id", "")
            passive_entity_id = triple.get("passive_entity_id", "")
            if not active_entity_id or not passive_entity_id:
                stats["unresolved_missing_entity_id"] += 1
                continue
            if active_entity_id not in entity_names or passive_entity_id not in entity_names:
                stats["unresolved_missing_kg_entity"] += 1
                unresolved_rows.append(
                    {
                        "point_id": payload.get("point_id", ""),
                        "input_triple_id": str(triple_id),
                        "reason": "missing_kg_entity",
                        "detail": f"{active_entity_id}|{passive_entity_id}",
                    }
                )
                continue
            if triple_id not in source_mapping:
                stats["unresolved_missing_source_mapping"] += 1
                unresolved_rows.append(
                    {
                        "point_id": payload.get("point_id", ""),
                        "input_triple_id": str(triple_id),
                        "reason": "missing_source_mapping",
                        "detail": "",
                    }
                )
                continue
            key = (active_entity_id, passive_entity_id, polarity)
            aggregate = aggregates.setdefault(key, RelationAggregate())
            aggregate.article_ids.add(payload.get("article_id") or payload.get("paper_id") or "")
            aggregate.point_ids.add(payload.get("point_id") or "")
            words = clean_relation_words(triple.get("relation", ""))
            aggregate.relation_words.update(words)
            aggregate.items.append(
                RelationItem(
                    point_id=payload.get("point_id", ""),
                    article_id=payload.get("article_id") or payload.get("paper_id") or "",
                    input_triple_id=triple_id,
                    relation_words=words,
                    condition=normalize_condition(correction.get("condition") or "none"),
                    description=" ".join((correction.get("description") or "").split()),
                    evidence_reference_ids=list(dict.fromkeys(evidence_ids)),
                    decision_reason=" ".join((correction.get("decision_reason") or "").split()),
                )
            )
            stats["corrections_resolved"] += 1
            for flag in flags:
                stats[f"deterministic_fix:{flag}"] += 1

    point_to_relations: dict[str, set[str]] = {}
    article_to_relations: dict[str, set[str]] = {}
    linkage_source_rows: list[dict[str, str]] = []
    linkage_reference_rows: list[dict[str, str]] = []

    linkage_index_path = LINKAGE_DIR / "linkage_index.jsonl"
    with linkage_index_path.open("w", encoding="utf-8") as handle:
        for relation_index, key in enumerate(sorted(aggregates), start=1):
            relation_id = f"L{relation_index:08d}"
            active_entity_id, passive_entity_id, polarity = key
            aggregate = aggregates[key]
            relation_items = []
            for item_index, item in enumerate(aggregate.items, start=1):
                relation_item_id = f"{relation_id}_{item_index:04d}"
                relation_items.append(
                    {
                        "relation_item_id": relation_item_id,
                        "point_id": item.point_id,
                        "reference_content_ids": item.evidence_reference_ids,
                        "relation_words": item.relation_words,
                        "relation_description": item.description,
                        "condition": item.condition,
                    }
                )
                point_to_relations.setdefault(item.point_id, set()).add(relation_id)
                article_to_relations.setdefault(item.article_id, set()).add(relation_id)
                source_row = source_mapping.get(item.input_triple_id, {})
                linkage_source_rows.append(
                    {
                        "relation_id": relation_id,
                        "relation_item_id": relation_item_id,
                        "input_triple_id": item.input_triple_id,
                        "source_paper_id": source_row.get("source_paper_id", ""),
                        "source_point_id": source_row.get("source_point_id", ""),
                        "source_triple_id": source_row.get("source_triple_id", ""),
                        "source_active_entity_id": source_row.get("source_active_entity_id", ""),
                        "source_passive_entity_id": source_row.get("source_passive_entity_id", ""),
                        "decision_reason": item.decision_reason,
                    }
                )
                for reference_id in item.evidence_reference_ids:
                    linkage_reference_rows.append(
                        {
                            "relation_id": relation_id,
                            "relation_item_id": relation_item_id,
                            "point_id": item.point_id,
                            "reference_content_id": reference_id,
                        }
                    )
            record = {
                "relation_id": relation_id,
                "active_entity_id": active_entity_id,
                "active_entity_name": entity_names.get(active_entity_id, ""),
                "passive_entity_id": passive_entity_id,
                "passive_entity_name": entity_names.get(passive_entity_id, ""),
                "biological_polarity": polarity,
                "relation_words": sorted(aggregate.relation_words),
                "article_ids": sorted(item for item in aggregate.article_ids if item),
                "point_ids": sorted(item for item in aggregate.point_ids if item),
                "evidence_count": len(aggregate.items),
                "relation_items": relation_items,
            }
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    with (AUDIT_DIR / "linkage_source_mapping.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=[
                "relation_id",
                "relation_item_id",
                "input_triple_id",
                "source_paper_id",
                "source_point_id",
                "source_triple_id",
                "source_active_entity_id",
                "source_passive_entity_id",
                "decision_reason",
            ],
        )
        writer.writeheader()
        writer.writerows(linkage_source_rows)

    with (AUDIT_DIR / "linkage_reference_mapping.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["relation_id", "relation_item_id", "point_id", "reference_content_id"])
        writer.writeheader()
        writer.writerows(linkage_reference_rows)

    with (AUDIT_DIR / "linkage_unresolved.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["point_id", "input_triple_id", "reason", "detail"])
        writer.writeheader()
        writer.writerows(unresolved_rows)

    with (AUDIT_DIR / "point_linkage_mapping.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["point_id", "relation_id"])
        writer.writeheader()
        for point_id in sorted(point_to_relations):
            for relation_id in sorted(point_to_relations[point_id]):
                writer.writerow({"point_id": point_id, "relation_id": relation_id})

    with (AUDIT_DIR / "article_linkage_mapping.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["article_id", "relation_id"])
        writer.writeheader()
        for article_id in sorted(article_to_relations):
            for relation_id in sorted(article_to_relations[article_id]):
                writer.writerow({"article_id": article_id, "relation_id": relation_id})

    manifest = {
        "created_at": now_utc(),
        "relation_count": len(aggregates),
        "relation_item_count": len(linkage_source_rows),
        "input_points_seen": stats["input_points_seen"],
        "unresolved_count": len(unresolved_rows),
        "polarity_values": sorted(ALLOWED_POLARITIES),
        "merge_key": ["active_entity_id", "passive_entity_id", "biological_polarity"],
        "relation_item_id_rule": "relation_id plus underscore plus four digit item index",
        "input_paths": [str(path) for path in input_paths],
        "result_paths": [str(path) for path in result_paths],
        "source_mapping_paths": [str(path) for path in source_mapping_paths],
        "exclude_triple_ids_path": args.exclude_triple_ids_path,
        "elapsed_seconds": round(time.time() - started, 2),
        "stats": dict(sorted(stats.items())),
        "output_files": {
            "linkage_index": str(linkage_index_path),
            "linkage_manifest": str(LINKAGE_DIR / "linkage_manifest.json"),
            "linkage_source_mapping": str(AUDIT_DIR / "linkage_source_mapping.tsv"),
            "linkage_reference_mapping": str(AUDIT_DIR / "linkage_reference_mapping.tsv"),
            "linkage_unresolved": str(AUDIT_DIR / "linkage_unresolved.tsv"),
            "point_linkage_mapping": str(AUDIT_DIR / "point_linkage_mapping.tsv"),
            "article_linkage_mapping": str(AUDIT_DIR / "article_linkage_mapping.tsv"),
        },
    }
    (LINKAGE_DIR / "linkage_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "full_linkage_materialization_summary.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
