#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
TEMP_DIR = DB_DIR / "temporary_entities"
INDEX_PATH = TEMP_DIR / "temporary_entity_index_full.tsv"
CLUSTER_STATS = TEMP_DIR / "clusters/temporary_similarity_cluster_statistics.json"
ENTITIES_DIR = DB_DIR / "entities"
FULL_WORK_DIR = ENTITIES_DIR / "_work/ds_cluster_merge_full_sharded"
LARGE_WORK_DIR = ENTITIES_DIR / "_work/ds_cluster_merge_large_iterative"
DEFAULT_OUT_DIR = ENTITIES_DIR / "_work/source_entities"


csv.field_size_limit(sys.maxsize)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clean_text(value: object) -> str:
    return " ".join(str(value or "").replace("\t", " ").split())


def split_values(value: object) -> list[str]:
    if isinstance(value, list):
        raw = value
    else:
        raw = re.split(r"[;\n]", str(value or ""))
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = clean_text(item)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def unique_join(values: list[str]) -> str:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = clean_text(value)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return "; ".join(out)


def load_temp_index(class_ids: set[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with INDEX_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row.get("class_id") in class_ids:
                rows[row["temporary_entity_id"]] = row
    return rows


def read_cluster_members(class_ids: set[str]) -> dict[str, tuple[str, str]]:
    stats = json.loads(CLUSTER_STATS.read_text(encoding="utf-8"))
    member_to_cluster: dict[str, tuple[str, str]] = {}
    for class_id in sorted(class_ids):
        info = stats[class_id]
        method = info.get("accepted_threshold_method") or info.get("threshold_method") or "q95"
        path = TEMP_DIR / "clusters" / class_id / method / f"{class_id}_clusters.tsv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                cluster_id = row["cluster_id"]
                for temp_id in [item for item in row.get("temporary_entity_ids", "").split(";") if item]:
                    member_to_cluster[temp_id] = (class_id, cluster_id)
    return member_to_cluster


def iter_parsed_records(work_dir: Path):
    parsed_dir = work_dir / "parsed_shards"
    for shard_path in sorted(parsed_dir.glob("*.parsed.jsonl")):
        with shard_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                parsed = record.get("parsed") or record
                cluster_id = str(parsed.get("cluster_id") or record.get("cluster_id") or "")
                yield cluster_id, parsed


def load_units(path: Path) -> list[dict]:
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                out.append(json.loads(line))
    return out


def entity_id(number: int) -> str:
    return f"RE{number:08d}"


def row_from_temp(re_id: str, temp_row: dict, origin_type: str, cluster_id: str) -> dict:
    return {
        "real_entity_id": re_id,
        "entity_name": clean_text(temp_row.get("entity_name")),
        "aliases": unique_join(split_values(temp_row.get("aliases"))),
        "definition": clean_text(temp_row.get("definition")),
        "class_id": clean_text(temp_row.get("class_id")),
        "class_name": clean_text(temp_row.get("class_name")),
        "content_type": clean_text(temp_row.get("content_type")),
        "special_type": clean_text(temp_row.get("special_type")),
        "database_mapping": clean_text(temp_row.get("database_mapping")),
        "source_temporary_entity_ids": temp_row["temporary_entity_id"],
        "source_original_entity_ids": unique_join(split_values(temp_row.get("source_entity_ids"))),
        "source_original_row_ids": unique_join(split_values(temp_row.get("source_row_ids"))),
        "source_original_entity_count": clean_text(temp_row.get("source_entity_count") or "1"),
        "origin_type": origin_type,
        "cluster_id": cluster_id,
    }


def row_from_temp_group(re_id: str, rows: list[dict], group: dict, origin_type: str, cluster_id: str) -> dict:
    names = [clean_text(group.get("merged_entity_name"))]
    names.extend(clean_text(row.get("entity_name")) for row in rows)
    aliases: list[str] = []
    definitions = [clean_text(group.get("merged_definition"))]
    original_ids: list[str] = []
    original_row_ids: list[str] = []
    original_count = 0
    for row in rows:
        aliases.append(clean_text(row.get("entity_name")))
        aliases.extend(split_values(row.get("aliases")))
        definitions.append(clean_text(row.get("definition")))
        original_ids.extend(split_values(row.get("source_entity_ids")))
        original_row_ids.extend(split_values(row.get("source_row_ids")))
        try:
            original_count += int(row.get("source_entity_count") or 1)
        except ValueError:
            original_count += 1
    entity_name = clean_text(group.get("merged_entity_name"))
    if not entity_name:
        candidates = [item for item in names if item]
        entity_name = sorted(candidates, key=lambda item: (len(item), item.casefold()))[0] if candidates else ""
    return {
        "real_entity_id": re_id,
        "entity_name": entity_name,
        "aliases": unique_join([item for item in aliases if item.casefold() != entity_name.casefold()]),
        "definition": unique_join([item for item in definitions if item]),
        "class_id": unique_join([row.get("class_id", "") for row in rows]),
        "class_name": unique_join([row.get("class_name", "") for row in rows]),
        "content_type": unique_join([row.get("content_type", "") for row in rows]),
        "special_type": unique_join([row.get("special_type", "") for row in rows]),
        "database_mapping": "yes" if any(clean_text(row.get("database_mapping")).casefold() == "yes" for row in rows) else "no",
        "source_temporary_entity_ids": ";".join(row["temporary_entity_id"] for row in rows),
        "source_original_entity_ids": unique_join(original_ids),
        "source_original_row_ids": unique_join(original_row_ids),
        "source_original_entity_count": str(original_count),
        "origin_type": origin_type,
        "cluster_id": cluster_id,
    }


def row_from_unit(re_id: str, unit: dict, cluster_id: str) -> dict:
    original_ids = split_values(unit.get("source_entity_ids"))
    return {
        "real_entity_id": re_id,
        "entity_name": clean_text(unit.get("name")),
        "aliases": unique_join(split_values(unit.get("aliases"))),
        "definition": clean_text(unit.get("definition")),
        "class_id": cluster_id[:3],
        "class_name": "",
        "content_type": "",
        "special_type": "",
        "database_mapping": "",
        "source_temporary_entity_ids": ";".join(split_values(unit.get("source_temporary_entity_ids"))),
        "source_original_entity_ids": unique_join(original_ids),
        "source_original_row_ids": "",
        "source_original_entity_count": str(len(original_ids)),
        "origin_type": clean_text(unit.get("unit_kind")) or "large_cluster_final_unit",
        "cluster_id": cluster_id,
    }


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build(args: argparse.Namespace) -> None:
    class_ids = {item.strip() for item in args.classes.split(",") if item.strip()}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_rows = load_temp_index(class_ids)
    member_to_cluster = read_cluster_members(class_ids)
    states = {}
    for cluster, state in (item.split("=", 1) for item in args.completed_round):
        if not re.fullmatch(r"s\d{2}c\d{8}", cluster) or not re.fullmatch(r"(?:bridge_)?round_\d+", state):
            raise ValueError("Invalid cluster or completed round")
        if cluster in states or not (LARGE_WORK_DIR / cluster / state / "apply_summary.json").is_file():
            raise ValueError(f"Duplicate or incomplete round: {cluster}={state}")
        states[cluster] = state
    override_clusters = set(states)

    entity_rows: list[dict] = []
    temp_mapping_rows: list[dict] = []
    a_mapping_rows: list[dict] = []
    assigned_temp_ids: set[str] = set()
    duplicate_temp_assignments: list[dict] = []
    next_number = 1

    def add_entity(row: dict, temp_ids: list[str], mapping_type: str) -> None:
        nonlocal entity_rows, temp_mapping_rows, a_mapping_rows, assigned_temp_ids
        entity_rows.append(row)
        re_id = row["real_entity_id"]
        for temp_id in temp_ids:
            expected_cluster = member_to_cluster.get(temp_id, ("", ""))[1]
            if expected_cluster != row.get("cluster_id", ""):
                raise ValueError(f"Temporary entity {temp_id} belongs to {expected_cluster}, not {row.get('cluster_id')}")
            if temp_id in assigned_temp_ids:
                duplicate_temp_assignments.append({"temporary_entity_id": temp_id, "real_entity_id": re_id})
            assigned_temp_ids.add(temp_id)
            temp_mapping_rows.append(
                {
                    "temporary_entity_id": temp_id,
                    "real_entity_id": re_id,
                    "cluster_id": row.get("cluster_id", ""),
                    "mapping_type": mapping_type,
                }
            )
        for original_id in split_values(row.get("source_original_entity_ids")):
            a_mapping_rows.append(
                {
                    "original_entity_id": original_id,
                    "real_entity_id": re_id,
                    "temporary_entity_ids": ";".join(temp_ids),
                    "cluster_id": row.get("cluster_id", ""),
                    "mapping_type": mapping_type,
                }
            )

    for cluster_id, parsed in iter_parsed_records(Path(args.full_work_dir)):
        if cluster_id in override_clusters:
            continue
        input_ids = []
        for group in parsed.get("merge_groups", []):
            input_ids.extend(group.get("source_temporary_entity_ids", []))
        input_ids.extend(parsed.get("do_not_merge_entity_ids", []))
        input_ids = [item for item in dict.fromkeys(input_ids) if item in temp_rows]
        local_assigned: set[str] = set()
        for group in parsed.get("merge_groups", []):
            source_ids = [item for item in group.get("source_temporary_entity_ids", []) if item in temp_rows and item not in local_assigned]
            if len(source_ids) < 2:
                continue
            re_id = entity_id(next_number)
            next_number += 1
            rows = [temp_rows[item] for item in source_ids]
            add_entity(row_from_temp_group(re_id, rows, group, "ds_merge", cluster_id), source_ids, "ds_merge")
            local_assigned.update(source_ids)
        for source_id in parsed.get("do_not_merge_entity_ids", []):
            if source_id not in temp_rows or source_id in local_assigned:
                continue
            re_id = entity_id(next_number)
            next_number += 1
            add_entity(row_from_temp(re_id, temp_rows[source_id], "cluster_unmerged", cluster_id), [source_id], "cluster_unmerged")
            local_assigned.add(source_id)

    for cluster_id, state_dir in states.items():
        units_path = LARGE_WORK_DIR / cluster_id / state_dir / "next_active_units.jsonl"
        for unit in load_units(units_path):
            temp_ids = [item for item in split_values(unit.get("source_temporary_entity_ids")) if item in temp_rows]
            if not temp_ids:
                continue
            re_id = entity_id(next_number)
            next_number += 1
            add_entity(row_from_unit(re_id, unit, cluster_id), temp_ids, "large_cluster_final_unit")

    for temp_id, row in temp_rows.items():
        if temp_id in assigned_temp_ids:
            continue
        cluster_id = member_to_cluster.get(temp_id, ("", ""))[1]
        if cluster_id:
            raise ValueError(f"Unreviewed cluster member: {cluster_id} / {temp_id}")
        origin_type = "unclustered_singleton"
        re_id = entity_id(next_number)
        next_number += 1
        add_entity(row_from_temp(re_id, row, origin_type, cluster_id), [temp_id], origin_type)

    all_original_ids = set()
    for row in temp_rows.values():
        all_original_ids.update(split_values(row.get("source_entity_ids")))
    mapped_original_to_re: dict[str, set[str]] = defaultdict(set)
    for row in a_mapping_rows:
        mapped_original_to_re[row["original_entity_id"]].add(row["real_entity_id"])
    mapped_re_to_original: dict[str, set[str]] = defaultdict(set)
    for row in a_mapping_rows:
        mapped_re_to_original[row["real_entity_id"]].add(row["original_entity_id"])
    all_re_ids = {row["real_entity_id"] for row in entity_rows}

    missing_original_rows = [{"original_entity_id": item} for item in sorted(all_original_ids - set(mapped_original_to_re))]
    multi_re_rows = [
        {
            "original_entity_id": original_id,
            "real_entity_count": len(re_ids),
            "real_entity_ids": ";".join(sorted(re_ids)),
        }
        for original_id, re_ids in sorted(mapped_original_to_re.items())
        if len(re_ids) > 1
    ]
    re_without_original_rows = [{"real_entity_id": re_id} for re_id in sorted(all_re_ids - set(mapped_re_to_original))]

    if duplicate_temp_assignments or missing_original_rows or multi_re_rows or re_without_original_rows:
        raise ValueError("Incomplete or conflicting entity ownership")
    entity_fieldnames = [
        "real_entity_id",
        "entity_name",
        "aliases",
        "definition",
        "class_id",
        "class_name",
        "content_type",
        "special_type",
        "database_mapping",
        "source_temporary_entity_ids",
        "source_original_entity_ids",
        "source_original_row_ids",
        "source_original_entity_count",
        "origin_type",
        "cluster_id",
    ]
    write_tsv(out_dir / "entity_index.tsv", entity_rows, entity_fieldnames)
    write_tsv(
        out_dir / "source_mappings" / "temporary_to_re_mapping.tsv",
        temp_mapping_rows,
        ["temporary_entity_id", "real_entity_id", "cluster_id", "mapping_type"],
    )
    write_tsv(
        out_dir / "source_mappings" / "a_to_re_mapping.tsv",
        a_mapping_rows,
        ["original_entity_id", "real_entity_id", "temporary_entity_ids", "cluster_id", "mapping_type"],
    )
    write_tsv(out_dir / "audit" / "missing_original_entities.tsv", missing_original_rows, ["original_entity_id"])
    write_tsv(out_dir / "audit" / "original_entities_with_multiple_re.tsv", multi_re_rows, ["original_entity_id", "real_entity_count", "real_entity_ids"])
    write_tsv(out_dir / "audit" / "real_entities_without_original_entity.tsv", re_without_original_rows, ["real_entity_id"])
    write_tsv(out_dir / "audit" / "duplicate_temporary_assignments.tsv", duplicate_temp_assignments, ["temporary_entity_id", "real_entity_id"])

    origin_counts: dict[str, int] = defaultdict(int)
    for row in entity_rows:
        origin_counts[row["origin_type"]] += 1
    summary = {
        "created_at": now_utc(),
        "real_entity_count": len(entity_rows),
        "temporary_entity_count": len(temp_rows),
        "original_entity_count": len(all_original_ids),
        "a_to_re_mapping_count": len(a_mapping_rows),
        "temporary_to_re_mapping_count": len(temp_mapping_rows),
        "missing_original_entity_count": len(missing_original_rows),
        "original_entities_with_multiple_re_count": len(multi_re_rows),
        "real_entities_without_original_entity_count": len(re_without_original_rows),
        "duplicate_temporary_assignment_count": len(duplicate_temp_assignments),
        "origin_type_counts": dict(sorted(origin_counts.items())),
        "override_final_states": states,
        "outputs": {
            "entity_index": str(out_dir / "entity_index.tsv"),
            "a_to_re_mapping": str(out_dir / "source_mappings" / "a_to_re_mapping.tsv"),
            "temporary_to_re_mapping": str(out_dir / "source_mappings" / "temporary_to_re_mapping.tsv"),
            "missing_original_entities": str(out_dir / "audit" / "missing_original_entities.tsv"),
            "original_entities_with_multiple_re": str(out_dir / "audit" / "original_entities_with_multiple_re.tsv"),
            "real_entities_without_original_entity": str(out_dir / "audit" / "real_entities_without_original_entity.tsv"),
            "duplicate_temporary_assignments": str(out_dir / "audit" / "duplicate_temporary_assignments.tsv"),
        },
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--completed-round", action="append", default=[], metavar="CLUSTER=ROUND")
    parser.add_argument("--classes", default="s01,s02,s03,s04,s05,s06,s07,s08,s09,s10")
    parser.add_argument("--full-work-dir", default=str(FULL_WORK_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
