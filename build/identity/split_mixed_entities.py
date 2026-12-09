#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from functools import cache
import re
import shutil
import time
from collections import Counter
import os
from pathlib import Path


csv.field_size_limit(2**31 - 1)

ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DATABASE = ROOT / "paper_database"
ENTITY_ROOT = DATABASE / "entities"
RE_INDEX = ENTITY_ROOT / "_work/source_entities/entity_index.tsv"
RE_TO_ME = ENTITY_ROOT / "ME/source_mappings/re_to_me_mapping.tsv"
ME_INDEX = ENTITY_ROOT / "ME/entity_index.tsv"
OLD_INDEX = DATABASE / "embedding/entity_embedding_index_full.tsv"
OUT_DIR = ENTITY_ROOT / "_work/content_types"

@cache
def load_class_names():
    path = (DATABASE / "clusters") / "semantic_class_definitions.json"
    definitions = json.loads(path.read_text(encoding="utf-8"))
    return {key: value["name"] if isinstance(value, dict) else value for key, value in definitions.items()}


RE_FIELDS = [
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

REPAIR_FIELDS = RE_FIELDS + [
    "type_repair_status",
    "proper_original_entity_ids",
    "generic_original_entity_ids",
    "combination_original_entity_ids",
    "missing_original_entity_ids",
    "proper_original_entity_count",
    "generic_original_entity_count",
    "combination_original_entity_count",
    "missing_original_entity_count",
]

SPLIT_ME_FIELDS = [
    "me_entity_id",
    "entity_name",
    "aliases",
    "definition",
    "class_id",
    "class_name",
    "content_type",
    "special_type",
    "library_mapping",
    "library_mapping_ids",
    "entity_type",
    "source_problem_re_id",
    "source_content_type_group",
    "source_original_entity_ids",
    "source_original_entity_count",
    "materialization_rule",
]

PROBLEM_TO_ME_FIELDS = [
    "problem_real_entity_id",
    "repair_me_entity_id",
    "content_type_group",
    "source_original_entity_ids",
    "source_original_entity_count",
]

ORIGINAL_TO_ME_FIELDS = [
    "original_entity_id",
    "problem_real_entity_id",
    "repair_me_entity_id",
    "content_type_group",
]


def reset_output_dir() -> None:
    resolved = OUT_DIR.resolve()
    expected_parent = (ENTITY_ROOT / "_work").resolve()
    if resolved.parent != expected_parent or resolved.name != "content_types":
        raise RuntimeError(f"refusing to clear unexpected path: {resolved}")
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "problem_repository").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "repair_me/source_mappings").mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "audit").mkdir(parents=True, exist_ok=True)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clean_text(value: object) -> str:
    return " ".join(str(value or "").replace("\t", " ").split())


def split_values(value: object) -> list[str]:
    if value is None:
        return []
    raw = re.split(r"[;|]", str(value))
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = clean_text(item)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def unique_join(values: list[str], sep: str = "; ") -> str:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = clean_text(value)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return sep.join(out)


def content_tokens(value: str) -> list[str]:
    return [item for item in split_values(value) if item in {"proper_noun", "generic_name"}]


def has_content_type_combination(value: str) -> bool:
    tokens = set(content_tokens(value))
    return "proper_noun" in tokens and "generic_name" in tokens


def source_group_status(proper_ids: list[str], generic_ids: list[str], missing_ids: list[str]) -> str:
    if proper_ids and generic_ids:
        return "combination"
    if proper_ids:
        return "proper"
    if generic_ids:
        return "generic"
    if missing_ids:
        return "unknown"
    return "unknown"


def repaired_content_type_from_status(status: str) -> str:
    if status == "proper":
        return "proper_noun"
    if status == "generic":
        return "generic_name"
    if status == "combination":
        return "combination"
    return "none"


def infer_entity_type(class_id: str, special_type: str) -> str:
    special = clean_text(special_type).casefold()
    if special == "gene" or class_id in {"s01", "s02"}:
        return "gene"
    if special == "protein" or class_id in {"s03", "s04"}:
        return "protein"
    return "other"


def normalize_special_type(values: list[str], class_id: str) -> str:
    clean = [item for item in unique_join(values).split("; ") if item]
    if not clean:
        if class_id in {"s01", "s02"}:
            return "gene"
        if class_id in {"s03", "s04"}:
            return "protein"
        return "none"
    normalized = sorted({item.casefold() for item in clean})
    if len(normalized) == 1:
        return normalized[0]
    if "gene" in normalized and "protein" not in normalized:
        return "gene"
    if "protein" in normalized and "gene" not in normalized:
        return "protein"
    if normalized == ["none"]:
        return "none"
    return "combination"


def normalize_database_mapping(values: list[str]) -> str:
    normalized = {clean_text(value).casefold() for value in values if clean_text(value)}
    if "yes" in normalized:
        return "yes"
    if "no" in normalized:
        return "no"
    return "no"


def sort_key_id(value: str) -> tuple[str, int]:
    match = re.search(r"(\d+)$", value or "")
    return ((value or "")[:2], int(match.group(1)) if match else -1)


def name_quality_score(value: str) -> tuple[int, int, str]:
    text = clean_text(value)
    low = text.casefold()
    score = 0
    if not text:
        score += 10000
    if len(text) > 120:
        score += 100
    if re.search(r"\b(source context|denotes|figure|table)\b", low):
        score += 100
    if text.endswith("s") and len(text) > 4:
        score += 3
    if re.search(r"[A-Z]", text) and re.search(r"[a-z]", text):
        score -= 2
    return (score, len(text), low)


def choose_name(rows: list[dict[str, str]], fallback: str) -> str:
    names = [row.get("entity_name", "") for row in rows]
    names = [clean_text(item) for item in names if clean_text(item)]
    if not names:
        return fallback
    return sorted(names, key=name_quality_score)[0]


def merge_aliases(rows: list[dict[str, str]], entity_name: str) -> str:
    values: list[str] = []
    for row in rows:
        values.append(row.get("entity_name", ""))
        values.extend(split_values(row.get("aliases", "")))
    return unique_join([item for item in values if item.casefold() != entity_name.casefold()])


def merge_definitions(rows: list[dict[str, str]], max_chars: int = 50000) -> str:
    out: list[str] = []
    total = 0
    seen: set[str] = set()
    for row in rows:
        definition = clean_text(row.get("definition", ""))
        if not definition:
            continue
        key = re.sub(r"[^a-z0-9]+", " ", definition.casefold()).strip()
        if key in seen:
            continue
        seen.add(key)
        if total + len(definition) + 1 > max_chars:
            out.append(
                f"[Definition concatenation truncated after {len(out)} unique definitions; "
                f"{len(rows)} source original entities are preserved in source_original_entity_ids.]"
            )
            break
        out.append(definition)
        total += len(definition) + 1
    return " ".join(out)


def next_me_start() -> int:
    max_seen = 0
    with ME_INDEX.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            match = re.search(r"ME(\d+)$", row.get("me_entity_id", ""))
            if match:
                max_seen = max(max_seen, int(match.group(1)))
    return max_seen + 1


def me_id(number: int) -> str:
    return f"ME{number:08d}"


def load_mapped_re_ids() -> set[str]:
    mapped: set[str] = set()
    with RE_TO_ME.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            mapped.add(row["real_entity_id"])
    return mapped


def read_re_rows(mapped_re_ids: set[str]) -> tuple[list[dict[str, str]], set[str], Counter]:
    direct_rows: list[dict[str, str]] = []
    needed_original_ids: set[str] = set()
    stats: Counter = Counter()
    with RE_INDEX.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row["real_entity_id"] in mapped_re_ids:
                continue
            direct_rows.append(row)
            stats["direct_re_count"] += 1
            current_mixed = has_content_type_combination(row.get("content_type", ""))
            empty_core = not row.get("content_type", "").strip()
            empty_core = empty_core or not row.get("special_type", "").strip()
            empty_core = empty_core or not row.get("class_name", "").strip()
            empty_core = empty_core or not row.get("database_mapping", "").strip()
            if current_mixed:
                stats["current_mixed_content_type_re_count"] += 1
            if empty_core:
                stats["empty_core_field_re_count"] += 1
            if current_mixed or empty_core:
                needed_original_ids.update(split_values(row.get("source_original_entity_ids", "")))
    return direct_rows, needed_original_ids, stats


def load_original_rows(needed_original_ids: set[str]) -> tuple[dict[str, dict[str, str]], set[str]]:
    found: dict[str, dict[str, str]] = {}
    with OLD_INDEX.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            entity_id = row.get("entity_id", "")
            if entity_id in needed_original_ids:
                found[entity_id] = {
                    "entity_id": entity_id,
                    "paper_id": row.get("paper_id", ""),
                    "entity_name": row.get("entity_name", ""),
                    "aliases": row.get("aliases", ""),
                    "definition": row.get("definition", ""),
                    "content_type": row.get("content_type", ""),
                    "special_type": row.get("special_type", ""),
                    "database_mapping": row.get("database_mapping", ""),
                }
                if len(found) == len(needed_original_ids):
                    break
    return found, needed_original_ids - set(found)


def source_type_groups(row: dict[str, str], original_rows: dict[str, dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    groups = {"proper_noun": [], "generic_name": [], "missing": []}
    for original_id in split_values(row.get("source_original_entity_ids", "")):
        original = original_rows.get(original_id)
        if not original:
            groups["missing"].append({"entity_id": original_id})
            continue
        tokens = content_tokens(original.get("content_type", ""))
        if "proper_noun" in tokens:
            groups["proper_noun"].append(original)
        elif "generic_name" in tokens:
            groups["generic_name"].append(original)
        else:
            groups["missing"].append(original)
    return groups


def repair_row(row: dict[str, str], groups: dict[str, list[dict[str, str]]]) -> dict[str, str]:
    proper_ids = [item["entity_id"] for item in groups["proper_noun"]]
    generic_ids = [item["entity_id"] for item in groups["generic_name"]]
    missing_ids = [item.get("entity_id", "") for item in groups["missing"] if item.get("entity_id", "")]
    status = source_group_status(proper_ids, generic_ids, missing_ids)
    repaired = dict(row)
    current_mixed = has_content_type_combination(row.get("content_type", ""))
    empty_content = not row.get("content_type", "").strip()
    empty_special = not row.get("special_type", "").strip()
    empty_class = not row.get("class_name", "").strip()
    empty_database = not row.get("database_mapping", "").strip()

    if empty_content or current_mixed:
        repaired["content_type"] = repaired_content_type_from_status(status)
    if empty_special:
        repaired["special_type"] = normalize_special_type(
            [item.get("special_type", "") for item in groups["proper_noun"] + groups["generic_name"]],
            row.get("class_id", ""),
        )
    if empty_class:
        repaired["class_name"] = load_class_names().get(row.get("class_id", ""), "")
    if empty_database:
        repaired["database_mapping"] = normalize_database_mapping(
            [item.get("database_mapping", "") for item in groups["proper_noun"] + groups["generic_name"]]
        )
    if current_mixed:
        repaired["type_repair_status"] = "problem_combination_from_existing_re"
    elif empty_content and status == "combination":
        repaired["type_repair_status"] = "problem_combination_after_empty_fill"
    elif empty_content:
        repaired["type_repair_status"] = f"empty_filled_as_{status}"
    else:
        repaired["type_repair_status"] = "not_affected"
    repaired["proper_original_entity_ids"] = ";".join(proper_ids)
    repaired["generic_original_entity_ids"] = ";".join(generic_ids)
    repaired["combination_original_entity_ids"] = ";".join(proper_ids + generic_ids) if proper_ids and generic_ids else ""
    repaired["missing_original_entity_ids"] = ";".join(missing_ids)
    repaired["proper_original_entity_count"] = str(len(proper_ids))
    repaired["generic_original_entity_count"] = str(len(generic_ids))
    repaired["combination_original_entity_count"] = str(len(proper_ids) + len(generic_ids)) if proper_ids and generic_ids else "0"
    repaired["missing_original_entity_count"] = str(len(missing_ids))
    return repaired


def write_tsv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_split_me(problem_rows: list[dict[str, str]], original_rows: dict[str, dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    repair_me_rows: list[dict[str, str]] = []
    problem_to_me_rows: list[dict[str, str]] = []
    original_to_me_rows: list[dict[str, str]] = []
    unsplittable_rows: list[dict[str, str]] = []
    next_number = next_me_start()
    for problem in problem_rows:
        groups = source_type_groups(problem, original_rows)
        emitted = 0
        for content_type in ("proper_noun", "generic_name"):
            rows = groups[content_type]
            if not rows:
                continue
            repair_me_id = me_id(next_number)
            next_number += 1
            emitted += 1
            entity_name = choose_name(rows, problem.get("entity_name", ""))
            special_type = normalize_special_type([row.get("special_type", "") for row in rows], problem.get("class_id", ""))
            source_original_ids = [row["entity_id"] for row in rows]
            repair_me_rows.append(
                {
                    "me_entity_id": repair_me_id,
                    "entity_name": entity_name,
                    "aliases": merge_aliases(rows, entity_name),
                    "definition": merge_definitions(rows),
                    "class_id": problem.get("class_id", ""),
                    "class_name": problem.get("class_name", "") or load_class_names().get(problem.get("class_id", ""), ""),
                    "content_type": content_type,
                    "special_type": special_type,
                    "library_mapping": "none",
                    "library_mapping_ids": "none",
                    "entity_type": infer_entity_type(problem.get("class_id", ""), special_type),
                    "source_problem_re_id": problem["real_entity_id"],
                    "source_content_type_group": content_type,
                    "source_original_entity_ids": ";".join(source_original_ids),
                    "source_original_entity_count": str(len(source_original_ids)),
                    "materialization_rule": "split_mixed_re_by_original_content_type_within_re",
                }
            )
            problem_to_me_rows.append(
                {
                    "problem_real_entity_id": problem["real_entity_id"],
                    "repair_me_entity_id": repair_me_id,
                    "content_type_group": content_type,
                    "source_original_entity_ids": ";".join(source_original_ids),
                    "source_original_entity_count": str(len(source_original_ids)),
                }
            )
            for original_id in source_original_ids:
                original_to_me_rows.append(
                    {
                        "original_entity_id": original_id,
                        "problem_real_entity_id": problem["real_entity_id"],
                        "repair_me_entity_id": repair_me_id,
                        "content_type_group": content_type,
                    }
                )
        if emitted == 0:
            unsplittable_rows.append(problem)
    return repair_me_rows, problem_to_me_rows, original_to_me_rows, unsplittable_rows


def main() -> None:
    reset_output_dir()
    mapped_re_ids = load_mapped_re_ids()
    direct_rows, needed_original_ids, initial_stats = read_re_rows(mapped_re_ids)
    original_rows, missing_original_ids = load_original_rows(needed_original_ids)

    non_problem_rows: list[dict[str, str]] = []
    problem_rows: list[dict[str, str]] = []
    annotation_rows: list[dict[str, str]] = []
    status_counter: Counter = Counter()
    class_counter: Counter = Counter()
    origin_counter: Counter = Counter()

    for row in direct_rows:
        current_mixed = has_content_type_combination(row.get("content_type", ""))
        empty_core = not row.get("content_type", "").strip()
        empty_core = empty_core or not row.get("special_type", "").strip()
        empty_core = empty_core or not row.get("class_name", "").strip()
        empty_core = empty_core or not row.get("database_mapping", "").strip()
        if current_mixed or empty_core:
            groups = source_type_groups(row, original_rows)
            repaired = repair_row(row, groups)
            annotation_rows.append(repaired)
        else:
            repaired = dict(row)
            repaired.update(
                {
                    "type_repair_status": "not_affected",
                    "proper_original_entity_ids": "",
                    "generic_original_entity_ids": "",
                    "combination_original_entity_ids": "",
                    "missing_original_entity_ids": "",
                    "proper_original_entity_count": "0",
                    "generic_original_entity_count": "0",
                    "combination_original_entity_count": "0",
                    "missing_original_entity_count": "0",
                }
            )
        if repaired.get("content_type") == "combination":
            problem_rows.append(repaired)
            class_counter[(repaired.get("class_id", ""), repaired.get("class_name", ""))] += 1
            origin_counter[repaired.get("origin_type", "")] += 1
        else:
            non_problem_rows.append(repaired)
        status_counter[repaired.get("type_repair_status", "")] += 1

    repair_me_rows, problem_to_me_rows, original_to_me_rows, unsplittable_rows = build_split_me(problem_rows, original_rows)

    write_tsv(OUT_DIR / "direct_re_index_type_filled_non_problem.tsv", non_problem_rows, REPAIR_FIELDS)
    write_tsv(OUT_DIR / "type_repair_annotation.tsv", annotation_rows, REPAIR_FIELDS)
    write_tsv(OUT_DIR / "problem_repository/problem_re_index.tsv", problem_rows, REPAIR_FIELDS)
    write_tsv(OUT_DIR / "problem_repository/unsplittable_problem_re.tsv", unsplittable_rows, REPAIR_FIELDS)
    write_tsv(OUT_DIR / "repair_me/split_me_entity_index.tsv", repair_me_rows, SPLIT_ME_FIELDS)
    write_tsv(OUT_DIR / "repair_me/source_mappings/problem_re_to_repair_me_mapping.tsv", problem_to_me_rows, PROBLEM_TO_ME_FIELDS)
    write_tsv(OUT_DIR / "repair_me/source_mappings/original_to_repair_me_mapping.tsv", original_to_me_rows, ORIGINAL_TO_ME_FIELDS)
    write_tsv(
        OUT_DIR / "audit/missing_original_entity_ids.tsv",
        [{"original_entity_id": item} for item in sorted(missing_original_ids)],
        ["original_entity_id"],
    )

    summary = {
        "created_at": now_utc(),
        "inputs": {
            "re_index": str(RE_INDEX),
            "re_to_me": str(RE_TO_ME),
            "old_index": str(OLD_INDEX),
        },
        "outputs": {
            "direct_re_index_type_filled_non_problem": str(OUT_DIR / "direct_re_index_type_filled_non_problem.tsv"),
            "type_repair_annotation": str(OUT_DIR / "type_repair_annotation.tsv"),
            "problem_re_index": str(OUT_DIR / "problem_repository/problem_re_index.tsv"),
            "split_me_entity_index": str(OUT_DIR / "repair_me/split_me_entity_index.tsv"),
            "problem_re_to_repair_me_mapping": str(OUT_DIR / "repair_me/source_mappings/problem_re_to_repair_me_mapping.tsv"),
            "original_to_repair_me_mapping": str(OUT_DIR / "repair_me/source_mappings/original_to_repair_me_mapping.tsv"),
        },
        "rules": {
            "empty_core_fields": "Trace RE to original paper entities and fill class_name, content_type, special_type, and database_mapping from original source fields.",
            "three_source_fields": "proper_original_entity_ids, generic_original_entity_ids, and combination_original_entity_ids record source partitioning.",
            "combination_handling": "After empty-field repair, RE rows with both proper_noun and generic_name sources are moved to the problem repository.",
            "split_me": "Each problem RE is split only within that RE by original content_type. No cross-RE or cross-type merge is allowed.",
        },
        "counts": {
            **dict(initial_stats),
            "needed_original_id_count": len(needed_original_ids),
            "loaded_original_id_count": len(original_rows),
            "missing_original_id_count": len(missing_original_ids),
            "non_problem_direct_re_count": len(non_problem_rows),
            "problem_re_count": len(problem_rows),
            "repair_annotation_row_count": len(annotation_rows),
            "repair_me_count": len(repair_me_rows),
            "problem_to_repair_me_row_count": len(problem_to_me_rows),
            "original_to_repair_me_row_count": len(original_to_me_rows),
            "unsplittable_problem_re_count": len(unsplittable_rows),
        },
        "status_counts": dict(status_counter),
        "problem_class_distribution": [
            {"class_id": key[0], "class_name": key[1], "count": value}
            for key, value in class_counter.most_common()
        ],
        "problem_origin_distribution": dict(origin_counter),
        "repair_me_content_type_counts": dict(Counter(row["content_type"] for row in repair_me_rows)),
        "repair_me_special_type_counts": dict(Counter(row["special_type"] for row in repair_me_rows)),
    }
    (OUT_DIR / "audit/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
