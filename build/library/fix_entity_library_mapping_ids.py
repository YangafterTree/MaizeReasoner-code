#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
ENTITY_DIR = ROOT / "KG/Entity"
ENTITY_INDEX = ENTITY_DIR / "entity_index.jsonl"
AUDIT_DIR = ROOT / "KG_audit"
STAGE_DIR = ROOT / "runs/library_transfer"

GENE_MAP_FILE = AUDIT_DIR / "library_gene_id_mapping.tsv"
PROTEIN_MAP_FILE = AUDIT_DIR / "library_protein_id_mapping.tsv"
CHANGE_AUDIT = AUDIT_DIR / "entity_library_mapping_id_fix.tsv"
MISSING_AUDIT = AUDIT_DIR / "entity_library_mapping_id_unresolved.tsv"
SUMMARY_OUT = STAGE_DIR / "entity_library_mapping_id_fix_summary.json"

GENE_RE = re.compile(r"^G\d{8}$")
PROTEIN_RE = re.compile(r"^P\d{8}$")
DG_RE = re.compile(r"^DG\d{8}$")
DP_RE = re.compile(r"^DP\d{8}$")
OLD_ID_RE = re.compile(r"\b(?:G|P)\d{8}\b")


def load_mapping(path: Path, old_field: str, new_field: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            old_id = (row.get(old_field) or "").strip()
            new_id = (row.get(new_field) or "").strip()
            if old_id and new_id:
                mapping[old_id] = new_id
    return mapping


def as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    if "|" in text:
        return [part.strip() for part in text.split("|") if part.strip()]
    if ";" in text:
        return [part.strip() for part in text.split(";") if part.strip()]
    return [text]


def unique_keep_order(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def convert_ids(
    values: list[str],
    gene_map: dict[str, str],
    protein_map: dict[str, str],
) -> tuple[list[str], list[tuple[str, str]]]:
    converted: list[str] = []
    unresolved: list[tuple[str, str]] = []
    for value in values:
        if not value or value.lower() == "none":
            continue
        if DG_RE.match(value) or DP_RE.match(value):
            converted.append(value)
            continue
        if GENE_RE.match(value):
            target = gene_map.get(value)
            if target:
                converted.append(target)
            else:
                unresolved.append((value, "missing_gene_library_id"))
            continue
        if PROTEIN_RE.match(value):
            target = protein_map.get(value)
            if target:
                converted.append(target)
            else:
                unresolved.append((value, "missing_protein_library_id"))
            continue
        unresolved.append((value, "unknown_library_id_format"))
    converted = unique_keep_order(converted)
    return (converted if converted else ["none"], unresolved)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def main() -> None:
    gene_map = load_mapping(GENE_MAP_FILE, "source_gene_database_id", "library_gene_id")
    protein_map = load_mapping(PROTEIN_MAP_FILE, "source_protein_database_id", "library_protein_id")

    tmp_index = ENTITY_INDEX.with_suffix(".jsonl.tmp")
    stats: Counter[str] = Counter()
    unresolved_stats: Counter[str] = Counter()

    with ENTITY_INDEX.open("r", encoding="utf-8", errors="replace") as in_handle, tmp_index.open(
        "w", encoding="utf-8"
    ) as index_handle, CHANGE_AUDIT.open("w", encoding="utf-8", newline="") as change_handle, MISSING_AUDIT.open(
        "w", encoding="utf-8", newline=""
    ) as missing_handle:
        change_writer = csv.DictWriter(
            change_handle,
            delimiter="\t",
            fieldnames=["entity_id", "old_library_mapping_ids", "new_library_mapping_ids", "library_mapping"],
        )
        missing_writer = csv.DictWriter(
            missing_handle,
            delimiter="\t",
            fieldnames=["entity_id", "unresolved_library_id", "reason", "library_mapping"],
        )
        change_writer.writeheader()
        missing_writer.writeheader()

        for line in in_handle:
            if not line.strip():
                continue
            stats["entities_seen"] += 1
            record = json.loads(line)
            entity_id = record["entity_id"]
            old_values = as_list(record.get("library_mapping_ids"))
            new_values, unresolved = convert_ids(old_values, gene_map, protein_map)
            old_unique = unique_keep_order(old_values) if old_values else ["none"]

            if new_values == ["none"]:
                record["library_mapping"] = "none"
            record["library_mapping_ids"] = new_values

            if old_unique != new_values:
                stats["entities_changed"] += 1
                change_writer.writerow(
                    {
                        "entity_id": entity_id,
                        "old_library_mapping_ids": "|".join(old_unique),
                        "new_library_mapping_ids": "|".join(new_values),
                        "library_mapping": record.get("library_mapping", "none"),
                    }
                )
            for unresolved_id, reason in unresolved:
                unresolved_stats[reason] += 1
                missing_writer.writerow(
                    {
                        "entity_id": entity_id,
                        "unresolved_library_id": unresolved_id,
                        "reason": reason,
                        "library_mapping": record.get("library_mapping", "none"),
                    }
                )

            entity_path = ENTITY_DIR / entity_id / "entity.json"
            write_json(entity_path, record)
            index_handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

            if stats["entities_seen"] % 50000 == 0:
                progress = {
                    "entities_seen": stats["entities_seen"],
                    "entities_changed": stats["entities_changed"],
                    "unresolved": sum(unresolved_stats.values()),
                }
                SUMMARY_OUT.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    os.replace(tmp_index, ENTITY_INDEX)

    leak_counts = {"entity_index": 0, "sample_entity_files": 0}
    with ENTITY_INDEX.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if OLD_ID_RE.search(line):
                leak_counts["entity_index"] += 1

    for path in list(ENTITY_DIR.glob("E*/entity.json"))[:1000]:
        if OLD_ID_RE.search(path.read_text(encoding="utf-8", errors="replace")):
            leak_counts["sample_entity_files"] += 1

    summary = {
        "entities_seen": stats["entities_seen"],
        "entities_changed": stats["entities_changed"],
        "unresolved_total": sum(unresolved_stats.values()),
        "unresolved_by_reason": dict(sorted(unresolved_stats.items())),
        "old_id_leak_counts": leak_counts,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
