#!/usr/bin/env python3
import csv
import json
from functools import cache
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np


csv.field_size_limit(sys.maxsize)

ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
CLUSTER_DIR = DB_DIR / "clusters"
OUT_DIR = CLUSTER_DIR / "mechanical_premerge_by_class"
INDEX_PATH = DB_DIR / "embedding/entity_embedding_index_full.tsv"
FINAL_CODES = CLUSTER_DIR / "entity_final_class_codes.npy"

@cache
def load_class_names():
    path = (CLUSTER_DIR) / "semantic_class_definitions.json"
    definitions = json.loads(path.read_text(encoding="utf-8"))
    return {key: value["name"] if isinstance(value, dict) else value for key, value in definitions.items()}


def write_status(stage, **extra):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {"stage": stage, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    data.update(extra)
    (OUT_DIR / "mechanical_premerge_by_class_status.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(data, ensure_ascii=False), flush=True)


def normalize_text(value):
    text = unicodedata.normalize("NFKC", value or "")
    text = text.lower()
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"[\u2018\u2019\u201c\u201d]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compact_key(value):
    return normalize_text(value).replace(" ", "")


def singular_key(value):
    words = normalize_text(value).split()
    if not words:
        return ""
    last = words[-1]
    if len(last) > 4 and last.endswith("ies"):
        words[-1] = last[:-3] + "y"
    elif len(last) > 3 and last.endswith("es"):
        words[-1] = last[:-2]
    elif len(last) > 3 and last.endswith("s"):
        words[-1] = last[:-1]
    return " ".join(words)


def alias_values(raw_aliases):
    return [x.strip() for x in (raw_aliases or "").split(";") if x.strip()]


def valid_key(key):
    return bool(key) and len(key) >= 2


def group_key(rule, value):
    if rule == "primary_name_exact":
        return normalize_text(value)
    if rule == "name_or_alias_exact":
        return normalize_text(value)
    if rule == "punctuation_or_spacing_variant":
        return compact_key(value)
    if rule == "singular_plural_variant":
        return singular_key(value)
    raise ValueError(rule)


def empty_class_writers(rule):
    handles = {}
    writers = {}
    fields = [
        "candidate_group_id",
        "class_id",
        "class_name",
        "rule",
        "match_key",
        "entity_count",
        "entity_ids",
        "entity_names",
    ]
    for code in range(1, 11):
        class_id = f"s{code:02d}"
        path = OUT_DIR / f"{class_id}_{rule}.tsv"
        handle = path.open("w", encoding="utf-8", newline="")
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        handles[class_id] = handle
        writers[class_id] = writer
    return handles, writers


def flush_groups(rule, buckets, writers, jsonl_handle, stats):
    group_no = Counter()
    for (class_id, key), records in buckets.items():
        if len(records) < 2:
            continue
        group_no[class_id] += 1
        candidate_group_id = f"{class_id}{rule.replace('_', '')[:8]}{group_no[class_id]:08d}"
        records = sorted(records, key=lambda x: x["entity_id"])
        payload = {
            "candidate_group_id": candidate_group_id,
            "class_id": class_id,
            "class_name": load_class_names()[class_id],
            "rule": rule,
            "match_key": key,
            "entity_count": len(records),
            "entities": records,
        }
        jsonl_handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        writers[class_id].writerow({
            "candidate_group_id": candidate_group_id,
            "class_id": class_id,
            "class_name": load_class_names()[class_id],
            "rule": rule,
            "match_key": key,
            "entity_count": len(records),
            "entity_ids": ";".join(x["entity_id"] for x in records),
            "entity_names": " | ".join(x["entity_name"] for x in records[:50]),
        })
        stats["candidate_group_count"] += 1
        stats["candidate_entity_mentions"] += len(records)
        stats[f"{class_id}_groups"] += 1
        stats[f"{class_id}_entity_mentions"] += len(records)


def build_rule(rule):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    codes = np.load(FINAL_CODES, mmap_mode="r")
    buckets = defaultdict(list)
    row_count = 0
    used_entity_count = 0
    with INDEX_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            row_count += 1
            row_id = int(row["row_id"])
            code = int(codes[row_id])
            if code < 1 or code > 10:
                continue
            class_id = f"s{code:02d}"
            names = [row["entity_name"]]
            if rule != "primary_name_exact":
                names.extend(alias_values(row["aliases"]))
            keys = sorted({group_key(rule, x) for x in names if valid_key(group_key(rule, x))})
            if not keys:
                continue
            record = {
                "source_entity_id": row["entity_id"],
                "entity_id": row["entity_id"],
                "entity_name": row["entity_name"],
                "aliases": alias_values(row["aliases"])[:20],
                "biological_definition": (row["definition"] or "")[:500],
            }
            for key in keys:
                buckets[(class_id, key)].append(record)
            used_entity_count += 1
            if row_count % 200000 == 0:
                write_status("rule_scan_running", rule=rule, row_count=row_count, used_entity_count=used_entity_count, bucket_count=len(buckets))

    stats = Counter()
    stats["input_rows"] = row_count
    stats["used_entity_count"] = used_entity_count
    stats["bucket_count"] = len(buckets)
    jsonl_path = OUT_DIR / f"{rule}.jsonl"
    handles, writers = empty_class_writers(rule)
    try:
        with jsonl_path.open("w", encoding="utf-8") as jout:
            flush_groups(rule, buckets, writers, jout, stats)
    finally:
        for handle in handles.values():
            handle.close()
    return dict(stats)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rules = [
        "primary_name_exact",
        "name_or_alias_exact",
        "punctuation_or_spacing_variant",
        "singular_plural_variant",
    ]
    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "whole semantic class; Q3 clusters are not used",
        "rules": {},
        "outputs": {
            "directory": str(OUT_DIR),
        },
    }
    for rule in rules:
        write_status("rule_start", rule=rule)
        summary["rules"][rule] = build_rule(rule)
        write_status("rule_done", rule=rule, stats=summary["rules"][rule])
    summary_path = OUT_DIR / "mechanical_premerge_by_class_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_status("complete", summary=summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
