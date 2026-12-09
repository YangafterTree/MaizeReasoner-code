#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = DB_DIR / "entities/_work/ds_cluster_merge_full_sharded"

sys.path.insert(0, str(SCRIPT_DIR))
import cluster_identity as cluster_review  # noqa: E402


csv.field_size_limit(sys.maxsize)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def strip_fence(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    return text


def find_key_value_start(text: str, key: str) -> int:
    match = re.search(rf'"{re.escape(key)}"\s*:', text)
    if not match:
        return -1
    pos = match.end()
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def json_string_value(text: str, key: str, default: str = "") -> str:
    start = find_key_value_start(text, key)
    if start < 0 or start >= len(text) or text[start] != '"':
        return default
    decoder = json.JSONDecoder()
    try:
        value, _ = decoder.raw_decode(text[start:])
    except json.JSONDecodeError:
        return default
    return str(value)


def scan_json_value_end(text: str, start: int) -> int:
    in_string = False
    escape = False
    stack: list[str] = []
    for pos in range(start, len(text)):
        ch = text[pos]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "[{":
            stack.append(ch)
        elif ch in "]}":
            if not stack:
                return pos
            opener = stack.pop()
            if (opener == "{" and ch != "}") or (opener == "[" and ch != "]"):
                raise json.JSONDecodeError("mismatched brackets", text, pos)
            if not stack:
                return pos + 1
    return -1


def complete_objects_from_array(text: str, key: str) -> list[dict]:
    start = find_key_value_start(text, key)
    if start < 0 or start >= len(text) or text[start] != "[":
        return []
    pos = start + 1
    objects: list[dict] = []
    while pos < len(text):
        while pos < len(text) and (text[pos].isspace() or text[pos] == ","):
            pos += 1
        if pos >= len(text) or text[pos] == "]":
            break
        if text[pos] != "{":
            pos += 1
            continue
        end = scan_json_value_end(text, pos)
        if end < 0:
            break
        snippet = text[pos:end]
        try:
            obj = json.loads(snippet)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            objects.append(obj)
        pos = end
    return objects


def complete_string_array(text: str, key: str) -> list[str]:
    start = find_key_value_start(text, key)
    if start < 0 or start >= len(text) or text[start] != "[":
        return []
    end = scan_json_value_end(text, start)
    if end < 0:
        return []
    try:
        value = json.loads(text[start:end])
    except json.JSONDecodeError:
        return []
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


def load_shard_index(work_dir: Path) -> dict[str, tuple[str, int]]:
    lookup: dict[str, tuple[str, int]] = {}
    with (work_dir / "shard_index.tsv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            lookup[row["cluster_id"]] = (row["shard_file"], int(row["line_number"]))
    return lookup


def payload_loader(work_dir: Path, shard_index: dict[str, tuple[str, int]]):
    cache: dict[str, dict[str, dict]] = {}

    def load(cluster_id: str) -> dict | None:
        info = shard_index.get(cluster_id)
        if not info:
            return None
        shard_file, _ = info
        if shard_file not in cache:
            payloads: dict[str, dict] = {}
            path = work_dir / "inputs_shards" / shard_file
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    payload = json.loads(line)
                    payloads[str(payload.get("cluster_id", ""))] = payload
            cache[shard_file] = payloads
        return cache[shard_file].get(cluster_id)

    return load


def parsed_cluster_ids(path: Path) -> set[str]:
    out = set()
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            cluster_id = record.get("cluster_id")
            if cluster_id:
                out.add(str(cluster_id))
    return out


def classify_failure(error: str) -> str:
    if "Expecting" in error and "delimiter" in error:
        return "format_fault_bad_delimiter"
    if "Unterminated string" in error:
        return "truncated_or_unclosed_string"
    return "other"


def repair_record(failure: dict, payload: dict) -> tuple[dict | None, dict]:
    raw_content = strip_fence(failure.get("raw_content") or "")
    raw_groups = complete_objects_from_array(raw_content, "merge_groups")
    raw_do_not = complete_string_array(raw_content, "do_not_merge_entity_ids")
    cluster_id = json_string_value(raw_content, "cluster_id", failure.get("cluster_id", ""))
    result = {
        "cluster_id": cluster_id,
        "merge_groups": raw_groups,
        "do_not_merge_entity_ids": raw_do_not,
        "notes": "Locally repaired from malformed DeepSeek JSON by preserving complete merge groups and assigning all remaining input entities to do_not_merge_entity_ids.",
    }
    repaired = cluster_review.repair_output(payload, result)
    issues = cluster_review.validate_output(payload, repaired)
    for group in repaired.get("merge_groups", []):
        if len(group.get("source_temporary_entity_ids", [])) >= 2 and not str(group.get("merge_reason", "")).strip():
            issues.append("merge_reason is missing or empty")
    meta = {
        "cluster_id": failure.get("cluster_id"),
        "class_id": failure.get("class_id"),
        "entity_count": failure.get("entity_count"),
        "raw_complete_group_count": len(raw_groups),
        "repaired_merge_group_count": len(repaired.get("merge_groups", [])),
        "repaired_do_not_count": len(repaired.get("do_not_merge_entity_ids", [])),
        "issues": issues,
    }
    if issues:
        return None, meta
    parsed_record = {
        "created_at": now_utc(),
        "cluster_id": failure.get("cluster_id"),
        "class_id": failure.get("class_id"),
        "entity_count": failure.get("entity_count"),
        "status": "format_repaired",
        "issues": [],
        "parsed": repaired,
        "repair": {
            "method": "preserve_complete_merge_groups_from_malformed_json",
            "raw_complete_group_count": len(raw_groups),
            "source_failure_error": failure.get("error", ""),
        },
    }
    return parsed_record, meta


def rewrite_failures_without_repaired(path: Path, repaired_ids: set[str]) -> int:
    if not path.exists() or not repaired_ids:
        return 0
    kept: list[str] = []
    removed = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                kept.append(line)
                continue
            if str(record.get("cluster_id", "")) in repaired_ids:
                removed += 1
            else:
                kept.append(line)
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(kept)
    return removed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--include-empty-group-repairs", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    repair_dir = work_dir / "format_repair"
    repair_dir.mkdir(parents=True, exist_ok=True)
    shard_index = load_shard_index(work_dir)
    load_payload = payload_loader(work_dir, shard_index)
    summary = {
        "created_at": now_utc(),
        "apply": args.apply,
        "candidate_count": 0,
        "repairable_count": 0,
        "skipped_existing_parsed_count": 0,
        "skipped_non_format_count": 0,
        "skipped_empty_group_count": 0,
        "unrepairable_count": 0,
        "applied_count": 0,
        "by_class": {},
    }
    preview_path = repair_dir / ("applied_format_repairs.jsonl" if args.apply else "preview_format_repairs.jsonl")
    report_path = repair_dir / ("applied_format_repair_report.jsonl" if args.apply else "preview_format_repair_report.jsonl")
    preview_path.unlink(missing_ok=True)
    report_path.unlink(missing_ok=True)

    repaired_by_failure_file: dict[Path, set[str]] = {}
    for failure_path in sorted((work_dir / "failure_shards").glob("*.failures.jsonl")):
        shard_name = failure_path.name.replace(".failures.jsonl", "")
        parsed_path = work_dir / "parsed_shards" / f"{shard_name}.parsed.jsonl"
        raw_path = work_dir / "raw_response_shards" / f"{shard_name}.raw.jsonl"
        already_parsed = parsed_cluster_ids(parsed_path)
        with failure_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                failure = json.loads(line)
                failure_type = classify_failure(failure.get("error", ""))
                if failure_type != "format_fault_bad_delimiter":
                    summary["skipped_non_format_count"] += 1
                    continue
                summary["candidate_count"] += 1
                cluster_id = str(failure.get("cluster_id", ""))
                if cluster_id in already_parsed:
                    summary["skipped_existing_parsed_count"] += 1
                    continue
                payload = load_payload(cluster_id)
                if payload is None:
                    summary["unrepairable_count"] += 1
                    append_jsonl(report_path, {**failure, "repair_status": "unrepairable_missing_payload"})
                    continue
                parsed_record, meta = repair_record(failure, payload)
                if parsed_record is None:
                    summary["unrepairable_count"] += 1
                    append_jsonl(report_path, {**failure, "repair_status": "unrepairable_validation_failed", "repair_meta": meta})
                    continue
                if meta["repaired_merge_group_count"] == 0 and not args.include_empty_group_repairs:
                    summary["skipped_empty_group_count"] += 1
                    append_jsonl(report_path, {**failure, "repair_status": "skipped_empty_group_repair", "repair_meta": meta})
                    continue
                summary["repairable_count"] += 1
                class_id = str(failure.get("class_id", ""))
                summary["by_class"][class_id] = summary["by_class"].get(class_id, 0) + 1
                append_jsonl(preview_path, parsed_record)
                append_jsonl(report_path, {**failure, "repair_status": "repairable", "repair_meta": meta})
                if args.apply:
                    raw_record = {
                        "created_at": parsed_record["created_at"],
                        "cluster_id": cluster_id,
                        "class_id": failure.get("class_id"),
                        "entity_count": failure.get("entity_count"),
                        "status": "format_repaired",
                        "issues": [],
                        "raw": failure.get("raw_response"),
                    }
                    append_jsonl(raw_path, raw_record)
                    append_jsonl(parsed_path, parsed_record)
                    repaired_by_failure_file.setdefault(failure_path, set()).add(cluster_id)
                    summary["applied_count"] += 1

    if args.apply:
        removed_total = 0
        for failure_path, ids in repaired_by_failure_file.items():
            removed_total += rewrite_failures_without_repaired(failure_path, ids)
        summary["removed_failure_records"] = removed_total

    summary["outputs"] = {"repairs": str(preview_path), "report": str(report_path)}
    summary_path = repair_dir / ("applied_format_repair_summary.json" if args.apply else "preview_format_repair_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
