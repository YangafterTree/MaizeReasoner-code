#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path


csv.field_size_limit(sys.maxsize)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="")
    tmp_path.replace(path)


def write_entity_json(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8", newline="")
    return str(path)


def load_similarity_map(similarity_path: Path) -> dict[str, list[str]]:
    grouped: dict[str, list[tuple[float, str]]] = defaultdict(list)
    with similarity_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            grouped[row["entity_id"]].append((float(row["similarity"]), row["similar_entity_id"]))
    return {
        entity_id: [similar_id for _, similar_id in sorted(values, key=lambda item: (-item[0], item[1]))]
        for entity_id, values in grouped.items()
    }


def load_block_map(member_path: Path) -> dict[str, str]:
    block_by_entity: dict[str, str] = {}
    with member_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            entity_id = row["entity_id"]
            block_id = row["block_id"]
            previous = block_by_entity.get(entity_id)
            if previous is not None and previous != block_id:
                raise ValueError(f"entity appears in multiple blocks: {entity_id} {previous} {block_id}")
            block_by_entity[entity_id] = block_id
    return block_by_entity


def load_block_sizes(block_path: Path) -> dict[str, int]:
    sizes = {}
    with block_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            sizes[row["block_id"]] = int(row["entity_count"])
    return sizes


def backfill_entities(repo_root: Path) -> dict[str, object]:
    entity_root = repo_root / "KG" / "Entity"
    index_path = entity_root / "entity_index.jsonl"
    kg_other = repo_root / "KG" / "other"
    kg_audit = repo_root / "KG_audit"
    kg_audit.mkdir(parents=True, exist_ok=True)

    similar_by_entity = load_similarity_map(kg_other / "entity_similarities.tsv")
    block_by_entity = load_block_map(kg_other / "entity_similarity_block_members.tsv")
    block_sizes = load_block_sizes(kg_other / "entity_similarity_blocks.tsv")

    index_tmp = index_path.with_name(index_path.name + ".tmp")
    audit_tmp = kg_audit / "entity_similarity_entity_backfill_audit.tsv.tmp"
    audit_path = kg_audit / "entity_similarity_entity_backfill_audit.tsv"
    status_path = repo_root / "runs" / "entity_similarity" / "backfill_status.json"

    total_entities = 0
    entities_with_similar = 0
    entities_with_block = 0
    missing_entity_files = 0
    written_entity_files = 0
    queued_entity_files = 0
    block_without_similarity = 0
    similarity_without_block = 0
    max_similar_count = 0
    total_similar_refs = 0

    audit_fields = [
        "entity_id",
        "entity_similarity_block_id",
        "similar_entity_count",
        "status",
    ]

    pending: set[Future[str]] = set()

    def collect_done(done: set[Future[str]]) -> None:
        nonlocal written_entity_files
        for future in done:
            future.result()
            written_entity_files += 1

    def wait_for_slot(max_pending: int) -> None:
        nonlocal pending
        if len(pending) < max_pending:
            return
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        collect_done(done)

    with ThreadPoolExecutor(max_workers=16) as executor, index_path.open(
        "r", encoding="utf-8"
    ) as index_handle, index_tmp.open("w", encoding="utf-8", newline="") as index_out, audit_tmp.open(
        "w", encoding="utf-8", newline=""
    ) as audit_handle:
        audit_writer = csv.DictWriter(audit_handle, fieldnames=audit_fields, delimiter="\t", lineterminator="\n")
        audit_writer.writeheader()

        for line in index_handle:
            if not line.strip():
                continue
            record = json.loads(line)
            entity_id = record["entity_id"]
            similar_ids = similar_by_entity.get(entity_id, [])
            block_id = block_by_entity.get(entity_id)
            if block_id is None:
                block_value = None
            else:
                block_value = block_id

            record["entity_similarity_block_id"] = block_value
            record["similar_entity_ids"] = similar_ids

            similar_count = len(similar_ids)
            if similar_count:
                entities_with_similar += 1
            if block_id is not None:
                entities_with_block += 1
            if block_id is not None and not similar_count:
                block_without_similarity += 1
            if similar_count and block_id is None:
                similarity_without_block += 1
            max_similar_count = max(max_similar_count, similar_count)
            total_similar_refs += similar_count
            total_entities += 1

            compact_json = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            index_out.write(compact_json + "\n")

            entity_json_path = entity_root / entity_id / "entity.json"
            if not entity_json_path.exists():
                missing_entity_files += 1
                status = "missing_entity_file"
            else:
                pretty_json = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
                wait_for_slot(4096)
                pending.add(executor.submit(write_entity_json, entity_json_path, pretty_json))
                queued_entity_files += 1
                status = "ok"

            audit_writer.writerow(
                {
                    "entity_id": entity_id,
                    "entity_similarity_block_id": block_id or "",
                    "similar_entity_count": str(similar_count),
                    "status": status,
                }
            )

            if total_entities % 10000 == 0:
                if pending:
                    done, pending = wait(pending, timeout=0, return_when=FIRST_COMPLETED)
                    collect_done(done)
                atomic_write_text(
                    status_path,
                    json.dumps(
                        {
                            "stage": "running",
                            "updated_at": utc_now(),
                            "processed_entities": total_entities,
                            "queued_entity_files": queued_entity_files,
                            "written_entity_files": written_entity_files,
                            "entities_with_similar": entities_with_similar,
                            "entities_with_block": entities_with_block,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                )

        if pending:
            done, pending = wait(pending)
            collect_done(done)

    index_tmp.replace(index_path)
    audit_tmp.replace(audit_path)

    expected_entities = json.loads((entity_root / "manifest.json").read_text(encoding="utf-8"))["entity_count"]
    if total_entities != expected_entities:
        raise ValueError(f"unexpected entity count {total_entities}, expected {expected_entities}")
    if missing_entity_files:
        raise ValueError(f"missing entity files: {missing_entity_files}")
    if similarity_without_block:
        raise ValueError(f"entities with similarity but no block: {similarity_without_block}")
    if block_without_similarity:
        raise ValueError(f"entities with block but no similarity: {block_without_similarity}")
    for entity_id, similar_ids in similar_by_entity.items():
        block_id = block_by_entity.get(entity_id)
        if block_id is None:
            raise ValueError(f"similar entity has no block: {entity_id}")
        if len(similar_ids) > block_sizes[block_id] - 1:
            raise ValueError(f"too many similar entities for block: {entity_id}")

    summary = {
        "created_at": utc_now(),
        "entity_count": total_entities,
        "written_entity_files": written_entity_files,
        "queued_entity_files": queued_entity_files,
        "missing_entity_files": missing_entity_files,
        "entities_with_similar": entities_with_similar,
        "entities_with_block": entities_with_block,
        "entities_without_similar": total_entities - entities_with_similar,
        "entities_without_block": total_entities - entities_with_block,
        "total_similar_entity_refs": total_similar_refs,
        "max_similar_entity_count": max_similar_count,
        "block_count": len(block_sizes),
        "fields_added": ["entity_similarity_block_id", "similar_entity_ids"],
        "source_files": {
            "similarities": str(kg_other / "entity_similarities.tsv"),
            "block_members": str(kg_other / "entity_similarity_block_members.tsv"),
            "blocks": str(kg_other / "entity_similarity_blocks.tsv"),
        },
        "outputs": {
            "entity_index": str(index_path),
            "entity_files_root": str(entity_root),
            "audit": str(audit_path),
        },
    }
    manifest_path = kg_audit / "entity_similarity_entity_backfill_manifest.json"
    atomic_write_text(manifest_path, json.dumps(summary, indent=2, sort_keys=True) + "\n")
    atomic_write_text(
        status_path,
        json.dumps({"stage": "complete", "updated_at": utc_now(), **summary}, indent=2, sort_keys=True) + "\n",
    )
    return summary


def main() -> None:
    summary = backfill_entities(Path.cwd())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
