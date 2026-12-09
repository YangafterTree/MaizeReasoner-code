#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import shutil
import time
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
PAPERS_DIR = ROOT / "paper_database" / "papers"
INPUT_CACHE_DIR = (ROOT / "runs/paper_identity/inputs_cache") / "inputs"
REPAIRED_DIR = (ROOT / "runs/paper_identity/reviews") / "repaired"
AUDIT_DIR = (ROOT / "runs/paper_identity")


TEXT_FIELDS = {
    "entity_name.txt": "entity_name",
    "aliases.txt": "aliases",
    "biological_definition.txt": "biological_definition",
    "content_type.txt": "content_type",
    "special_type.txt": "special_type",
    "database_mapping.txt": "database_mapping",
    "source_entity_ids.txt": "source_entity_ids",
    "reference_ids.txt": "reference_ids",
    "mapping_source.txt": "mapping_source",
    "mapping_passage_points.txt": "mapping_passage_points",
    "reference_sentence_ids.txt": "reference_sentence_ids",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))


def clean_text(value: object) -> str:
    return " ".join(str(value or "").split())


def as_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [clean_text(item) for item in value if clean_text(item)]
    item = clean_text(value)
    return [item] if item else []


def unique_preserve(values: list[str]) -> list[str]:
    out = []
    seen = set()
    for value in values:
        item = clean_text(value)
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def text_value(value: object) -> str:
    if isinstance(value, list):
        return "\n".join(str(item) for item in value if str(item).strip())
    return str(value or "").strip()


def write_text(path: Path, value: object) -> None:
    path.write_text(text_value(value) + "\n", encoding="utf-8")


def enrich_entity(entity: dict, source_lookup: dict[str, dict]) -> dict:
    source_ids = as_list(entity.get("source_entity_ids"))
    source_entities = [source_lookup[source_id] for source_id in source_ids if source_id in source_lookup]
    passage_points = unique_preserve([str(source.get("passage_point_id", "")) for source in source_entities])
    reference_ids = []
    for source in source_entities:
        reference_ids.extend(as_list(source.get("reference_ids")))
    reference_ids.extend(as_list(entity.get("reference_ids")))
    enriched = dict(entity)
    enriched["mapping_source"] = source_ids
    enriched["mapping_passage_points"] = passage_points
    enriched["reference_sentence_ids"] = unique_preserve(reference_ids)
    enriched["reference_ids"] = unique_preserve(reference_ids)
    enriched["source_entity_ids"] = source_ids
    return enriched


def expected_complete(paper_dir: Path, paper_id: str, original_count: int, new_count: int, storage_mode: str) -> bool:
    entity_mapping_dir = paper_dir / "entity_mapping"
    manifest_path = entity_mapping_dir / "manifest.json"
    table_path = entity_mapping_dir / "entity_mapping_table.tsv"
    if not manifest_path.exists() or not table_path.exists():
        return False
    try:
        manifest = read_json(manifest_path)
    except Exception:
        return False
    if manifest.get("paper_id") != paper_id:
        return False
    if int(manifest.get("original_entity_count", -1)) != original_count:
        return False
    if int(manifest.get("new_entity_count", -1)) != new_count:
        return False
    if manifest.get("storage_mode") != storage_mode:
        return False
    return True


def replace_entity_mapping(paper_dir: Path, tmp_dir: Path, overwrite: bool) -> str:
    final_dir = paper_dir / "entity_mapping"
    if final_dir.exists():
        if not overwrite:
            raise RuntimeError(f"entity_mapping_exists:{final_dir}")
        backup_dir = paper_dir / f".entity_mapping_backup_before_transfer_{int(time.time())}"
        suffix = 1
        while backup_dir.exists():
            backup_dir = paper_dir / f".entity_mapping_backup_before_transfer_{int(time.time())}_{suffix}"
            suffix += 1
        final_dir.rename(backup_dir)
    tmp_dir.rename(final_dir)
    return str(final_dir)


def process_paper(repaired_path: Path, overwrite: bool, skip_complete: bool, storage_mode: str) -> dict:
    paper_id = repaired_path.name.replace(".repaired.json", "")
    paper_dir = PAPERS_DIR / paper_id
    input_path = INPUT_CACHE_DIR / f"{paper_id}.input.json"
    if not paper_dir.exists():
        return {"paper_id": paper_id, "status": "missing_paper_dir"}
    if not input_path.exists():
        return {"paper_id": paper_id, "status": "missing_input"}

    repaired = read_json(repaired_path)
    input_payload = read_json(input_path)
    original_entities = input_payload.get("source_entities", [])
    merged_entities = repaired.get("merged_entities", [])
    source_lookup = {source["source_entity_id"]: source for source in original_entities}
    original_count = len(source_lookup)
    new_count = len(merged_entities)

    if skip_complete and expected_complete(paper_dir, paper_id, original_count, new_count, storage_mode):
        return {
            "paper_id": paper_id,
            "status": "exists_complete",
            "original_entity_count": original_count,
            "new_entity_count": new_count,
        }

    tmp_dir = paper_dir / f"entity_mapping.__tmp_{os.getpid()}_{int(time.time() * 1000)}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    rows: list[tuple[str, str]] = []
    entity_records: list[dict] = []
    new_entity_ids = []
    mapped_original_ids = []

    try:
        for index, entity in enumerate(merged_entities, start=1):
            new_entity_id = f"{paper_id}E{index:04d}"
            new_entity_ids.append(new_entity_id)
            enriched = enrich_entity(entity, source_lookup)
            enriched["new_entity_id"] = new_entity_id
            if storage_mode == "folder":
                entity_dir = tmp_dir / new_entity_id
                entity_dir.mkdir()
                for filename, field in TEXT_FIELDS.items():
                    write_text(entity_dir / filename, enriched.get(field, ""))
            entity_records.append(
                {
                    "new_entity_id": new_entity_id,
                    "entity_name": enriched.get("entity_name", ""),
                    "aliases": enriched.get("aliases", []),
                    "biological_definition": enriched.get("biological_definition", ""),
                    "content_type": enriched.get("content_type", ""),
                    "special_type": enriched.get("special_type", ""),
                    "database_mapping": enriched.get("database_mapping", ""),
                    "source_entity_ids": enriched.get("source_entity_ids", []),
                    "reference_ids": enriched.get("reference_ids", []),
                    "mapping_source": enriched.get("mapping_source", []),
                    "mapping_passage_points": enriched.get("mapping_passage_points", []),
                    "reference_sentence_ids": enriched.get("reference_sentence_ids", []),
                }
            )
            for source_id in enriched.get("source_entity_ids", []):
                rows.append((source_id, new_entity_id))
                mapped_original_ids.append(source_id)

        with (tmp_dir / "entity_records.jsonl").open("w", encoding="utf-8") as handle:
            for record in entity_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        with (tmp_dir / "entity_mapping_table.tsv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["original_entity_id", "new_entity_id"])
            writer.writerows(rows)

        manifest = {
            "paper_id": paper_id,
            "source": "within_paper_identity",
            "original_entity_count": original_count,
            "new_entity_count": new_count,
            "mapping_row_count": len(rows),
            "created_at_unix": int(time.time()),
            "storage_mode": storage_mode,
            "fields": sorted(TEXT_FIELDS),
            "entity_records_file": "entity_records.jsonl",
            "mapping_table_file": "entity_mapping_table.tsv",
        }
        (tmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        missing_original = sorted(set(source_lookup) - set(mapped_original_ids))
        duplicate_original = sorted(source_id for source_id in set(mapped_original_ids) if mapped_original_ids.count(source_id) > 1)
        missing_new = sorted(set(new_entity_ids) - {new_id for _, new_id in rows})
        if missing_original or duplicate_original or missing_new:
            raise RuntimeError(
                "coverage_error:"
                f"missing_original={len(missing_original)};"
                f"duplicate_original={len(duplicate_original)};"
                f"missing_new={len(missing_new)}"
            )

        final_path = replace_entity_mapping(paper_dir, tmp_dir, overwrite=overwrite)
        return {
            "paper_id": paper_id,
            "status": "ok",
            "entity_mapping_path": final_path,
            "original_entity_count": original_count,
            "new_entity_count": new_count,
            "mapping_row_count": len(rows),
        }
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def selected_paths(limit: int, paper_ids: set[str] | None) -> list[Path]:
    paths = sorted(REPAIRED_DIR.glob("A*.repaired.json"))
    if paper_ids is not None:
        paths = [path for path in paths if path.name.replace(".repaired.json", "") in paper_ids]
    return paths[:limit] if limit else paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-complete", action="store_true")
    parser.add_argument("--storage-mode", choices=["jsonl", "folder"], default="jsonl")
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--audit-jsonl", default=str(AUDIT_DIR / "database_entity_mapping_transfer_results.jsonl"))
    args = parser.parse_args()

    paper_ids = set(args.paper_id) if args.paper_id else None
    paths = selected_paths(args.limit, paper_ids)
    audit_path = Path(args.audit_jsonl)
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    completed = 0
    ok = 0
    failed = 0
    with audit_path.open("a", encoding="utf-8") as audit:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(process_paper, path, args.overwrite, args.skip_complete, args.storage_mode): path.name.replace(".repaired.json", "")
                for path in paths
            }
            for future in concurrent.futures.as_completed(futures):
                paper_id = futures[future]
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001
                    result = {"paper_id": paper_id, "status": "failed", "error": repr(exc)}
                    failed += 1
                else:
                    if result.get("status") in {"ok", "exists_complete"}:
                        ok += 1
                    else:
                        failed += 1
                completed += 1
                audit.write(json.dumps(result, ensure_ascii=False) + "\n")
                audit.flush()
                if completed % args.progress_every == 0 or completed == len(paths):
                    print(
                        json.dumps(
                            {
                                "processed": completed,
                                "total": len(paths),
                                "ok": ok,
                                "failed": failed,
                                "last": result,
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )

    print(json.dumps({"processed": completed, "ok": ok, "failed": failed, "audit_jsonl": str(audit_path)}, ensure_ascii=False))

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
