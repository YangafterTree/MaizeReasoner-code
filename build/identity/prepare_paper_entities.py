#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import time
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
PAPERS_DIR = ROOT / "paper_database" / "papers"
DEFAULT_CACHE_DIR = (ROOT / "runs/paper_identity/inputs_cache")

ALLOWED_CONTENT_TYPES = {"proper_noun", "generic_name"}
ALLOWED_SPECIAL_TYPES = {"gene", "protein", "none"}
ALLOWED_MAPPING_VALUES = {"yes", "no"}
REFERENCE_RE = re.compile(r"^\[(?P<reference_id>[^\]]+)\]:\s*\[(?P<section>[^\]]*)\]\s*(?P<text>.*)$")


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\ufeff", "").strip())


def read_text(path: Path, default: str = "") -> str:
    try:
        return clean_text(path.read_text(encoding="utf-8-sig", errors="replace"))
    except FileNotFoundError:
        return default


def read_aliases(path: Path) -> list[str]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not text:
        return []
    if "\n" in text:
        parts = text.splitlines()
    elif ";" in text:
        parts = text.split(";")
    elif "|" in text:
        parts = text.split("|")
    else:
        parts = [text]
    output = []
    seen = set()
    for part in parts:
        item = clean_text(part)
        if not item:
            continue
        key = item.lower()
        if key not in seen:
            seen.add(key)
            output.append(item)
    return output


def normalize_content_type(value: str) -> str:
    value = clean_text(value).lower()
    if value == "proper_name":
        value = "proper_noun"
    return value if value in ALLOWED_CONTENT_TYPES else "generic_name"


def normalize_special_type(value: str) -> str:
    value = clean_text(value).lower()
    return value if value in ALLOWED_SPECIAL_TYPES else "none"


def normalize_mapping(value: str) -> str:
    value = clean_text(value).lower()
    return "yes" if value == "yes" else "no"


def extract_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def latest_raw_response_entities(passage_points_dir: Path, passage_point_id: str) -> list[dict] | None:
    raw_dir = passage_points_dir / ".entity_extraction" / "raw_responses" / passage_point_id
    if not raw_dir.is_dir():
        return None
    attempts = sorted(raw_dir.glob("attempt_*.json"))
    for attempt_path in reversed(attempts):
        try:
            raw_payload = json.loads(attempt_path.read_text(encoding="utf-8-sig", errors="replace"))
            content = raw_payload.get("content", "")
            parsed = extract_json_object(content)
            entities = parsed.get("entities", [])
            if isinstance(entities, list):
                return [entity for entity in entities if isinstance(entity, dict)]
        except Exception:  # noqa: BLE001
            continue
    return None


def entity_folder_ids(point_dir: Path) -> list[str]:
    entities_dir = point_dir / "entities"
    if not entities_dir.is_dir():
        return []
    return sorted(p.name for p in entities_dir.iterdir() if p.is_dir())


def raw_entity_to_source(entity: dict, source_entity_id: str, passage_point_id: str, reference_ids: list[str]) -> dict:
    return {
        "source_entity_id": source_entity_id,
        "passage_point_id": passage_point_id,
        "primary_name": clean_text(str(entity.get("primary_name", ""))),
        "aliases": [clean_text(str(item)) for item in entity.get("aliases", []) if clean_text(str(item))]
        if isinstance(entity.get("aliases", []), list)
        else read_aliases_from_value(str(entity.get("aliases", ""))),
        "biological_definition": clean_text(str(entity.get("biological_definition", ""))),
        "content_type": normalize_content_type(str(entity.get("content_type", ""))),
        "special_type": normalize_special_type(str(entity.get("special_type", ""))),
        "database_mapping": "no",
        "reference_ids": reference_ids,
        "library_candidates": [],
    }


def read_aliases_from_value(value: str) -> list[str]:
    value = clean_text(value)
    if not value:
        return []
    if ";" in value:
        parts = value.split(";")
    elif "|" in value:
        parts = value.split("|")
    else:
        parts = [value]
    output = []
    seen = set()
    for part in parts:
        item = clean_text(part)
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            output.append(item)
    return output


def parse_references(path: Path) -> list[dict]:
    references = []
    try:
        raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
    except FileNotFoundError:
        raw_text = ""
    for line in raw_text.splitlines():
        line = clean_text(line)
        if not line:
            continue
        match = REFERENCE_RE.match(line)
        if match:
            references.append(
                {
                    "reference_id": match.group("reference_id"),
                    "section": match.group("section"),
                    "text": match.group("text"),
                }
            )
        else:
            reference_id = f"{path.parent.name}R{len(references) + 1:04d}"
            references.append({"reference_id": reference_id, "section": "", "text": line})
    return references


def build_paper_input(paper_dir: Path, prefer_raw_response: bool = True) -> tuple[dict | None, dict]:
    paper_id = paper_dir.name
    passage_points_dir = paper_dir / "passage_points"
    if not passage_points_dir.is_dir():
        return None, {"paper_id": paper_id, "status": "missing_passage_points"}

    references = []
    reference_seen = set()
    source_entities = []
    passage_point_count = 0
    entity_folder_count = 0
    missing_reference_files = 0
    raw_response_entity_count = 0
    txt_entity_count = 0
    raw_response_passage_count = 0

    for point_dir in sorted(p for p in passage_points_dir.iterdir() if p.is_dir() and p.name.startswith(paper_id + "K")):
        passage_point_id = point_dir.name
        passage_point_count += 1
        reference_path = point_dir / "passage_point_references.txt"
        point_references = parse_references(reference_path)
        if not point_references:
            missing_reference_files += 1
        reference_ids = []
        for ref in point_references:
            reference_id = ref["reference_id"]
            reference_ids.append(reference_id)
            if reference_id not in reference_seen:
                reference_seen.add(reference_id)
                references.append(ref)

        source_ids = entity_folder_ids(point_dir)
        entity_folder_count += len(source_ids)
        raw_entities = latest_raw_response_entities(passage_points_dir, passage_point_id) if prefer_raw_response else None
        if raw_entities and len(raw_entities) == len(source_ids):
            raw_response_passage_count += 1
            for source_entity_id, raw_entity in zip(source_ids, raw_entities, strict=False):
                source_entities.append(raw_entity_to_source(raw_entity, source_entity_id, passage_point_id, reference_ids))
                raw_response_entity_count += 1
            continue

        entities_dir = point_dir / "entities"
        if not entities_dir.is_dir():
            continue
        for source_entity_id in source_ids:
            entity_dir = entities_dir / source_entity_id
            source_entities.append(
                {
                    "source_entity_id": source_entity_id,
                    "passage_point_id": passage_point_id,
                    "primary_name": read_text(entity_dir / "primary_name.txt"),
                    "aliases": read_aliases(entity_dir / "aliases.txt"),
                    "biological_definition": read_text(entity_dir / "biological_definition.txt"),
                    "content_type": normalize_content_type(read_text(entity_dir / "content_type.txt")),
                    "special_type": normalize_special_type(read_text(entity_dir / "special_type.txt")),
                    "database_mapping": normalize_mapping(read_text(entity_dir / "library_mapping.txt")),
                    "reference_ids": reference_ids,
                    "library_candidates": [],
                }
            )
            txt_entity_count += 1

    if not source_entities:
        return None, {
            "paper_id": paper_id,
            "status": "no_source_entities",
            "passage_point_count": passage_point_count,
            "reference_count": len(references),
            "entity_folder_count": entity_folder_count,
            "raw_response_entity_count": raw_response_entity_count,
            "txt_entity_count": txt_entity_count,
        }

    payload = {
        "paper_id": paper_id,
        "allowed_content_type_values": sorted(ALLOWED_CONTENT_TYPES),
        "allowed_special_type_values": sorted(ALLOWED_SPECIAL_TYPES),
        "allowed_database_mapping_values": sorted(ALLOWED_MAPPING_VALUES),
        "source_entities": source_entities,
        "references": references,
    }
    report = {
        "paper_id": paper_id,
        "status": "ok",
        "passage_point_count": passage_point_count,
        "reference_count": len(references),
        "source_entity_count": len(source_entities),
        "entity_folder_count": entity_folder_count,
        "missing_reference_files": missing_reference_files,
        "raw_response_passage_count": raw_response_passage_count,
        "raw_response_entity_count": raw_response_entity_count,
        "txt_entity_count": txt_entity_count,
    }
    return payload, report


def iter_paper_dirs(limit: int = 0, paper_ids: set[str] | None = None) -> list[Path]:
    paper_dirs = []
    with os.scandir(PAPERS_DIR) as handle:
        for entry in handle:
            if not entry.is_dir():
                continue
            if not re.match(r"^A\d{12}$", entry.name):
                continue
            if paper_ids is not None and entry.name not in paper_ids:
                continue
            paper_dirs.append(Path(entry.path))
    paper_dirs.sort(key=lambda path: path.name)
    return paper_dirs[:limit] if limit else paper_dirs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--paper-id-list", default="")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-raw-response", action="store_true")
    parser.add_argument("--read-existing-metadata", action="store_true")
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    input_dir = cache_dir / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    started = time.time()
    ok_count = 0
    skipped_existing = 0

    selected_ids = set(args.paper_id)
    if args.paper_id_list:
        for line in Path(args.paper_id_list).read_text(encoding="utf-8-sig", errors="replace").splitlines():
            item = line.strip().split("\t")[0].strip()
            if item:
                selected_ids.add(item)
    selected_ids = selected_ids or None

    paper_dirs = iter_paper_dirs(args.limit, selected_ids)

    def process_one(paper_dir: Path) -> dict:
        paper_id = paper_dir.name
        output_path = input_dir / f"{paper_id}.input.json"
        if output_path.exists() and output_path.stat().st_size > 0 and not args.overwrite:
            if not args.read_existing_metadata:
                return {"paper_id": paper_id, "status": "exists", "input_size_bytes": output_path.stat().st_size}
            try:
                existing = json.loads(output_path.read_text(encoding="utf-8-sig", errors="replace"))
                return {
                    "paper_id": paper_id,
                    "status": "exists",
                    "reference_count": len(existing.get("references", [])),
                    "source_entity_count": len(existing.get("source_entities", [])),
                }
            except Exception as exc:  # noqa: BLE001
                return {"paper_id": paper_id, "status": "existing_read_error", "error": repr(exc)}

        payload, report = build_paper_input(paper_dir, prefer_raw_response=not args.no_raw_response)
        if payload is not None:
            output_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        return report

    processed_count = 0
    if args.workers <= 1:
        for paper_dir in paper_dirs:
            report = process_one(paper_dir)
            reports.append(report)
            processed_count += 1
            if report.get("status") in {"ok", "exists"}:
                ok_count += 1
            if report.get("status") == "exists":
                skipped_existing += 1
            if args.progress_every and processed_count % args.progress_every == 0:
                elapsed = time.time() - started
                print(json.dumps({"processed": processed_count, "ok": ok_count, "elapsed_sec": round(elapsed, 1)}, ensure_ascii=False), flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_paper = {executor.submit(process_one, paper_dir): paper_dir.name for paper_dir in paper_dirs}
            for future in concurrent.futures.as_completed(future_to_paper):
                paper_id = future_to_paper[future]
                try:
                    report = future.result()
                except Exception as exc:  # noqa: BLE001
                    report = {"paper_id": paper_id, "status": "worker_error", "error": repr(exc)}
                reports.append(report)
                processed_count += 1
                if report.get("status") in {"ok", "exists"}:
                    ok_count += 1
                if report.get("status") == "exists":
                    skipped_existing += 1
                if args.progress_every and processed_count % args.progress_every == 0:
                    elapsed = time.time() - started
                    print(json.dumps({"processed": processed_count, "ok": ok_count, "elapsed_sec": round(elapsed, 1)}, ensure_ascii=False), flush=True)

    reports.sort(key=lambda item: item.get("paper_id", ""))

    manifest = {
        "cache_dir": str(cache_dir),
        "input_dir": str(input_dir),
        "paper_dir": str(PAPERS_DIR),
        "total_papers_seen": len(reports),
        "ok_or_existing_count": ok_count,
        "skipped_existing_count": skipped_existing,
        "status_counts": {},
        "total_source_entities": 0,
        "total_references": 0,
        "created_at_epoch": int(time.time()),
        "elapsed_sec": round(time.time() - started, 1),
        "reports": reports,
    }
    for report in reports:
        status = report.get("status", "unknown")
        manifest["status_counts"][status] = manifest["status_counts"].get(status, 0) + 1
        manifest["total_source_entities"] += int(report.get("source_entity_count", 0) or 0)
        manifest["total_references"] += int(report.get("reference_count", 0) or 0)

    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    with (cache_dir / "input_index.jsonl").open("w", encoding="utf-8") as handle:
        for report in reports:
            if report.get("status") in {"ok", "exists"}:
                paper_id = report["paper_id"]
                row = {
                    "paper_id": paper_id,
                    "input_path": str(input_dir / f"{paper_id}.input.json"),
                    "source_entity_count": report.get("source_entity_count", 0),
                    "reference_count": report.get("reference_count", 0),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({key: manifest[key] for key in manifest if key != "reports"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
