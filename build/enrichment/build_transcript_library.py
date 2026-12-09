#!/usr/bin/env python3
"""Issue transcript Library IDs and materialize self-contained KG records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator


TRANSCRIPT_ID_PATTERN = re.compile(r"^DGT\d{8}$")
MAPPING_COLUMNS = (
    "library_transcript_id",
    "source_transcript_id",
    "library_gene_id",
    "issuance_source_file",
    "issuance_source_field",
)


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield payload


def stable_strings(values: Iterable[Any]) -> list[str]:
    return list(dict.fromkeys(value.strip() for value in values if isinstance(value, str) and value.strip()))


def json_cell(values: Iterable[str]) -> str:
    return json.dumps(list(values), ensure_ascii=False, separators=(",", ":"))


def atomic_write_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8", newline="")
    os.replace(temporary, path)


def write_tsv(path: Path, columns: tuple[str, ...], rows: Iterable[dict[str, Any]]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    atomic_write_text(path, buffer.getvalue())


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def source_snapshot(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest.hexdigest()}


def collect_source_transcripts(gene_index: Path) -> tuple[list[tuple[str, str]], list[dict[str, str]]]:
    ordered: list[tuple[str, str]] = []
    owner_by_transcript: dict[str, str] = {}
    conflicts: list[dict[str, str]] = []
    for item in iter_jsonl(gene_index):
        gene_id = str(item.get("library_gene_id", "")).strip()
        if not gene_id:
            raise ValueError("A Gene Library record is missing library_gene_id")
        transcript_ids = item.get("transcript_ids", [])
        if not isinstance(transcript_ids, list):
            raise ValueError(f"Gene Library record {gene_id} has a non-list transcript_ids field")
        for transcript_id in stable_strings(transcript_ids):
            previous_owner = owner_by_transcript.get(transcript_id)
            if previous_owner is None:
                owner_by_transcript[transcript_id] = gene_id
                ordered.append((transcript_id, gene_id))
            elif previous_owner != gene_id:
                conflicts.append({
                    "source_transcript_id": transcript_id,
                    "first_library_gene_id": previous_owner,
                    "conflicting_library_gene_id": gene_id,
                    "reason": "source_transcript_has_multiple_gene_owners",
                })
    return ordered, conflicts


def issue_mapping(source_entries: list[tuple[str, str]], mapping_path: Path) -> list[dict[str, str]]:
    existing_rows = read_tsv(mapping_path) if mapping_path.is_file() else []
    by_source: dict[str, dict[str, str]] = {}
    used_ids: set[str] = set()
    maximum_number = 0
    for row in existing_rows:
        transcript_id = str(row.get("library_transcript_id", "")).strip()
        source_id = str(row.get("source_transcript_id", "")).strip()
        if not TRANSCRIPT_ID_PATTERN.fullmatch(transcript_id) or not source_id:
            raise ValueError(f"Invalid existing transcript mapping row: {row}")
        if transcript_id in used_ids or source_id in by_source:
            raise ValueError(f"Duplicate existing transcript mapping row: {row}")
        used_ids.add(transcript_id)
        by_source[source_id] = row
        maximum_number = max(maximum_number, int(transcript_id[3:]))

    output_rows: list[dict[str, str]] = []
    for source_id, gene_id in source_entries:
        existing = by_source.get(source_id)
        if existing is not None:
            if str(existing.get("library_gene_id", "")).strip() != gene_id:
                raise ValueError(
                    f"Existing mapping owner changed for {source_id}: {existing.get('library_gene_id')} != {gene_id}"
                )
            output_rows.append({column: str(existing.get(column, "")) for column in MAPPING_COLUMNS})
            continue
        maximum_number += 1
        if maximum_number > 99_999_999:
            raise OverflowError("DGT identifier capacity was exhausted")
        transcript_id = f"DGT{maximum_number:08d}"
        if transcript_id in used_ids:
            raise ValueError(f"Newly issued transcript ID collides with an existing mapping: {transcript_id}")
        used_ids.add(transcript_id)
        row = {
            "library_transcript_id": transcript_id,
            "source_transcript_id": source_id,
            "library_gene_id": gene_id,
            "issuance_source_file": "Library/gene_index.jsonl",
            "issuance_source_field": "transcript_ids",
        }
        by_source[source_id] = row
        output_rows.append(row)
    return output_rows


def load_explicit_mapping(mapping_path: Path) -> dict[tuple[str, str], str]:
    mapping: dict[tuple[str, str], str] = {}
    seen_ids: set[str] = set()
    for row in read_tsv(mapping_path):
        library_id = str(row.get("library_transcript_id", "")).strip()
        source_id = str(row.get("source_transcript_id", "")).strip()
        gene_id = str(row.get("library_gene_id", "")).strip()
        if not TRANSCRIPT_ID_PATTERN.fullmatch(library_id) or not source_id or not gene_id:
            raise ValueError(f"Invalid transcript mapping row: {row}")
        key = (source_id, gene_id)
        if key in mapping or library_id in seen_ids:
            raise ValueError(f"Non-unique transcript mapping row: {row}")
        mapping[key] = library_id
        seen_ids.add(library_id)
    return mapping


def protein_sequence_index(protein_index: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for item in iter_jsonl(protein_index):
        protein_id = str(item.get("library_protein_id", "")).strip()
        if not protein_id:
            raise ValueError("A Protein Library record is missing library_protein_id")
        sequences = item.get("protein_sequences", [])
        if not isinstance(sequences, list):
            raise ValueError(f"Protein Library record {protein_id} has a non-list protein_sequences field")
        for sequence in sequences:
            if not isinstance(sequence, dict):
                continue
            sequence_name = str(sequence.get("sequence_name", "")).strip()
            if sequence_name:
                result[sequence_name].add(protein_id)
    return result


def resolve_protein_mapping(
    source_protein_ids: list[str],
    sequence_to_proteins: dict[str, set[str]],
    confirmed_gene_proteins: set[str],
    suspect_gene_proteins: set[str],
) -> tuple[str, list[str], list[str], list[str]]:
    if not source_protein_ids:
        return "no_explicit_source_protein_id", [], [], []
    if len(source_protein_ids) != 1:
        return "multiple_explicit_source_protein_ids", [], [], []
    source_protein_id = source_protein_ids[0]
    exact_candidates = set(sequence_to_proteins.get(source_protein_id, set()))
    confirmed_candidates = exact_candidates & confirmed_gene_proteins
    suspect_candidates = exact_candidates & suspect_gene_proteins
    if len(confirmed_candidates) == 1:
        return "confirmed_exact_source_id_and_gene_association", sorted(confirmed_candidates), [], sorted(exact_candidates)
    if len(confirmed_candidates) > 1:
        return "ambiguous_confirmed_gene_association", [], [], sorted(confirmed_candidates)
    if len(suspect_candidates) == 1:
        return "suspect_exact_source_id_and_gene_association", [], sorted(suspect_candidates), sorted(exact_candidates)
    if len(suspect_candidates) > 1:
        return "ambiguous_suspect_gene_association", [], [], sorted(suspect_candidates)
    if len(exact_candidates) == 1:
        return "confirmed_unique_exact_source_id", sorted(exact_candidates), [], sorted(exact_candidates)
    if not exact_candidates:
        return "no_exact_dp_source_id_match", [], [], []
    return "ambiguous_exact_dp_source_id_match", [], [], sorted(exact_candidates)


def transcript_record(
    item: dict[str, Any],
    source_transcript_id: str,
    library_transcript_id: str,
    sequence_to_proteins: dict[str, set[str]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    gene_id = str(item.get("library_gene_id", "")).strip()
    regions = [
        dict(region)
        for region in item.get("cds_regions", [])
        if isinstance(region, dict) and str(region.get("transcript_id", "")).strip() == source_transcript_id
    ]
    source_databases = stable_strings(region.get("source_database") for region in regions)
    source_gene_ids = stable_strings(region.get("gene_id") for region in regions)
    source_protein_ids = stable_strings(region.get("protein_id") for region in regions)
    chromosomes = stable_strings(region.get("chromosome") for region in regions)
    strands = stable_strings(region.get("strand") for region in regions)
    confirmed_gene_proteins = set(stable_strings(item.get("associated_protein_ids", [])))
    suspect_gene_proteins = set(stable_strings(item.get("suspect_associated_protein_ids", [])))
    status, confirmed, suspect, candidates = resolve_protein_mapping(
        source_protein_ids,
        sequence_to_proteins,
        confirmed_gene_proteins,
        suspect_gene_proteins,
    )
    evidence = []
    if source_protein_ids:
        evidence.append("exact source_protein_id equality with Protein Library protein_sequences.sequence_name")
    if confirmed or status == "ambiguous_confirmed_gene_association":
        evidence.append("candidate retained by explicit parent Gene Library associated_protein_ids")
    elif suspect or status == "ambiguous_suspect_gene_association":
        evidence.append("candidate retained by explicit parent Gene Library suspect_associated_protein_ids")
    if not evidence:
        evidence.append("no explicit cross-record protein identifier match was accepted")

    record = {
        "library_transcript_id": library_transcript_id,
        "library_gene_id": gene_id,
        "source_transcript_id": source_transcript_id,
        "source_databases": source_databases,
        "source_gene_ids": source_gene_ids,
        "source_protein_ids": source_protein_ids,
        "chromosomes": chromosomes,
        "strands": strands,
        "cds_region_count": len(regions),
        "cds_regions": regions,
        "associated_protein_ids": confirmed,
        "suspect_associated_protein_ids": suspect,
        "unresolved_protein_candidate_ids": candidates if not confirmed and not suspect else [],
        "protein_mapping_status": status,
        "protein_mapping_evidence": evidence,
        "source_gene_record": f"Library/Gene/{gene_id}/library_gene.json",
    }
    source_audit = {
        "library_transcript_id": library_transcript_id,
        "source_transcript_id": source_transcript_id,
        "library_gene_id": gene_id,
        "source_databases": json_cell(source_databases),
        "source_gene_ids": json_cell(source_gene_ids),
        "source_protein_ids": json_cell(source_protein_ids),
        "cds_region_ids": json_cell(stable_strings(region.get("region_id") for region in regions)),
        "source_gene_record": record["source_gene_record"],
    }
    protein_audit = {
        "library_transcript_id": library_transcript_id,
        "source_transcript_id": source_transcript_id,
        "library_gene_id": gene_id,
        "source_protein_ids": json_cell(source_protein_ids),
        "mapping_status": status,
        "associated_protein_ids": json_cell(confirmed),
        "suspect_associated_protein_ids": json_cell(suspect),
        "candidate_protein_ids": json_cell(candidates),
        "evidence": json_cell(evidence),
    }
    return record, source_audit, protein_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    workspace = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
    parser.add_argument("--kg-root", type=Path, default=workspace / "KG")
    parser.add_argument("--audit-root", type=Path, default=workspace / "KG_audit")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    kg_root = args.kg_root.resolve()
    audit_root = args.audit_root.resolve()
    library_root = kg_root / "Library"
    gene_index = library_root / "gene_index.jsonl"
    protein_index = library_root / "protein_index.jsonl"
    manifest_path = library_root / "manifest.json"
    mapping_path = audit_root / "library_transcript_id_mapping.tsv"
    source_mapping_path = audit_root / "library_transcript_source_mapping.tsv"
    protein_mapping_path = audit_root / "library_transcript_protein_mapping.tsv"
    unresolved_path = audit_root / "library_transcript_unresolved.tsv"
    audit_manifest_path = audit_root / "library_transcript_build_manifest.json"
    transcript_index_path = library_root / "transcript_index.jsonl"
    transcript_root = library_root / "Transcript"
    building_root = library_root / f".Transcript.building.{os.getpid()}"

    for required in (gene_index, protein_index, manifest_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    audit_root.mkdir(parents=True, exist_ok=True)
    if transcript_root.exists() or transcript_index_path.exists():
        raise FileExistsError("Transcript Library output already exists; refusing an implicit replacement")

    started = time.time()
    source_entries, conflicts = collect_source_transcripts(gene_index)
    if conflicts:
        write_tsv(
            unresolved_path,
            ("source_transcript_id", "first_library_gene_id", "conflicting_library_gene_id", "reason"),
            conflicts,
        )
        raise ValueError(f"Found {len(conflicts):,} source transcript ownership conflicts")
    mapping_rows = issue_mapping(source_entries, mapping_path)
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "source_transcript_count": len(source_entries),
            "first_mapping": mapping_rows[0] if mapping_rows else None,
            "last_mapping": mapping_rows[-1] if mapping_rows else None,
        }, ensure_ascii=False, indent=2))
        return 0

    write_tsv(mapping_path, MAPPING_COLUMNS, mapping_rows)
    explicit_mapping = load_explicit_mapping(mapping_path)
    if len(explicit_mapping) != len(source_entries):
        raise ValueError("Reloaded explicit transcript mapping does not cover the current source transcript set")
    sequence_to_proteins = protein_sequence_index(protein_index)
    mapping_status_counts: Counter[str] = Counter()
    source_rows: list[dict[str, Any]] = []
    protein_rows: list[dict[str, Any]] = []
    unresolved_rows: list[dict[str, Any]] = []
    transcript_count = 0
    cds_region_count = 0
    transcript_with_cds = 0
    temporary_index = transcript_index_path.with_name(f".{transcript_index_path.name}.tmp")
    if building_root.exists():
        shutil.rmtree(building_root)
    building_root.mkdir(parents=True)
    try:
        with temporary_index.open("w", encoding="utf-8", newline="\n") as index_handle:
            for item in iter_jsonl(gene_index):
                gene_id = str(item.get("library_gene_id", "")).strip()
                for source_transcript_id in stable_strings(item.get("transcript_ids", [])):
                    library_transcript_id = explicit_mapping.get((source_transcript_id, gene_id))
                    if not library_transcript_id:
                        raise ValueError(f"Missing explicit DGT mapping for {gene_id}:{source_transcript_id}")
                    record, source_audit, protein_audit = transcript_record(
                        item,
                        source_transcript_id,
                        library_transcript_id,
                        sequence_to_proteins,
                    )
                    record_directory = building_root / library_transcript_id
                    record_directory.mkdir()
                    (record_directory / "library_transcript.json").write_text(
                        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
                    index_handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    source_rows.append(source_audit)
                    protein_rows.append(protein_audit)
                    status = str(record["protein_mapping_status"])
                    mapping_status_counts[status] += 1
                    if not record["associated_protein_ids"] and not record["suspect_associated_protein_ids"]:
                        unresolved_rows.append({
                            "library_transcript_id": library_transcript_id,
                            "source_transcript_id": source_transcript_id,
                            "library_gene_id": gene_id,
                            "reason": status,
                            "source_protein_ids": json_cell(record["source_protein_ids"]),
                            "candidate_protein_ids": json_cell(record["unresolved_protein_candidate_ids"]),
                        })
                    transcript_count += 1
                    regions = int(record["cds_region_count"])
                    cds_region_count += regions
                    transcript_with_cds += int(regions > 0)
                    if transcript_count % 10_000 == 0:
                        print(f"  Transcript Library records: {transcript_count:,}", flush=True)

        if transcript_count != len(explicit_mapping):
            raise ValueError(f"Generated {transcript_count:,} records for {len(explicit_mapping):,} explicit mappings")
        write_tsv(
            source_mapping_path,
            (
                "library_transcript_id", "source_transcript_id", "library_gene_id", "source_databases",
                "source_gene_ids", "source_protein_ids", "cds_region_ids", "source_gene_record",
            ),
            source_rows,
        )
        write_tsv(
            protein_mapping_path,
            (
                "library_transcript_id", "source_transcript_id", "library_gene_id", "source_protein_ids",
                "mapping_status", "associated_protein_ids", "suspect_associated_protein_ids",
                "candidate_protein_ids", "evidence",
            ),
            protein_rows,
        )
        write_tsv(
            unresolved_path,
            (
                "library_transcript_id", "source_transcript_id", "library_gene_id", "reason",
                "source_protein_ids", "candidate_protein_ids",
            ),
            unresolved_rows,
        )

        os.replace(temporary_index, transcript_index_path)
        os.replace(building_root, transcript_root)
        source_snapshots = {"gene_index": source_snapshot(gene_index), "protein_index": source_snapshot(protein_index)}
        audit_manifest = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_scope": "KG/Library only",
            "id_issuance_rule": "DGT IDs are issued once by this stage and all later stages consume library_transcript_id_mapping.tsv",
            "transcript_count": transcript_count,
            "transcript_with_cds_regions": transcript_with_cds,
            "transcript_without_cds_regions": transcript_count - transcript_with_cds,
            "cds_region_count": cds_region_count,
            "protein_mapping_status_counts": dict(sorted(mapping_status_counts.items())),
            "unresolved_protein_mapping_count": len(unresolved_rows),
            "source_snapshots": source_snapshots,
            "outputs": {
                "id_mapping": str(mapping_path),
                "source_mapping": str(source_mapping_path),
                "protein_mapping": str(protein_mapping_path),
                "unresolved": str(unresolved_path),
                "transcript_index": str(transcript_index_path),
                "transcript_root": str(transcript_root),
            },
            "elapsed_seconds": round(time.time() - started, 2),
        }
        atomic_write_text(audit_manifest_path, json.dumps(audit_manifest, ensure_ascii=False, indent=2) + "\n")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Library manifest is not an object")
        manifest.update({
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "transcript_count": transcript_count,
            "transcript_with_cds_regions": transcript_with_cds,
            "transcript_without_cds_regions": transcript_count - transcript_with_cds,
            "transcript_cds_region_count": cds_region_count,
            "transcript_with_confirmed_protein_mapping": sum(count for status, count in mapping_status_counts.items() if status.startswith("confirmed_")),
            "transcript_with_suspect_protein_mapping": sum(count for status, count in mapping_status_counts.items() if status.startswith("suspect_")),
            "transcript_unresolved_protein_mapping_count": len(unresolved_rows),
        })
        outputs = manifest.get("outputs") if isinstance(manifest.get("outputs"), dict) else {}
        outputs.update({"transcript_dir": str(transcript_root), "transcript_index": str(transcript_index_path)})
        manifest["outputs"] = outputs
        atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(audit_manifest, ensure_ascii=False, indent=2), flush=True)
        return 0
    except BaseException:
        if temporary_index.exists():
            temporary_index.unlink()
        if building_root.exists():
            shutil.rmtree(building_root)
        raise


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Transcript Library build interrupted; incomplete temporary outputs were removed.", file=sys.stderr)
        raise SystemExit(130)
