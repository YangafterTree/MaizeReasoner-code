#!/usr/bin/env python3
"""Enrich Transcript Library records with Ensembl peptides and audited DP mappings."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


RELEASE = "63"
ASSEMBLY = "Zm-B73-REFERENCE-NAM-5.0"
ASSEMBLY_ACCESSION = "GCA_902167145.1"
FASTA_NAME = f"Zea_mays.{ASSEMBLY}.pep.all.fa.gz"
FASTA_RELATIVE_PATH = Path("Library") / "Source" / "Ensembl_Plants" / f"release-{RELEASE}" / FASTA_NAME
SOURCE_URL = (
    f"https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-{RELEASE}/"
    f"fasta/zea_mays/pep/{FASTA_NAME}"
)
EXPECTED_BSD_CHECKSUM = 63568
EXPECTED_1K_BLOCKS = 11679
EXPECTED_SHA256 = "9b608fa17224550687582e4447ebe420baadb37a2120a70b95f0cf39a5556840"
PROTEIN_MAPPING_COLUMNS = (
    "library_transcript_id",
    "source_transcript_id",
    "library_gene_id",
    "source_protein_ids",
    "mapping_status",
    "associated_protein_ids",
    "suspect_associated_protein_ids",
    "candidate_protein_ids",
    "evidence",
)
PEPTIDE_MAPPING_COLUMNS = (
    "library_transcript_id",
    "source_transcript_id",
    "library_gene_id",
    "source_protein_ids",
    "fasta_protein_ids",
    "fasta_missing_protein_ids",
    "identifier_candidate_protein_ids",
    "sequence_candidate_protein_ids",
    "identifier_sequence_concordant_protein_ids",
    "selected_associated_protein_ids",
    "selected_suspect_associated_protein_ids",
    "mapping_status",
    "sequence_validation_status",
    "sequence_sha256",
    "evidence",
)
UNRESOLVED_COLUMNS = (
    "library_transcript_id",
    "source_transcript_id",
    "library_gene_id",
    "reason",
    "source_protein_ids",
    "candidate_protein_ids",
)
CONFLICT_COLUMNS = (
    "library_transcript_id",
    "source_transcript_id",
    "library_gene_id",
    "source_protein_id",
    "ensembl_sequence_sha256",
    "identifier_candidate_protein_ids",
    "sequence_candidate_protein_ids",
    "reason",
)


def stable_strings(value: Any) -> list[str]:
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    return sorted({str(item).strip() for item in values if str(item).strip()})


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def atomic_write_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(content, encoding="utf-8", newline="")
    os.replace(temporary, path)


def tsv_content(columns: tuple[str, ...], rows: Iterable[dict[str, Any]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(columns), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({column: row.get(column, "") for column in columns})
    return buffer.getvalue()


def normalized_sequence(sequence: str) -> str:
    return "".join(sequence.split()).upper().rstrip("*")


def sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(normalized_sequence(sequence).encode("ascii")).hexdigest()


def source_checksums(path: Path) -> dict[str, Any]:
    bsd_checksum = 0
    size = 0
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            for byte in chunk:
                bsd_checksum = ((bsd_checksum >> 1) + ((bsd_checksum & 1) << 15) + byte) & 0xFFFF
    return {
        "size": size,
        "blocks_1k": (size + 1023) // 1024,
        "bsd_checksum": bsd_checksum,
        "sha256": digest.hexdigest(),
    }


def parse_header(header: str) -> dict[str, str]:
    output: dict[str, str] = {"header": header}
    parts = header.split()
    if parts:
        output["protein_id"] = parts[0]
    for token in parts[1:]:
        if token == "pep":
            continue
        if token.startswith("chromosome:") or token.startswith("scaffold:"):
            output["location"] = token
            continue
        if ":" not in token:
            continue
        key, value = token.split(":", 1)
        output[key] = value
    return output


def load_fasta(path: Path) -> dict[str, dict[str, Any]]:
    peptides: dict[str, dict[str, Any]] = {}
    current_header = ""
    parts: list[str] = []

    def flush() -> None:
        nonlocal current_header, parts
        if not current_header:
            return
        metadata = parse_header(current_header)
        protein_id = metadata.get("protein_id", "")
        sequence = normalized_sequence("".join(parts))
        if not protein_id or not sequence:
            raise ValueError(f"Invalid FASTA record: {current_header}")
        if protein_id in peptides:
            raise ValueError(f"Duplicate FASTA protein identifier: {protein_id}")
        peptides[protein_id] = {
            **metadata,
            "sequence": sequence,
            "sequence_length": len(sequence),
            "sequence_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
        }
        current_header = ""
        parts = []

    with gzip.open(path, "rt", encoding="utf-8", errors="strict") as handle:
        for line in handle:
            if line.startswith(">"):
                flush()
                current_header = line[1:].strip()
            else:
                parts.append(line.strip())
        flush()
    return peptides


def load_dp_indices(protein_index: Path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    identifier_index: dict[str, set[str]] = defaultdict(set)
    sequence_index: dict[str, set[str]] = defaultdict(set)
    with protein_index.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            dp_id = str(record.get("library_protein_id", "")).strip()
            if not dp_id:
                raise ValueError("Protein Library record lacks library_protein_id")
            for peptide in record.get("protein_sequences") or []:
                sequence_name = str(peptide.get("sequence_name", "")).strip()
                sequence = normalized_sequence(str(peptide.get("sequence", "")))
                if sequence_name:
                    identifier_index[sequence_name].add(dp_id)
                if sequence:
                    sequence_index[hashlib.sha256(sequence.encode("ascii")).hexdigest()].add(dp_id)
    return identifier_index, sequence_index


def load_gene_associations(gene_index: Path) -> dict[str, tuple[set[str], set[str]]]:
    output: dict[str, tuple[set[str], set[str]]] = {}
    with gene_index.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            gene_id = str(record.get("library_gene_id", "")).strip()
            if gene_id in output:
                raise ValueError(f"Duplicate Gene Library identifier: {gene_id}")
            output[gene_id] = (
                set(stable_strings(record.get("associated_protein_ids"))),
                set(stable_strings(record.get("suspect_associated_protein_ids"))),
            )
    return output


def append_evidence(existing: Any, additions: Iterable[str]) -> list[str]:
    output = stable_strings(existing)
    for item in additions:
        if item and item not in output:
            output.append(item)
    return output


def peptide_payload(peptide: dict[str, Any], source_relative_path: str) -> dict[str, Any]:
    return {
        "source_database": "Ensembl_Plants",
        "source_release": RELEASE,
        "assembly": ASSEMBLY,
        "assembly_accession": ASSEMBLY_ACCESSION,
        "protein_id": peptide.get("protein_id", ""),
        "gene_id": peptide.get("gene", ""),
        "transcript_id": peptide.get("transcript", ""),
        "gene_biotype": peptide.get("gene_biotype", ""),
        "transcript_biotype": peptide.get("transcript_biotype", ""),
        "gene_symbol": peptide.get("gene_symbol", ""),
        "location": peptide.get("location", ""),
        "sequence_length": peptide.get("sequence_length", 0),
        "sequence_sha256": peptide.get("sequence_sha256", ""),
        "sequence": peptide.get("sequence", ""),
        "source_file": source_relative_path,
        "source_url": SOURCE_URL,
    }


def enrich_record(
    record: dict[str, Any],
    peptides: dict[str, dict[str, Any]],
    identifier_index: dict[str, set[str]],
    sequence_index: dict[str, set[str]],
    gene_associations: dict[str, tuple[set[str], set[str]]],
    source_relative_path: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    transcript_id = str(record.get("library_transcript_id", "")).strip()
    source_transcript_id = str(record.get("source_transcript_id", "")).strip()
    gene_id = str(record.get("library_gene_id", "")).strip()
    source_protein_ids = stable_strings(record.get("source_protein_ids"))
    prior_mapping = record.get("peptide_dp_mapping") if isinstance(record.get("peptide_dp_mapping"), dict) else {}
    prior_sequence_confirmed = set(stable_strings(prior_mapping.get("selected_associated_protein_ids")))
    prior_sequence_suspect = set(stable_strings(prior_mapping.get("selected_suspect_associated_protein_ids")))
    associated = set(stable_strings(record.get("associated_protein_ids"))) - prior_sequence_confirmed
    suspect = set(stable_strings(record.get("suspect_associated_protein_ids"))) - prior_sequence_suspect
    fasta_protein_ids: list[str] = []
    fasta_missing_ids: list[str] = []
    translated_proteins: list[dict[str, Any]] = []
    identifier_candidates: set[str] = set()
    sequence_candidates: set[str] = set()
    concordant_candidates: set[str] = set()
    sequence_hashes: dict[str, str] = {}
    conflicts: list[dict[str, Any]] = []

    for source_protein_id in source_protein_ids:
        identifier_dp_ids = identifier_index.get(source_protein_id, set())
        identifier_candidates.update(identifier_dp_ids)
        peptide = peptides.get(source_protein_id)
        if peptide is None:
            fasta_missing_ids.append(source_protein_id)
            continue
        fasta_protein_ids.append(source_protein_id)
        translated_proteins.append(peptide_payload(peptide, source_relative_path))
        digest = str(peptide["sequence_sha256"])
        sequence_hashes[source_protein_id] = digest
        sequence_dp_ids = sequence_index.get(digest, set())
        sequence_candidates.update(sequence_dp_ids)
        concordant = identifier_dp_ids & sequence_dp_ids
        concordant_candidates.update(concordant)
        if identifier_dp_ids and not concordant:
            conflicts.append({
                "library_transcript_id": transcript_id,
                "source_transcript_id": source_transcript_id,
                "library_gene_id": gene_id,
                "source_protein_id": source_protein_id,
                "ensembl_sequence_sha256": digest,
                "identifier_candidate_protein_ids": json_cell(sorted(identifier_dp_ids)),
                "sequence_candidate_protein_ids": json_cell(sorted(sequence_dp_ids)),
                "reason": "exact_source_identifier_present_but_full_length_sequence_hash_differs",
            })

    selected_confirmed: list[str] = []
    selected_suspect: list[str] = []
    original_status = str(record.get("protein_mapping_status", "")).strip()
    status = original_status
    # This stage is authoritative for peptide-to-DP evidence. Rebuild the
    # evidence on every run so facts from an older Protein Library snapshot
    # cannot survive after the identifier or sequence indices change.
    evidence: list[str] = []
    unresolved_candidates = set(stable_strings(record.get("unresolved_protein_candidate_ids")))
    sequence_validation_status = "no_source_protein_id"

    if source_protein_ids and fasta_missing_ids:
        sequence_validation_status = "source_peptide_missing"
    elif identifier_candidates:
        if conflicts:
            sequence_validation_status = "exact_identifier_sequence_conflict"
            evidence = append_evidence(evidence, [
                f"Ensembl Plants release {RELEASE} peptide sequence was loaded",
                "exact source identifier exists in the Protein Library but the full-length sequence SHA-256 differs",
            ])
        else:
            sequence_validation_status = "exact_identifier_sequence_concordant"
            evidence = append_evidence(evidence, [
                f"Ensembl Plants release {RELEASE} peptide sequence was loaded",
                "exact source identifier and full-length sequence SHA-256 are concordant with the Protein Library",
            ])
    elif source_protein_ids:
        confirmed_gene_dp, suspect_gene_dp = gene_associations.get(gene_id, (set(), set()))
        confirmed_intersection = sequence_candidates & confirmed_gene_dp
        suspect_intersection = sequence_candidates & suspect_gene_dp
        if len(confirmed_intersection) == 1:
            selected_confirmed = sorted(confirmed_intersection)
            associated.update(selected_confirmed)
            suspect.difference_update(selected_confirmed)
            unresolved_candidates.clear()
            status = "confirmed_exact_sequence_hash_and_gene_association"
            sequence_validation_status = "exact_sequence_hash_confirmed_by_parent_gene"
            evidence = append_evidence(evidence, [
                f"Ensembl Plants release {RELEASE} peptide sequence was loaded",
                "full-length peptide sequence SHA-256 equality with Protein Library protein_sequences.sequence",
                "candidate uniquely retained by explicit parent Gene Library associated_protein_ids",
            ])
        elif not confirmed_intersection and len(suspect_intersection) == 1:
            selected_suspect = sorted(suspect_intersection)
            suspect.update(selected_suspect)
            unresolved_candidates.clear()
            status = "suspect_exact_sequence_hash_and_gene_association"
            sequence_validation_status = "exact_sequence_hash_suspect_by_parent_gene"
            evidence = append_evidence(evidence, [
                f"Ensembl Plants release {RELEASE} peptide sequence was loaded",
                "full-length peptide sequence SHA-256 equality with Protein Library protein_sequences.sequence",
                "candidate uniquely retained by explicit parent Gene Library suspect_associated_protein_ids",
            ])
        elif len(sequence_candidates) == 1:
            unresolved_candidates = set(sequence_candidates)
            status = "exact_sequence_hash_without_gene_association"
            sequence_validation_status = "unique_exact_sequence_hash_without_parent_gene_support"
            evidence = append_evidence(evidence, [
                f"Ensembl Plants release {RELEASE} peptide sequence was loaded",
                "one full-length sequence-identical DP candidate exists but lacks explicit parent Gene Library support",
            ])
        elif sequence_candidates:
            unresolved_candidates = set(sequence_candidates)
            status = "ambiguous_exact_sequence_hash_candidates"
            sequence_validation_status = "multiple_exact_sequence_hash_candidates"
            evidence = append_evidence(evidence, [
                f"Ensembl Plants release {RELEASE} peptide sequence was loaded",
                "multiple full-length sequence-identical DP candidates remain after parent Gene Library filtering",
            ])
        else:
            unresolved_candidates.clear()
            status = "no_exact_dp_sequence_hash_match"
            sequence_validation_status = "no_existing_dp_sequence_hash_match"
            evidence = append_evidence(evidence, [
                f"Ensembl Plants release {RELEASE} peptide sequence was loaded",
                "no Protein Library sequence has the same full-length peptide SHA-256",
            ])

    if not evidence:
        if source_protein_ids:
            evidence = [f"Ensembl Plants release {RELEASE} peptide sequence was loaded"]
        else:
            evidence = ["no explicit source protein identifier is available for sequence mapping"]

    mapping = {
        "source_database": "Ensembl_Plants",
        "source_release": RELEASE,
        "source_file": source_relative_path,
        "source_sha256": EXPECTED_SHA256,
        "identifier_candidate_protein_ids": sorted(identifier_candidates),
        "sequence_candidate_protein_ids": sorted(sequence_candidates),
        "identifier_sequence_concordant_protein_ids": sorted(concordant_candidates),
        "selected_associated_protein_ids": selected_confirmed,
        "selected_suspect_associated_protein_ids": selected_suspect,
        "sequence_validation_status": sequence_validation_status,
    }
    record["translated_proteins"] = translated_proteins
    record["peptide_dp_mapping"] = mapping
    record["associated_protein_ids"] = sorted(associated)
    record["suspect_associated_protein_ids"] = sorted(suspect - associated)
    record["unresolved_protein_candidate_ids"] = sorted(unresolved_candidates - associated - suspect)
    record["protein_mapping_status"] = status
    record["protein_mapping_evidence"] = evidence

    audit_row = {
        "library_transcript_id": transcript_id,
        "source_transcript_id": source_transcript_id,
        "library_gene_id": gene_id,
        "source_protein_ids": json_cell(source_protein_ids),
        "fasta_protein_ids": json_cell(sorted(fasta_protein_ids)),
        "fasta_missing_protein_ids": json_cell(sorted(fasta_missing_ids)),
        "identifier_candidate_protein_ids": json_cell(sorted(identifier_candidates)),
        "sequence_candidate_protein_ids": json_cell(sorted(sequence_candidates)),
        "identifier_sequence_concordant_protein_ids": json_cell(sorted(concordant_candidates)),
        "selected_associated_protein_ids": json_cell(selected_confirmed),
        "selected_suspect_associated_protein_ids": json_cell(selected_suspect),
        "mapping_status": status,
        "sequence_validation_status": sequence_validation_status,
        "sequence_sha256": json_cell(sequence_hashes),
        "evidence": json_cell(evidence),
    }
    return record, audit_row, conflicts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--apply", action="store_true", help="Replace Transcript Library outputs after full validation")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    kg_root = root / "KG"
    audit_root = root / "KG_audit"
    library_root = kg_root / "Library"
    fasta_path = kg_root / FASTA_RELATIVE_PATH
    transcript_index = library_root / "transcript_index.jsonl"
    transcript_root = library_root / "Transcript"
    protein_index = library_root / "protein_index.jsonl"
    gene_index = library_root / "gene_index.jsonl"
    manifest_path = library_root / "manifest.json"
    for required in (fasta_path, transcript_index, transcript_root, protein_index, gene_index, manifest_path):
        if not required.exists():
            raise FileNotFoundError(required)

    checksums = source_checksums(fasta_path)
    if (
        checksums["bsd_checksum"] != EXPECTED_BSD_CHECKSUM
        or checksums["blocks_1k"] != EXPECTED_1K_BLOCKS
        or checksums["sha256"] != EXPECTED_SHA256
    ):
        raise ValueError(f"Ensembl peptide FASTA checksum mismatch: {checksums}")

    started = time.time()
    print("Loading Ensembl Plants peptide FASTA", flush=True)
    peptides = load_fasta(fasta_path)
    print(f"  Peptides: {len(peptides):,}", flush=True)
    print("Building existing Protein Library identifier and sequence indices", flush=True)
    identifier_index, sequence_index = load_dp_indices(protein_index)
    gene_associations = load_gene_associations(gene_index)

    building_root = library_root / f".Transcript.peptide-building.{os.getpid()}"
    temporary_index = transcript_index.with_name(f".{transcript_index.name}.peptide.tmp")
    if building_root.exists():
        shutil.rmtree(building_root)
    building_root.mkdir(parents=True)
    peptide_rows: list[dict[str, Any]] = []
    mapping_rows: list[dict[str, Any]] = []
    unresolved_rows: list[dict[str, Any]] = []
    conflict_rows: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    validation_counts: Counter[str] = Counter()
    peptide_count = 0
    translated_sequence_count = 0
    confirmed_count = 0
    suspect_count = 0
    try:
        with transcript_index.open("r", encoding="utf-8") as source_handle, temporary_index.open(
            "w", encoding="utf-8", newline="\n"
        ) as index_handle:
            for count, line in enumerate(source_handle, start=1):
                record = json.loads(line)
                record, peptide_row, conflicts = enrich_record(
                    record,
                    peptides,
                    identifier_index,
                    sequence_index,
                    gene_associations,
                    FASTA_RELATIVE_PATH.as_posix(),
                )
                transcript_id = str(record["library_transcript_id"])
                transcript_dir = building_root / transcript_id
                transcript_dir.mkdir()
                record_text = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
                (transcript_dir / "library_transcript.json").write_text(record_text, encoding="utf-8", newline="")
                index_handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                peptide_rows.append(peptide_row)
                conflict_rows.extend(conflicts)
                status = str(record.get("protein_mapping_status", ""))
                validation = str(record.get("peptide_dp_mapping", {}).get("sequence_validation_status", ""))
                status_counts[status] += 1
                validation_counts[validation] += 1
                translated = record.get("translated_proteins") or []
                peptide_count += 1 if translated else 0
                translated_sequence_count += len(translated)
                associated_ids = stable_strings(record.get("associated_protein_ids"))
                suspect_ids = stable_strings(record.get("suspect_associated_protein_ids"))
                confirmed_count += 1 if associated_ids else 0
                suspect_count += 1 if not associated_ids and suspect_ids else 0
                mapping_rows.append({
                    "library_transcript_id": transcript_id,
                    "source_transcript_id": record.get("source_transcript_id", ""),
                    "library_gene_id": record.get("library_gene_id", ""),
                    "source_protein_ids": json_cell(stable_strings(record.get("source_protein_ids"))),
                    "mapping_status": status,
                    "associated_protein_ids": json_cell(associated_ids),
                    "suspect_associated_protein_ids": json_cell(suspect_ids),
                    "candidate_protein_ids": json_cell(stable_strings(record.get("unresolved_protein_candidate_ids"))),
                    "evidence": json_cell(stable_strings(record.get("protein_mapping_evidence"))),
                })
                if not associated_ids and not suspect_ids:
                    unresolved_rows.append({
                        "library_transcript_id": transcript_id,
                        "source_transcript_id": record.get("source_transcript_id", ""),
                        "library_gene_id": record.get("library_gene_id", ""),
                        "reason": status,
                        "source_protein_ids": json_cell(stable_strings(record.get("source_protein_ids"))),
                        "candidate_protein_ids": json_cell(stable_strings(record.get("unresolved_protein_candidate_ids"))),
                    })
                if count % 25000 == 0:
                    print(f"  Transcript records prepared: {count:,}", flush=True)

        if len(peptide_rows) != len({row["library_transcript_id"] for row in peptide_rows}):
            raise ValueError(f"Unexpected Transcript Library record count: {len(peptide_rows):,}")
        if any(json.loads(row["fasta_missing_protein_ids"]) for row in peptide_rows):
            raise ValueError(f"Not every explicit transcript protein was loaded from FASTA: {translated_sequence_count:,}")

        created_at = datetime.now(timezone.utc).isoformat()
        manifest = {
            "created_at": created_at,
            "source_scope": "KG only after source acquisition",
            "source": {
                "database": "Ensembl_Plants",
                "release": RELEASE,
                "assembly": ASSEMBLY,
                "assembly_accession": ASSEMBLY_ACCESSION,
                "url": SOURCE_URL,
                "kg_relative_path": FASTA_RELATIVE_PATH.as_posix(),
                "checksums": checksums,
                "official_bsd_checksum": EXPECTED_BSD_CHECKSUM,
                "official_1k_blocks": EXPECTED_1K_BLOCKS,
            },
            "fasta_peptide_count": len(peptides),
            "transcript_record_count": len(peptide_rows),
            "transcript_with_peptide_count": peptide_count,
            "translated_sequence_count": translated_sequence_count,
            "transcript_with_confirmed_dp_count": confirmed_count,
            "transcript_with_suspect_dp_count": suspect_count,
            "transcript_unresolved_dp_count": len(unresolved_rows),
            "protein_mapping_status_counts": dict(sorted(status_counts.items())),
            "sequence_validation_status_counts": dict(sorted(validation_counts.items())),
            "sequence_conflict_count": len(conflict_rows),
            "elapsed_seconds": round(time.time() - started, 2),
        }
        print(json.dumps({**manifest, "apply": bool(args.apply)}, ensure_ascii=False, indent=2), flush=True)
        if not args.apply:
            return 0

        audit_root.mkdir(parents=True, exist_ok=True)
        prepared_text = {
            audit_root / "library_transcript_ensembl_peptide_mapping.tsv": tsv_content(PEPTIDE_MAPPING_COLUMNS, peptide_rows),
            audit_root / "library_transcript_protein_mapping.tsv": tsv_content(PROTEIN_MAPPING_COLUMNS, mapping_rows),
            audit_root / "library_transcript_unresolved.tsv": tsv_content(UNRESOLVED_COLUMNS, unresolved_rows),
            audit_root / "library_transcript_sequence_conflicts.tsv": tsv_content(CONFLICT_COLUMNS, conflict_rows),
            audit_root / "library_transcript_peptide_mapping_manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            audit_root / "ensembl_plants_release_63_peptide_source.json": json.dumps(manifest["source"], ensure_ascii=False, indent=2) + "\n",
        }
        audit_temporary: dict[Path, Path] = {}
        for target, content in prepared_text.items():
            temporary = target.with_name(f".{target.name}.peptide.tmp")
            temporary.write_text(content, encoding="utf-8", newline="")
            audit_temporary[target] = temporary

        library_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        library_manifest.update({
            "updated_at": created_at,
            "transcript_with_ensembl_peptide": peptide_count,
            "transcript_translated_sequence_count": translated_sequence_count,
            "transcript_with_confirmed_protein_mapping": confirmed_count,
            "transcript_with_suspect_protein_mapping": suspect_count,
            "transcript_unresolved_protein_mapping_count": len(unresolved_rows),
            "transcript_sequence_conflict_count": len(conflict_rows),
            "transcript_protein_mapping_status_counts": dict(sorted(status_counts.items())),
            "ensembl_peptide_source": manifest["source"],
        })
        manifest_temporary = manifest_path.with_name(f".{manifest_path.name}.peptide.tmp")
        manifest_temporary.write_text(json.dumps(library_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="")

        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        backup_root = library_root / f".Transcript.before-peptide.{stamp}"
        backup_index = transcript_index.with_name(f".{transcript_index.name}.before-peptide.{stamp}")
        backup_manifest = manifest_path.with_name(f".{manifest_path.name}.before-peptide.{stamp}")
        audit_backups = {
            target: target.with_name(f".{target.name}.before-peptide.{stamp}")
            for target in prepared_text
            if target.exists()
        }
        if (
            backup_root.exists()
            or backup_index.exists()
            or backup_manifest.exists()
            or any(path.exists() for path in audit_backups.values())
        ):
            raise FileExistsError("Transcript peptide backup target already exists")
        root_moved = False
        index_moved = False
        root_installed = False
        index_installed = False
        manifest_moved = False
        manifest_installed = False
        installed_audits: list[Path] = []
        try:
            os.replace(transcript_root, backup_root)
            root_moved = True
            os.replace(transcript_index, backup_index)
            index_moved = True
            os.replace(building_root, transcript_root)
            root_installed = True
            os.replace(temporary_index, transcript_index)
            index_installed = True
            os.replace(manifest_path, backup_manifest)
            manifest_moved = True
            os.replace(manifest_temporary, manifest_path)
            manifest_installed = True
            for target, backup in audit_backups.items():
                os.replace(target, backup)
            for target, temporary in audit_temporary.items():
                os.replace(temporary, target)
                installed_audits.append(target)
        except BaseException:
            for target in installed_audits:
                if target.exists():
                    target.unlink()
            for target, backup in audit_backups.items():
                if backup.exists():
                    os.replace(backup, target)
            if manifest_installed and manifest_path.exists():
                manifest_path.unlink()
            if manifest_moved and backup_manifest.exists():
                os.replace(backup_manifest, manifest_path)
            if root_installed and transcript_root.exists():
                shutil.rmtree(transcript_root)
            if index_installed and transcript_index.exists():
                transcript_index.unlink()
            if root_moved and backup_root.exists():
                os.replace(backup_root, transcript_root)
            if index_moved and backup_index.exists():
                os.replace(backup_index, transcript_index)
            raise
        shutil.rmtree(backup_root)
        backup_index.unlink()
        backup_manifest.unlink()
        for backup in audit_backups.values():
            backup.unlink()
        print("Transcript Library peptide enrichment committed", flush=True)
        return 0
    finally:
        if building_root.exists():
            shutil.rmtree(building_root)
        if temporary_index.exists():
            temporary_index.unlink()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Transcript peptide mapping interrupted; temporary outputs were removed.", file=sys.stderr)
        raise SystemExit(130)
