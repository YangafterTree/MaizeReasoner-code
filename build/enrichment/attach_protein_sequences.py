#!/usr/bin/env python3
"""Materialize UniProt and UniParc peptide sequences in Protein Library records."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


UNIPROT_RELEASE = os.environ.get("MAIZE_UNIPROT_RELEASE") or "2026_03"
TAXONOMY_ID = 4577
ACTIVE_FASTA_NAME = "Zea_mays_4577_uniprotkb_active.fasta.gz"
UNIPARC_NAME = "Zea_mays_4577_uniprotkb_inactive_to_uniparc.jsonl.gz"
MAIZEGDB_RELEASE = "Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1"
MAIZEGDB_UNIPROT_NAME = "Zm-B73-REFERENCE-NAM.UniProt.proteins.tab.gz"
PIPELINE_NAME = "dp_uniprot_uniparc_sequence_enrichment_v1"
AUDIT_COLUMNS = (
    "library_protein_id",
    "source_accession",
    "source_record_type",
    "source_sequence_id",
    "sequence_id",
    "sequence_length",
    "sequence_sha256",
    "mapping_method",
    "source_file",
    "evidence",
)
SEQUENCE_ID_PATTERN = re.compile(r"^DP\d{8}S(\d{4,})$")


def normalized_sequence(value: str) -> str:
    return "".join(value.split()).upper().rstrip("*")


def sequence_sha256(value: str) -> str:
    return hashlib.sha256(normalized_sequence(value).encode("ascii")).hexdigest()


def file_snapshot(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    md5_digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
            md5_digest.update(chunk)
    stat = path.stat()
    return {"size": stat.st_size, "sha256": digest.hexdigest(), "md5": md5_digest.hexdigest()}


def load_official_md5(path: Path) -> dict[str, str]:
    output: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="strict") as handle:
        for line in handle:
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and len(parts[0]) == 32:
                output[parts[1].lstrip("*")] = parts[0].lower()
    return output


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


def parse_uniprot_header(header: str) -> dict[str, str]:
    token, _, description = header.partition(" ")
    parts = token.split("|")
    if len(parts) != 3 or not parts[1]:
        raise ValueError(f"Unexpected UniProt FASTA header: {header}")
    protein_description = description.split(" OS=", 1)[0].strip()
    return {
        "entry_type": "reviewed" if parts[0] == "sp" else "unreviewed",
        "accession": parts[1],
        "entry_name": parts[2],
        "header": header,
        "description": protein_description,
    }


def load_active_fasta(path: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    current_header = ""
    parts: list[str] = []

    def flush() -> None:
        nonlocal current_header, parts
        if not current_header:
            return
        metadata = parse_uniprot_header(current_header)
        accession = metadata["accession"]
        sequence = normalized_sequence("".join(parts))
        if not sequence or accession in output:
            raise ValueError(f"Invalid or duplicate active UniProt record: {accession}")
        output[accession] = {
            **metadata,
            "sequence": sequence,
            "sequence_length": len(sequence),
            "sequence_sha256": sequence_sha256(sequence),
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
    return output


def normalize_mapping(item: dict[str, Any]) -> dict[str, Any]:
    accession = str(item.get("from", "")).strip()
    target = item.get("to")
    if not accession or not isinstance(target, dict):
        raise ValueError(f"Invalid UniParc mapping result: {item}")
    sequence = target.get("sequence")
    sequence_value = str(sequence.get("value", "")).strip().upper() if isinstance(sequence, dict) else ""
    if not sequence_value:
        raise ValueError(f"UniParc mapping has no sequence for {accession}")
    taxon_ids = sorted({
        int(taxon["commonTaxonId"])
        for taxon in target.get("commonTaxons") or []
        if isinstance(taxon, dict) and str(taxon.get("commonTaxonId", "")).isdigit()
    })
    return {
        "source_accession": accession,
        "uniparc_id": str(target.get("uniParcId", "")).strip(),
        "uniprotkb_accessions": sorted({
            str(value).strip() for value in target.get("uniProtKBAccessions") or [] if str(value).strip()
        }),
        "common_taxon_ids": taxon_ids,
        "sequence": sequence_value,
        "sequence_length": len(sequence_value),
        "sequence_md5": str(sequence.get("md5", "")).strip() if isinstance(sequence, dict) else "",
        "sequence_crc64": str(sequence.get("crc64", "")).strip() if isinstance(sequence, dict) else "",
        "oldest_cross_reference_created": str(target.get("oldestCrossRefCreated", "")).strip(),
        "most_recent_cross_reference_updated": str(target.get("mostRecentCrossRefUpdated", "")).strip(),
        "mapping_method": "UniProtKB_AC-ID_to_UniParc_official_id_mapping",
    }

def iter_uniparc_records(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        if path.name.endswith((".json", ".json.gz")):
            document = json.load(handle)
            for row in document["results"]:
                yield normalize_mapping(row)
        else:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def load_uniparc(path: Path) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for line_number, record in enumerate(iter_uniparc_records(path), start=1):
        accession = str(record.get("source_accession", "")).strip()
        uniparc_id = str(record.get("uniparc_id", "")).strip()
        sequence = normalized_sequence(str(record.get("sequence", "")))
        key = (accession, uniparc_id)
        if not accession or not uniparc_id or not sequence or key in seen:
            raise ValueError(f"Invalid UniParc record at {path}:{line_number}")
        if int(record.get("sequence_length", 0)) != len(sequence):
            raise ValueError(f"UniParc sequence length mismatch at {path}:{line_number}")
        seen.add(key)
        record["sequence"] = sequence
        record["sequence_sha256"] = sequence_sha256(sequence)
        output[accession].append(record)
    for accession in output:
        output[accession].sort(key=lambda item: str(item.get("uniparc_id", "")))
    return dict(output)


def load_maizegdb_accessions(path: Path) -> set[str]:
    output: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8", errors="strict") as handle:
        header = handle.readline()
        if not header.startswith("#Entry\t"):
            raise ValueError(f"Unexpected MaizeGDB UniProt table header: {header.rstrip()}")
        for line in handle:
            accession = line.split("\t", 1)[0].strip()
            if accession:
                output.add(accession)
    return output


def next_sequence_number(dp_id: str, sequences: list[dict[str, Any]]) -> int:
    maximum = 0
    for item in sequences:
        sequence_id = str(item.get("sequence_id", "")).strip()
        match = SEQUENCE_ID_PATTERN.fullmatch(sequence_id)
        if match and sequence_id.startswith(f"{dp_id}S"):
            maximum = max(maximum, int(match.group(1)))
    return maximum + 1


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_active_payload(
    item: dict[str, Any], source_file: str, sequence_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    accession = str(item["accession"])
    method = "exact_DP_uniprot_accession_to_UniProtKB_active_accession"
    evidence = [
        f"DP uniprot_accessions contains exact accession {accession}",
        f"UniProtKB release {UNIPROT_RELEASE} taxonomy {TAXONOMY_ID} FASTA contains exact accession {accession}",
    ]
    payload = {
        "source_database": "UniProt",
        "source_release": UNIPROT_RELEASE,
        "taxonomy_id": TAXONOMY_ID,
        "entry_type": item.get("entry_type", ""),
        "source_accession": accession,
        "entry_name": item.get("entry_name", ""),
        "sequence_name": accession,
        "description": item.get("description", ""),
        "fasta_header": item.get("header", ""),
        "sequence": item["sequence"],
        "sequence_length": item["sequence_length"],
        "sequence_sha256": item["sequence_sha256"],
        "sequence_id": sequence_id,
        "source_file": source_file,
        "source_url": (
            "https://rest.uniprot.org/uniprotkb/stream?compressed=true&format=fasta&query=%28organism_id%3A4577%29"
        ),
        "mapping_method": method,
        "mapping_evidence": evidence,
        "sequence_enrichment_pipeline": PIPELINE_NAME,
    }
    audit = {
        "source_accession": accession,
        "source_record_type": "UniProtKB_active",
        "source_sequence_id": accession,
        "sequence_id": sequence_id,
        "sequence_length": item["sequence_length"],
        "sequence_sha256": item["sequence_sha256"],
        "mapping_method": method,
        "source_file": source_file,
        "evidence": json_cell(evidence),
    }
    return payload, audit


def build_uniparc_payload(
    accession: str,
    item: dict[str, Any],
    source_file: str,
    maizegdb_source_file: str,
    sequence_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    uniparc_id = str(item["uniparc_id"])
    versioned = [
        value for value in item.get("uniprotkb_accessions") or [] if str(value).split(".", 1)[0] == accession
    ]
    source_sequence_id = versioned[0] if len(versioned) == 1 else uniparc_id
    method = "exact_DP_uniprot_accession_via_UniProtKB_AC-ID_to_UniParc"
    evidence = [
        f"DP raw_protein_key contains exact MaizeGDB_UniProt accession {accession}",
        f"MaizeGDB UniProt metadata table contains exact accession {accession}",
        f"UniProt official ID mapping maps {accession} to {uniparc_id}",
        "all returned UniParc sequence versions are retained because the DP source does not specify an accession version",
    ]
    payload = {
        "source_database": "UniParc",
        "source_release": UNIPROT_RELEASE,
        "taxonomy_id": TAXONOMY_ID,
        "source_accession": accession,
        "uniparc_id": uniparc_id,
        "uniprotkb_accession_versions": item.get("uniprotkb_accessions") or [],
        "sequence_name": source_sequence_id,
        "description": "Archived sequence for an inactive UniProtKB accession",
        "sequence": item["sequence"],
        "sequence_length": item["sequence_length"],
        "sequence_sha256": item["sequence_sha256"],
        "sequence_md5": item.get("sequence_md5", ""),
        "sequence_crc64": item.get("sequence_crc64", ""),
        "sequence_id": sequence_id,
        "source_file": source_file,
        "source_metadata_file": maizegdb_source_file,
        "source_url": f"https://rest.uniprot.org/uniparc/{uniparc_id}",
        "mapping_method": method,
        "mapping_evidence": evidence,
        "sequence_enrichment_pipeline": PIPELINE_NAME,
    }
    audit = {
        "source_accession": accession,
        "source_record_type": "UniProtKB_inactive_UniParc_archive",
        "source_sequence_id": source_sequence_id,
        "sequence_id": sequence_id,
        "sequence_length": item["sequence_length"],
        "sequence_sha256": item["sequence_sha256"],
        "mapping_method": method,
        "source_file": source_file,
        "evidence": json_cell(evidence),
    }
    return payload, audit


def enrich_record(
    record: dict[str, Any],
    active: dict[str, dict[str, Any]],
    archived: dict[str, list[dict[str, Any]]],
    active_source_file: str,
    archive_source_file: str,
    maizegdb_source_file: str,
    maizegdb_accessions: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dp_id = str(record.get("library_protein_id", "")).strip()
    if not dp_id:
        raise ValueError("Protein Library record lacks library_protein_id")
    existing = [
        item for item in record.get("protein_sequences") or []
        if item.get("sequence_enrichment_pipeline") != PIPELINE_NAME
    ]
    next_number = next_sequence_number(dp_id, existing)
    generated: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    matched_active: list[str] = []
    matched_archived: dict[str, list[str]] = {}

    raw_keys = {str(value).strip() for value in record.get("raw_protein_key") or [] if str(value).strip()}
    for accession in sorted({str(value).strip() for value in record.get("uniprot_accessions") or [] if str(value).strip()}):
        if accession in active:
            if f"UniProt:{accession}" not in raw_keys:
                raise ValueError(f"Active accession {accession} lacks an exact UniProt raw key in {dp_id}")
            sequence_id = f"{dp_id}S{next_number:04d}"
            next_number += 1
            payload, audit = build_active_payload(active[accession], active_source_file, sequence_id)
            generated.append(payload)
            audit_rows.append({"library_protein_id": dp_id, **audit})
            matched_active.append(accession)
        for item in archived.get(accession, []):
            if f"MaizeGDB_UniProt:{accession}" not in raw_keys:
                raise ValueError(f"Archived accession {accession} lacks an exact MaizeGDB_UniProt raw key in {dp_id}")
            if accession not in maizegdb_accessions:
                raise ValueError(f"Archived accession {accession} is absent from the MaizeGDB UniProt table")
            sequence_id = f"{dp_id}S{next_number:04d}"
            next_number += 1
            payload, audit = build_uniparc_payload(
                accession, item, archive_source_file, maizegdb_source_file, sequence_id
            )
            generated.append(payload)
            audit_rows.append({"library_protein_id": dp_id, **audit})
            matched_archived.setdefault(accession, []).append(str(item["uniparc_id"]))

    record["protein_sequences"] = existing + generated
    accessions = {str(value).strip() for value in record.get("uniprot_accessions") or [] if str(value).strip()}
    matched = set(matched_active) | set(matched_archived)
    record["dp_sequence_enrichment"] = {
        "pipeline": PIPELINE_NAME,
        "uniprot_release": UNIPROT_RELEASE,
        "taxonomy_id": TAXONOMY_ID,
        "active_accessions": matched_active,
        "archived_accession_uniparc_ids": matched_archived,
        "unresolved_accessions": sorted(accessions - matched),
        "added_sequence_count": len(generated),
    }
    return record, audit_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve())
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    library_root = root / "KG" / "Library"
    source_root = library_root / "Source" / "UniProt" / f"release-{UNIPROT_RELEASE}"
    active_path = source_root / ACTIVE_FASTA_NAME
    archive_path = source_root / UNIPARC_NAME
    if not archive_path.is_file():
        archive_path = next((p for p in (source_root / "uniparc_mapping.json.gz", source_root / "uniparc_mapping.json")
                             if p.is_file()), archive_path)
    maizegdb_path = (
        library_root / "Source" / "MaizeGDB" / MAIZEGDB_RELEASE / MAIZEGDB_UNIPROT_NAME
    )
    maizegdb_root = maizegdb_path.parent
    maizegdb_source_names = (
        "Zm-B73-REFERENCE-NAM-5.0.md5",
        "Zm-B73-REFERENCE-NAM-5.0.README",
        "Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.protein.fa.gz",
        "Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3.gz",
        "Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1_entap_results.tsv.gz",
        "Zm00001eb.1.fulldata.txt.gz",
        MAIZEGDB_UNIPROT_NAME,
    )
    maizegdb_sources = [maizegdb_root / name for name in maizegdb_source_names]
    protein_index = library_root / "protein_index.jsonl"
    protein_root = library_root / "Protein"
    library_manifest_path = library_root / "manifest.json"
    audit_root = root / "KG_audit"
    for required in (
        active_path,
        archive_path,
        *maizegdb_sources,
        protein_index,
        protein_root,
        library_manifest_path,
    ):
        if not required.exists():
            raise FileNotFoundError(required)

    started = time.time()
    print("Loading active UniProt maize FASTA", flush=True)
    active = load_active_fasta(active_path)
    print(f"  Active sequences: {len(active):,}", flush=True)
    print("Loading inactive UniProt accession mappings from UniParc", flush=True)
    archived = load_uniparc(archive_path)
    print(
        f"  Archived accessions: {len(archived):,}; sequence versions: {sum(len(v) for v in archived.values()):,}",
        flush=True,
    )
    maizegdb_accessions = load_maizegdb_accessions(maizegdb_path)
    print(f"  MaizeGDB UniProt metadata accessions: {len(maizegdb_accessions):,}", flush=True)
    official_maizegdb_md5 = load_official_md5(maizegdb_root / "Zm-B73-REFERENCE-NAM-5.0.md5")
    maizegdb_source_manifest: list[dict[str, Any]] = []
    for path in maizegdb_sources:
        snapshot = file_snapshot(path)
        expected_md5 = "" if path.name == "Zm-B73-REFERENCE-NAM-5.0.md5" else official_maizegdb_md5.get(path.name, "")
        if expected_md5 and snapshot["md5"] != expected_md5:
            raise ValueError(f"MaizeGDB checksum mismatch for {path.name}")
        maizegdb_source_manifest.append({
            "path": f"Library/Source/MaizeGDB/{MAIZEGDB_RELEASE}/{path.name}",
            **snapshot,
            "official_md5": expected_md5,
            "official_md5_verified": bool(expected_md5),
        })

    active_relative = f"Library/Source/UniProt/release-{UNIPROT_RELEASE}/{ACTIVE_FASTA_NAME}"
    archive_relative = f"Library/Source/UniProt/release-{UNIPROT_RELEASE}/{archive_path.name}"
    maizegdb_relative = f"Library/Source/MaizeGDB/{MAIZEGDB_RELEASE}/{MAIZEGDB_UNIPROT_NAME}"
    temporary_index = protein_index.with_name(f".{protein_index.name}.sequence.tmp")
    building_root = library_root / f".Protein.sequence-building.{os.getpid()}"
    if building_root.exists():
        shutil.rmtree(building_root)
    building_root.mkdir(parents=True)
    audit_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    seen_accession_owner: dict[str, str] = {}
    record_count = 0
    try:
        with protein_index.open("r", encoding="utf-8") as source, temporary_index.open(
            "w", encoding="utf-8", newline="\n"
        ) as target:
            for record_count, line in enumerate(source, start=1):
                record = json.loads(line)
                dp_id = str(record.get("library_protein_id", "")).strip()
                for value in record.get("uniprot_accessions") or []:
                    accession = str(value).strip()
                    previous = seen_accession_owner.get(accession)
                    if previous and previous != dp_id:
                        raise ValueError(f"UniProt accession {accession} belongs to both {previous} and {dp_id}")
                    seen_accession_owner[accession] = dp_id
                before = len(record.get("protein_sequences") or [])
                record, rows = enrich_record(
                    record,
                    active,
                    archived,
                    active_relative,
                    archive_relative,
                    maizegdb_relative,
                    maizegdb_accessions,
                )
                after = len(record.get("protein_sequences") or [])
                audit_rows.extend(rows)
                summary = record["dp_sequence_enrichment"]
                counts["records"] += 1
                counts["records_with_sequences_before"] += int(before > 0)
                counts["records_with_sequences_after"] += int(after > 0)
                counts["records_with_active_accession"] += int(bool(summary["active_accessions"]))
                counts["records_with_archived_accession"] += int(bool(summary["archived_accession_uniparc_ids"]))
                counts["records_with_unresolved_accession"] += int(bool(summary["unresolved_accessions"]))
                counts["sequence_count_before"] += before
                counts["sequence_count_after"] += after
                counts["sequence_count_added"] += summary["added_sequence_count"]
                record_text = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
                record_dir = building_root / dp_id
                record_dir.mkdir()
                (record_dir / "library_protein.json").write_text(record_text, encoding="utf-8", newline="")
                target.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                if record_count % 25000 == 0:
                    print(f"  Protein records prepared: {record_count:,}", flush=True)

        expected_accessions = set(active) | set(archived)
        missing_owners = expected_accessions - set(seen_accession_owner)
        if missing_owners:
            raise ValueError(f"Source sequences include {len(missing_owners)} accessions absent from DP records")
        unresolved_source_accessions = set(seen_accession_owner) - expected_accessions
        if unresolved_source_accessions:
            raise ValueError(f"DP records include {len(unresolved_source_accessions)} accessions without source sequences")

        created_at = datetime.now(timezone.utc).isoformat()
        manifest = {
            "created_at": created_at,
            "source_scope": "KG only after source acquisition",
            "pipeline": PIPELINE_NAME,
            "uniprot_release": UNIPROT_RELEASE,
            "taxonomy_id": TAXONOMY_ID,
            "active_source": {"path": active_relative, **file_snapshot(active_path)},
            "uniparc_source": {"path": archive_relative, **file_snapshot(archive_path)},
            "maizegdb_uniprot_source": {"path": maizegdb_relative, **file_snapshot(maizegdb_path)},
            "maizegdb_sources": maizegdb_source_manifest,
            "active_accession_count": len(active),
            "archived_accession_count": len(archived),
            "archived_sequence_version_count": sum(len(items) for items in archived.values()),
            "unique_dp_accession_count": len(seen_accession_owner),
            **dict(counts),
            "audit_row_count": len(audit_rows),
            "elapsed_seconds": round(time.time() - started, 2),
        }
        print(json.dumps({**manifest, "apply": bool(args.apply)}, ensure_ascii=False, indent=2), flush=True)
        if not args.apply:
            return 0

        audit_root.mkdir(parents=True, exist_ok=True)
        audit_targets = {
            audit_root / "library_protein_sequence_source_mapping.tsv": tsv_content(AUDIT_COLUMNS, audit_rows),
            audit_root / "library_protein_sequence_enrichment_manifest.json": json.dumps(
                manifest, ensure_ascii=False, indent=2
            ) + "\n",
        }
        audit_temporaries: dict[Path, Path] = {}
        for target, content in audit_targets.items():
            temporary = target.with_name(f".{target.name}.sequence.tmp")
            temporary.write_text(content, encoding="utf-8", newline="")
            audit_temporaries[target] = temporary

        library_manifest = json.loads(library_manifest_path.read_text(encoding="utf-8"))
        library_manifest.update({
            "updated_at": created_at,
            "protein_with_sequences": counts["records_with_sequences_after"],
            "protein_sequence_count": counts["sequence_count_after"],
            "protein_sequence_enrichment": manifest,
        })
        manifest_temporary = library_manifest_path.with_name(f".{library_manifest_path.name}.sequence.tmp")
        manifest_temporary.write_text(
            json.dumps(library_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline=""
        )

        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        backup_root = library_root / f".Protein.before-sequence.{stamp}"
        backup_index = protein_index.with_name(f".{protein_index.name}.before-sequence.{stamp}")
        backup_manifest = library_manifest_path.with_name(f".{library_manifest_path.name}.before-sequence.{stamp}")
        os.replace(protein_root, backup_root)
        os.replace(protein_index, backup_index)
        os.replace(library_manifest_path, backup_manifest)
        os.replace(building_root, protein_root)
        os.replace(temporary_index, protein_index)
        os.replace(manifest_temporary, library_manifest_path)
        for target, temporary in audit_temporaries.items():
            if target.exists():
                os.replace(target, target.with_name(f".{target.name}.before-sequence.{stamp}"))
            os.replace(temporary, target)
        print(f"Applied Protein Library sequence enrichment; backup: {backup_root.name}", flush=True)
        return 0
    finally:
        if building_root.exists():
            shutil.rmtree(building_root)
        if temporary_index.exists():
            temporary_index.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
