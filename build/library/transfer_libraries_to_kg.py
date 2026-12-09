#!/usr/bin/env python3
from __future__ import annotations

import csv
import gzip
import json
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB = ROOT / "paper_database"
KG_LIBRARY = ROOT / "KG/Library"
KG_ENTITY = ROOT / "KG/Entity"
KG_AUDIT = ROOT / "KG_audit"
WORK_DIR = ROOT / "runs/library_transfer"
RAW_DIR = Path(os.environ.get("MAIZE_RAW_DIR", ROOT / "inputs/molecular/sources"))

SOURCE_DIR = Path(os.environ.get("MAIZE_SOURCE_DIR", ROOT / "inputs/molecular/identity_tables"))
GENE_IN = SOURCE_DIR / "raw_gene_information_light_identity_deduplicated.tsv"
PROTEIN_IN = SOURCE_DIR / "raw_protein_information_light_identity_deduplicated.tsv"

ME_TO_LIBRARY = DB / "entities/ME/source_mappings/me_to_library_mapping.tsv"
RE_TO_ME = DB / "entities/ME/source_mappings/re_to_me_mapping.tsv"
ENTITY_ID_MAPPING = KG_AUDIT / "entity_id_mapping.tsv"

PREVIOUS_EVIDENCE_FILES = [
    DB / "entities/library_mappings/re_gene_library_precise_mapping_collapsed.tsv",
    DB / "entities/library_mappings/re_gene_library_fuzzy_candidates_collapsed.tsv",
    DB / "entities/library_mappings/re_protein_library_precise_mapping_collapsed.tsv",
    DB / "entities/library_mappings/re_protein_library_fuzzy_candidates_collapsed.tsv",
    DB / "entities/library_mappings/re_gene_library_possible_inferred_guaranteed_mapping.tsv",
    DB / "entities/library_mappings/re_protein_library_possible_inferred_guaranteed_mapping.tsv",
]
EVIDENCE_FILES = []
for previous in PREVIOUS_EVIDENCE_FILES:
    source = "library_ranked" if "guaranteed" in previous.name else "library_name_matches"
    generated_candidates = DB / "entities/_work" / source / previous.name
    EVIDENCE_FILES.append(generated_candidates if generated_candidates.is_file() else previous)


GENE_DIR = KG_LIBRARY / "Gene"
PROTEIN_DIR = KG_LIBRARY / "Protein"
GENE_INDEX = KG_LIBRARY / "gene_index.jsonl"
PROTEIN_INDEX = KG_LIBRARY / "protein_index.jsonl"
MANIFEST = KG_LIBRARY / "manifest.json"
SUMMARY = WORK_DIR / "library_transfer_summary.json"
PROGRESS = WORK_DIR / "library_transfer_progress.json"

GENE_AUDIT = KG_AUDIT / "library_gene_id_mapping.tsv"
PROTEIN_AUDIT = KG_AUDIT / "library_protein_id_mapping.tsv"
GENE_ENTITY_AUDIT = KG_AUDIT / "library_gene_entity_mapping.tsv"
PROTEIN_ENTITY_AUDIT = KG_AUDIT / "library_protein_entity_mapping.tsv"
GENE_PROTEIN_AUDIT = KG_AUDIT / "library_gene_protein_mapping.tsv"

OLD_ID_RE = re.compile(r"\b(?:G\d{8}|P\d{8}|ME\d{8}|RE\d{8}|A\d{12}(?:K\d{4}|E\d{4}|L\d{4}|P\d{4})?)\b")
DG_RE = re.compile(r"^DG\d{8}$")
DP_RE = re.compile(r"^DP\d{8}$")

DROP_GENE_COLUMNS = {
    "gene_database_id",
    "merged_source_database_ids",
    "identity_group_size",
    "identity_merge_evidence",
    "source_record_ids",
    "source_files",
    "associated_proteins",
    "suspect_associated_proteins",
}

DROP_PROTEIN_COLUMNS = {
    "protein_database_id",
    "merged_source_database_ids",
    "identity_group_size",
    "identity_merge_evidence",
    "source_record_ids",
    "source_files",
    "associated_genes",
    "suspect_associated_genes",
}

GENE_FIELDS = [
    "library_gene_id",
    "entity_mappings",
    "source_databases",
    "cds_regions",
    "raw_gene_key",
    "ncbi_gene_ids",
    "gene_symbols",
    "locus_tags",
    "synonyms",
    "chromosomes",
    "map_locations",
    "functional_descriptions",
    "gene_types",
    "nomenclature_symbols",
    "nomenclature_full_names",
    "other_designations_or_product_names",
    "feature_types",
    "gene_model_ids",
    "transcript_ids",
    "genomic_starts",
    "genomic_ends",
    "strands",
    "go_annotations",
    "genome_versions",
    "annotation_versions",
    "subgenomes",
    "clone_ids",
    "gene_families",
    "associated_protein_ids",
    "suspect_associated_protein_ids",
]

PROTEIN_FIELDS = [
    "library_protein_id",
    "entity_mappings",
    "source_databases",
    "protein_sequences",
    "raw_protein_key",
    "uniprot_accessions",
    "uniprot_entry_names",
    "protein_names",
    "ec_numbers",
    "associated_gene_names",
    "primary_gene_names",
    "orf_names",
    "protein_synonyms",
    "refseq_cross_references",
    "ensembl_cross_references",
    "protein_families",
    "transcription_factor_ids",
    "corresponding_gene_ids",
    "protein_descriptions",
    "associated_gene_ids",
    "suspect_associated_gene_ids",
]


def set_csv_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def json_line(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def clean(value: str | None) -> str:
    if value is None:
        return ""
    value = str(value).replace("\u00a0", " ")
    return re.sub(r"\s+", " ", value.strip())


def split_values(value: str | None) -> list[str]:
    value = clean(value)
    if not value:
        return []
    out: list[str] = []
    seen = set()
    for part in value.split("|"):
        item = clean(part)
        if not item or item.startswith("__TRUNCATED_"):
            continue
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def value_array(value: str | None) -> list[str]:
    return split_values(value)


def source_database_from_file(file_name: str) -> str:
    name = file_name.lower()
    if "ncbi" in name:
        return "NCBI_Gene"
    if "ensembl" in name:
        return "Ensembl_Plants"
    if "maizegdb" in name and "uniprot" in name:
        return "MaizeGDB_UniProt"
    if "maizegdb" in name:
        return "MaizeGDB"
    if "grassius" in name:
        return "GRASSIUS"
    if "planttfdb" in name:
        return "PlantTFDB"
    if "uniprot" in name:
        return "UniProt"
    return "unknown"


def source_databases(row: dict[str, str]) -> list[str]:
    values = [source_database_from_file(item) for item in split_values(row.get("source_files"))]
    return sorted({value for value in values if value and value != "unknown"})


def source_gene_to_dg(source_id: str, source_gene_to_library: dict[str, str]) -> str | None:
    return source_gene_to_library.get(source_id)


def source_protein_to_dp(source_id: str, source_protein_to_library: dict[str, str]) -> str | None:
    return source_protein_to_library.get(source_id)


def parse_attrs(raw: str) -> dict[str, str]:
    out = {}
    for part in raw.split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        out[key] = clean(value)
    return out


def add_token(index: dict[str, list[int]], token: str, item_index: int) -> None:
    token = clean(token)
    if token:
        index[token].append(item_index)


def load_cds_regions() -> tuple[list[dict], dict[str, list[int]]]:
    regions: list[dict] = []
    token_index: dict[str, list[int]] = defaultdict(list)
    path = RAW_DIR / "ensembl_plants_zea_mays.gff3.gz"
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9:
                continue
            seqid, source, feature, start, end, score, strand, phase, attrs_raw = fields
            if feature != "CDS":
                continue
            attrs = parse_attrs(attrs_raw)
            transcript_id = attrs.get("Parent", "").replace("transcript:", "")
            protein_id = attrs.get("protein_id", "")
            gene_id = transcript_id.split("_T")[0] if "_T" in transcript_id else ""
            item = {
                "source_database": "Ensembl_Plants",
                "gene_id": gene_id,
                "transcript_id": transcript_id,
                "protein_id": protein_id,
                "chromosome": seqid,
                "start": int(start) if start.isdigit() else start,
                "end": int(end) if end.isdigit() else end,
                "strand": strand,
                "phase": phase,
            }
            idx = len(regions)
            regions.append(item)
            add_token(token_index, gene_id, idx)
            add_token(token_index, transcript_id, idx)
            add_token(token_index, protein_id, idx)
    return regions, token_index


def load_protein_sequences() -> tuple[list[dict], dict[str, list[int]]]:
    sequences: list[dict] = []
    token_index: dict[str, list[int]] = defaultdict(list)
    seen = set()

    def add_sequence(sequence_name: str, sequence: str, source_database: str, description: str = "") -> None:
        sequence_name = clean(sequence_name)
        sequence = clean(sequence).replace(" ", "")
        if not sequence_name or not sequence:
            return
        key = (sequence_name, sequence, source_database)
        if key in seen:
            return
        seen.add(key)
        gene_id = sequence_name.split("_P")[0] if "_P" in sequence_name else ""
        item = {
            "source_database": source_database,
            "sequence_name": sequence_name,
            "corresponding_gene_id": gene_id,
            "description": clean(description),
            "sequence": sequence,
        }
        idx = len(sequences)
        sequences.append(item)
        add_token(token_index, sequence_name, idx)
        add_token(token_index, gene_id, idx)

    csv_path = RAW_DIR / "grassius_maize_v5_sequences.csv"
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            add_sequence(row.get("transcript ID", ""), row.get("sequence", ""), "GRASSIUS")

    for file_name, source_database in [
        ("grassius_maize_v5_sequences.fasta", "GRASSIUS"),
        ("planttfdb_Zma_pep.fas.gz", "PlantTFDB"),
    ]:
        path = RAW_DIR / file_name
        opener = gzip.open if path.suffix == ".gz" else open
        current_id = ""
        current_desc = ""
        parts: list[str] = []

        def flush() -> None:
            nonlocal current_id, current_desc, parts
            if current_id:
                add_sequence(current_id, "".join(parts), source_database, current_desc)
            current_id = ""
            current_desc = ""
            parts = []

        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    flush()
                    header = line[1:]
                    header_parts = header.split(maxsplit=1)
                    current_id = clean(header_parts[0])
                    current_desc = clean(header_parts[1] if len(header_parts) > 1 else "")
                else:
                    parts.append(line)
            flush()
    return sequences, token_index


def collect_indexed_items(
    tokens: list[str],
    items: list[dict],
    index: dict[str, list[int]],
    id_prefix: str,
    id_label: str,
) -> list[dict]:
    seen = set()
    selected = []
    for token in tokens:
        for item_index in index.get(token, []):
            item = items[item_index]
            signature = json.dumps(item, ensure_ascii=False, sort_keys=True)
            if signature in seen:
                continue
            seen.add(signature)
            selected.append(dict(item))
    for idx, item in enumerate(selected, start=1):
        item[id_label] = f"{id_prefix}{idx:04d}"
    return selected


def load_library_id_maps() -> tuple[dict[str, str], dict[str, str]]:
    gene_map = {}
    protein_map = {}
    with GENE_IN.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for idx, row in enumerate(csv.DictReader(handle, delimiter="\t"), start=1):
            source_id = row["gene_database_id"]
            gene_map[source_id] = f"DG{idx:08d}"
    with PROTEIN_IN.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for idx, row in enumerate(csv.DictReader(handle, delimiter="\t"), start=1):
            source_id = row["protein_database_id"]
            protein_map[source_id] = f"DP{idx:08d}"
    return gene_map, protein_map


def load_me_to_entity() -> dict[str, str]:
    mapping = {}
    with ENTITY_ID_MAPPING.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["source_layer"] == "ME":
                mapping[row["source_entity_id"]] = row["entity_id"]
    return mapping


def load_me_library_rows() -> list[dict[str, str]]:
    rows = []
    with ME_TO_LIBRARY.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            rows.append(row)
    return rows


def load_me_to_re(needed_me: set[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    with RE_TO_ME.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            me_id = row["me_entity_id"]
            if me_id in needed_me:
                out[me_id].append(row["real_entity_id"])
    return out


def compact_evidence(value: str, max_items: int = 5) -> list[str]:
    items = [clean(item) for item in value.split(" | ") if clean(item)]
    if not items and clean(value):
        items = [clean(value)]
    return items[:max_items]


def load_re_library_evidence(needed_pairs: set[tuple[str, str]]) -> dict[tuple[str, str], list[str]]:
    evidence: dict[tuple[str, str], list[str]] = defaultdict(list)
    for path in EVIDENCE_FILES:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                pair = (row.get("real_entity_id", ""), row.get("library_entity_id", ""))
                if pair not in needed_pairs:
                    continue
                for item in compact_evidence(row.get("match_evidence", "")):
                    if item not in evidence[pair] and len(evidence[pair]) < 5:
                        evidence[pair].append(item)
    return dict(evidence)


def build_entity_mappings(
    gene_id_map: dict[str, str],
    protein_id_map: dict[str, str],
) -> tuple[dict[str, list[dict]], dict[str, list[dict]], dict]:
    me_to_entity = load_me_to_entity()
    me_library_rows = load_me_library_rows()
    needed_me = {row["me_entity_id"] for row in me_library_rows if row["me_entity_id"] in me_to_entity}
    me_to_re = load_me_to_re(needed_me)
    needed_pairs = set()
    for row in me_library_rows:
        me_id = row["me_entity_id"]
        library_id = row["library_entity_id"]
        for real_entity_id in me_to_re.get(me_id, []):
            needed_pairs.add((real_entity_id, library_id))
    re_evidence = load_re_library_evidence(needed_pairs)

    gene_entities: dict[str, list[dict]] = defaultdict(list)
    protein_entities: dict[str, list[dict]] = defaultdict(list)
    stats = Counter()
    for row in me_library_rows:
        me_id = row["me_entity_id"]
        entity_id = me_to_entity.get(me_id)
        if not entity_id:
            stats["missing_me_entity_id"] += 1
            continue
        source_library_id = row["library_entity_id"]
        entity_type = row["entity_type"]
        if entity_type == "gene":
            library_id = gene_id_map.get(source_library_id)
            target = gene_entities
        elif entity_type == "protein":
            library_id = protein_id_map.get(source_library_id)
            target = protein_entities
        else:
            stats["unknown_entity_type"] += 1
            continue
        if not library_id:
            stats[f"missing_{entity_type}_library_id"] += 1
            continue
        evidence_items: list[str] = []
        for real_entity_id in me_to_re.get(me_id, []):
            for item in re_evidence.get((real_entity_id, source_library_id), []):
                if item not in evidence_items and len(evidence_items) < 8:
                    evidence_items.append(item)
        if not evidence_items:
            evidence_items = ["final_me_library_mapping_without_detailed_match_evidence"]
            stats["mappings_without_detailed_evidence"] += 1
        target[library_id].append(
            {
                "entity_id": entity_id,
                "library_mapping": row["library_mapping"],
                "evidence": evidence_items,
            }
        )
        stats[f"{entity_type}_entity_mappings"] += 1
    for target in [gene_entities, protein_entities]:
        for key, values in list(target.items()):
            values.sort(key=lambda item: item["entity_id"])
    return dict(gene_entities), dict(protein_entities), dict(stats)


def clean_output() -> None:
    KG_LIBRARY.mkdir(parents=True, exist_ok=True)
    for folder, pattern in [(GENE_DIR, DG_RE), (PROTEIN_DIR, DP_RE)]:
        folder.mkdir(parents=True, exist_ok=True)
        for child in folder.iterdir():
            if child.is_dir() and pattern.fullmatch(child.name):
                shutil.rmtree(child)
    for path in [GENE_INDEX, PROTEIN_INDEX, MANIFEST]:
        if path.exists():
            path.unlink()


def convert_gene_row(
    row: dict[str, str],
    library_gene_id: str,
    entity_mappings: list[dict],
    protein_id_map: dict[str, str],
    cds_items: list[dict],
    cds_index: dict[str, list[int]],
) -> dict:
    tokens = value_array(row.get("gene_model_ids")) + value_array(row.get("transcript_ids"))
    cds_regions = collect_indexed_items(tokens, cds_items, cds_index, library_gene_id + "CDS", "region_id")
    payload = {
        "library_gene_id": library_gene_id,
        "entity_mappings": entity_mappings,
        "source_databases": source_databases(row),
        "cds_regions": cds_regions,
    }
    for field in GENE_FIELDS:
        if field in payload or field in DROP_GENE_COLUMNS or field.startswith("associated_") or field.startswith("suspect_associated_"):
            continue
        payload[field] = value_array(row.get(field))
    payload["associated_protein_ids"] = sorted(
        {protein_id_map[item] for item in value_array(row.get("associated_proteins")) if item in protein_id_map}
    )
    payload["suspect_associated_protein_ids"] = sorted(
        {protein_id_map[item] for item in value_array(row.get("suspect_associated_proteins")) if item in protein_id_map}
    )
    return {field: payload.get(field, [] if field not in {"library_gene_id"} else "") for field in GENE_FIELDS}


def convert_protein_row(
    row: dict[str, str],
    library_protein_id: str,
    entity_mappings: list[dict],
    gene_id_map: dict[str, str],
    sequence_items: list[dict],
    sequence_index: dict[str, list[int]],
) -> dict:
    raw_key = clean(row.get("raw_protein_key"))
    raw_key_token = raw_key.split(":", 1)[1] if ":" in raw_key else raw_key
    tokens = (
        [raw_key_token]
        + value_array(row.get("corresponding_gene_ids"))
        + value_array(row.get("transcription_factor_ids"))
        + value_array(row.get("orf_names"))
        + value_array(row.get("ensembl_cross_references"))
    )
    protein_sequences = collect_indexed_items(tokens, sequence_items, sequence_index, library_protein_id + "S", "sequence_id")
    payload = {
        "library_protein_id": library_protein_id,
        "entity_mappings": entity_mappings,
        "source_databases": source_databases(row),
        "protein_sequences": protein_sequences,
    }
    for field in PROTEIN_FIELDS:
        if field in payload or field in DROP_PROTEIN_COLUMNS or field.startswith("associated_") or field.startswith("suspect_associated_"):
            continue
        payload[field] = value_array(row.get(field))
    payload["associated_gene_ids"] = sorted(
        {gene_id_map[item] for item in value_array(row.get("associated_genes")) if item in gene_id_map}
    )
    payload["suspect_associated_gene_ids"] = sorted(
        {gene_id_map[item] for item in value_array(row.get("suspect_associated_genes")) if item in gene_id_map}
    )
    return {field: payload.get(field, [] if field not in {"library_protein_id"} else "") for field in PROTEIN_FIELDS}


def write_library_json(folder: Path, filename: str, payload: dict) -> bool:
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    leak = bool(OLD_ID_RE.search(text))
    (folder / filename).write_text(text, encoding="utf-8")
    return leak


def transfer() -> dict:
    set_csv_limit()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    clean_output()
    gene_id_map, protein_id_map = load_library_id_maps()
    write_json(PROGRESS, {"stage": "load_cds_regions", "updated_at": now_iso()})
    cds_items, cds_index = load_cds_regions()
    write_json(PROGRESS, {"stage": "load_protein_sequences", "updated_at": now_iso(), "cds_region_count": len(cds_items)})
    sequence_items, sequence_index = load_protein_sequences()
    write_json(PROGRESS, {"stage": "build_entity_mappings", "updated_at": now_iso(), "protein_sequence_count": len(sequence_items)})
    gene_entity_mappings, protein_entity_mappings, entity_mapping_stats = build_entity_mappings(gene_id_map, protein_id_map)

    stats = Counter()
    start = time.time()
    with (
        GENE_INDEX.open("w", encoding="utf-8") as gene_index,
        PROTEIN_INDEX.open("w", encoding="utf-8") as protein_index,
        GENE_AUDIT.open("w", encoding="utf-8", newline="") as gene_audit,
        PROTEIN_AUDIT.open("w", encoding="utf-8", newline="") as protein_audit,
        GENE_ENTITY_AUDIT.open("w", encoding="utf-8", newline="") as gene_entity_audit,
        PROTEIN_ENTITY_AUDIT.open("w", encoding="utf-8", newline="") as protein_entity_audit,
        GENE_PROTEIN_AUDIT.open("w", encoding="utf-8", newline="") as gene_protein_audit,
    ):
        gene_audit.write("library_gene_id\tsource_gene_database_id\n")
        protein_audit.write("library_protein_id\tsource_protein_database_id\n")
        gene_entity_audit.write("library_gene_id\tentity_id\tlibrary_mapping\tevidence_count\n")
        protein_entity_audit.write("library_protein_id\tentity_id\tlibrary_mapping\tevidence_count\n")
        gene_protein_audit.write("library_gene_id\tlibrary_protein_id\trelation_type\n")

        with GENE_IN.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            for idx, row in enumerate(csv.DictReader(handle, delimiter="\t"), start=1):
                source_id = row["gene_database_id"]
                library_id = gene_id_map[source_id]
                payload = convert_gene_row(
                    row,
                    library_id,
                    gene_entity_mappings.get(library_id, []),
                    protein_id_map,
                    cds_items,
                    cds_index,
                )
                if write_library_json(GENE_DIR / library_id, "library_gene.json", payload):
                    stats["gene_old_id_leak"] += 1
                gene_index.write(json_line(payload))
                gene_audit.write(f"{library_id}\t{source_id}\n")
                for item in payload["entity_mappings"]:
                    gene_entity_audit.write(
                        f"{library_id}\t{item['entity_id']}\t{item['library_mapping']}\t{len(item['evidence'])}\n"
                    )
                for protein_id in payload["associated_protein_ids"]:
                    gene_protein_audit.write(f"{library_id}\t{protein_id}\tassociated\n")
                for protein_id in payload["suspect_associated_protein_ids"]:
                    gene_protein_audit.write(f"{library_id}\t{protein_id}\tsuspect_associated\n")
                stats["gene_count"] += 1
                stats["gene_cds_regions"] += len(payload["cds_regions"])
                stats["gene_with_cds_regions"] += 1 if payload["cds_regions"] else 0
                stats["gene_entity_mapping_count"] += len(payload["entity_mappings"])
                if idx % 10000 == 0:
                    write_json(PROGRESS, {"stage": "write_gene", "done": idx, "updated_at": now_iso()})

        with PROTEIN_IN.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            for idx, row in enumerate(csv.DictReader(handle, delimiter="\t"), start=1):
                source_id = row["protein_database_id"]
                library_id = protein_id_map[source_id]
                payload = convert_protein_row(
                    row,
                    library_id,
                    protein_entity_mappings.get(library_id, []),
                    gene_id_map,
                    sequence_items,
                    sequence_index,
                )
                if write_library_json(PROTEIN_DIR / library_id, "library_protein.json", payload):
                    stats["protein_old_id_leak"] += 1
                protein_index.write(json_line(payload))
                protein_audit.write(f"{library_id}\t{source_id}\n")
                for item in payload["entity_mappings"]:
                    protein_entity_audit.write(
                        f"{library_id}\t{item['entity_id']}\t{item['library_mapping']}\t{len(item['evidence'])}\n"
                    )
                for gene_id in payload["associated_gene_ids"]:
                    gene_protein_audit.write(f"{gene_id}\t{library_id}\tassociated\n")
                for gene_id in payload["suspect_associated_gene_ids"]:
                    gene_protein_audit.write(f"{gene_id}\t{library_id}\tsuspect_associated\n")
                stats["protein_count"] += 1
                stats["protein_sequences"] += len(payload["protein_sequences"])
                stats["protein_with_sequences"] += 1 if payload["protein_sequences"] else 0
                stats["protein_entity_mapping_count"] += len(payload["entity_mappings"])
                if idx % 25000 == 0:
                    write_json(PROGRESS, {"stage": "write_protein", "done": idx, "updated_at": now_iso()})

    elapsed = time.time() - start
    summary = {
        "created_at": now_iso(),
        "gene_count": stats["gene_count"],
        "protein_count": stats["protein_count"],
        "gene_entity_mapping_count": stats["gene_entity_mapping_count"],
        "protein_entity_mapping_count": stats["protein_entity_mapping_count"],
        "gene_with_cds_regions": stats["gene_with_cds_regions"],
        "gene_cds_region_count": stats["gene_cds_regions"],
        "protein_with_sequences": stats["protein_with_sequences"],
        "protein_sequence_count": stats["protein_sequences"],
        "old_id_leak_counts": {
            "gene": stats["gene_old_id_leak"],
            "protein": stats["protein_old_id_leak"],
        },
        "entity_mapping_stats": entity_mapping_stats,
        "loaded_auxiliary_counts": {
            "cds_regions": len(cds_items),
            "protein_sequences": len(sequence_items),
        },
        "elapsed_seconds": round(elapsed, 2),
        "outputs": {
            "library_dir": str(KG_LIBRARY),
            "gene_index": str(GENE_INDEX),
            "protein_index": str(PROTEIN_INDEX),
            "manifest": str(MANIFEST),
            "gene_audit": str(GENE_AUDIT),
            "protein_audit": str(PROTEIN_AUDIT),
            "gene_entity_audit": str(GENE_ENTITY_AUDIT),
            "protein_entity_audit": str(PROTEIN_ENTITY_AUDIT),
            "gene_protein_audit": str(GENE_PROTEIN_AUDIT),
        },
    }
    write_json(MANIFEST, summary)
    write_json(SUMMARY, summary)
    write_json(PROGRESS, {**summary, "stage": "complete", "updated_at": now_iso()})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    transfer()
