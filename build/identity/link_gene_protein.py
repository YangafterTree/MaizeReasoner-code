#!/usr/bin/env python3
"""Build gene-protein entity link tables from deduplicated gene and protein records."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
OUT_DIR = (ROOT / "runs/molecular") / "outputs"
MAPPING_DIR = Path(os.environ.get("MAIZE_SOURCE_DIR", ROOT / "inputs/molecular/identity_tables"))

GENE_TABLE = MAPPING_DIR / "raw_gene_information_light_identity_deduplicated.tsv"
PROTEIN_TABLE = MAPPING_DIR / "raw_protein_information_light_identity_deduplicated.tsv"
GENE_NAME_MAP = MAPPING_DIR / "gene_entity_id_name_mapping.tsv"
GENE_NAME_SUSPECT_MAP = MAPPING_DIR / "gene_entity_id_name_mapping_suspect.tsv"

LINK_OUT = MAPPING_DIR / "gene_protein_entity_links.tsv"
SUSPECT_OUT = MAPPING_DIR / "gene_protein_entity_links_suspect.tsv"
SUMMARY_OUT = OUT_DIR / "gene_protein_entity_link_summary.json"

LINK_COLUMNS = [
    "gene_database_id",
    "protein_database_id",
    "mapping_confidence",
    "mapping_evidence_types",
    "mapping_evidence_values",
]

SUSPECT_COLUMNS = [
    "gene_database_id",
    "protein_database_id",
    "mapping_confidence",
    "mapping_evidence_types",
    "mapping_evidence_values",
    "candidate_gene_counts",
    "suspect_reasons",
]

PROTEIN_QUERY_FIELDS = [
    "corresponding_gene_ids",
    "primary_gene_names",
    "associated_gene_names",
    "orf_names",
    "source_record_ids",
]

FIELD_CONFIDENCE = {
    "corresponding_gene_ids": "high",
    "primary_gene_names": "high",
    "orf_names": "medium",
    "associated_gene_names": "medium",
    "source_record_ids": "medium",
}

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
INVALID_QUERY_VALUES = {"", "-", ".", "nan", "none", "null", "na", "n/a"}


def split_values(value: str) -> list[str]:
    return [
        item.strip()
        for item in str(value or "").split("|")
        if item.strip() and not item.strip().startswith("__TRUNCATED_")
    ]


def norm(value: str) -> str:
    return " ".join(str(value or "").strip().lower().split())


def is_valid_query(value: str) -> bool:
    value = norm(value)
    return value not in INVALID_QUERY_VALUES


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_rows(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def add_index(index: dict[str, set[str]], key: str, gene_id: str) -> None:
    key = norm(key)
    if key:
        index[key].add(gene_id)


def load_gene_name_index(path: Path) -> dict[str, str]:
    index = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            index[row["name"]] = row["gene_database_id"]
    return index


def load_gene_suspect_index(path: Path) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            index[row["name"]].add(row["gene_database_id"])
    return index


def build_direct_gene_indices(gene_rows: list[dict[str, str]]) -> dict[str, dict[str, set[str]]]:
    indices: dict[str, dict[str, set[str]]] = {
        "ncbi_gene_id": defaultdict(set),
        "gene_model_id": defaultdict(set),
        "transcript_id": defaultdict(set),
        "locus_tag": defaultdict(set),
        "clone_id": defaultdict(set),
    }
    field_map = {
        "ncbi_gene_id": "ncbi_gene_ids",
        "gene_model_id": "gene_model_ids",
        "transcript_id": "transcript_ids",
        "locus_tag": "locus_tags",
        "clone_id": "clone_ids",
    }
    for row in gene_rows:
        gene_id = row["gene_database_id"]
        for index_name, field in field_map.items():
            for value in split_values(row.get(field, "")):
                add_index(indices[index_name], value, gene_id)
    return indices


def direct_matches(value: str, indices: dict[str, dict[str, set[str]]]) -> list[tuple[str, set[str]]]:
    key = norm(value)
    out = []
    if not key:
        return out
    for evidence_type, index in indices.items():
        hits = index.get(key)
        if hits:
            out.append((evidence_type, set(hits)))
    return out


def best_confidence(values: list[str]) -> str:
    return max(values, key=lambda item: CONFIDENCE_RANK[item])


def main() -> None:
    gene_rows = read_rows(GENE_TABLE)
    protein_rows = read_rows(PROTEIN_TABLE)
    gene_name_index = load_gene_name_index(GENE_NAME_MAP)
    gene_suspect_index = load_gene_suspect_index(GENE_NAME_SUSPECT_MAP)
    direct_indices = build_direct_gene_indices(gene_rows)

    link_evidence: dict[tuple[str, str], dict[str, set[str]]] = {}
    link_confidences: dict[tuple[str, str], list[str]] = defaultdict(list)
    suspect_evidence: dict[tuple[str, str], dict[str, set[str]]] = {}
    suspect_confidences: dict[tuple[str, str], list[str]] = defaultdict(list)
    main_evidence_counts = Counter()
    suspect_reason_counts = Counter()
    protein_with_links = set()

    def record_main(gene_id: str, protein_id: str, evidence_type: str, evidence_value: str, confidence: str) -> None:
        key = (gene_id, protein_id)
        if key not in link_evidence:
            link_evidence[key] = {"types": set(), "values": set()}
        link_evidence[key]["types"].add(evidence_type)
        link_evidence[key]["values"].add(norm(evidence_value))
        link_confidences[key].append(confidence)
        main_evidence_counts[evidence_type] += 1
        protein_with_links.add(protein_id)

    def record_suspect(
        gene_ids: set[str],
        protein_id: str,
        evidence_type: str,
        evidence_value: str,
        reason: str,
        confidence: str,
    ) -> None:
        suspect_reason_counts[reason] += len(gene_ids)
        for gene_id in sorted(gene_ids):
            key = (gene_id, protein_id)
            if key not in suspect_evidence:
                suspect_evidence[key] = {"types": set(), "values": set(), "counts": set(), "reasons": set()}
            suspect_evidence[key]["types"].add(evidence_type)
            suspect_evidence[key]["values"].add(norm(evidence_value))
            suspect_evidence[key]["counts"].add(str(len(gene_ids)))
            suspect_evidence[key]["reasons"].add(reason)
            suspect_confidences[key].append(confidence)

    for protein in protein_rows:
        protein_id = protein["protein_database_id"]
        for field in PROTEIN_QUERY_FIELDS:
            field_confidence = FIELD_CONFIDENCE[field]
            for value in split_values(protein.get(field, "")):
                query = norm(value)
                if not is_valid_query(query):
                    continue

                direct_hit = False
                for direct_type, gene_ids in direct_matches(query, direct_indices):
                    evidence_type = f"{field}_to_{direct_type}"
                    if len(gene_ids) == 1:
                        record_main(next(iter(gene_ids)), protein_id, evidence_type, query, field_confidence)
                    else:
                        record_suspect(
                            gene_ids,
                            protein_id,
                            evidence_type,
                            query,
                            "direct_identifier_maps_to_multiple_gene_entities",
                            field_confidence,
                        )
                    direct_hit = True

                gene_id = gene_name_index.get(query)
                if gene_id:
                    record_main(gene_id, protein_id, f"{field}_to_unique_gene_name", query, field_confidence)
                    continue

                suspect_gene_ids = gene_suspect_index.get(query)
                if suspect_gene_ids:
                    record_suspect(
                        suspect_gene_ids,
                        protein_id,
                        f"{field}_to_suspect_gene_name",
                        query,
                        "gene_name_maps_to_multiple_gene_entities",
                        field_confidence,
                    )
                elif not direct_hit:
                    continue

    link_rows = []
    for (gene_id, protein_id), evidence in sorted(link_evidence.items()):
        link_rows.append(
            {
                "gene_database_id": gene_id,
                "protein_database_id": protein_id,
                "mapping_confidence": best_confidence(link_confidences[(gene_id, protein_id)]),
                "mapping_evidence_types": "|".join(sorted(evidence["types"])),
                "mapping_evidence_values": "|".join(sorted(evidence["values"])),
            }
        )

    suspect_rows = []
    for (gene_id, protein_id), evidence in sorted(suspect_evidence.items()):
        suspect_rows.append(
            {
                "gene_database_id": gene_id,
                "protein_database_id": protein_id,
                "mapping_confidence": best_confidence(suspect_confidences[(gene_id, protein_id)]),
                "mapping_evidence_types": "|".join(sorted(evidence["types"])),
                "mapping_evidence_values": "|".join(sorted(evidence["values"])),
                "candidate_gene_counts": "|".join(sorted(evidence["counts"], key=int)),
                "suspect_reasons": "|".join(sorted(evidence["reasons"])),
            }
        )

    write_rows(LINK_OUT, link_rows, LINK_COLUMNS)
    write_rows(SUSPECT_OUT, suspect_rows, SUSPECT_COLUMNS)

    linked_genes = {row["gene_database_id"] for row in link_rows}
    linked_proteins = {row["protein_database_id"] for row in link_rows}
    summary = {
        "gene_entities": len(gene_rows),
        "protein_entities": len(protein_rows),
        "main_link_rows": len(link_rows),
        "main_link_gene_entities": len(linked_genes),
        "main_link_protein_entities": len(linked_proteins),
        "suspect_link_rows": len(suspect_rows),
        "main_evidence_type_counts": dict(main_evidence_counts.most_common()),
        "suspect_reason_counts": dict(suspect_reason_counts.most_common()),
        "outputs": {
            "main": str(LINK_OUT),
            "suspect": str(SUSPECT_OUT),
        },
        "policy": {
            "main_table": "Only evidence values mapping to one gene entity are written to the main link table.",
            "suspect_table": "Evidence values mapping to multiple gene entities are written to the suspect link table.",
            "not_used": "Protein names are not used for gene-protein linking to avoid mixing protein labels with gene labels.",
            "allowed_cardinality": "Many-to-many links are allowed. Main output has one row per gene-protein pair with merged evidence.",
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
