#!/usr/bin/env python3
"""Build entity-to-name mapping tables for deduplicated gene and protein entities."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
OUT_DIR = (ROOT / "runs/molecular") / "outputs"
MAPPING_DIR = Path(os.environ.get("MAIZE_SOURCE_DIR", ROOT / "inputs/molecular/identity_tables"))
GENE_IN = MAPPING_DIR / "raw_gene_information_light_identity_deduplicated.tsv"
PROTEIN_IN = MAPPING_DIR / "raw_protein_information_light_identity_deduplicated.tsv"
GENE_OUT = MAPPING_DIR / "gene_entity_id_name_mapping.tsv"
PROTEIN_OUT = MAPPING_DIR / "protein_entity_id_name_mapping.tsv"
GENE_SUSPECT_OUT = MAPPING_DIR / "gene_entity_id_name_mapping_suspect.tsv"
PROTEIN_SUSPECT_OUT = MAPPING_DIR / "protein_entity_id_name_mapping_suspect.tsv"
SUMMARY_OUT = OUT_DIR / "entity_id_name_mapping_summary.json"

GENE_NAME_FIELDS = [
    "gene_symbols",
    "locus_tags",
    "synonyms",
    "nomenclature_symbols",
    "nomenclature_full_names",
    "other_designations_or_product_names",
    "gene_model_ids",
    "transcript_ids",
    "clone_ids",
]

PROTEIN_NAME_FIELDS = [
    "uniprot_accessions",
    "uniprot_entry_names",
    "protein_names",
    "ec_numbers",
    "protein_synonyms",
    "refseq_cross_references",
    "transcription_factor_ids",
]


def split_values(value: str) -> list[str]:
    return [
        item.strip()
        for item in str(value or "").split("|")
        if item.strip() and not item.strip().startswith("__TRUNCATED_")
    ]


def normalize_name(value: str) -> str:
    value = value.strip()
    value = re.sub(r"\s+", " ", value)
    return value


def output_name(value: str) -> str:
    return normalize_name(value).lower()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_rows(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build_mapping(
    rows: list[dict[str, str]],
    id_column: str,
    fields: list[str],
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict]:
    raw_output = []
    name_to_entities: dict[str, set[str]] = defaultdict(set)
    field_counts = Counter()
    ambiguous_examples = []

    for row in rows:
        entity_id = row[id_column]
        seen_entity_names = set()
        for field in fields:
            for raw_name in split_values(row.get(field, "")):
                name = output_name(raw_name)
                if not name:
                    continue
                if name in seen_entity_names:
                    continue
                seen_entity_names.add(name)
                field_counts[field] += 1
                name_to_entities[name].add(entity_id)
                raw_output.append(
                    {
                        id_column: entity_id,
                        "name": name,
                    }
                )

    ambiguous_names = {name for name, entities in name_to_entities.items() if len(entities) > 1}
    output = [row for row in raw_output if row["name"] not in ambiguous_names]
    suspect_output = [row for row in raw_output if row["name"] in ambiguous_names]

    for name, entities in sorted(name_to_entities.items(), key=lambda item: (-len(item[1]), item[0])):
        if len(entities) <= 1:
            break
        ambiguous_examples.append(
            {
                "name": name,
                "entity_count": len(entities),
                "example_entity_ids": sorted(entities)[:10],
            }
        )
        if len(ambiguous_examples) >= 20:
            break

    summary = {
        "entity_rows": len(rows),
        "raw_mapping_rows_before_suspect_split": len(raw_output),
        "mapping_rows": len(output),
        "suspect_mapping_rows": len(suspect_output),
        "unique_names": len(name_to_entities),
        "ambiguous_names_moved_to_suspect": len(ambiguous_names),
        "name_source_field_counts": dict(field_counts.most_common()),
        "ambiguous_name_examples": ambiguous_examples,
    }
    return output, suspect_output, summary


def main() -> None:
    MAPPING_DIR.mkdir(parents=True, exist_ok=True)
    gene_rows = read_rows(GENE_IN)
    protein_rows = read_rows(PROTEIN_IN)

    gene_mapping, gene_suspect_mapping, gene_summary = build_mapping(gene_rows, "gene_database_id", GENE_NAME_FIELDS)
    protein_mapping, protein_suspect_mapping, protein_summary = build_mapping(protein_rows, "protein_database_id", PROTEIN_NAME_FIELDS)

    write_rows(GENE_OUT, gene_mapping, ["gene_database_id", "name"])
    write_rows(PROTEIN_OUT, protein_mapping, ["protein_database_id", "name"])
    write_rows(GENE_SUSPECT_OUT, gene_suspect_mapping, ["gene_database_id", "name"])
    write_rows(PROTEIN_SUSPECT_OUT, protein_suspect_mapping, ["protein_database_id", "name"])

    summary = {
        "gene": gene_summary,
        "protein": protein_summary,
        "outputs": {
            "gene": str(GENE_OUT),
            "protein": str(PROTEIN_OUT),
            "gene_suspect": str(GENE_SUSPECT_OUT),
            "protein_suspect": str(PROTEIN_SUSPECT_OUT),
        },
        "policy": {
            "row_shape": "One entity ID and one name per row. Source fields are not retained in the output table.",
            "deduplication": "Within each entity, exact duplicate names and case-only duplicate names are collapsed after lowercasing. Similar but non-identical names are retained.",
            "case_policy": "All output names are lowercased.",
            "suspect_split_policy": "Names mapped to more than one entity ID are removed from the main mapping tables and written to suspect mapping tables.",
            "gene_name_fields": GENE_NAME_FIELDS,
            "protein_name_fields": PROTEIN_NAME_FIELDS,
            "protein_fields_excluded_to_reduce_gene_protein_mixing": [
                "associated_gene_names",
                "primary_gene_names",
                "orf_names",
                "corresponding_gene_ids",
            ],
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
