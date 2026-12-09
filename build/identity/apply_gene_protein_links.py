#!/usr/bin/env python3
"""Add gene-protein link columns to deduplicated gene and protein entity tables."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
OUT_DIR = (ROOT / "runs/molecular") / "outputs"
MAPPING_DIR = Path(os.environ.get("MAIZE_SOURCE_DIR", ROOT / "inputs/molecular/identity_tables"))

GENE_TABLE = MAPPING_DIR / "raw_gene_information_light_identity_deduplicated.tsv"
PROTEIN_TABLE = MAPPING_DIR / "raw_protein_information_light_identity_deduplicated.tsv"
MAIN_LINKS = MAPPING_DIR / "gene_protein_entity_links.tsv"
SUSPECT_LINKS = MAPPING_DIR / "gene_protein_entity_links_suspect.tsv"
SUMMARY_OUT = OUT_DIR / "gene_protein_link_column_update_summary.json"

GENE_LINK_COLUMNS = ["associated_proteins", "suspect_associated_proteins"]
PROTEIN_LINK_COLUMNS = ["associated_genes", "suspect_associated_genes"]


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader.fieldnames or []), list(reader)


def write_rows(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load_links(path: Path) -> tuple[dict[str, set[str]], dict[str, set[str]], int]:
    gene_to_proteins: dict[str, set[str]] = defaultdict(set)
    protein_to_genes: dict[str, set[str]] = defaultdict(set)
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            gene_id = row["gene_database_id"]
            protein_id = row["protein_database_id"]
            if gene_id and protein_id:
                gene_to_proteins[gene_id].add(protein_id)
                protein_to_genes[protein_id].add(gene_id)
                row_count += 1
    return gene_to_proteins, protein_to_genes, row_count


def with_link_columns(columns: list[str], link_columns: list[str]) -> list[str]:
    columns = [column for column in columns if column not in link_columns]
    return columns + link_columns


def join_ids(values: set[str]) -> str:
    return "|".join(sorted(values))


def main() -> None:
    main_gene_to_proteins, main_protein_to_genes, main_link_rows = load_links(MAIN_LINKS)
    suspect_gene_to_proteins, suspect_protein_to_genes, suspect_link_rows = load_links(SUSPECT_LINKS)

    gene_columns, gene_rows = read_rows(GENE_TABLE)
    protein_columns, protein_rows = read_rows(PROTEIN_TABLE)

    gene_columns = with_link_columns(gene_columns, GENE_LINK_COLUMNS)
    protein_columns = with_link_columns(protein_columns, PROTEIN_LINK_COLUMNS)

    genes_with_associated = 0
    genes_with_suspect = 0
    for row in gene_rows:
        gene_id = row["gene_database_id"]
        associated = main_gene_to_proteins.get(gene_id, set())
        suspect = suspect_gene_to_proteins.get(gene_id, set())
        row["associated_proteins"] = join_ids(associated)
        row["suspect_associated_proteins"] = join_ids(suspect)
        genes_with_associated += bool(associated)
        genes_with_suspect += bool(suspect)

    proteins_with_associated = 0
    proteins_with_suspect = 0
    for row in protein_rows:
        protein_id = row["protein_database_id"]
        associated = main_protein_to_genes.get(protein_id, set())
        suspect = suspect_protein_to_genes.get(protein_id, set())
        row["associated_genes"] = join_ids(associated)
        row["suspect_associated_genes"] = join_ids(suspect)
        proteins_with_associated += bool(associated)
        proteins_with_suspect += bool(suspect)

    write_rows(GENE_TABLE, gene_columns, gene_rows)
    write_rows(PROTEIN_TABLE, protein_columns, protein_rows)

    summary = {
        "updated_tables": {
            "gene": str(GENE_TABLE),
            "protein": str(PROTEIN_TABLE),
        },
        "link_sources": {
            "main_links": str(MAIN_LINKS),
            "suspect_links": str(SUSPECT_LINKS),
        },
        "main_link_rows": main_link_rows,
        "suspect_link_rows": suspect_link_rows,
        "gene_rows": len(gene_rows),
        "protein_rows": len(protein_rows),
        "genes_with_associated_proteins": genes_with_associated,
        "genes_with_suspect_associated_proteins": genes_with_suspect,
        "proteins_with_associated_genes": proteins_with_associated,
        "proteins_with_suspect_associated_genes": proteins_with_suspect,
        "policy": {
            "associated_columns": "All main gene-protein links are added, regardless of confidence.",
            "suspect_columns": "All suspect gene-protein links are added, regardless of confidence.",
            "format": "Multiple IDs are pipe-delimited.",
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
