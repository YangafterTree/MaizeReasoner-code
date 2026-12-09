#!/usr/bin/env python3
"""Build strict same-gene and same-protein identity tables from light raw tables."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
OUT_DIR = (ROOT / "runs/molecular") / "outputs"
MAPPING_DIR = Path(os.environ.get("MAIZE_SOURCE_DIR", ROOT / "inputs/molecular/identity_tables"))

GENE_IN = MAPPING_DIR / "raw_gene_information_light.tsv"
PROTEIN_IN = MAPPING_DIR / "raw_protein_information_light.tsv"
GENE_OUT = MAPPING_DIR / "raw_gene_information_light_identity_deduplicated.tsv"
PROTEIN_OUT = MAPPING_DIR / "raw_protein_information_light_identity_deduplicated.tsv"
SUMMARY_OUT = OUT_DIR / "raw_entity_light_identity_deduplication_summary.json"

GENE_ID_COLUMN = "gene_database_id"
PROTEIN_ID_COLUMN = "protein_database_id"
MERGED_IDS_COLUMN = "merged_source_database_ids"
EVIDENCE_COLUMN = "identity_merge_evidence"
GROUP_SIZE_COLUMN = "identity_group_size"

DESCRIPTION_COLUMNS = {
    "functional_descriptions",
    "other_designations_or_product_names",
    "protein_descriptions",
}


def split_values(value: str) -> list[str]:
    return [
        item
        for item in str(value or "").split("|")
        if item and not item.startswith("__TRUNCATED_")
    ]


def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader.fieldnames or []), list(reader)


def write_tsv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def normalize_text(value: str) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def token_jaccard(a: str, b: str) -> float:
    left = set(normalize_text(a).split())
    right = set(normalize_text(b).split())
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def is_highly_similar_description(a: str, b: str) -> bool:
    left = normalize_text(a)
    right = normalize_text(b)
    if not left or not right:
        return False
    if left == right:
        return True
    if len(left) < 35 or len(right) < 35:
        return False
    return SequenceMatcher(None, left, right).ratio() >= 0.94 or token_jaccard(left, right) >= 0.90


class DSU:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def add_key(index: dict[str, list[int]], key: str, row_index: int) -> None:
    key = key.strip()
    if key:
        index[key].append(row_index)


def gene_identity_keys(row: dict[str, str]) -> list[str]:
    keys = []
    for value in split_values(row.get("ncbi_gene_ids", "")):
        if value.isdigit():
            keys.append(f"ncbi_gene_id:{value}")
    for value in split_values(row.get("gene_model_ids", "")):
        if re.fullmatch(r"(?:Zm|GRMZM)[A-Za-z0-9_.-]+", value):
            keys.append(f"exact_gene_model:{value}")
    for value in split_values(row.get("locus_tags", "")):
        if value.startswith("ZEAMMB73_"):
            keys.append(f"exact_locus_tag:{value}")
    for value in split_values(row.get("source_record_ids", "")):
        if value.startswith("EnsemblRapid:"):
            keys.append(f"exact_ensembl_rapid:{value}")
    coordinate_values = [
        split_values(row.get("genome_versions", "")),
        split_values(row.get("chromosomes", "")),
        split_values(row.get("genomic_starts", "")),
        split_values(row.get("genomic_ends", "")),
        split_values(row.get("strands", "")),
    ]
    if all(len(values) == 1 for values in coordinate_values):
        genome, chromosome, start, end, strand = [values[0] for values in coordinate_values]
        if start.isdigit() and end.isdigit() and strand in {"+", "-"}:
            keys.append(f"exact_same_assembly_coordinates:{genome}:{chromosome}:{start}:{end}:{strand}")
    return keys


def protein_identity_keys(row: dict[str, str]) -> list[str]:
    keys = []
    for value in split_values(row.get("uniprot_accessions", "")):
        if re.fullmatch(r"[A-Z0-9]{6,10}(?:-\d+)?", value):
            keys.append(f"uniprot_accession:{value}")
    for value in split_values(row.get("uniprot_entry_names", "")):
        if value.endswith("_MAIZE"):
            keys.append(f"uniprot_entry_name:{value}")
    for value in split_values(row.get("refseq_cross_references", "")):
        if re.fullmatch(r"(?:NP|XP|YP|WP|AP)_[0-9.]+", value):
            keys.append(f"refseq_protein:{value}")
    for value in split_values(row.get("transcription_factor_ids", "")):
        if re.fullmatch(r"ZmaTF[0-9A-Za-z_.-]+", value):
            keys.append(f"exact_tf_id:{value}")
    return keys


def compact_column(values: list[str], column: str) -> str:
    kept: list[str] = []
    seen_exact = set()
    for value in values:
        if not value or value in seen_exact:
            continue
        if column in DESCRIPTION_COLUMNS and any(is_highly_similar_description(value, old) for old in kept):
            continue
        seen_exact.add(value)
        kept.append(value)
    return "|".join(kept)


def deduplicate(
    rows: list[dict[str, str]],
    columns: list[str],
    id_column: str,
    id_prefix: str,
    key_func,
) -> tuple[list[dict[str, str]], dict]:
    dsu = DSU(len(rows))
    key_index: dict[str, list[int]] = defaultdict(list)
    row_keys: list[list[str]] = []
    key_prefix_counts = Counter()

    for row_index, row in enumerate(rows):
        keys = sorted(set(key_func(row)))
        row_keys.append(keys)
        for key in keys:
            add_key(key_index, key, row_index)
            key_prefix_counts[key.split(":", 1)[0]] += 1

    for members in key_index.values():
        if len(members) > 1:
            first = members[0]
            for member in members[1:]:
                dsu.union(first, member)

    groups: dict[int, list[int]] = defaultdict(list)
    for row_index in range(len(rows)):
        groups[dsu.find(row_index)].append(row_index)

    group_evidence: dict[int, list[str]] = defaultdict(list)
    evidence_for_merged_groups = Counter()
    for key, key_members in key_index.items():
        roots = defaultdict(list)
        for member in key_members:
            roots[dsu.find(member)].append(member)
        for root, members in roots.items():
            if len(members) > 1:
                group_evidence[root].append(key)
                evidence_for_merged_groups[key.split(":", 1)[0]] += 1

    output_columns = (
        [id_column, MERGED_IDS_COLUMN, GROUP_SIZE_COLUMN, EVIDENCE_COLUMN]
        + [column for column in columns if column != id_column]
    )
    merged_rows = []
    group_size_counts = Counter()

    for new_index, members in enumerate(sorted(groups.values(), key=lambda group: min(group)), start=1):
        group_size_counts[len(members)] += 1
        row = {column: "" for column in output_columns}
        row[id_column] = f"{id_prefix}{new_index:08d}"
        row[MERGED_IDS_COLUMN] = "|".join(rows[member].get(id_column, "") for member in members)
        row[GROUP_SIZE_COLUMN] = str(len(members))
        row[EVIDENCE_COLUMN] = "|".join(sorted(group_evidence.get(dsu.find(members[0]), [])))

        for column in columns:
            if column == id_column:
                continue
            values = []
            for member in members:
                values.extend(split_values(rows[member].get(column, "")))
            row[column] = compact_column(values, column)
        merged_rows.append(row)

    summary = {
        "input_rows": len(rows),
        "output_rows": len(merged_rows),
        "merged_away_rows": len(rows) - len(merged_rows),
        "groups_by_size": dict(sorted(group_size_counts.items())),
        "identity_key_prefix_counts": dict(key_prefix_counts.most_common()),
        "merged_group_evidence_prefix_counts": dict(evidence_for_merged_groups.most_common()),
    }
    return merged_rows, summary


def main() -> None:
    MAPPING_DIR.mkdir(parents=True, exist_ok=True)
    gene_columns, gene_rows = read_tsv(GENE_IN)
    protein_columns, protein_rows = read_tsv(PROTEIN_IN)

    gene_deduplicated, gene_summary = deduplicate(
        gene_rows,
        gene_columns,
        GENE_ID_COLUMN,
        "G",
        gene_identity_keys,
    )
    protein_deduplicated, protein_summary = deduplicate(
        protein_rows,
        protein_columns,
        PROTEIN_ID_COLUMN,
        "P",
        protein_identity_keys,
    )

    write_tsv(GENE_OUT, gene_deduplicated, list(gene_deduplicated[0]))
    write_tsv(PROTEIN_OUT, protein_deduplicated, list(protein_deduplicated[0]))

    summary = {
        "gene": gene_summary,
        "protein": protein_summary,
        "outputs": {
            "gene": str(GENE_OUT),
            "protein": str(PROTEIN_OUT),
        },
        "policy": {
            "gene_automatic_merge": [
                "same NCBI GeneID",
                "same exact gene model ID",
                "same exact locus tag",
                "same exact Ensembl Rapid source ID",
                "same exact chromosome, strand, start, end, and genome version",
            ],
            "protein_automatic_merge": [
                "same UniProt accession",
                "same UniProt entry name",
                "same RefSeq protein accession",
                "same transcription factor ID",
            ],
            "not_used_for_automatic_merge": [
                "gene or protein symbols",
                "synonyms and aliases",
                "family names",
                "functional descriptions",
                "protein-gene correspondence",
                "cross-assembly coordinate similarity",
            ],
            "merged_information_policy": "All source values are retained as multi-value columns. Exact duplicate names are collapsed. Highly similar descriptions are collapsed. Similar but non-identical names are retained.",
        },
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
