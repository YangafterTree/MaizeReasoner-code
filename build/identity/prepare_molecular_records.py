#!/usr/bin/env python3
"""Build light raw gene and protein information tables from source files."""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections import Counter
import os
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
RAW_DIR = Path(os.environ.get("MAIZE_RAW_DIR", ROOT / "inputs/molecular/sources"))
WORK_DIR = (ROOT / "runs/molecular")
OUT_DIR = WORK_DIR / "outputs"
MAPPING_DIR = Path(os.environ.get("MAIZE_SOURCE_DIR", ROOT / "inputs/molecular/identity_tables"))

GENE_COLUMNS = [
    "gene_database_id",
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
    "source_record_ids",
    "source_files",
]

PROTEIN_COLUMNS = [
    "protein_database_id",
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
    "source_record_ids",
    "source_files",
]


def clean(value: str) -> str:
    value = unquote(str(value or ""))
    value = value.replace("\u00a0", " ")
    value = re.sub(r"\s+", " ", value.strip())
    return "" if value == "-" else value


def split_multi(value: str) -> list[str]:
    value = clean(value)
    if not value:
        return []
    out = []
    seen = set()
    for part in re.split(r"[|;,]", value):
        item = clean(part)
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def split_space(value: str) -> list[str]:
    value = clean(value)
    if not value:
        return []
    out = []
    seen = set()
    for part in value.split():
        item = clean(part)
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def compact(values: set[str], max_items: int = 200) -> str:
    items = sorted(v for v in values if clean(v))
    if len(items) > max_items:
        return "|".join(items[:max_items]) + f"|__TRUNCATED_{len(items) - max_items}_ITEMS__"
    return "|".join(items)


def parse_ec_numbers(value: str) -> set[str]:
    return set(re.findall(r"EC\s+([0-9.-]+\.[0-9.-]+\.[0-9.-]+\.[0-9.-]+)", value or ""))


def parse_parenthetical_names(value: str) -> set[str]:
    out = set()
    for item in re.findall(r"\(([^()]+)\)", value or ""):
        item = clean(re.sub(r"^EC\s+", "", item))
        if item and not re.fullmatch(r"[0-9.-]+\.[0-9.-]+\.[0-9.-]+\.[0-9.-]+", item):
            out.add(item)
    return out


def parse_gff_attrs(value: str) -> dict[str, str]:
    out = {}
    for part in value.split(";"):
        if "=" in part:
            key, raw = part.split("=", 1)
            out[key] = clean(raw)
    return out


def iter_grassius_gene_rows(path: Path):
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        header = handle.readline().rstrip("\n").split(",")
        for line in handle:
            parts = line.rstrip("\n").split(",")
            if len(parts) < 8:
                continue
            if len(parts) > 8:
                parts = parts[:2] + [",".join(parts[2:-5])] + parts[-5:]
            yield dict(zip(header, parts))


class Store:
    def __init__(self, columns: list[str], key_column: str) -> None:
        self.columns = columns
        self.key_column = key_column
        self.records: dict[str, dict[str, set[str] | str]] = {}
        self.strong_index: dict[str, str] = {}
        self.source_counts: Counter[str] = Counter()

    def get(self, key: str) -> dict[str, set[str] | str]:
        if key not in self.records:
            row: dict[str, set[str] | str] = {column: set() for column in self.columns}
            row[self.key_column] = key
            self.records[key] = row
        return self.records[key]

    def add(self, key: str, column: str, value: str) -> None:
        value = clean(value)
        if not value:
            return
        target = self.get(key)[column]
        if isinstance(target, set):
            target.add(value)
        else:
            self.records[key][column] = value

    def add_many(self, key: str, column: str, values: list[str] | set[str]) -> None:
        for value in values:
            self.add(key, column, value)

    def add_source(self, key: str, file_name: str) -> None:
        self.add(key, "source_files", file_name)
        self.source_counts[file_name] += 1

    def add_index(self, key: str, token: str) -> None:
        token = clean(token)
        if not token:
            return
        self.strong_index.setdefault(token, key)
        self.strong_index.setdefault(token.lower(), key)

    def resolve(self, *tokens: str) -> str | None:
        hits = set()
        for token in tokens:
            token = clean(token)
            if not token:
                continue
            hit = self.strong_index.get(token) or self.strong_index.get(token.lower())
            if hit:
                hits.add(hit)
        return next(iter(hits)) if len(hits) == 1 else None

    def rows(self, id_prefix: str) -> list[dict[str, str]]:
        rows = []
        for key, record in sorted(self.records.items()):
            row = {}
            for column in self.columns:
                value = record.get(column, "")
                row[column] = compact(value) if isinstance(value, set) else clean(value)
            rows.append(row)
        id_column = self.columns[0]
        for index, row in enumerate(rows, start=1):
            row[id_column] = f"{id_prefix}{index:08d}"
        return rows


def read_ncbi_gene(genes: Store) -> None:
    file_name = "ncbi_Zea_mays.gene_info.gz"
    with gzip.open(RAW_DIR / file_name, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            gene_id = clean(row.get("GeneID", ""))
            if not gene_id:
                continue
            key = f"NCBI_GeneID:{gene_id}"
            genes.add(key, "ncbi_gene_ids", gene_id)
            genes.add(key, "gene_symbols", row.get("Symbol", ""))
            genes.add(key, "locus_tags", row.get("LocusTag", ""))
            genes.add_many(key, "synonyms", split_multi(row.get("Synonyms", "")))
            genes.add(key, "chromosomes", row.get("chromosome", ""))
            genes.add(key, "map_locations", row.get("map_location", ""))
            genes.add(key, "functional_descriptions", row.get("description", ""))
            genes.add(key, "gene_types", row.get("type_of_gene", ""))
            genes.add(key, "nomenclature_symbols", row.get("Symbol_from_nomenclature_authority", ""))
            genes.add(key, "nomenclature_full_names", row.get("Full_name_from_nomenclature_authority", ""))
            genes.add_many(key, "other_designations_or_product_names", split_multi(row.get("Other_designations", "")))
            genes.add(key, "feature_types", row.get("Feature_type", ""))
            for xref in split_multi(row.get("dbXrefs", "")):
                genes.add(key, "source_record_ids", xref)
                if xref.startswith("EnsemblRapid:"):
                    genes.add(key, "gene_model_ids", xref.split(":", 1)[1])
                    genes.add_index(key, xref.split(":", 1)[1])
            genes.add_source(key, file_name)
            genes.add_index(key, gene_id)
            genes.add_index(key, row.get("LocusTag", ""))


def read_maizegdb_fulldata(genes: Store) -> None:
    file_name = "maizegdb_Zm00001eb.1.fulldata.txt.gz"
    with gzip.open(RAW_DIR / file_name, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 14:
                continue
            source_record_id = clean(fields[0])
            gene_model = clean(fields[1])
            assembly = clean(fields[2])
            annotation = clean(fields[3])
            transcript = clean(fields[5])
            chromosome = clean(fields[7])
            start = clean(fields[8])
            end = clean(fields[9])
            symbol = clean(fields[10])
            go_text = clean(fields[13])
            key = genes.resolve(gene_model, source_record_id) or f"MaizeGDB:{gene_model or source_record_id}"
            genes.add(key, "source_record_ids", source_record_id)
            genes.add(key, "gene_model_ids", gene_model)
            genes.add(key, "transcript_ids", transcript)
            genes.add(key, "chromosomes", chromosome)
            genes.add(key, "genomic_starts", start)
            genes.add(key, "genomic_ends", end)
            genes.add(key, "gene_symbols", symbol)
            genes.add(key, "go_annotations", go_text)
            genes.add(key, "genome_versions", assembly)
            genes.add(key, "annotation_versions", annotation)
            genes.add_source(key, file_name)
            genes.add_index(key, source_record_id)
            genes.add_index(key, gene_model)
            genes.add_index(key, transcript)


def read_maizegdb_locus(genes: Store) -> None:
    file_name = "maizegdb_Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.genemodel_locus.txt.gz"
    with gzip.open(RAW_DIR / file_name, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            gene_model = clean(row.get("gene_name", ""))
            locus = clean(row.get("locus_name     ", "") or row.get("locus_name", ""))
            if not gene_model:
                continue
            key = genes.resolve(gene_model) or f"MaizeGDB:{gene_model}"
            genes.add(key, "gene_model_ids", gene_model)
            genes.add(key, "synonyms", locus)
            genes.add_source(key, file_name)
            genes.add_index(key, gene_model)


def read_ensembl_gff3(genes: Store) -> None:
    file_name = "ensembl_plants_zea_mays.gff3.gz"
    with gzip.open(RAW_DIR / file_name, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] not in {"gene", "mRNA", "transcript"}:
                continue
            seqid, source, feature, start, end, score, strand, phase, attrs_raw = fields
            attrs = parse_gff_attrs(attrs_raw)
            if feature == "gene":
                gene_id = attrs.get("gene_id") or attrs.get("ID", "").replace("gene:", "")
                key = genes.resolve(gene_id) or f"Ensembl:{gene_id}"
                genes.add(key, "gene_model_ids", gene_id)
                genes.add(key, "gene_types", attrs.get("biotype", ""))
                genes.add(key, "chromosomes", seqid)
                genes.add(key, "genomic_starts", start)
                genes.add(key, "genomic_ends", end)
                genes.add(key, "strands", strand)
                genes.add(key, "genome_versions", "Zm-B73-REFERENCE-NAM-5.0")
                genes.add(key, "annotation_versions", "Ensembl Plants release 63")
                genes.add_source(key, file_name)
                genes.add_index(key, gene_id)
            else:
                parent = attrs.get("Parent", "").replace("gene:", "")
                transcript_id = attrs.get("transcript_id") or attrs.get("ID", "").replace("transcript:", "")
                key = genes.resolve(parent, transcript_id) or f"Ensembl:{parent or transcript_id}"
                genes.add(key, "transcript_ids", transcript_id)
                genes.add(key, "gene_types", attrs.get("biotype", ""))
                genes.add_source(key, file_name)
                genes.add_index(key, transcript_id)


def read_grassius(genes: Store, proteins: Store) -> None:
    file_name = "grassius_maize_v5_gene_list.csv"
    for row in iter_grassius_gene_rows(RAW_DIR / file_name):
        gene_id = clean(row.get("gene ID", ""))
        protein_name = clean(row.get("protein name", ""))
        family = clean(row.get("family", ""))
        synonym = clean(row.get("synonym", ""))
        clone = clean(row.get("clone", ""))
        all_gene_ids = split_space(row.get("all gene IDs", ""))
        key = genes.resolve(gene_id, *all_gene_ids) or f"GRASSIUS:{gene_id or protein_name or synonym}"
        genes.add(key, "gene_model_ids", gene_id)
        genes.add_many(key, "gene_model_ids", all_gene_ids)
        genes.add(key, "synonyms", synonym)
        genes.add(key, "other_designations_or_product_names", protein_name)
        genes.add(key, "subgenomes", row.get("subgenome", ""))
        genes.add(key, "clone_ids", clone)
        genes.add(key, "gene_families", family)
        genes.add_source(key, file_name)
        for token in [gene_id, *all_gene_ids]:
            genes.add_index(key, token)
        protein_key = f"GRASSIUS:{gene_id or protein_name or synonym}"
        proteins.add(protein_key, "protein_names", protein_name)
        proteins.add(protein_key, "protein_families", family)
        proteins.add(protein_key, "associated_gene_names", synonym)
        proteins.add(protein_key, "corresponding_gene_ids", gene_id)
        proteins.add_many(protein_key, "corresponding_gene_ids", all_gene_ids)
        proteins.add(protein_key, "source_record_ids", clone)
        proteins.add_source(protein_key, file_name)
        proteins.add_index(protein_key, gene_id)


def read_planttfdb(genes: Store, proteins: Store) -> None:
    file_name = "planttfdb_Zma_TF_list.txt.gz"
    with gzip.open(RAW_DIR / file_name, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            tf_id = clean(row.get("TF_ID", ""))
            gene_id = clean(row.get("Gene_ID", ""))
            family = clean(row.get("Family", ""))
            key = genes.resolve(gene_id) or f"PlantTFDB:{gene_id}"
            genes.add(key, "gene_model_ids", gene_id)
            genes.add(key, "gene_families", family)
            genes.add(key, "source_record_ids", tf_id)
            genes.add_source(key, file_name)
            genes.add_index(key, gene_id)
            protein_key = f"PlantTFDB:{tf_id or gene_id}"
            proteins.add(protein_key, "transcription_factor_ids", tf_id)
            proteins.add(protein_key, "corresponding_gene_ids", gene_id)
            proteins.add(protein_key, "protein_families", family)
            proteins.add_source(protein_key, file_name)
            proteins.add_index(protein_key, tf_id)


def read_uniprot(proteins: Store) -> None:
    file_name = "uniprot_zea_mays_uniprotkb.tsv"
    with (RAW_DIR / file_name).open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            accession = clean(row.get("Entry", ""))
            if not accession:
                continue
            key = f"UniProt:{accession}"
            protein_name = clean(row.get("Protein names", ""))
            gene_names = split_space(row.get("Gene Names", ""))
            primary_gene = clean(row.get("Gene Names (primary)", ""))
            proteins.add(key, "uniprot_accessions", accession)
            proteins.add(key, "uniprot_entry_names", row.get("Entry Name", ""))
            proteins.add(key, "protein_names", protein_name)
            proteins.add_many(key, "ec_numbers", parse_ec_numbers(protein_name))
            proteins.add_many(key, "associated_gene_names", gene_names)
            proteins.add(key, "primary_gene_names", primary_gene)
            proteins.add_many(key, "protein_synonyms", parse_parenthetical_names(protein_name))
            proteins.add_many(key, "refseq_cross_references", split_multi(row.get("RefSeq", "")))
            proteins.add_many(key, "ensembl_cross_references", split_multi(row.get("Ensembl", "")))
            proteins.add(key, "protein_descriptions", protein_name)
            proteins.add_source(key, file_name)
            proteins.add_index(key, accession)


def read_maizegdb_uniprot(proteins: Store) -> None:
    file_name = "maizegdb_Zm-B73-REFERENCE-NAM.UniProt.proteins.tab.gz"
    with gzip.open(RAW_DIR / file_name, "rt", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            accession = clean(row.get("#Entry", ""))
            if not accession:
                continue
            key = proteins.resolve(accession) or f"MaizeGDB_UniProt:{accession}"
            protein_name = clean(row.get("Protein names", ""))
            primary_names = split_space(row.get("Gene names  (primary )", ""))
            orf_names = split_space(row.get("Gene names (ORF)", ""))
            synonym_names = split_space(row.get("Gene names  (synonym )", ""))
            proteins.add(key, "uniprot_accessions", accession)
            proteins.add(key, "uniprot_entry_names", row.get("Entry name", ""))
            proteins.add(key, "protein_names", protein_name)
            proteins.add_many(key, "ec_numbers", parse_ec_numbers(protein_name))
            proteins.add_many(key, "associated_gene_names", primary_names + orf_names + synonym_names)
            proteins.add_many(key, "primary_gene_names", primary_names)
            proteins.add_many(key, "orf_names", orf_names)
            proteins.add_many(key, "protein_synonyms", parse_parenthetical_names(protein_name))
            proteins.add(key, "protein_descriptions", protein_name)
            proteins.add_source(key, file_name)
            proteins.add_index(key, accession)


def write_tsv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def coverage(rows: list[dict[str, str]], columns: list[str]) -> dict[str, int]:
    return {column: sum(1 for row in rows if row.get(column)) for column in columns}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MAPPING_DIR.mkdir(parents=True, exist_ok=True)
    genes = Store(GENE_COLUMNS, "raw_gene_key")
    proteins = Store(PROTEIN_COLUMNS, "raw_protein_key")
    read_ncbi_gene(genes)
    read_maizegdb_fulldata(genes)
    read_maizegdb_locus(genes)
    read_ensembl_gff3(genes)
    read_grassius(genes, proteins)
    read_planttfdb(genes, proteins)
    read_uniprot(proteins)
    read_maizegdb_uniprot(proteins)
    gene_rows = genes.rows("G")
    protein_rows = proteins.rows("P")
    gene_path = MAPPING_DIR / "raw_gene_information_light.tsv"
    protein_path = MAPPING_DIR / "raw_protein_information_light.tsv"
    write_tsv(gene_path, gene_rows, GENE_COLUMNS)
    write_tsv(protein_path, protein_rows, PROTEIN_COLUMNS)
    summary = {
        "gene_rows": len(gene_rows),
        "protein_rows": len(protein_rows),
        "gene_columns": GENE_COLUMNS,
        "protein_columns": PROTEIN_COLUMNS,
        "gene_nonempty_by_column": coverage(gene_rows, GENE_COLUMNS),
        "protein_nonempty_by_column": coverage(protein_rows, PROTEIN_COLUMNS),
        "gene_source_counts": dict(genes.source_counts.most_common()),
        "protein_source_counts": dict(proteins.source_counts.most_common()),
        "outputs": {
            "gene": str(gene_path),
            "protein": str(protein_path),
        },
        "excluded_heavy_fields": [
            "exon_structure",
            "utr_regions",
            "cds_regions",
            "protein_sequences",
        ],
    }
    (OUT_DIR / "raw_entity_light_table_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
