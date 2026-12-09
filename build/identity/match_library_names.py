#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from difflib import SequenceMatcher
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
RE_ENTITY_INDEX = ROOT / "paper_database/entities/_work/source_entities/entity_index.tsv"
LIBRARY_DIR = Path(os.environ.get("MAIZE_SOURCE_DIR", ROOT / "inputs/molecular/identity_tables"))
GENE_NAME_TABLE = LIBRARY_DIR / "gene_entity_id_name_mapping.tsv"
PROTEIN_NAME_TABLE = LIBRARY_DIR / "protein_entity_id_name_mapping.tsv"
GENE_SUSPECT_TABLE = LIBRARY_DIR / "gene_entity_id_name_mapping_suspect.tsv"
PROTEIN_SUSPECT_TABLE = LIBRARY_DIR / "protein_entity_id_name_mapping_suspect.tsv"
DEFAULT_OUT_DIR = ROOT / "paper_database/entities/_work/library_name_matches"

csv.field_size_limit(sys.maxsize)

ROMAN_TO_ARABIC = {
    "x": "10",
    "ix": "9",
    "viii": "8",
    "vii": "7",
    "vi": "6",
    "v": "5",
    "iv": "4",
    "iii": "3",
    "ii": "2",
    "i": "1",
}
ARABIC_TO_ROMAN = {value: key for key, value in ROMAN_TO_ARABIC.items()}

CONTEXT_PREFIXES = ("zeammb73", "zeamays", "maize", "gene", "protein")
CONTEXT_SUFFIXES = ("gene", "genes", "protein", "proteins")
GENERIC_KEYS = {
    "gene",
    "genes",
    "protein",
    "proteins",
    "enzyme",
    "enzymes",
    "transporter",
    "transporters",
    "factor",
    "factors",
    "domain",
    "domains",
    "family",
    "families",
    "subunit",
    "subunits",
}


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clean_text(value: object) -> str:
    return " ".join(str(value or "").replace("\t", " ").split())


def normalize(value: str) -> str:
    text = clean_text(value).casefold()
    text = text.replace("α", "alpha").replace("β", "beta").replace("γ", "gamma").replace("δ", "delta")
    return re.sub(r"[^a-z0-9]+", "", text)


def is_informative_key(key: str, min_len: int) -> bool:
    if len(key) < min_len:
        return False
    if key in GENERIC_KEYS:
        return False
    if key.isdigit() and len(key) < 5:
        return False
    return True


def strip_context_key(key: str) -> str:
    out = key
    changed = True
    while changed:
        changed = False
        for prefix in CONTEXT_PREFIXES:
            if out.startswith(prefix) and len(out) > len(prefix) + 2:
                out = out[len(prefix) :]
                changed = True
        if out.startswith("zm") and len(out) > 4 and not out[2].isdigit():
            out = out[2:]
            changed = True
        for suffix in CONTEXT_SUFFIXES:
            if out.endswith(suffix) and len(out) > len(suffix) + 2:
                out = out[: -len(suffix)]
                changed = True
    return out


def roman_arabic_key_variants(key: str) -> set[str]:
    variants = {key}
    for roman, arabic in ROMAN_TO_ARABIC.items():
        if key.endswith(roman) and len(key) > len(roman) + 1:
            variants.add(key[: -len(roman)] + arabic)
    digit_match = re.search(r"([1-9]|10)$", key)
    if digit_match and len(key) > len(digit_match.group(1)) + 1:
        digit = digit_match.group(1)
        roman = ARABIC_TO_ROMAN.get(digit)
        if roman:
            variants.add(key[: -len(digit)] + roman)
    return variants


def split_name_parts(value: str) -> list[tuple[str, str]]:
    text = clean_text(value)
    parts = [("full", text)]
    for token in re.split(r"[\s,;()\\[\\]{}]+", text):
        token = token.strip()
        if token:
            parts.append(("token", token))
    for token in re.split(r"[/|]+", text):
        token = token.strip()
        if token and token != text:
            parts.append(("segment", token))
    return parts


def name_variants(value: str, min_len: int) -> list[tuple[str, str, str]]:
    variants: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    for part_kind, part in split_name_parts(value):
        base = normalize(part)
        keys = {base, strip_context_key(base)}
        expanded = set()
        for key in keys:
            expanded.update(roman_arabic_key_variants(key))
            stripped = strip_context_key(key)
            expanded.add(stripped)
            expanded.update(roman_arabic_key_variants(stripped))
        for key in expanded:
            if not is_informative_key(key, min_len):
                continue
            variant_type = f"{part_kind}"
            if key != base:
                variant_type += ":normalized_prefix_or_roman"
            marker = (key, variant_type)
            if marker not in seen:
                seen.add(marker)
                variants.append((key, part, variant_type))
    return variants


def split_values(value: object) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in re.split(r"[;\n|]", str(value or "")):
        text = clean_text(item)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def iter_re_entities(class_name: str, min_len: int):
    with RE_ENTITY_INDEX.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if clean_text(row.get("class_name")).casefold() != class_name.casefold():
                continue
            variants: list[tuple[str, str, str, str]] = []
            for field in ("entity_name", "aliases"):
                for name in split_values(row.get(field, "")):
                    for key, source_part, variant_type in name_variants(name, min_len):
                        variants.append((key, field, source_part, variant_type))
            yield row["real_entity_id"], row["entity_name"], row["aliases"], variants


def load_library_variants(path: Path, id_field: str, min_len: int, source: str):
    key_to_records: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    all_records: list[tuple[str, str, str, str, str]] = []
    row_count = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            row_count += 1
            library_id = clean_text(row.get(id_field))
            name = clean_text(row.get("name"))
            if not library_id or not name:
                continue
            for key, source_part, variant_type in name_variants(name, min_len):
                record = (library_id, name, source_part, variant_type, source)
                key_to_records[key].append(record)
                all_records.append((key, *record))
    return key_to_records, all_records, row_count


def merge_key_maps(*maps: dict[str, list[tuple[str, str, str, str]]]):
    out: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for mapping in maps:
        for key, records in mapping.items():
            out[key].extend(records)
    return dict(out)


def evidence(mode: str, library_name: str, library_variant: str, re_field: str, re_name: str, re_variant: str, score: float | None = None) -> str:
    score_part = f":score={score:.3f}" if score is not None else ""
    return f"{mode}{score_part}:library_name:{library_name}:library_variant:{library_variant}=>{re_field}:{re_name}:re_variant:{re_variant}"


def build_precise(
    class_name: str,
    library_path: Path,
    id_field: str,
    output_path: Path,
    min_len: int,
) -> tuple[dict, set[str]]:
    library_keys, _, library_rows = load_library_variants(library_path, id_field, min_len, "trusted")
    mapped_re: set[str] = set()
    seen: set[tuple[str, str, str]] = set()
    mapping_count = 0
    re_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["real_entity_id", "library_entity_id", "match_evidence"], delimiter="\t")
        writer.writeheader()
        for re_id, _, _, re_variants in iter_re_entities(class_name, min_len):
            re_count += 1
            for re_key, re_field, re_name, re_variant_type in re_variants:
                for library_id, library_name, _, library_variant_type, _ in library_keys.get(re_key, []):
                    match_evidence = evidence("precise_normalized_equivalence", library_name, library_variant_type, re_field, re_name, re_variant_type)
                    row_key = (re_id, library_id, match_evidence)
                    if row_key in seen:
                        continue
                    seen.add(row_key)
                    writer.writerow({"real_entity_id": re_id, "library_entity_id": library_id, "match_evidence": match_evidence})
                    mapping_count += 1
                    mapped_re.add(re_id)
    return {
        "class_name": class_name,
        "re_entity_count": re_count,
        "library_name_row_count": library_rows,
        "mapping_count": mapping_count,
        "matched_re_entity_count": len(mapped_re),
        "matched_library_entity_count": len({row[1] for _, row in []}),
        "output_path": str(output_path),
    }, mapped_re


def add_to_gram_index(gram_index: dict[str, set[int]], key: str, record_index: int) -> None:
    if len(key) < 3:
        return
    for start in range(0, len(key) - 2):
        gram_index[key[start : start + 3]].add(record_index)


def score_pair(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    ratio = SequenceMatcher(None, a, b).ratio()
    if a in b or b in a:
        ratio = max(ratio, min(len(a), len(b)) / max(len(a), len(b)))
    return ratio


def build_fuzzy(
    class_name: str,
    trusted_library_path: Path,
    suspect_library_path: Path,
    id_field: str,
    output_path: Path,
    min_len: int,
    precise_mapped_re: set[str],
    max_candidates_per_re: int,
    threshold: float,
) -> dict:
    trusted_keys, trusted_records, trusted_rows = load_library_variants(trusted_library_path, id_field, min_len, "trusted")
    suspect_keys, suspect_records, suspect_rows = load_library_variants(suspect_library_path, id_field, min_len, "suspect")
    records = trusted_records + suspect_records
    gram_index: dict[str, set[int]] = defaultdict(set)
    for index, record in enumerate(records):
        key = record[0]
        add_to_gram_index(gram_index, key, index)

    re_count = 0
    unmatched_re_count = 0
    candidate_re_count = 0
    mapping_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["real_entity_id", "library_entity_id", "match_evidence"], delimiter="\t")
        writer.writeheader()
        for re_id, _, _, re_variants in iter_re_entities(class_name, min_len):
            re_count += 1
            if re_id in precise_mapped_re:
                continue
            unmatched_re_count += 1
            candidates: dict[tuple[str, str, str], tuple[float, str]] = {}
            for re_key, re_field, re_name, re_variant_type in re_variants:
                if len(re_key) < min_len:
                    continue
                grams = sorted(
                    {re_key[start : start + 3] for start in range(0, max(0, len(re_key) - 2))},
                    key=lambda gram: len(gram_index.get(gram, set())),
                )
                if not grams:
                    continue
                candidate_indices = set(gram_index.get(grams[0], set()))
                for gram in grams[1:4]:
                    candidate_indices &= gram_index.get(gram, set())
                    if len(candidate_indices) <= 2000:
                        break
                if not candidate_indices and grams:
                    candidate_indices = set()
                    for gram in grams[:3]:
                        candidate_indices |= gram_index.get(gram, set())
                        if len(candidate_indices) > 5000:
                            break
                for record_index in list(candidate_indices)[:6000]:
                    library_key, library_id, library_name, _, library_variant_type, source = records[record_index]
                    score = score_pair(re_key, library_key)
                    if score < threshold:
                        continue
                    mode = f"fuzzy_{source}"
                    match_evidence = evidence(mode, library_name, library_variant_type, re_field, re_name, re_variant_type, score)
                    key = (library_id, mode, match_evidence)
                    previous = candidates.get(key)
                    if previous is None or score > previous[0]:
                        candidates[key] = (score, match_evidence)
            ranked = sorted(candidates.items(), key=lambda item: (-item[1][0], item[0][0], item[1][1]))[:max_candidates_per_re]
            if ranked:
                candidate_re_count += 1
            for (library_id, _, _), (_, match_evidence) in ranked:
                writer.writerow({"real_entity_id": re_id, "library_entity_id": library_id, "match_evidence": match_evidence})
                mapping_count += 1
    return {
        "class_name": class_name,
        "re_entity_count": re_count,
        "precise_unmatched_re_count": unmatched_re_count,
        "fuzzy_candidate_re_count": candidate_re_count,
        "fuzzy_mapping_count": mapping_count,
        "trusted_library_name_row_count": trusted_rows,
        "suspect_library_name_row_count": suspect_rows,
        "threshold": threshold,
        "output_path": str(output_path),
    }


def count_matched_library(path: Path) -> int:
    ids = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            ids.add(row["library_entity_id"])
    return len(ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--min-name-length", type=int, default=3)
    parser.add_argument("--fuzzy-threshold", type=float, default=0.88)
    parser.add_argument("--max-fuzzy-candidates-per-re", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    gene_precise_path = out_dir / "re_gene_library_precise_mapping.tsv"
    protein_precise_path = out_dir / "re_protein_library_precise_mapping.tsv"
    gene_fuzzy_path = out_dir / "re_gene_library_fuzzy_candidates.tsv"
    protein_fuzzy_path = out_dir / "re_protein_library_fuzzy_candidates.tsv"

    gene_precise, gene_mapped = build_precise("gene proper", GENE_NAME_TABLE, "gene_database_id", gene_precise_path, args.min_name_length)
    protein_precise, protein_mapped = build_precise("protein proper", PROTEIN_NAME_TABLE, "protein_database_id", protein_precise_path, args.min_name_length)
    gene_precise["matched_library_entity_count"] = count_matched_library(gene_precise_path)
    protein_precise["matched_library_entity_count"] = count_matched_library(protein_precise_path)

    gene_fuzzy = build_fuzzy(
        "gene proper",
        GENE_NAME_TABLE,
        GENE_SUSPECT_TABLE,
        "gene_database_id",
        gene_fuzzy_path,
        args.min_name_length,
        gene_mapped,
        args.max_fuzzy_candidates_per_re,
        args.fuzzy_threshold,
    )
    protein_fuzzy = build_fuzzy(
        "protein proper",
        PROTEIN_NAME_TABLE,
        PROTEIN_SUSPECT_TABLE,
        "protein_database_id",
        protein_fuzzy_path,
        args.min_name_length,
        protein_mapped,
        args.max_fuzzy_candidates_per_re,
        args.fuzzy_threshold,
    )

    summary = {
        "created_at": now_utc(),
        "method": {
            "precise": "normalized equivalence with common context prefixes removed and terminal Roman/Arabic numeral variants",
            "fuzzy": "remaining RE entities only; trusted plus suspect library names; ngram candidate retrieval and SequenceMatcher scoring",
        },
        "min_name_length": args.min_name_length,
        "fuzzy_threshold": args.fuzzy_threshold,
        "max_fuzzy_candidates_per_re": args.max_fuzzy_candidates_per_re,
        "gene_precise": gene_precise,
        "protein_precise": protein_precise,
        "gene_fuzzy": gene_fuzzy,
        "protein_fuzzy": protein_fuzzy,
        "outputs": {
            "gene_precise_mapping": str(gene_precise_path),
            "protein_precise_mapping": str(protein_precise_path),
            "gene_fuzzy_candidates": str(gene_fuzzy_path),
            "protein_fuzzy_candidates": str(protein_fuzzy_path),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mapping_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
