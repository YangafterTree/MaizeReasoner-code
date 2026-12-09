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
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import match_library_names as v4  # noqa: E402


V4_DIR = ROOT / "paper_database/entities/_work/library_name_matches"
DEFAULT_OUT_DIR = ROOT / "paper_database/entities/_work/library_candidates"

csv.field_size_limit(sys.maxsize)

STOP_KEYS = {
    "a",
    "b",
    "c",
    "d",
    "g",
    "h",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "x",
    "y",
    "z",
    "at",
    "os",
    "gm",
    "sb",
    "arabidopsis",
    "rice",
    "soybean",
    "sorghum",
    "wheat",
    "gene",
    "genes",
    "protein",
    "proteins",
    "family",
    "families",
    "transcription",
    "factor",
    "enzyme",
    "domain",
}


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_mapped_re(paths: list[Path]) -> set[str]:
    mapped: set[str] = set()
    for path in paths:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                re_id = v4.clean_text(row.get("real_entity_id"))
                if re_id:
                    mapped.add(re_id)
    return mapped


def compact_key(key: str) -> str:
    return v4.strip_context_key(v4.normalize(key))


def alpha_digit_signature(key: str) -> tuple[str, str]:
    stripped = compact_key(key)
    match = re.fullmatch(r"([a-z]+)([0-9]+[a-z]?)", stripped)
    if not match:
        return "", ""
    prefix, suffix = match.groups()
    if prefix in STOP_KEYS or len(prefix) < 2:
        return "", ""
    if len(prefix) == 2 and len(suffix) <= 2 and len(stripped) <= 4:
        return "", ""
    return prefix, suffix


def is_gene_model_like(key: str) -> bool:
    stripped = compact_key(key)
    return bool(re.fullmatch(r"(zm|zeammb73|zeamays)?[a-z]*[0-9]{5,}[a-z0-9]*", stripped)) or bool(
        re.search(r"[0-9]{6,}", stripped)
    )


def is_safe_possible_pair(re_key: str, library_key: str, score: float) -> tuple[str, str]:
    if not re_key or not library_key:
        return "", ""
    if re_key == library_key:
        return "possible_late_exact", "keys became equal after fallback normalization"

    shorter, longer = sorted((re_key, library_key), key=len)
    length_ratio = len(shorter) / max(1, len(longer))
    if shorter in STOP_KEYS or len(shorter) < 3:
        return "", ""

    re_prefix, re_suffix = alpha_digit_signature(re_key)
    lib_prefix, lib_suffix = alpha_digit_signature(library_key)
    if re_prefix and re_prefix == lib_prefix:
        if re_suffix == lib_suffix:
            return "possible_same_family_member", "same alphanumeric family-member signature after prefix normalization"
        if score >= 0.80:
            return "possible_near_family_member", "same family stem with nearby member suffix"

    if shorter in longer:
        if len(shorter) >= 5 and length_ratio >= 0.45:
            if library_key in re_key:
                return "possible_library_key_inside_re_key", "library key is contained in the RE key after normalization"
            return "possible_re_key_inside_library_key", "RE key is contained in the library key after normalization"
        if len(shorter) >= 4 and re_prefix and lib_prefix and re_prefix == lib_prefix:
            return "possible_family_stem_containment", "shorter key is contained and shares an alphanumeric family stem"

    if is_gene_model_like(re_key) and is_gene_model_like(library_key) and score >= 0.80 and len(shorter) >= 10:
        return "possible_gene_model_similarity", "long gene-model-like identifiers have low-threshold similarity"
    if score >= 0.76 and len(shorter) >= 6 and re_prefix and lib_prefix and re_prefix == lib_prefix:
        return "possible_family_similarity", "normalized keys have moderate similarity with a shared family stem"
    return "", ""


def load_library_records(
    trusted_path: Path,
    suspect_path: Path,
    id_field: str,
    min_len: int,
) -> tuple[list[dict], dict[str, set[int]], dict[str, set[int]]]:
    records: list[dict] = []
    seen = set()
    for source, path in (("trusted", trusted_path), ("suspect", suspect_path)):
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                library_id = v4.clean_text(row.get(id_field))
                library_name = v4.clean_text(row.get("name"))
                if not library_id or not library_name:
                    continue
                for library_key, source_part, variant_type in v4.name_variants(library_name, min_len):
                    key = (library_id, library_name, library_key, variant_type, source)
                    if key in seen:
                        continue
                    seen.add(key)
                    records.append(
                        {
                            "library_id": library_id,
                            "library_name": library_name,
                            "library_key": library_key,
                            "library_variant_type": variant_type,
                            "source": source,
                        }
                    )
    gram_index: dict[str, set[int]] = defaultdict(set)
    family_index: dict[str, set[int]] = defaultdict(set)
    for index, record in enumerate(records):
        key = record["library_key"]
        if len(key) < 3:
            continue
        prefix, _ = alpha_digit_signature(key)
        if prefix:
            family_index[prefix].add(index)
        for start in range(0, len(key) - 2):
            gram_index[key[start : start + 3]].add(index)
    return records, gram_index, family_index


def candidate_indices_for_key(
    key: str,
    gram_index: dict[str, set[int]],
    family_index: dict[str, set[int]],
    max_pool: int,
) -> set[int]:
    if len(key) < 3:
        return set()
    prefix, _ = alpha_digit_signature(key)
    family_candidates = family_index.get(prefix, set()) if prefix else set()
    if family_candidates and len(family_candidates) <= max_pool:
        return set(family_candidates)
    if len(key) <= 4 and not family_candidates:
        return set()
    grams = sorted(
        {key[start : start + 3] for start in range(0, len(key) - 2)},
        key=lambda gram: len(gram_index.get(gram, set())),
    )
    if not grams:
        return set()
    candidates = set(gram_index.get(grams[0], set()))
    for gram in grams[1:4]:
        candidates &= gram_index.get(gram, set())
        if 0 < len(candidates) <= max_pool:
            if family_candidates:
                candidates &= family_candidates
            return candidates
    if candidates:
        if family_candidates:
            candidates &= family_candidates
        return candidates
    candidates = set()
    for gram in grams[:3]:
        candidates |= gram_index.get(gram, set())
        if len(candidates) >= max_pool:
            break
    if family_candidates:
        candidates &= family_candidates
    return candidates


def trim_candidate_indices(key: str, candidate_indices: set[int], records: list[dict], max_pool: int) -> list[int]:
    if len(candidate_indices) <= max_pool:
        return list(candidate_indices)
    prefix, suffix = alpha_digit_signature(key)
    scored = []
    for index in candidate_indices:
        library_key = records[index]["library_key"]
        lib_prefix, lib_suffix = alpha_digit_signature(library_key)
        signature_bonus = 0
        if prefix and prefix == lib_prefix:
            signature_bonus -= 100
            if suffix == lib_suffix:
                signature_bonus -= 100
        containment_bonus = -30 if (key in library_key or library_key in key) else 0
        length_delta = abs(len(key) - len(library_key))
        scored.append((signature_bonus + containment_bonus + length_delta, len(library_key), library_key, index))
    return [item[-1] for item in sorted(scored)[:max_pool]]


def iter_unmapped_re(class_name: str, excluded_re: set[str], min_len: int):
    for re_id, entity_name, aliases, variants in v4.iter_re_entities(class_name, min_len):
        if re_id in excluded_re:
            continue
        yield re_id, entity_name, aliases, variants


def evidence(
    mode: str,
    source: str,
    score: float,
    reason: str,
    library_name: str,
    library_variant: str,
    re_field: str,
    re_name: str,
    re_variant: str,
) -> str:
    return (
        f"possible_inferred:{mode}:source={source}:score={score:.3f}:reason={reason}:"
        f"library_name:{library_name}:library_variant:{library_variant}=>"
        f"{re_field}:{re_name}:re_variant:{re_variant}"
    )


def build_possible(
    label: str,
    class_name: str,
    trusted_path: Path,
    suspect_path: Path,
    id_field: str,
    excluded_re: set[str],
    output_path: Path,
    args: argparse.Namespace,
) -> dict:
    records, gram_index, family_index = load_library_records(trusted_path, suspect_path, id_field, args.min_name_length)
    re_count = 0
    candidate_re = 0
    pair_evidence: dict[tuple[str, str], list[tuple[float, str]]] = defaultdict(list)
    for re_id, _, _, re_variants in iter_unmapped_re(class_name, excluded_re, args.min_name_length):
        re_count += 1
        local: dict[tuple[str, str], tuple[float, str]] = {}
        for re_key, re_field, re_name, re_variant_type in re_variants:
            if len(re_key) < args.min_name_length:
                continue
            candidate_indices = candidate_indices_for_key(re_key, gram_index, family_index, args.max_candidate_pool)
            for record_index in trim_candidate_indices(re_key, candidate_indices, records, args.max_candidate_pool):
                rec = records[record_index]
                library_key = rec["library_key"]
                score = SequenceMatcher(None, re_key, library_key).ratio()
                mode, reason = is_safe_possible_pair(re_key, library_key, score)
                if not mode:
                    continue
                match_evidence = evidence(
                    mode,
                    rec["source"],
                    score,
                    reason,
                    rec["library_name"],
                    rec["library_variant_type"],
                    re_field,
                    re_name,
                    re_variant_type,
                )
                pair_key = (re_id, rec["library_id"])
                previous = local.get(pair_key)
                if previous is None or score > previous[0]:
                    local[pair_key] = (score, match_evidence)
        ranked = sorted(local.items(), key=lambda item: (-item[1][0], item[0][1]))[: args.max_candidates_per_re]
        if ranked:
            candidate_re += 1
        for pair_key, item in ranked:
            pair_evidence[pair_key].append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["real_entity_id", "library_entity_id", "match_evidence"], delimiter="\t")
        writer.writeheader()
        for (re_id, library_id), items in sorted(pair_evidence.items()):
            ordered = sorted(items, key=lambda item: (-item[0], item[1]))
            writer.writerow(
                {
                    "real_entity_id": re_id,
                    "library_entity_id": library_id,
                    "match_evidence": " | ".join(e for _, e in ordered),
                }
            )

    matched_libraries = {library_id for _, library_id in pair_evidence}
    return {
        "label": label,
        "class_name": class_name,
        "excluded_already_mapped_re_count": len(excluded_re),
        "remaining_re_count": re_count,
        "possible_inferred_re_count": candidate_re,
        "possible_inferred_pair_count": len(pair_evidence),
        "matched_library_entity_count": len(matched_libraries),
        "output_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--min-name-length", type=int, default=3)
    parser.add_argument("--max-candidate-pool", type=int, default=400)
    parser.add_argument("--max-candidates-per-re", type=int, default=3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    gene_excluded = read_mapped_re(
        [
            V4_DIR / "re_gene_library_precise_mapping_collapsed.tsv",
            V4_DIR / "re_gene_library_fuzzy_candidates_collapsed.tsv",
        ]
    )
    protein_excluded = read_mapped_re(
        [
            V4_DIR / "re_protein_library_precise_mapping_collapsed.tsv",
            V4_DIR / "re_protein_library_fuzzy_candidates_collapsed.tsv",
        ]
    )

    gene_summary = build_possible(
        "gene",
        "gene proper",
        v4.GENE_NAME_TABLE,
        v4.GENE_SUSPECT_TABLE,
        "gene_database_id",
        gene_excluded,
        out_dir / "re_gene_library_possible_inferred_mapping.tsv",
        args,
    )
    protein_summary = build_possible(
        "protein",
        "protein proper",
        v4.PROTEIN_NAME_TABLE,
        v4.PROTEIN_SUSPECT_TABLE,
        "protein_database_id",
        protein_excluded,
        out_dir / "re_protein_library_possible_inferred_mapping.tsv",
        args,
    )
    summary = {
        "created_at": now_utc(),
        "scope": "RE entities not present in v4 precise collapsed mapping and not present in v4 fuzzy collapsed candidates",
        "level": "possible_inferred",
        "method": {
            "inputs": "trusted and suspect library name rows are used as search material, but all output rows are downgraded to possible_inferred",
            "filters": [
                "exclude any RE already found in precise or fuzzy tables",
                "fallback normalized exactness",
                "same alphanumeric family-member signature",
                "directional containment with minimum length and length-ratio constraints",
                "low-threshold normalized similarity with extra length or family-stem constraints",
            ],
            "warning": "This output is a third-level candidate set and should not be treated as confirmed library mapping without later adjudication.",
        },
        "parameters": {
            "min_name_length": args.min_name_length,
            "max_candidate_pool": args.max_candidate_pool,
            "max_candidates_per_re": args.max_candidates_per_re,
        },
        "gene": gene_summary,
        "protein": protein_summary,
        "outputs": {
            "gene_possible_inferred_mapping": str(out_dir / "re_gene_library_possible_inferred_mapping.tsv"),
            "protein_possible_inferred_mapping": str(out_dir / "re_protein_library_possible_inferred_mapping.tsv"),
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "possible_inferred_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
