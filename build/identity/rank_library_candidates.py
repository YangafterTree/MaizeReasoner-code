#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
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
import infer_library_candidates as v5  # noqa: E402


V4_DIR = ROOT / "paper_database/entities/_work/library_name_matches"
DEFAULT_OUT_DIR = ROOT / "paper_database/entities/_work/library_ranked"

csv.field_size_limit(sys.maxsize)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def add_index(index: dict[str, list[int]], key: str, record_index: int) -> None:
    if key:
        index[key].append(record_index)


def load_records(trusted_path: Path, suspect_path: Path, id_field: str, min_len: int) -> tuple[list[dict], dict[str, list[int]], dict[str, list[int]], dict[str, list[int]]]:
    records: list[dict] = []
    seen = set()
    gram_index: dict[str, list[int]] = defaultdict(list)
    prefix2_index: dict[str, list[int]] = defaultdict(list)
    first_index: dict[str, list[int]] = defaultdict(list)
    for source, path in (("trusted", trusted_path), ("suspect", suspect_path)):
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                library_id = v4.clean_text(row.get(id_field))
                library_name = v4.clean_text(row.get("name"))
                if not library_id or not library_name:
                    continue
                for library_key, _, variant_type in v4.name_variants(library_name, min_len):
                    if not library_key:
                        continue
                    item = (library_id, library_key, library_name, variant_type, source)
                    if item in seen:
                        continue
                    seen.add(item)
                    record_index = len(records)
                    records.append(
                        {
                            "library_id": library_id,
                            "library_name": library_name,
                            "library_key": library_key,
                            "library_variant_type": variant_type,
                            "source": source,
                        }
                    )
                    add_index(prefix2_index, library_key[:2], record_index)
                    add_index(first_index, library_key[:1], record_index)
                    if len(library_key) >= 3:
                        for start in range(0, len(library_key) - 2):
                            add_index(gram_index, library_key[start : start + 3], record_index)
    return records, gram_index, prefix2_index, first_index


def unique_limited(values: list[int], limit: int) -> list[int]:
    out = []
    seen = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
        if len(out) >= limit:
            break
    return out


def candidate_indices(key: str, gram_index: dict[str, list[int]], prefix2_index: dict[str, list[int]], first_index: dict[str, list[int]], limit: int) -> tuple[list[int], str]:
    if not key:
        return [], "empty_key"
    if len(key) >= 3:
        grams = sorted(
            {key[start : start + 3] for start in range(0, len(key) - 2)},
            key=lambda gram: len(gram_index.get(gram, [])),
        )
        if grams:
            inter = set(gram_index.get(grams[0], []))
            for gram in grams[1:4]:
                inter &= set(gram_index.get(gram, []))
                if 0 < len(inter) <= limit:
                    return unique_limited(sorted(inter), limit), "gram_intersection"
            if inter:
                return unique_limited(sorted(inter), limit), "gram_intersection_large"
            union = []
            for gram in grams[:4]:
                union.extend(gram_index.get(gram, []))
            out = unique_limited(union, limit)
            if out:
                return out, "gram_union"
    out = unique_limited(prefix2_index.get(key[:2], []), limit)
    if out:
        return out, "prefix2"
    out = unique_limited(first_index.get(key[:1], []), limit)
    if out:
        return out, "first_letter"
    return list(range(min(limit, 1))), "global_first_record"


def infer_mode(re_key: str, library_key: str, score: float, source_mode: str) -> tuple[str, str]:
    mode, reason = v5.is_safe_possible_pair(re_key, library_key, score)
    if mode:
        return mode, reason
    return f"forced_best_available_{source_mode}", "no precise or fuzzy mapping existed, so the best available indexed candidate was retained for guaranteed coverage"


def confidence(mode: str, raw_score: float, source: str) -> tuple[str, float]:
    trusted_bonus = 0.03 if source == "trusted" else 0.0
    if mode in {"possible_late_exact", "possible_same_family_member"}:
        return "medium", min(0.74, raw_score + trusted_bonus)
    if mode in {"possible_gene_model_similarity", "possible_library_key_inside_re_key", "possible_re_key_inside_library_key"}:
        if raw_score >= 0.88:
            return "medium", min(0.68, raw_score - 0.18 + trusted_bonus)
        return "low", min(0.55, raw_score - 0.20 + trusted_bonus)
    if mode in {"possible_near_family_member", "possible_family_similarity", "possible_family_stem_containment"}:
        return "low", min(0.50, raw_score - 0.22 + trusted_bonus)
    if mode.startswith("forced_best_available"):
        return "very_low", min(0.30, raw_score * 0.30 + trusted_bonus)
    return "very_low", min(0.25, raw_score * 0.25)


def confidence_order(level: str) -> int:
    return {
        "medium": 4,
        "low": 3,
        "very_low": 2,
    }.get(level, 1)


def evidence(mode: str, source: str, score: float, reason: str, library_name: str, library_variant: str, re_field: str, re_name: str, re_variant: str, re_key: str, library_key: str) -> str:
    return (
        f"possible_inferred_guaranteed:{mode}:source={source}:score={score:.3f}:reason={reason}:"
        f"library_name:{library_name}:library_key:{library_key}:library_variant:{library_variant}=>"
        f"{re_field}:{re_name}:re_key:{re_key}:re_variant:{re_variant}"
    )


def mapped_re(label: str) -> set[str]:
    return v5.read_mapped_re(
        [
            V4_DIR / f"re_{label}_library_precise_mapping_collapsed.tsv",
            V4_DIR / f"re_{label}_library_fuzzy_candidates_collapsed.tsv",
        ]
    )


def score_candidate(re_key: str, rec: dict) -> float:
    library_key = rec["library_key"]
    score = SequenceMatcher(None, re_key, library_key).ratio()
    if re_key in library_key or library_key in re_key:
        score = max(score, min(len(re_key), len(library_key)) / max(1, max(len(re_key), len(library_key))))
    if rec["source"] == "trusted":
        score += 0.015
    return min(score, 1.0)


def build(label: str, class_name: str, trusted_path: Path, suspect_path: Path, id_field: str, out_path: Path, args: argparse.Namespace) -> dict:
    excluded = mapped_re(label)
    records, gram_index, prefix2_index, first_index = load_records(trusted_path, suspect_path, id_field, args.min_name_length)
    re_total = 0
    written = 0
    mode_counts = defaultdict(int)
    source_counts = defaultdict(int)
    confidence_counts = defaultdict(int)
    per_re_rows = defaultdict(int)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "real_entity_id",
                "library_entity_id",
                "candidate_rank",
                "confidence_level",
                "confidence_score",
                "match_evidence",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for re_id, _, _, variants in v5.iter_unmapped_re(class_name, excluded, args.min_name_length):
            re_total += 1
            best_by_library: dict[str, tuple[float, float, str, str, str, str]] = {}
            for re_key, re_field, re_name, re_variant_type in variants:
                indices, source_mode = candidate_indices(re_key, gram_index, prefix2_index, first_index, args.max_candidate_pool)
                for index in indices:
                    rec = records[index]
                    raw_score = SequenceMatcher(None, re_key, rec["library_key"]).ratio()
                    rank_score = score_candidate(re_key, rec)
                    mode, reason = infer_mode(re_key, rec["library_key"], raw_score, source_mode)
                    match_evidence = evidence(
                        mode,
                        rec["source"],
                        raw_score,
                        reason,
                        rec["library_name"],
                        rec["library_variant_type"],
                        re_field,
                        re_name,
                        re_variant_type,
                        re_key,
                        rec["library_key"],
                    )
                    level, conf_score = confidence(mode, raw_score, rec["source"])
                    if not mode.startswith("forced_best_available"):
                        rank_score += 0.20
                    candidate = (rank_score, conf_score, rec["library_id"], match_evidence, mode, level)
                    previous = best_by_library.get(rec["library_id"])
                    if previous is None or candidate[0] > previous[0]:
                        best_by_library[rec["library_id"]] = candidate
            ranked_candidates = sorted(
                best_by_library.values(),
                key=lambda item: (
                    -item[1],
                    -confidence_order(item[5]),
                    item[4].startswith("forced_best_available"),
                    -item[0],
                    item[2],
                ),
            )
            selected = ranked_candidates[: args.max_candidates_per_re]
            if not selected:
                rec = records[0]
                raw_score = 0.0
                mode = "forced_best_available_no_re_variant"
                level, conf_score = confidence(mode, raw_score, rec["source"])
                selected = [(
                    0.0,
                    conf_score,
                    rec["library_id"],
                    evidence(
                        mode,
                        rec["source"],
                        raw_score,
                        "the RE had no usable normalized name variant, so the first available library record was retained for guaranteed coverage",
                        rec["library_name"],
                        rec["library_variant_type"],
                        "entity_name",
                        "",
                        "none",
                        "",
                        rec["library_key"],
                    ),
                    mode,
                    level,
                )]
            for rank, item in enumerate(selected, start=1):
                _, conf_score, library_id, match_evidence, mode, level = item
                writer.writerow(
                    {
                        "real_entity_id": re_id,
                        "library_entity_id": library_id,
                        "candidate_rank": rank,
                        "confidence_level": level,
                        "confidence_score": f"{conf_score:.3f}",
                        "match_evidence": match_evidence,
                    }
                )
                written += 1
                per_re_rows[re_id] += 1
                mode_counts[mode] += 1
                confidence_counts[level] += 1
                if ":source=trusted:" in match_evidence:
                    source_counts["trusted"] += 1
                elif ":source=suspect:" in match_evidence:
                    source_counts["suspect"] += 1
    return {
        "label": label,
        "class_name": class_name,
        "excluded_already_mapped_re_count": len(excluded),
        "remaining_re_count": re_total,
        "guaranteed_mapping_rows": written,
        "min_rows_per_re": min(per_re_rows.values()) if per_re_rows else 0,
        "max_rows_per_re": max(per_re_rows.values()) if per_re_rows else 0,
        "coverage_ok": len(per_re_rows) == re_total and all(1 <= value <= args.max_candidates_per_re for value in per_re_rows.values()),
        "mode_counts": dict(sorted(mode_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "confidence_counts": dict(sorted(confidence_counts.items())),
        "output_path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--min-name-length", type=int, default=3)
    parser.add_argument("--max-candidate-pool", type=int, default=500)
    parser.add_argument("--max-candidates-per-re", type=int, default=3)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gene = build(
        "gene",
        "gene proper",
        v4.GENE_NAME_TABLE,
        v4.GENE_SUSPECT_TABLE,
        "gene_database_id",
        out_dir / "re_gene_library_possible_inferred_guaranteed_mapping.tsv",
        args,
    )
    protein = build(
        "protein",
        "protein proper",
        v4.PROTEIN_NAME_TABLE,
        v4.PROTEIN_SUSPECT_TABLE,
        "protein_database_id",
        out_dir / "re_protein_library_possible_inferred_guaranteed_mapping.tsv",
        args,
    )
    summary = {
        "created_at": now_utc(),
        "level": "possible_inferred_guaranteed",
        "scope": "all gene proper and protein proper RE entities that were not already mapped by v4 precise or v4 fuzzy",
        "guarantee": "one to three fallback rows are written for every remaining RE entity; weak rows are explicitly marked forced_best_available",
        "gene": gene,
        "protein": protein,
    }
    (out_dir / "possible_inferred_guaranteed_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
