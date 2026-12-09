#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
ENTITY_INDEX = ROOT / "paper_database/entities/_work/source_entities/entity_index.tsv"
V4_DIR = ROOT / "paper_database/entities/_work/library_name_matches"
V5_DIR = ROOT / "paper_database/entities/_work/library_candidates"
V6_DIR = ROOT / "paper_database/entities/_work/library_ranked"
LIB_DIR = Path(os.environ.get("MAIZE_SOURCE_DIR", ROOT / "inputs/molecular/identity_tables"))
GENE_MAIN = LIB_DIR / "raw_gene_information_light_identity_deduplicated.tsv"
PROTEIN_MAIN = LIB_DIR / "raw_protein_information_light_identity_deduplicated.tsv"
DEFAULT_OUT = ROOT / "paper_database/entities/_work/library_review"

csv.field_size_limit(sys.maxsize)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clean(value: object) -> str:
    return " ".join(str(value or "").replace("\t", " ").split())


def read_tsv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def split_pipe(value: str) -> list[str]:
    out = []
    seen = set()
    for item in str(value or "").replace(";", "|").split("|"):
        text = clean(item)
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            out.append(text)
    return out


def load_re_info() -> dict[str, dict]:
    info = {}
    with ENTITY_INDEX.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            info[row["real_entity_id"]] = {
                "real_entity_id": row["real_entity_id"],
                "entity_name": clean(row.get("entity_name")),
                "aliases": clean(row.get("aliases")),
                "definition": clean(row.get("definition")),
                "class_name": clean(row.get("class_name")),
                "content_type": clean(row.get("content_type")),
                "special_type": clean(row.get("special_type")),
                "database_mapping": clean(row.get("database_mapping")),
            }
    return info


def library_summary(row: dict, label: str) -> dict:
    if label == "gene":
        names = []
        for field in ("gene_symbols", "locus_tags", "synonyms", "nomenclature_symbols", "nomenclature_full_names", "other_designations_or_product_names", "gene_model_ids", "transcript_ids", "gene_families"):
            names.extend(split_pipe(row.get(field, "")))
        description = " | ".join(split_pipe(row.get("functional_descriptions", ""))[:6])
        return {
            "library_entity_id": row["gene_database_id"],
            "library_names": "; ".join(names[:40]),
            "library_definition": description,
            "library_type": "gene",
        }
    names = []
    for field in ("uniprot_accessions", "uniprot_entry_names", "protein_names", "associated_gene_names", "primary_gene_names", "orf_names", "protein_synonyms", "protein_families", "transcription_factor_ids", "corresponding_gene_ids"):
        names.extend(split_pipe(row.get(field, "")))
    description = " | ".join(split_pipe(row.get("protein_descriptions", ""))[:6])
    return {
        "library_entity_id": row["protein_database_id"],
        "library_names": "; ".join(names[:40]),
        "library_definition": description,
        "library_type": "protein",
    }


def load_library(label: str) -> dict[str, dict]:
    path = GENE_MAIN if label == "gene" else PROTEIN_MAIN
    id_field = "gene_database_id" if label == "gene" else "protein_database_id"
    out = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            out[row[id_field]] = library_summary(row, label)
    return out


def normalize_candidate(row: dict, source_layer: str, source_file: str) -> dict:
    out = {
        "real_entity_id": clean(row.get("real_entity_id")),
        "library_entity_id": clean(row.get("library_entity_id")),
        "source_layer": source_layer,
        "source_file": source_file,
        "match_evidence": clean(row.get("match_evidence")),
        "candidate_rank": clean(row.get("candidate_rank")),
        "confidence_level": clean(row.get("confidence_level")),
        "confidence_score": clean(row.get("confidence_score")),
    }
    return out


def merge_candidates(rows: list[dict]) -> list[dict]:
    merged: dict[tuple[str, str], dict] = {}
    for row in rows:
        key = (row["real_entity_id"], row["library_entity_id"])
        if key not in merged:
            merged[key] = dict(row)
            continue
        target = merged[key]
        for field in ("source_layer", "source_file", "match_evidence", "confidence_level", "confidence_score"):
            old = target.get(field, "")
            new = row.get(field, "")
            if new and new not in old.split(" || "):
                target[field] = f"{old} || {new}" if old else new
        ranks = [value for value in [target.get("candidate_rank", ""), row.get("candidate_rank", "")] if value]
        target["candidate_rank"] = min(ranks) if ranks else ""
    return sorted(merged.values(), key=lambda item: (item["real_entity_id"], item["library_entity_id"]))


def enrich(row: dict, re_info: dict[str, dict], library_info: dict[str, dict]) -> dict:
    out = dict(row)
    out.update({f"re_{k}": v for k, v in re_info.get(row["real_entity_id"], {}).items() if k != "real_entity_id"})
    lib = library_info.get(row["library_entity_id"], {})
    out["library_names"] = lib.get("library_names", "")
    out["library_definition"] = lib.get("library_definition", "")
    out["library_type"] = lib.get("library_type", "")
    return out


def build_ds_input(path: Path, label: str, rows: list[dict], re_info: dict[str, dict], library_info: dict[str, dict], task: str) -> int:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["real_entity_id"]].append(row)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for re_id in sorted(grouped):
            entity = re_info.get(re_id, {})
            candidates = []
            for index, row in enumerate(sorted(grouped[re_id], key=lambda item: (item.get("candidate_rank") or "999", item["library_entity_id"])), start=1):
                lib = library_info.get(row["library_entity_id"], {})
                candidates.append(
                    {
                        "candidate_id": f"C{index:03d}",
                        "library_entity_id": row["library_entity_id"],
                        "library_names": lib.get("library_names", ""),
                        "library_definition": lib.get("library_definition", ""),
                        "source_layer": row.get("source_layer", ""),
                        "confidence_level": row.get("confidence_level", ""),
                        "confidence_score": row.get("confidence_score", ""),
                        "match_evidence": row.get("match_evidence", "")[:1800],
                    }
                )
            payload = {
                "request_id": f"{label}_{task}_{re_id}",
                "entity_type": label,
                "task": task,
                "real_entity": {
                    "real_entity_id": re_id,
                    "entity_name": entity.get("entity_name", ""),
                    "aliases": entity.get("aliases", ""),
                    "definition": entity.get("definition", "")[:2200],
                    "class_name": entity.get("class_name", ""),
                },
                "candidates": candidates,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def process_label(label: str, out_dir: Path, re_info: dict[str, dict]) -> dict:
    library_info = load_library(label)
    precise_path = V4_DIR / f"re_{label}_library_precise_mapping_collapsed.tsv"
    fuzzy_path = V4_DIR / f"re_{label}_library_fuzzy_candidates_collapsed.tsv"
    possible_path = V5_DIR / f"re_{label}_library_possible_inferred_mapping.tsv"
    fallback_path = V6_DIR / f"re_{label}_library_possible_inferred_guaranteed_mapping.tsv"
    label_dir = out_dir / label
    label_dir.mkdir(parents=True, exist_ok=True)

    precise_rows = [normalize_candidate(row, "precise", precise_path.name) for row in read_tsv(precise_path)]
    by_re: dict[str, list[dict]] = defaultdict(list)
    for row in precise_rows:
        by_re[row["real_entity_id"]].append(row)
    precise_unique = []
    precise_demoted = []
    unique_re = set()
    demoted_re = set()
    for re_id, items in sorted(by_re.items()):
        lib_ids = {item["library_entity_id"] for item in items}
        if len(lib_ids) == 1:
            row = dict(items[0])
            row["review_status"] = "precise_unique_retained"
            precise_unique.append(row)
            unique_re.add(re_id)
        else:
            for item in items:
                row = dict(item)
                row["source_layer"] = "demoted_precise_multi_hit"
                row["review_status"] = "precise_multi_hit_demoted_to_guess"
                precise_demoted.append(row)
            demoted_re.add(re_id)

    guess_rows = []
    guess_rows.extend(normalize_candidate(row, "fuzzy", fuzzy_path.name) for row in read_tsv(fuzzy_path))
    if possible_path.exists():
        guess_rows.extend(normalize_candidate(row, "possible_inferred", possible_path.name) for row in read_tsv(possible_path))
    guess_rows.extend(precise_demoted)
    guess_rows = [row for row in guess_rows if row["real_entity_id"] not in unique_re]
    guess_rows = merge_candidates(guess_rows)

    fallback_rows = [normalize_candidate(row, "fallback_guaranteed", fallback_path.name) for row in read_tsv(fallback_path)]
    fallback_rows = [row for row in fallback_rows if row["real_entity_id"] not in unique_re]
    fallback_rows = merge_candidates(fallback_rows)

    fields = ["real_entity_id", "library_entity_id", "source_layer", "source_file", "candidate_rank", "confidence_level", "confidence_score", "review_status", "match_evidence"]
    enriched_fields = fields + ["re_entity_name", "re_aliases", "re_definition", "re_class_name", "re_content_type", "re_special_type", "re_database_mapping", "library_names", "library_definition", "library_type"]
    write_tsv(label_dir / "final_precise_mapping.tsv", [enrich(row, re_info, library_info) for row in precise_unique], enriched_fields)
    write_tsv(label_dir / "precise_demoted_to_guess.tsv", [enrich(row, re_info, library_info) for row in precise_demoted], enriched_fields)
    write_tsv(label_dir / "guess_candidates_for_ds.tsv", [enrich(row, re_info, library_info) for row in guess_rows], enriched_fields)
    write_tsv(label_dir / "fallback_candidates_for_ds.tsv", [enrich(row, re_info, library_info) for row in fallback_rows], enriched_fields)

    guess_request_count = build_ds_input(label_dir / "guess_review_input.jsonl", label, guess_rows, re_info, library_info, "guess_trustworthiness_review")
    fallback_request_count = build_ds_input(label_dir / "fallback_review_input.jsonl", label, fallback_rows, re_info, library_info, "fallback_possibility_review")
    return {
        "label": label,
        "raw_precise_rows": len(precise_rows),
        "raw_precise_re_count": len(by_re),
        "precise_unique_re_count": len(unique_re),
        "precise_multi_hit_demoted_re_count": len(demoted_re),
        "precise_demoted_rows": len(precise_demoted),
        "guess_candidate_rows_after_stage1": len(guess_rows),
        "guess_request_count": guess_request_count,
        "fallback_candidate_rows_after_stage1": len(fallback_rows),
        "fallback_request_count": fallback_request_count,
        "outputs": {
            "final_precise_mapping": str(label_dir / "final_precise_mapping.tsv"),
            "precise_demoted_to_guess": str(label_dir / "precise_demoted_to_guess.tsv"),
            "guess_candidates_for_ds": str(label_dir / "guess_candidates_for_ds.tsv"),
            "fallback_candidates_for_ds": str(label_dir / "fallback_candidates_for_ds.tsv"),
            "guess_review_input": str(label_dir / "guess_review_input.jsonl"),
            "fallback_review_input": str(label_dir / "fallback_review_input.jsonl"),
        },
    }


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    re_info = load_re_info()
    summary = {
        "created_at": now_utc(),
        "stage": "prepare_three_stage_review_inputs",
        "method": {
            "stage1": "precise REs with one library id are retained; precise REs with multiple library ids are demoted to guess",
            "guess": "v4 fuzzy, v5 possible_inferred, and demoted precise multi-hit candidates; precise-unique REs are removed",
            "fallback": "v6 guaranteed candidates; precise-unique REs are removed",
        },
        "gene": process_label("gene", out_dir, re_info),
        "protein": process_label("protein", out_dir, re_info),
    }
    (out_dir / "stage1_prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
