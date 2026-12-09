#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path


csv.field_size_limit(sys.maxsize)

ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DATABASE = ROOT / "paper_database"
ENTITY_ROOT = DATABASE / "entities"
RE_WORK = ENTITY_ROOT / "_work/source_entities"
LAYER_WORK = ENTITY_ROOT / "_work/library_review"
LIBRARY_ROOT = Path(os.environ.get("MAIZE_SOURCE_DIR", ROOT / "inputs/molecular/identity_tables"))
OUTPUT = ENTITY_ROOT / "ME"

RE_INDEX = RE_WORK / "entity_index.tsv"
GENE_LIBRARY = LIBRARY_ROOT / "raw_gene_information_light_identity_deduplicated.tsv"
PROTEIN_LIBRARY = LIBRARY_ROOT / "raw_protein_information_light_identity_deduplicated.tsv"

LAYERS = ("precise", "guess", "fallback", "no_possible")
MAPPED_LAYERS = ("precise", "guess", "fallback")

ME_FIELDS = [
    "me_entity_id",
    "entity_name",
    "aliases",
    "definition",
    "class_id",
    "class_name",
    "content_type",
    "special_type",
    "library_mapping",
    "library_mapping_ids",
    "entity_type",
]

RE_TO_ME_FIELDS = [
    "real_entity_id",
    "me_entity_id",
    "entity_type",
    "library_mapping",
    "library_mapping_ids",
    "materialization_rule",
]

ME_TO_LIBRARY_FIELDS = [
    "me_entity_id",
    "library_entity_id",
    "entity_type",
    "library_mapping",
]


def safe_reset_dir(path: Path) -> None:
    resolved = path.resolve()
    expected_parent = ENTITY_ROOT.resolve()
    if resolved.name != "ME":
        raise RuntimeError(f"refusing to reset unexpected path: {resolved}")
    if resolved.parent != expected_parent:
        raise RuntimeError(f"refusing to reset path outside entity root: {resolved}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def iter_tsv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def write_tsv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def split_values(value: str | None) -> list[str]:
    if not value:
        return []
    pieces = re.split(r"[|;]", value)
    return [piece.strip() for piece in pieces if piece and piece.strip()]


def norm(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip()).lower()


def sort_key_id(value: str) -> tuple[str, int]:
    match = re.search(r"(\d+)$", value or "")
    return ((value or "")[:2], int(match.group(1)) if match else -1)


def unique_join(values: list[str], exclude: set[str] | None = None) -> str:
    exclude_norm = {norm(item) for item in (exclude or set())}
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        clean = re.sub(r"\s+", " ", (value or "").strip())
        if not clean:
            continue
        key = norm(clean)
        if key in exclude_norm or key in seen:
            continue
        seen.add(key)
        out.append(clean)
    return "|".join(out)


def merge_field(rows: list[dict[str, str]], field: str) -> str:
    return unique_join([row.get(field, "") for row in rows])


def library_name_score(name: str) -> tuple[int, int, str]:
    value = name.strip()
    low = value.lower()
    score = 0
    if not value:
        score += 10000
    if len(value) > 80:
        score += 70
    if " " in value:
        score += 30
    if "_" in value:
        score += 16
    if low.startswith("loc"):
        score += 90
    if low.startswith("zeammb73_"):
        score += 75
    if low.startswith("grmzm"):
        score += 50
    if re.match(r"^zm\d{5}", low):
        score += 55
    if re.search(r"_t\d+$", low):
        score += 65
    if low in {"gene", "protein", "uncharacterized protein", "predicted protein"}:
        score += 100
    if len(value) <= 2:
        score += 25
    if any(ch.isalpha() for ch in value) and any(ch.isdigit() for ch in value):
        score -= 6
    if re.search(r"[A-Z]", value) and re.search(r"[a-z]", value):
        score -= 8
    if value.startswith("Zm") and len(value) > 2 and any(ch.isalpha() for ch in value[2:]):
        score -= 6
    return (score, len(value), value.lower())


def choose_canonical_name(names: list[str], fallback: str) -> str:
    clean_names = [name.strip() for name in names if name and name.strip()]
    if not clean_names:
        return fallback
    return sorted(clean_names, key=library_name_score)[0]


def library_gene_names(row: dict[str, str]) -> list[str]:
    fields = [
        "nomenclature_symbols",
        "synonyms",
        "gene_symbols",
        "gene_model_ids",
        "locus_tags",
        "other_designations_or_product_names",
        "nomenclature_full_names",
        "transcript_ids",
        "gene_families",
    ]
    names: list[str] = []
    for field in fields:
        names.extend(split_values(row.get(field, "")))
    return names


def library_protein_names(row: dict[str, str]) -> list[str]:
    fields = [
        "protein_names",
        "protein_synonyms",
        "associated_gene_names",
        "primary_gene_names",
        "orf_names",
        "uniprot_entry_names",
        "uniprot_accessions",
        "protein_families",
        "transcription_factor_ids",
        "corresponding_gene_ids",
    ]
    names: list[str] = []
    for field in fields:
        names.extend(split_values(row.get(field, "")))
    return names


def library_definition(row: dict[str, str], entity_type: str) -> str:
    if entity_type == "gene":
        return unique_join(
            split_values(row.get("functional_descriptions", ""))
            + split_values(row.get("nomenclature_full_names", ""))
            + split_values(row.get("other_designations_or_product_names", ""))
            + split_values(row.get("gene_families", ""))
        )
    return unique_join(
        split_values(row.get("protein_descriptions", ""))
        + split_values(row.get("protein_names", ""))
        + split_values(row.get("protein_families", ""))
    )


def load_layers(label: str) -> dict[str, list[dict[str, str]]]:
    layer_dir = LAYER_WORK / label / "layer_upgrade_audit"
    data: dict[str, list[dict[str, str]]] = {}
    for layer in MAPPED_LAYERS:
        data[layer] = read_tsv(layer_dir / f"recommended_{layer}_mapping.tsv")
    data["no_possible"] = read_tsv(layer_dir / "recommended_no_possible_candidate.tsv")
    return data


def collect_needed_ids(layer_data: dict[str, dict[str, list[dict[str, str]]]]) -> tuple[set[str], dict[str, set[str]]]:
    re_ids: set[str] = set()
    library_ids = {"gene": set(), "protein": set()}
    for label, data in layer_data.items():
        for layer, rows in data.items():
            for row in rows:
                re_id = row.get("real_entity_id", "")
                if re_id:
                    re_ids.add(re_id)
                library_id = row.get("library_entity_id", "")
                if library_id:
                    library_ids[label].add(library_id)
    return re_ids, library_ids


def load_re_index(needed_re_ids: set[str]) -> tuple[dict[str, dict[str, str]], set[str]]:
    found: dict[str, dict[str, str]] = {}
    for row in iter_tsv(RE_INDEX):
        re_id = row.get("real_entity_id", "")
        if re_id in needed_re_ids:
            found[re_id] = row
            if len(found) == len(needed_re_ids):
                break
    return found, needed_re_ids - set(found)


def load_library(path: Path, id_field: str, needed_ids: set[str], entity_type: str) -> tuple[dict[str, dict[str, str]], set[str]]:
    found: dict[str, dict[str, str]] = {}
    for row in iter_tsv(path):
        item_id = row.get(id_field, "")
        if item_id in needed_ids:
            names = library_gene_names(row) if entity_type == "gene" else library_protein_names(row)
            row["_library_all_names"] = unique_join(names)
            row["_library_canonical_name"] = choose_canonical_name(names, item_id)
            row["_library_definition"] = library_definition(row, entity_type)
            found[item_id] = row
            if len(found) == len(needed_ids):
                break
    return found, needed_ids - set(found)


def build_definition(library_definitions: list[str], re_rows: list[dict[str, str]]) -> str:
    parts: list[str] = []
    library_definition_values: list[str] = []
    for value in library_definitions:
        library_definition_values.extend(split_values(value))
    lib_def = unique_join(library_definition_values)
    if lib_def:
        parts.append(f"Library definition: {lib_def}")
    source_def = unique_join([row.get("definition", "") for row in re_rows])
    if source_def:
        parts.append(f"Source definition: {source_def}")
    return " ".join(parts)


def make_me_id(counter: int) -> str:
    return f"ME{counter:08d}"


def materialize_label(
    label: str,
    data: dict[str, list[dict[str, str]]],
    re_index: dict[str, dict[str, str]],
    library_index: dict[str, dict[str, str]],
    start_counter: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], int, dict[str, object]]:
    me_rows: list[dict[str, str]] = []
    re_to_me_rows: list[dict[str, str]] = []
    me_to_library_rows: list[dict[str, str]] = []
    counter = start_counter

    by_precise_library: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in data["precise"]:
        by_precise_library[row["library_entity_id"]].append(row)

    precise_group_sizes = Counter()
    for library_id in sorted(by_precise_library, key=sort_key_id):
        rows = by_precise_library[library_id]
        source_re_ids = sorted({row["real_entity_id"] for row in rows}, key=sort_key_id)
        source_re_rows = [re_index[re_id] for re_id in source_re_ids if re_id in re_index]
        library = library_index.get(library_id, {})
        canonical_name = library.get("_library_canonical_name", library_id)
        library_aliases = split_values(library.get("_library_all_names", "")) or split_values(rows[0].get("library_names", ""))
        original_names: list[str] = []
        for re_row in source_re_rows:
            original_names.append(re_row.get("entity_name", ""))
            original_names.extend(split_values(re_row.get("aliases", "")))
        me_id = make_me_id(counter)
        counter += 1
        precise_group_sizes[len(source_re_ids)] += 1
        me_rows.append(
            {
                "me_entity_id": me_id,
                "entity_name": canonical_name,
                "aliases": unique_join(library_aliases + original_names, exclude={canonical_name}),
                "definition": build_definition(
                    [library.get("_library_definition", ""), rows[0].get("library_definition", "")],
                    source_re_rows,
                ),
                "class_id": merge_field(source_re_rows, "class_id") or ("s01" if label == "gene" else "s03"),
                "class_name": merge_field(source_re_rows, "class_name") or f"{label} proper",
                "content_type": merge_field(source_re_rows, "content_type") or "proper_noun",
                "special_type": merge_field(source_re_rows, "special_type") or label,
                "library_mapping": "precise",
                "library_mapping_ids": library_id,
                "source_real_entity_ids": "|".join(source_re_ids),
                "source_real_entity_count": str(len(source_re_ids)),
                "entity_type": label,
                "materialization_rule": "precise_same_library_mechanical_merge",
            }
        )
        for re_id in source_re_ids:
            re_to_me_rows.append(
                {
                    "real_entity_id": re_id,
                    "me_entity_id": me_id,
                    "entity_type": label,
                    "library_mapping": "precise",
                    "library_mapping_ids": library_id,
                    "materialization_rule": "precise_same_library_mechanical_merge",
                }
            )
        me_to_library_rows.append(
            {
                "me_entity_id": me_id,
                "library_entity_id": library_id,
                "entity_type": label,
                "library_mapping": "precise",
            }
        )

    for layer in ("guess", "fallback"):
        rows_by_re: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in data[layer]:
            rows_by_re[row["real_entity_id"]].append(row)
        for re_id in sorted(rows_by_re, key=sort_key_id):
            rows = rows_by_re[re_id]
            re_row = re_index.get(re_id, {})
            library_ids = sorted(unique_join([row.get("library_entity_id", "") for row in rows]).split("|"), key=sort_key_id)
            library_ids = [item for item in library_ids if item]
            me_id = make_me_id(counter)
            counter += 1
            me_rows.append(
                {
                    "me_entity_id": me_id,
                    "entity_name": re_row.get("entity_name", rows[0].get("re_entity_name", re_id)),
                    "aliases": unique_join(split_values(re_row.get("aliases", rows[0].get("re_aliases", "")))),
                    "definition": re_row.get("definition", rows[0].get("re_definition", "")),
                    "class_id": re_row.get("class_id", ""),
                    "class_name": re_row.get("class_name", rows[0].get("re_class_name", "")),
                    "content_type": re_row.get("content_type", rows[0].get("re_content_type", "")),
                    "special_type": re_row.get("special_type", rows[0].get("re_special_type", "")),
                    "library_mapping": layer,
                    "library_mapping_ids": "|".join(library_ids) if library_ids else "none",
                    "source_real_entity_ids": re_id,
                    "source_real_entity_count": "1",
                    "entity_type": label,
                    "materialization_rule": f"{layer}_single_re_retained",
                }
            )
            re_to_me_rows.append(
                {
                    "real_entity_id": re_id,
                    "me_entity_id": me_id,
                    "entity_type": label,
                    "library_mapping": layer,
                    "library_mapping_ids": "|".join(library_ids) if library_ids else "none",
                    "materialization_rule": f"{layer}_single_re_retained",
                }
            )
            for library_id in library_ids:
                me_to_library_rows.append(
                    {
                        "me_entity_id": me_id,
                        "library_entity_id": library_id,
                        "entity_type": label,
                        "library_mapping": layer,
                    }
                )

    for row in sorted(data["no_possible"], key=lambda item: sort_key_id(item.get("real_entity_id", ""))):
        re_id = row.get("real_entity_id", "")
        re_row = re_index.get(re_id, {})
        me_id = make_me_id(counter)
        counter += 1
        me_rows.append(
            {
                "me_entity_id": me_id,
                "entity_name": re_row.get("entity_name", re_id),
                "aliases": unique_join(split_values(re_row.get("aliases", ""))),
                "definition": re_row.get("definition", ""),
                "class_id": re_row.get("class_id", ""),
                "class_name": re_row.get("class_name", f"{label} proper"),
                "content_type": re_row.get("content_type", ""),
                "special_type": re_row.get("special_type", label),
                "library_mapping": "none",
                "library_mapping_ids": "none",
                "source_real_entity_ids": re_id,
                "source_real_entity_count": "1",
                "entity_type": label,
                "materialization_rule": "no_possible_single_re_retained",
            }
        )
        re_to_me_rows.append(
            {
                "real_entity_id": re_id,
                "me_entity_id": me_id,
                "entity_type": label,
                "library_mapping": "none",
                "library_mapping_ids": "none",
                "materialization_rule": "no_possible_single_re_retained",
            }
        )
        me_to_library_rows.append(
            {
                "me_entity_id": me_id,
                "library_entity_id": "none",
                "entity_type": label,
                "library_mapping": "none",
            }
        )

    report = {
        "input_re_counts": {layer: len({row.get("real_entity_id", "") for row in data[layer] if row.get("real_entity_id", "")}) for layer in LAYERS},
        "input_row_counts": {layer: len(data[layer]) for layer in LAYERS},
        "output_me_count": len(me_rows),
        "output_re_to_me_count": len(re_to_me_rows),
        "output_me_to_library_count": len(me_to_library_rows),
        "precise_library_group_count": len(by_precise_library),
        "precise_group_size_distribution": dict(sorted(precise_group_sizes.items())),
        "me_library_mapping_counts": dict(Counter(row["library_mapping"] for row in me_rows)),
        "me_entity_type_counts": dict(Counter(row["entity_type"] for row in me_rows)),
    }
    return me_rows, re_to_me_rows, me_to_library_rows, counter, report


def audit_outputs(me_rows: list[dict[str, str]], re_to_me_rows: list[dict[str, str]], expected_re_ids: set[str]) -> dict[str, object]:
    re_counter = Counter(row["real_entity_id"] for row in re_to_me_rows)
    me_ids = {row["me_entity_id"] for row in me_rows}
    mapping_me_ids = {row["me_entity_id"] for row in re_to_me_rows}
    duplicate_re = sorted([re_id for re_id, count in re_counter.items() if count != 1], key=sort_key_id)
    missing_re = sorted(expected_re_ids - set(re_counter), key=sort_key_id)
    extra_re = sorted(set(re_counter) - expected_re_ids, key=sort_key_id)
    me_without_re = sorted(me_ids - mapping_me_ids, key=sort_key_id)
    return {
        "expected_re_count": len(expected_re_ids),
        "mapped_re_count": len(re_counter),
        "missing_re_count": len(missing_re),
        "extra_re_count": len(extra_re),
        "duplicate_or_multi_mapped_re_count": len(duplicate_re),
        "me_count": len(me_ids),
        "me_without_re_count": len(me_without_re),
        "all_expected_re_mapped_once": not missing_re and not extra_re and not duplicate_re,
        "every_me_has_source_re": not me_without_re,
        "missing_re_sample": missing_re[:20],
        "extra_re_sample": extra_re[:20],
        "duplicate_re_sample": duplicate_re[:20],
        "me_without_re_sample": me_without_re[:20],
        "library_mapping_counts": dict(Counter(row["library_mapping"] for row in me_rows)),
        "entity_type_counts": dict(Counter(row["entity_type"] for row in me_rows)),
    }


def main() -> None:
    safe_reset_dir(OUTPUT)
    (OUTPUT / "source_mappings").mkdir(parents=True, exist_ok=True)
    (OUTPUT / "audit").mkdir(parents=True, exist_ok=True)

    layer_data = {"gene": load_layers("gene"), "protein": load_layers("protein")}
    needed_re_ids, needed_library_ids = collect_needed_ids(layer_data)
    re_index, missing_re_index_ids = load_re_index(needed_re_ids)
    gene_library, missing_gene_library_ids = load_library(GENE_LIBRARY, "gene_database_id", needed_library_ids["gene"], "gene")
    protein_library, missing_protein_library_ids = load_library(
        PROTEIN_LIBRARY, "protein_database_id", needed_library_ids["protein"], "protein"
    )

    all_me_rows: list[dict[str, str]] = []
    all_re_to_me_rows: list[dict[str, str]] = []
    all_me_to_library_rows: list[dict[str, str]] = []
    label_reports: dict[str, object] = {}
    counter = 1

    gene_rows, gene_re_map, gene_lib_map, counter, gene_report = materialize_label(
        "gene", layer_data["gene"], re_index, gene_library, counter
    )
    label_reports["gene"] = gene_report
    all_me_rows.extend(gene_rows)
    all_re_to_me_rows.extend(gene_re_map)
    all_me_to_library_rows.extend(gene_lib_map)

    protein_rows, protein_re_map, protein_lib_map, counter, protein_report = materialize_label(
        "protein", layer_data["protein"], re_index, protein_library, counter
    )
    label_reports["protein"] = protein_report
    all_me_rows.extend(protein_rows)
    all_re_to_me_rows.extend(protein_re_map)
    all_me_to_library_rows.extend(protein_lib_map)

    write_tsv(OUTPUT / "entity_index.tsv", all_me_rows, ME_FIELDS)
    write_tsv(OUTPUT / "gene_entity_index.tsv", gene_rows, ME_FIELDS)
    write_tsv(OUTPUT / "protein_entity_index.tsv", protein_rows, ME_FIELDS)
    write_tsv(OUTPUT / "source_mappings/re_to_me_mapping.tsv", all_re_to_me_rows, RE_TO_ME_FIELDS)
    write_tsv(OUTPUT / "source_mappings/me_to_library_mapping.tsv", all_me_to_library_rows, ME_TO_LIBRARY_FIELDS)

    missing_rows = [{"real_entity_id": re_id} for re_id in sorted(missing_re_index_ids, key=sort_key_id)]
    write_tsv(OUTPUT / "audit/missing_re_index_rows.tsv", missing_rows, ["real_entity_id"])
    write_tsv(
        OUTPUT / "audit/missing_gene_library_ids.tsv",
        [{"library_entity_id": item} for item in sorted(missing_gene_library_ids, key=sort_key_id)],
        ["library_entity_id"],
    )
    write_tsv(
        OUTPUT / "audit/missing_protein_library_ids.tsv",
        [{"library_entity_id": item} for item in sorted(missing_protein_library_ids, key=sort_key_id)],
        ["library_entity_id"],
    )

    audit = audit_outputs(all_me_rows, all_re_to_me_rows, needed_re_ids)
    summary = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "description": "ME materialization from reviewed RE-library mapping layers for gene proper and protein proper entities.",
        "rules": {
            "id_prefix": "ME",
            "precise": "RE entities with the same precise library gene or protein id are mechanically merged into one ME entity.",
            "guess": "Guess-layer RE entities are retained one-to-one as ME entities with library_mapping=guess.",
            "fallback": "Fallback-layer RE entities are retained one-to-one as ME entities with library_mapping=fallback.",
            "no_possible": "No-possible RE entities are retained one-to-one as ME entities with library_mapping=none and library_mapping_ids=none.",
            "precise_name": "A precise ME entity uses the selected library name as entity_name.",
            "precise_aliases": "A precise ME entity aliases include library names plus original RE names and aliases, with duplicates removed.",
        },
        "inputs": {
            "re_index": str(RE_INDEX),
            "gene_layers": str(LAYER_WORK / "gene/layer_upgrade_audit"),
            "protein_layers": str(LAYER_WORK / "protein/layer_upgrade_audit"),
            "gene_library": str(GENE_LIBRARY),
            "protein_library": str(PROTEIN_LIBRARY),
        },
        "outputs": {
            "entity_index": str(OUTPUT / "entity_index.tsv"),
            "gene_entity_index": str(OUTPUT / "gene_entity_index.tsv"),
            "protein_entity_index": str(OUTPUT / "protein_entity_index.tsv"),
            "re_to_me_mapping": str(OUTPUT / "source_mappings/re_to_me_mapping.tsv"),
            "me_to_library_mapping": str(OUTPUT / "source_mappings/me_to_library_mapping.tsv"),
        },
        "label_reports": label_reports,
        "missing_inputs": {
            "missing_re_index_count": len(missing_re_index_ids),
            "missing_gene_library_id_count": len(missing_gene_library_ids),
            "missing_protein_library_id_count": len(missing_protein_library_ids),
        },
        "audit": audit,
    }
    (OUTPUT / "audit/summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
