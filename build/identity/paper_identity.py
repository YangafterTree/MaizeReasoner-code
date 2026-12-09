#!/usr/bin/env python3

from __future__ import annotations

import re


ALLOWED_CONTENT_TYPES = {"proper_noun", "generic_name"}
ALLOWED_SPECIAL_TYPES = {"gene", "protein", "none"}
ALLOWED_MAPPING_VALUES = {"yes", "no"}
VAGUE_ALIASES = {
    "it",
    "its",
    "they",
    "them",
    "this",
    "that",
    "these",
    "those",
    "this gene",
    "the gene",
    "these genes",
    "this protein",
    "the protein",
    "these proteins",
    "this treatment",
    "the treatment",
    "this pathway",
    "the pathway",
    "this enzyme",
    "the enzyme",
}


def as_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if value in (None, ""):
        return []
    return [str(value).strip()]


def clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def normalize_alias(value: object) -> str:
    return clean_text(value)


def is_good_alias(value: str) -> bool:
    value_norm = value.lower().strip()
    return bool(value_norm) and value_norm not in VAGUE_ALIASES


def unique_preserve(values: list[str]) -> list[str]:
    out = []
    seen = set()
    for value in values:
        item = clean_text(value)
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def source_database_mapping(source: dict) -> str:
    value = str(source.get("database_mapping", "")).strip().lower()
    if value not in ALLOWED_MAPPING_VALUES:
        value = str(source.get("library_mapping", "")).strip().lower()
    return "yes" if value == "yes" else "no"


def inherited_aliases(sources: list[dict]) -> list[str]:
    aliases = []
    for source in sources:
        aliases.append(source.get("primary_name", ""))
        aliases.extend(as_list(source.get("aliases")))
    return [item for item in unique_preserve([normalize_alias(item) for item in aliases]) if is_good_alias(item)]


def inherited_definition(sources: list[dict], candidate_definition: str = "") -> str:
    definitions = []
    if candidate_definition:
        definitions.append(candidate_definition)
    definitions.extend(clean_text(source.get("biological_definition", "")) for source in sources)
    return " ".join(unique_preserve([item for item in definitions if item]))


def make_entity(paper_id: str, index: int, sources: list[dict], candidate: dict | None = None) -> dict:
    candidate = candidate or {}
    source_ids = [source["source_entity_id"] for source in sources]
    content_types = [source.get("content_type", "") for source in sources]
    special_types = [source.get("special_type", "") for source in sources]
    content_type = content_types[0] if content_types and content_types[0] in ALLOWED_CONTENT_TYPES else "generic_name"
    special_type = special_types[0] if special_types and special_types[0] in ALLOWED_SPECIAL_TYPES else "none"
    candidate_name = clean_text(candidate.get("entity_name", ""))
    primary_name = clean_text(sources[0].get("primary_name", "")) if sources else ""
    entity_name = candidate_name or primary_name or f"{paper_id}E{index:04d}"
    aliases = inherited_aliases(sources)
    if entity_name and entity_name.lower() not in {alias.lower() for alias in aliases}:
        aliases.insert(0, entity_name)
    database_mapping = "yes" if any(source_database_mapping(source) == "yes" for source in sources) else "no"
    reference_ids = []
    for source in sources:
        reference_ids.extend(as_list(source.get("reference_ids")))
    reference_ids.extend(as_list(candidate.get("reference_ids")))
    return {
        "entity_name": entity_name,
        "aliases": unique_preserve(aliases),
        "biological_definition": inherited_definition(sources, clean_text(candidate.get("biological_definition", ""))),
        "content_type": content_type,
        "special_type": special_type,
        "database_mapping": database_mapping,
        "source_entity_ids": source_ids,
        "reference_ids": unique_preserve(reference_ids),
    }


def singleton_payload(input_payload: dict) -> dict:
    paper_id = input_payload.get("paper_id", "")
    entities = [
        make_entity(paper_id, index, [source])
        for index, source in enumerate(input_payload.get("source_entities", []), start=1)
    ]
    return {"paper_id": paper_id, "merged_entities": entities, "_fallback": "singleton"}


def repair_payload(input_payload: dict, candidate_payload: dict | None) -> dict:
    paper_id = input_payload.get("paper_id", "")
    source_lookup = {source["source_entity_id"]: source for source in input_payload.get("source_entities", [])}
    assigned = set()
    repaired = []
    next_index = 1

    for candidate in (candidate_payload or {}).get("merged_entities", []):
        valid_ids = []
        for source_id in as_list(candidate.get("source_entity_ids")):
            if source_id in source_lookup and source_id not in assigned:
                valid_ids.append(source_id)
                assigned.add(source_id)
        if not valid_ids:
            continue
        groups: dict[tuple[str, str], list[dict]] = {}
        for source_id in valid_ids:
            source = source_lookup[source_id]
            key = (str(source.get("content_type", "")), str(source.get("special_type", "")))
            groups.setdefault(key, []).append(source)
        for _, sources in sorted(groups.items(), key=lambda item: item[0]):
            repaired.append(make_entity(paper_id, next_index, sources, candidate))
            next_index += 1

    for source_id in sorted(set(source_lookup) - assigned):
        repaired.append(make_entity(paper_id, next_index, [source_lookup[source_id]]))
        next_index += 1

    return {"paper_id": paper_id, "merged_entities": repaired}
