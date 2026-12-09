from __future__ import annotations

import json

import re

from datetime import datetime, timezone

from pathlib import Path

from typing import Any

DEFAULT_MODEL = "deepseek-v4-flash"

CONTENT_TYPES = {"proper_name", "generic_name"}

SPECIAL_TYPES = {"gene", "protein", "none"}

NON_ENGLISH_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff"
    r"\u0400-\u052f\u0590-\u05ff\u0900-\u0dff"
    r"\u0e00-\u0e7f\u3040-\u30ff\uac00-\ud7af]"
)

GENERIC_ALIAS_TERMS = {
    "gene",
    "genes",
    "protein",
    "proteins",
    "genotype",
    "genotypes",
    "mutant",
    "mutants",
    "line",
    "lines",
    "treatment",
    "treatments",
    "pathway",
    "pathways",
    "enzyme",
    "enzymes",
    "trait",
    "traits",
    "plant",
    "plants",
    "long version",
    "short version",


}

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").strip()

def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)

def normalize_name(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())

def extract_json_object(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start < 0 or end <= start:
            raise
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Response root must be a JSON object")
    return parsed

def sanitize_aliases(primary_name: str, value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        raw = [line.strip(" -\t") for line in value.splitlines()]
    elif isinstance(value, list):
        raw = [str(item).strip() for item in value]
    else:
        return []
    primary_norm = normalize_name(primary_name)
    seen: set[str] = set()
    aliases: list[str] = []
    for alias in raw:
        normalized = normalize_name(alias)
        if not alias or not normalized or normalized == primary_norm or normalized in seen:
            continue
        if normalized in GENERIC_ALIAS_TERMS:
            continue
        seen.add(normalized)
        aliases.append(" ".join(alias.split()))
    return aliases

def normalize_enum(value: Any, allowed: set[str]) -> str:
    normalized = normalize_name(str(value or "")).replace(" ", "_")
    aliases = {
        "proper_noun": "proper_name",
        "specific_name": "proper_name",
        "generic_noun": "generic_name",
        "general_name": "generic_name",
        "not_applicable": "none",
        "n_a": "none",
        "na": "none",
    }
    normalized = aliases.get(normalized, normalized)
    return normalized if normalized in allowed else ""

def validate_and_sanitize(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    raw_entities = payload.get("entities")
    if not isinstance(raw_entities, list):
        return [], ["entities must be an array"]
    entities: list[dict[str, Any]] = []
    issues: list[str] = []
    seen_primary: set[str] = set()
    for index, raw in enumerate(raw_entities, start=1):
        if not isinstance(raw, dict):
            issues.append(f"entity {index} is not an object")
            continue
        primary = " ".join(str(raw.get("primary_name") or "").split())
        definition = " ".join(str(raw.get("biological_definition") or "").split())
        content_type = normalize_enum(raw.get("content_type"), CONTENT_TYPES)
        special_type = normalize_enum(raw.get("special_type"), SPECIAL_TYPES)
        primary_norm = normalize_name(primary)
        if not primary or not primary_norm:
            issues.append(f"entity {index} has no primary_name")
            continue
        if primary_norm in seen_primary:
            continue
        if not definition:
            issues.append(f"entity {index} has no biological_definition")
            continue
        if not content_type:
            issues.append(f"entity {index} has invalid content_type")
            continue
        if not special_type:
            issues.append(f"entity {index} has invalid special_type")
            continue
        if NON_ENGLISH_RE.search(primary + " " + definition):
            issues.append(f"entity {index} contains non-English text")
            continue
        aliases = sanitize_aliases(primary, raw.get("aliases"))
        aliases = [alias for alias in aliases if not NON_ENGLISH_RE.search(alias)]
        seen_primary.add(primary_norm)
        entities.append(
            {
                "primary_name": primary,
                "aliases": aliases,
                "biological_definition": definition,
                "content_type": content_type,
                "special_type": special_type,
            }
        )
    # Only deterministic structural failures trigger a retry. Semantic incompleteness is scored later.
    if raw_entities and not entities:
        issues.append("all returned entities failed structural validation")
    return entities, issues

def output_is_complete(point_dir: Path) -> bool:
    entities_root = point_dir / "entities"
    if not entities_root.is_dir():
        return False
    if (entities_root / "no_entities_reason.txt").is_file():
        return True
    entity_dirs = [path for path in entities_root.iterdir() if path.is_dir()]
    required = {
        "primary_name.txt",
        "aliases.txt",
        "biological_definition.txt",
        "content_type.txt",
        "special_type.txt",
        "library_mapping.txt",
    }
    return bool(entity_dirs) and all(
        required.issubset({path.name for path in entity_dir.iterdir() if path.is_file()})
        for entity_dir in entity_dirs
    )
