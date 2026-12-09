from __future__ import annotations

import argparse

import json

import re

import subprocess

import time

import uuid

from datetime import datetime, timezone

from pathlib import Path

from typing import Any

DEFAULT_MODEL = "deepseek-v4-flash"

POLARITIES = {
    "positive",
    "neutral",
    "negative",
    "positive_negated",
    "neutral_negated",
    "negative_negated",
}

EXCLUSION_REASONS = {
    "internal_nested",
    "process_concept",
    "background_condition",
    "multivalent_relation",
    "erroneous_entity",
    "not_relation_endpoint",
    "duplicate_or_alias_only",
}

NON_ENGLISH_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff"
    r"\u0400-\u052f\u0590-\u0dff"
    r"\u0e00-\u0e7f\u3040-\u30ff\uac00-\ud7af]"
)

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

def write_text(path: Path, value: str) -> None:
    path.write_text(str(value).rstrip() + "\n", encoding="utf-8")

def normalize_ws(value: Any) -> str:
    return " ".join(str(value or "").replace("\ufeff", "").split())

def normalize_id(value: Any) -> str:
    return normalize_ws(value)

def normalize_enum(value: Any, allowed: set[str], aliases: dict[str, str] | None = None) -> str:
    text = normalize_ws(value).lower().replace("-", "_").replace(" ", "_")
    aliases = aliases or {}
    text = aliases.get(text, text)
    return text if text in allowed else ""

def extract_json_object(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        start = value.find("{")
        if start < 0:
            raise
        parsed, _ = decoder.raw_decode(value[start:])
    if not isinstance(parsed, dict):
        raise ValueError("Response root must be a JSON object")
    return parsed

def load_entities(point_dir: Path) -> dict[str, dict[str, Any]]:
    entities: dict[str, dict[str, Any]] = {}
    entities_root = point_dir / "entities"
    for entity_dir in sorted(path for path in entities_root.iterdir() if path.is_dir()):
        aliases_path = entity_dir / "aliases.txt"
        aliases = (
            [line.strip() for line in aliases_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if aliases_path.is_file()
            else []
        )
        entities[entity_dir.name] = {
            "entity_id": entity_dir.name,
            "primary_name": read_text(entity_dir / "primary_name.txt"),
            "aliases": aliases,
            "biological_definition": read_text(entity_dir / "biological_definition.txt"),
            "content_type": read_text(entity_dir / "content_type.txt"),
            "special_type": read_text(entity_dir / "special_type.txt"),
        }
    return entities

def validate_and_sanitize(
    payload: dict[str, Any],
    entities: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[str]]:
    issues: list[str] = []
    triples_value = payload.get("triples")
    excluded_value = payload.get("excluded_entities", [])
    if not isinstance(triples_value, list):
        return [], [], ["triples must be an array"]
    if not isinstance(excluded_value, list):
        issues.append("excluded_entities must be an array")
        excluded_value = []
    triples: list[dict[str, str]] = []
    seen_triples: set[tuple[str, str, str, str]] = set()
    polarity_aliases = {
        "negated_positive": "positive_negated",
        "negated_neutral": "neutral_negated",
        "negated_negative": "negative_negated",
        "no_change": "neutral_negated",
    }
    for index, raw in enumerate(triples_value, start=1):
        if not isinstance(raw, dict):
            issues.append(f"triple {index} is not an object")
            continue
        active_id = normalize_id(raw.get("active_entity_id"))
        passive_id = normalize_id(raw.get("passive_entity_id"))
        relation = normalize_ws(raw.get("relation"))
        polarity = normalize_enum(raw.get("polarity"), POLARITIES, polarity_aliases)
        if active_id not in entities:
            issues.append(f"triple {index} has unknown active_entity_id")
            continue
        if passive_id not in entities:
            issues.append(f"triple {index} has unknown passive_entity_id")
            continue
        if active_id == passive_id:
            issues.append(f"triple {index} is self-referential")
            continue
        if not relation:
            issues.append(f"triple {index} has empty relation")
            continue
        if NON_ENGLISH_RE.search(relation):
            issues.append(f"triple {index} contains non-English relation")
            continue
        if not polarity:
            issues.append(f"triple {index} has invalid polarity")
            continue
        signature = (active_id, passive_id, relation.lower(), polarity)
        if signature in seen_triples:
            continue
        seen_triples.add(signature)
        triples.append(
            {
                "active_entity_id": active_id,
                "active_entity_name": entities[active_id]["primary_name"],
                "relation": relation,
                "passive_entity_id": passive_id,
                "passive_entity_name": entities[passive_id]["primary_name"],
                "polarity": polarity,
            }
        )
    exclusions: list[dict[str, str]] = []
    seen_exclusions: set[str] = set()
    reason_aliases = {
        "nested": "internal_nested",
        "nested_entity": "internal_nested",
        "process": "process_concept",
        "condition": "background_condition",
        "background": "background_condition",
        "multi_entity_relation": "multivalent_relation",
        "multi_relation": "multivalent_relation",
        "wrong_entity": "erroneous_entity",
        "ocr_error": "erroneous_entity",
        "not_endpoint": "not_relation_endpoint",
        "alias_only": "duplicate_or_alias_only",
    }
    for index, raw in enumerate(excluded_value, start=1):
        if not isinstance(raw, dict):
            issues.append(f"excluded entity {index} is not an object")
            continue
        entity_id = normalize_id(raw.get("entity_id"))
        reason = normalize_enum(raw.get("reason"), EXCLUSION_REASONS, reason_aliases)
        if entity_id not in entities:
            issues.append(f"excluded entity {index} has unknown entity_id")
            continue
        if not reason:
            issues.append(f"excluded entity {index} has invalid reason")
            continue
        if entity_id in seen_exclusions:
            continue
        seen_exclusions.add(entity_id)
        exclusions.append({"entity_id": entity_id, "reason": reason})
    return triples, exclusions, issues

def call_deepseek_curl(
    *,
    args: argparse.Namespace,
    api_key: str,
    request_text: str,
    paper_id: str,
    passage_id: str,
    attempt: int,
) -> dict[str, Any]:
    payload = {
        "model": args.model,
        "messages": [
            {
                "role": "system",
                "content": "Extract maize biology triples and return only one strict JSON object in English.",
            },
            {"role": "user", "content": request_text},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},

    }
    tmp_root = args.output_root / "_tmp_curl_payloads"
    tmp_root.mkdir(parents=True, exist_ok=True)
    payload_path = tmp_root / f"{paper_id}_{passage_id}_{attempt}_{uuid.uuid4().hex}.json"
    payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    config_lines = [
        f'url = "{args.api_url}"',
        'header = "Content-Type: application/json"',
        f'header = "Authorization: Bearer {api_key}"',
        f'data = "@{payload_path.as_posix()}"',
        f"max-time = {max(1, int(args.timeout))}",
        "silent",
        "show-error",
    ]
    started = time.monotonic()
    try:
        process = subprocess.run(
            ["curl", "--config", "-"],
            input="\n".join(config_lines) + "\n",
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=args.timeout + 15,
            check=False,
        )
    finally:
        try:
            payload_path.unlink()
        except FileNotFoundError:
            pass
    elapsed = time.monotonic() - started
    if process.returncode != 0:
        raise ConnectionError(
            f"curl returncode={process.returncode}; stderr={process.stderr.strip()[:500]}"
        )
    try:
        response_payload = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError(f"curl response is not JSON: {exc}; body={process.stdout[:500]}") from exc
    if isinstance(response_payload, dict) and response_payload.get("error"):
        error = response_payload["error"]
        if isinstance(error, dict):
            message = error.get("message") or str(error)
            code = error.get("code") or error.get("type") or "api_error"
            raise RuntimeError(f"DeepSeek API error {code}: {message}")
        raise RuntimeError(f"DeepSeek API error: {error}")
    choices = response_payload.get("choices") if isinstance(response_payload, dict) else None
    if not choices:
        raise ValueError(f"DeepSeek response has no choices: {process.stdout[:500]}")
    message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
    content = message.get("content") or ""
    return {
        "transport": "curl",
        "response_id": response_payload.get("id"),
        "finish_reason": choices[0].get("finish_reason") if isinstance(choices[0], dict) else None,
        "usage": response_payload.get("usage"),
        "content": content,
        "elapsed_seconds": elapsed,
    }
