#!/usr/bin/env python3

from __future__ import annotations

import json
import os
from urllib.parse import urlsplit
import re
import subprocess
import tempfile
from pathlib import Path


API_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"


class RawTextParseError(RuntimeError):
    def __init__(self, message: str, raw_text: str) -> None:
        super().__init__(message)
        self.raw_text = raw_text


def extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def compact_payload(payload: dict) -> dict:
    entities = payload.get("source_entities", [])
    ref_lookup = {ref.get("reference_id"): ref for ref in payload.get("references", [])}
    max_ref_chars = int(os.environ.get("MAIZE_IDENTITY_MAX_REF_CHARS", "600"))
    compact_entities = []
    used_reference_ids = set()
    for entity in entities:
        reference_ids = [item for item in entity.get("reference_ids", []) if item]
        used_reference_ids.update(reference_ids)
        compact_entity = {
            "source_entity_id": entity.get("source_entity_id"),
            "passage_point_id": entity.get("passage_point_id"),
            "primary_name": entity.get("primary_name"),
            "aliases": entity.get("aliases", []),
            "biological_definition": entity.get("biological_definition"),
            "content_type": entity.get("content_type"),
            "special_type": entity.get("special_type"),
            "database_mapping": entity.get("database_mapping"),
            "reference_ids": reference_ids,
            "library_candidates": entity.get("library_candidates", []),
        }
        compact_entities.append(compact_entity)
    compact_references = []
    for reference_id in sorted(used_reference_ids):
        ref = ref_lookup.get(reference_id)
        if not ref:
            continue
        text = str(ref.get("text", ""))
        if len(text) > max_ref_chars:
            text = text[:max_ref_chars].rstrip() + " ..."
        compact_references.append(
            {
                "reference_id": reference_id,
                "section": ref.get("section", ""),
                "text": text,
            }
        )
    return {
        "paper_id": payload.get("paper_id"),
        "allowed_content_type_values": payload.get("allowed_content_type_values"),
        "allowed_special_type_values": payload.get("allowed_special_type_values"),
        "allowed_database_mapping_values": payload.get("allowed_database_mapping_values"),
        "source_entities": compact_entities,
        "references": compact_references,
    }


def make_chunk_payload(payload: dict, source_entities: list[dict]) -> dict:
    return {
        "paper_id": payload.get("paper_id"),
        "allowed_content_type_values": payload.get("allowed_content_type_values"),
        "allowed_special_type_values": payload.get("allowed_special_type_values"),
        "allowed_database_mapping_values": payload.get("allowed_database_mapping_values"),
        "source_entities": source_entities,
        "references": payload.get("references", []),
    }


def iter_entity_chunks(payload: dict, chunk_size: int) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for entity in payload.get("source_entities", []):
        key = (str(entity.get("content_type", "")), str(entity.get("special_type", "")))
        groups.setdefault(key, []).append(entity)
    chunks = []
    for key in sorted(groups):
        entities = groups[key]
        for start in range(0, len(entities), chunk_size):
            chunks.append(make_chunk_payload(payload, entities[start : start + chunk_size]))
    return chunks


def call_deepseek(prompt: dict, payload: dict) -> tuple[dict, str, dict]:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    model = os.environ.get("DEEPSEEK_MODEL", prompt.get("model", "deepseek-v4-flash"))
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt["system_prompt"]},
            {"role": "user", "content": prompt["user_template"] + json.dumps(compact_payload(payload), ensure_ascii=False)},
        ],
        "temperature": float(os.environ.get("MAIZE_IDENTITY_TEMPERATURE", "0.0")),
        "stream": False,
        "thinking": {"type": os.environ.get("MAIZE_IDENTITY_THINKING_TYPE", "disabled")},
        "reasoning_effort": os.environ.get("MAIZE_IDENTITY_REASONING_EFFORT", "low"),
        "max_tokens": int(os.environ.get("MAIZE_IDENTITY_MAX_TOKENS", "8192")),
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(body).encode("utf-8")
    resolve_ip = os.environ.get("DEEPSEEK_RESOLVE_IP", "").strip()
    curl_max_time = int(os.environ.get("DEEPSEEK_CURL_MAX_TIME", "300"))
    curl_connect_timeout = int(os.environ.get("DEEPSEEK_CURL_CONNECT_TIMEOUT", "30"))
    with tempfile.NamedTemporaryFile(delete=False) as body_file:
        body_file.write(data)
        body_path = body_file.name
    config_path = ""
    try:
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8") as config:
            config.write(f'header = "Authorization: Bearer {api_key}"\n')
            config.write('header = "Content-Type: application/json"\n')
            config_path = config.name
        command = [
            "curl",
            "-sS",
            "--connect-timeout",
            str(curl_connect_timeout),
            "--max-time",
            str(curl_max_time),
            "--config",
            config_path,
            "--data-binary",
            f"@{body_path}",
            API_URL,
        ]
        if resolve_ip:
            endpoint = urlsplit(API_URL)
            port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
            command[6:6] = ["--resolve", f"{endpoint.hostname}:{port}:{resolve_ip}"]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=curl_max_time + 30, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"curl_failed:{completed.returncode}:{completed.stderr[:500]}")
        response_data = json.loads(completed.stdout)
    finally:
        try:
            Path(body_path).unlink()
        except FileNotFoundError:
            pass
        if config_path:
            try:
                Path(config_path).unlink()
            except FileNotFoundError:
                pass
    if "error" in response_data:
        raise RuntimeError(f"deepseek_error:{response_data['error']}")
    raw_text = response_data["choices"][0]["message"]["content"]
    try:
        parsed = extract_json(raw_text)
    except Exception as exc:  # noqa: BLE001
        raise RawTextParseError(repr(exc), raw_text) from exc
    return parsed, raw_text, response_data.get("usage", {})
