from __future__ import annotations

import argparse

import json

import re

import subprocess

import tempfile

import time

from collections import Counter

import os
from pathlib import Path

API_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"

ALLOWED_POLARITIES = {"positive", "negative", "neutral", "no_positive", "no_negative", "no_neutral"}

class ParseFailure(RuntimeError):
    def __init__(self, message: str, raw_response: str = "", raw_content: str = "", usage: dict | None = None) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.raw_content = raw_content
        self.usage = usage or {}

def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def extract_json(text: str) -> dict:
    raw = (text or "").strip()
    if not raw:
        raise ValueError("empty_content")
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))

def build_messages(prompt: str, payload: dict) -> list[dict]:
    compact = {
        "article_id": payload.get("article_id", payload.get("paper_id", "")),
        "paper_id": payload.get("paper_id", payload.get("article_id", "")),
        "point_id": payload["point_id"],
        "passage_point": payload.get("passage_point", ""),
        "reference_sentences": payload.get("reference_sentences", []),
        "triples": payload.get("triples", []),
    }
    user = (
        "Correct the biological polarity, condition, description, evidence reference ids, and decision reason "
        "for every triple in this input JSON. Return JSON only.\n\nInput JSON:\n"
        + json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    )
    return [{"role": "system", "content": prompt}, {"role": "user", "content": user}]

def call_deepseek(payload: dict, args: argparse.Namespace, prompt: str, api_key: str) -> tuple[dict, str, dict, str]:
    body = {
        "model": args.model,
        "messages": build_messages(prompt, payload),
        "temperature": args.temperature,
        "stream": False,
        "thinking": {"type": args.thinking},
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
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
            str(args.connect_timeout),
            "--max-time",
            str(args.timeout),
            "--config",
            config_path,
            "--data-binary",
            f"@{body_path}",
            API_URL,
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=args.timeout + 30,
            check=False,
        )
        if completed.returncode != 0:
            raise ParseFailure(f"curl_failed:{completed.returncode}:{completed.stderr[:800]}")
        raw_response = completed.stdout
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
    try:
        response_data = json.loads(raw_response)
    except Exception as exc:
        raise ParseFailure(f"api_json_parse_error:{repr(exc)}", raw_response=raw_response) from exc
    if "error" in response_data:
        raise ParseFailure(f"deepseek_error:{response_data['error']}", raw_response=raw_response)
    content = response_data.get("choices", [{}])[0].get("message", {}).get("content") or ""
    try:
        parsed = extract_json(content)
    except Exception as exc:
        raise ParseFailure(f"content_json_parse_error:{repr(exc)}", raw_response=raw_response, raw_content=content, usage=response_data.get("usage", {})) from exc
    return parsed, content, response_data.get("usage", {}), raw_response

def validate_result(payload: dict, parsed: dict) -> list[str]:
    errors = []
    input_ids = [item["triple_id"] for item in payload.get("triples", [])]
    input_id_set = set(input_ids)
    reference_ids = {item.get("reference_id") for item in payload.get("reference_sentences", [])}
    corrections = parsed.get("triple_corrections")
    if not isinstance(corrections, list):
        return ["missing_triple_corrections"]
    seen = []
    for item in corrections:
        if not isinstance(item, dict):
            errors.append("correction_not_object")
            continue
        triple_id = item.get("triple_id")
        seen.append(triple_id)
        if triple_id not in input_id_set:
            errors.append(f"unknown_triple_id:{triple_id}")
        polarity = item.get("biological_polarity")
        if polarity not in ALLOWED_POLARITIES:
            errors.append(f"invalid_polarity:{triple_id}:{polarity}")
        condition = item.get("condition")
        if not isinstance(condition, str) or not condition.strip():
            errors.append(f"missing_condition:{triple_id}")
        elif "under no specific condition" in condition.lower():
            errors.append(f"template_condition:{triple_id}")
        if not isinstance(item.get("description"), str) or not item.get("description", "").strip():
            errors.append(f"missing_description:{triple_id}")
        if not isinstance(item.get("decision_reason"), str) or not item.get("decision_reason", "").strip():
            errors.append(f"missing_decision_reason:{triple_id}")
        evidence = item.get("evidence_reference_ids")
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"missing_evidence:{triple_id}")
        else:
            for ref_id in evidence:
                if ref_id not in reference_ids:
                    errors.append(f"unknown_reference_id:{triple_id}:{ref_id}")
    duplicates = sorted(item for item, count in Counter(seen).items() if count > 1)
    missing = sorted(input_id_set - set(seen))
    if duplicates:
        errors.append("duplicate_triple_ids:" + ",".join(str(item) for item in duplicates[:10]))
    if missing:
        errors.append("missing_triple_ids:" + ",".join(missing[:10]))
    return errors

def process_one(payload: dict, args: argparse.Namespace, prompt: str, api_key: str) -> dict:
    last = None
    for attempt in range(1, args.retries + 2):
        started = time.time()
        try:
            parsed, raw_content, usage, raw_response = call_deepseek(payload, args, prompt, api_key)
            validation_errors = validate_result(payload, parsed)
            row = {
                "request_id": payload["request_id"],
                "paper_id": payload["paper_id"],
                "point_id": payload["point_id"],
                "ok": not validation_errors,
                "retry_exhausted": False,
                "attempt": attempt,
                "created_at": now_utc(),
                "elapsed_seconds": round(time.time() - started, 3),
                "validation_errors": validation_errors,
                "raw_content": raw_content,
                "parsed": parsed,
                "usage": usage,
            }
            if not validation_errors:
                return row
            last = row
        except ParseFailure as exc:
            last = {
                "request_id": payload["request_id"],
                "paper_id": payload["paper_id"],
                "point_id": payload["point_id"],
                "ok": False,
                "retry_exhausted": False,
                "attempt": attempt,
                "created_at": now_utc(),
                "elapsed_seconds": round(time.time() - started, 3),
                "error_type": "parse_or_api_failure",
                "error": str(exc),
                "raw_response": exc.raw_response,
                "raw_content": exc.raw_content,
                "usage": exc.usage,
            }
        if attempt <= args.retries:
            time.sleep(min(20, 2 * attempt))
    assert last is not None
    last["retry_exhausted"] = True
    return last
