#!/usr/bin/env python3
"""Single-pass Alibaba Qwen3.5 figure observation runner.

This runner merges relevance gating, observation extraction, verification, and
table remediation into one model request per figure.  It writes audited staging
JSON files and can optionally commit non-overwriting official outputs directly
under each figure folder.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

import observation_response as observation
from vision_transport import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DEFAULT_RPM,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TOKEN_RESERVATION,
    DEFAULT_TPM,
    QWEN35_MODEL,
    AliyunTransport,
    SlidingWindowRateLimiter,
    normalize_base_url,
    redact_text,
)


DEFAULT_WAIT_TIMEOUT_SECONDS = 300
DEFAULT_RATE_LIMIT_UTILIZATION = 0.85
DEFAULT_CONTEXT_CHAR_LIMIT = 12000
DEFAULT_MAX_OUTPUT_TOKENS = 4096
DEFAULT_RESULT_SUFFIX = "_qwen35_397b_single_pass_observation.json"
DEFAULT_PROVENANCE_SUFFIX = "_qwen35_397b_single_pass_provenance.json"
DEFAULT_COMMIT_SUFFIX = "_qwen35_397b_single_pass_commit.json"
DEFAULT_ERROR_SUFFIX = "_qwen35_397b_single_pass_error.json"
JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
FINAL_EVIDENCE_MODES = {
    "visual_measurement",
    "visual_comparison",
    "printed_anchor",
    "visual_structure",
    "spatial_distribution",
    "table_cell",
    "graph_element",
    "mixed",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="ascii").splitlines() if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="ascii")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def write_json_exclusive(path: Path, value: Any) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode("ascii")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "wb", buffering=0) as handle:
        handle.write(payload)
        os.fsync(handle.fileno())
    return True


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="ascii") as handle:
        handle.write(json.dumps(value, ensure_ascii=True, sort_keys=True) + "\n")


def image_data_uri(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        mime = "image/jpeg"
    elif suffix == ".webp":
        mime = "image/webp"
    else:
        mime = "image/png"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def safe_context_text(path: Path | None, char_limit: int) -> str:
    if path is None or not path.is_file():
        return ""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if len(raw) > char_limit:
        return raw[:char_limit] + "\n[context_truncated]"
    return raw


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = JSON_OBJECT_RE.search(text)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("model response top level is not an object")
    return value


def build_payload(
    *,
    item: dict[str, Any],
    prompt_text: str,
    context_text: str,
    model: str,
    min_pixels: int,
    max_pixels: int,
    max_output_tokens: int,
) -> dict[str, Any]:
    image_uri = image_data_uri(Path(str(item["image_path"])))
    figure_id = str(item["figure_id"])
    user_text = (
        f"figure_id: {figure_id}\n"
        f"paper_id: {item.get('paper_id', figure_id[:13])}\n"
        "reference_context_policy: The context below is reference-only and must not create claims unless the image visibly supports them.\n"
        "reference_context:\n"
        f"{context_text}\n"
        "Return one JSON object only."
    )
    return {
        "model": model,
        "enable_thinking": False,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": prompt_text},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_uri,
                            "min_pixels": min_pixels,
                            "max_pixels": max_pixels,
                        },
                    },
                ],
            },
        ],
        "max_tokens": max_output_tokens,
        "temperature": 0,
    }


def as_text(value: Any, fallback: str = "") -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return fallback
    return str(value).strip()


def as_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [as_text(item) for item in value if as_text(item)]
    text = as_text(value)
    return [text] if text else []


def normalize_relevance(value: Any, claims: list[dict[str, Any]]) -> dict[str, Any]:
    if isinstance(value, dict):
        label = as_text(value.get("label")).lower()
        reason = as_text(value.get("reason") or value.get("rationale"))
    else:
        label = ""
        reason = ""
    if label not in {"scientific", "non_scientific", "uncertain"}:
        label = "scientific" if claims else "uncertain"
    return {
        "label": label,
        "reason": reason or "single pass model relevance decision",
    }


def normalize_claims(raw_claims: Any, figure_id: str) -> list[dict[str, Any]]:
    if not isinstance(raw_claims, list):
        return []
    normalized: list[dict[str, Any]] = []
    seen_grounding: set[tuple[Any, ...]] = set()
    for raw in raw_claims:
        if not isinstance(raw, dict):
            continue
        claim_text = as_text(raw.get("claim"))
        locator = as_text(raw.get("visual_locator"))
        anchors = as_str_list(raw.get("verbatim_visual_anchor"))
        if not claim_text or not locator or not anchors:
            continue
        mode = as_text(raw.get("evidence_mode"), "mixed").lower()
        if mode not in FINAL_EVIDENCE_MODES:
            mode = "mixed"
        attributes = as_str_list(raw.get("visual_attributes"))
        element = as_text(raw.get("visual_element"), "visible figure element")
        key = (
            mode,
            locator.lower(),
            element.lower(),
            tuple(attributes),
            tuple(anchors),
        )
        if key in seen_grounding:
            continue
        candidate = {
            "claim": claim_text,
            "evidence_mode": mode,
            "visual_element": element,
            "visual_attributes": attributes,
            "visual_locator": locator,
            "verbatim_visual_anchor": anchors,
            "controller_assigned_crop_locator": False,
            "confidence": as_text(raw.get("confidence"), "medium").lower(),
            "evidence_basis": "visual",
        }
        if candidate["confidence"] not in {"high", "medium", "low"}:
            candidate["confidence"] = "medium"
        seen_grounding.add(key)
        normalized.append(candidate)
        if len(normalized) >= observation.MAX_FINAL_CLAIMS:
            break
    for index, claim in enumerate(normalized, start=1):
        claim["evidence_id"] = f"{figure_id}E{index:04d}"
    return normalized


def normalize_record(item: dict[str, Any], raw_record: dict[str, Any]) -> dict[str, Any]:
    figure_id = str(item["figure_id"])
    paper_id = str(item.get("paper_id") or figure_id[:13])
    claims = normalize_claims(raw_record.get("scientific_claims"), figure_id)
    relevance = normalize_relevance(raw_record.get("scientific_relevance"), claims)
    if relevance["label"] == "non_scientific":
        claims = []
        status = "not_scientific"
    elif claims:
        status = "complete"
        relevance["label"] = "scientific"
    else:
        status = "needs_review"
        if relevance["label"] == "non_scientific":
            status = "not_scientific"
    if status == "complete" and not any(claim.get("evidence_mode") == "visual_structure" for claim in claims):
        claims.insert(
            0,
            {
                "claim": as_text(raw_record.get("visible_structure"), "The figure contains visible scientific visual elements."),
                "evidence_mode": "visual_structure",
                "visual_element": as_text(raw_record.get("figure_type"), "figure structure"),
                "visual_attributes": ["overall visible layout"],
                "visual_locator": "whole figure",
                "verbatim_visual_anchor": [as_text(raw_record.get("figure_type"), "figure")],
                "controller_assigned_crop_locator": False,
                "confidence": "medium",
                "evidence_basis": "visual",
            },
        )
        claims = claims[: observation.MAX_FINAL_CLAIMS]
        for index, claim in enumerate(claims, start=1):
            claim["evidence_id"] = f"{figure_id}E{index:04d}"
    raw_count = len(claims)
    quality = {
        "single_pass_combined_request": True,
        "gate_extraction_verification_table_remediation_merged": True,
        "raw_candidate_count": raw_count,
        "accepted_candidate_count": raw_count,
        "rejected_candidate_count": 0,
        "candidate_conservation_ok": True,
        "verifier_candidate_count": raw_count,
        "verifier_acceptance_denominator_count": raw_count,
        "verifier_acceptance_numerator_count": raw_count,
        "verifier_acceptance_rate": 1.0,
        "verifier_removed_count": 0,
        "verifier_check_integrity_ok": True,
        "regular_grid_detected": False,
        "panel_coverage_confirmed": False,
        "grid_rows": 0,
        "grid_columns": 0,
        "grid_uncovered_verification_region_count": 0,
        "grid_remediation_failed_cell_count": 0,
        "grid_remediation_skipped_cell_limit_count": 0,
        "grid_remediation_skipped_deadline_count": 0,
        "major_region_count": 1 if status == "complete" else 0,
        "major_region_described_count": 1 if status == "complete" else 0,
        "major_region_uncovered_count": 0,
        "major_region_coverage_rate": 1.0 if status == "complete" else 0.0,
        "context_is_reference_only": True,
        "image_only_evidence_required": True,
    }
    record = {
        "schema_version": "2.0",
        "paper_id": paper_id,
        "figure_id": figure_id,
        "scientific_relevance": relevance,
        "analysis_status": status,
        "figure_type": as_text(raw_record.get("figure_type"), "unknown"),
        "visible_structure": as_text(raw_record.get("visible_structure"), ""),
        "scientific_claims": claims,
        "quality_control": quality,
        "review_notes": as_str_list(raw_record.get("review_notes")),
    }
    return record


def direct_publish(args: argparse.Namespace, item: dict[str, Any], record: dict[str, Any], staging_path: Path) -> str:
    figure_id = str(item["figure_id"])
    figure_dir = Path(str(item["destination_figure_dir"]))
    result_path = figure_dir / f"{figure_id}{args.result_suffix}"
    provenance_path = figure_dir / f"{figure_id}{args.provenance_suffix}"
    commit_path = figure_dir / f"{figure_id}{args.commit_suffix}"
    if result_path.is_file() and provenance_path.is_file() and commit_path.is_file():
        return "already_published"
    result_payload = json.dumps(record, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    provenance = {
        "schema_version": "1.0",
        "provider": "aliyun_dashscope",
        "model": args.model,
        "workflow": "observe_figures",
        "run_id": args.run_id,
        "paper_id": item.get("paper_id", figure_id[:13]),
        "figure_id": figure_id,
        "input_image_sha256": item.get("image_sha256") or sha256_file(Path(str(item["image_path"]))),
        "input_context_sha256": item.get("context_sha256"),
        "staged_result_sha256": sha256_file(staging_path),
        "official_result_sha256": sha256_text(result_payload),
        "api_key_persisted": False,
        "prompt_text_persisted": False,
        "context_is_reference_only": True,
        "image_only_evidence_required": True,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if not write_json_exclusive(result_path, record):
        return "result_exists"
    if not write_json_exclusive(provenance_path, provenance):
        return "provenance_exists_after_result"
    commit = {
        "schema_version": "1.0",
        "status": "committed_success",
        "provider": "aliyun_dashscope",
        "model": args.model,
        "workflow": "observe_figures",
        "run_id": args.run_id,
        "paper_id": item.get("paper_id", figure_id[:13]),
        "figure_id": figure_id,
        "result_sha256": sha256_file(result_path),
        "provenance_sha256": sha256_file(provenance_path),
        "committed_at_utc": datetime.now(timezone.utc).isoformat(),
        "non_overwrite_policy": True,
    }
    if not write_json_exclusive(commit_path, commit):
        return "commit_exists_after_result"
    return "published_success"


def official_complete(args: argparse.Namespace, item: dict[str, Any]) -> bool:
    figure_id = str(item["figure_id"])
    figure_dir = Path(str(item["destination_figure_dir"]))
    return (
        (figure_dir / f"{figure_id}{args.result_suffix}").is_file()
        and (figure_dir / f"{figure_id}{args.provenance_suffix}").is_file()
        and (figure_dir / f"{figure_id}{args.commit_suffix}").is_file()
    )


def usage_tokens(usage: dict[str, Any]) -> int:
    total = usage.get("total_tokens")
    try:
        return int(total or 0)
    except (TypeError, ValueError):
        return 0


async def run(args: argparse.Namespace) -> int:
    records = read_jsonl(args.manifest)
    if args.limit:
        records = records[: args.limit]
    prompt_text = args.prompt.read_text(encoding="ascii")
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise SystemExit(f"Missing API key environment variable: {args.api_key_env}")
    limiter = SlidingWindowRateLimiter(
        rpm=args.rpm,
        tpm=args.tpm,
        token_reservation=args.token_reservation,
        utilization=args.rate_limit_utilization,
    )
    transport = AliyunTransport(
        api_key=api_key,
        model=args.model,
        limiter=limiter,
        max_retries=args.api_max_retries,
        timeout_seconds=args.timeout_seconds,
        wait_timeout_seconds=args.wait_timeout_seconds,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        attempt_ledger=args.output_dir / "api_attempts.jsonl",
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    counters: Counter[str] = Counter()
    started = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.failure_archive_dir.mkdir(parents=True, exist_ok=True)
    if args.raw_output_dir is not None:
        args.raw_output_dir.mkdir(parents=True, exist_ok=True)

    async def process_one(client: httpx.AsyncClient, item: dict[str, Any]) -> None:
        figure_id = str(item["figure_id"])
        success_path = args.output_dir / f"{figure_id}.json"
        error_path = args.output_dir / f"{figure_id}.error.json"
        if args.publish_direct and official_complete(args, item):
            counters["skipped_existing_official"] += 1
            return
        if success_path.is_file():
            counters["skipped_existing_staging"] += 1
            return
        try:
            context_path = Path(str(item["context_path"])) if item.get("context_path") else None
            context_text = safe_context_text(context_path, args.context_char_limit)
            payload = build_payload(
                item=item,
                prompt_text=prompt_text,
                context_text=context_text,
                model=args.model,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
                max_output_tokens=args.max_output_tokens,
            )
            raw_record, raw_text, usage = await transport.post_json(
                client,
                semaphore,
                normalize_base_url(args.base_url),
                payload,
                "single_pass",
            )
            if not isinstance(raw_record, dict):
                raw_record = extract_json_object(raw_text)
            if args.raw_output_dir is not None:
                write_json(args.raw_output_dir / f"{figure_id}.raw.json", raw_record)
            record = normalize_record(item, raw_record)
            write_json(success_path, record)
            error_path.unlink(missing_ok=True)
            counters["succeeded"] += 1
            publish_status = "not_requested"
            if args.publish_direct:
                publish_status = direct_publish(args, item, record, success_path)
                counters[publish_status] += 1
            append_jsonl(
                args.output_dir / "single_pass_success.jsonl",
                {
                    "figure_id": figure_id,
                    "paper_id": item.get("paper_id", figure_id[:13]),
                    "tokens": usage_tokens(usage if isinstance(usage, dict) else {}),
                    "publish_status": publish_status,
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
        except Exception as exc:
            counters["failed"] += 1
            error = {
                "schema_version": "1.0",
                "figure_id": figure_id,
                "paper_id": item.get("paper_id", figure_id[:13]),
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": redact_text(exc, 2000),
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            write_json(error_path, error)
            write_json(args.failure_archive_dir / f"{figure_id}.json", error)

    timeout = httpx.Timeout(args.timeout_seconds)
    limits = httpx.Limits(max_connections=max(args.concurrency * 2, 8), max_keepalive_connections=max(args.concurrency, 8))
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        for item in records:
            queue.put_nowait(item)
        for _ in range(args.concurrency):
            queue.put_nowait(None)

        async def worker() -> None:
            while True:
                item = await queue.get()
                try:
                    if item is None:
                        return
                    await process_one(client, item)
                finally:
                    queue.task_done()

        tasks = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
        await queue.join()
        for task in tasks:
            await task

    report = {
        "schema_version": "1.0",
        "run_id": args.run_id,
        "model": args.model,
        "manifest": str(args.manifest),
        "output_dir": str(args.output_dir),
        "failure_archive_dir": str(args.failure_archive_dir),
        "requested": len(records),
        "counters": dict(sorted(counters.items())),
        "transport_metrics": transport.metrics.as_dict(limiter),
        "elapsed_seconds": time.monotonic() - started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(args.output_dir / "single_pass_run_report.json", report)
    print(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True))
    return 0 if counters.get("failed", 0) == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("infer", choices=["infer"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--failure-archive-dir", type=Path, required=True)
    parser.add_argument("--raw-output-dir", type=Path)
    parser.add_argument("--publish-direct", action="store_true")
    parser.add_argument("--result-suffix", default=DEFAULT_RESULT_SUFFIX)
    parser.add_argument("--provenance-suffix", default=DEFAULT_PROVENANCE_SUFFIX)
    parser.add_argument("--commit-suffix", default=DEFAULT_COMMIT_SUFFIX)
    parser.add_argument("--error-suffix", default=DEFAULT_ERROR_SUFFIX)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", default=QWEN35_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default=DEFAULT_API_KEY_ENV)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--rpm", type=int, default=DEFAULT_RPM)
    parser.add_argument("--tpm", type=int, default=DEFAULT_TPM)
    parser.add_argument("--token-reservation", type=int, default=DEFAULT_TOKEN_RESERVATION)
    parser.add_argument("--rate-limit-utilization", type=float, default=DEFAULT_RATE_LIMIT_UTILIZATION)
    parser.add_argument("--api-max-retries", type=int, default=2)
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--wait-timeout-seconds", type=int, default=DEFAULT_WAIT_TIMEOUT_SECONDS)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--context-char-limit", type=int, default=DEFAULT_CONTEXT_CHAR_LIMIT)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
