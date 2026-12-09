#!/usr/bin/env python3
"""Run batched DeepSeek reference mapping adjudication."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_RUN_ROOT = (
    PROJECT_ROOT / "runs/reference_mapping"
)
DEFAULT_PROMPT = (
    Path(__file__).resolve().parent / "prompts/match_references.md"
)
DEFAULT_MODEL = "deepseek-v4-flash"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--batches", type=Path)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--request-pool", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--limit-batches", type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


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


def normalize_result(batch: dict[str, Any], payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows_by_id = {row["reference_id"]: row for row in batch["references"]}
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("Response must contain a results array")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        reference_id = str(item.get("reference_id") or "").strip()
        row = rows_by_id.get(reference_id)
        if not row or reference_id in seen:
            continue
        seen.add(reference_id)
        candidate_ids = {str(candidate["paper_id"]) for candidate in row["candidates"]}
        mapped_paper_id = str(item.get("mapped_paper_id") or "").strip()
        decision = str(item.get("decision") or "").strip().lower()
        confidence = str(item.get("confidence") or "").strip().lower()
        reason = " ".join(str(item.get("reason") or "").split())
        issues: list[str] = []
        if decision not in {"mapped", "unmapped"}:
            issues.append("invalid_decision")
        if confidence not in {"high", "medium", "low"}:
            issues.append("invalid_confidence")
        if decision == "mapped" and mapped_paper_id not in candidate_ids:
            issues.append("mapped_id_not_in_candidates")
        if decision == "unmapped" and mapped_paper_id:
            issues.append("unmapped_has_mapped_id")
        if not reason:
            issues.append("missing_reason")
        normalized.append(
            {
                "batch_id": batch["batch_id"],
                "citing_paper_id": row["citing_paper_id"],
                "reference_id": reference_id,
                "reference_title": row["reference_title"],
                "retrieval_category": row.get("retrieval_category", ""),
                "best_score": row.get("best_score", row["candidates"][0]["score"]),
                "best_candidate_id": row["candidates"][0]["paper_id"],
                "decision": decision,
                "mapped_paper_id": mapped_paper_id,
                "confidence": confidence,
                "reason": reason,
                "issues": issues,
            }
        )
    for reference_id, row in rows_by_id.items():
        if reference_id in seen:
            continue
        normalized.append(
            {
                "batch_id": batch["batch_id"],
                "citing_paper_id": row["citing_paper_id"],
                "reference_id": reference_id,
                "reference_title": row["reference_title"],
                "retrieval_category": row.get("retrieval_category", ""),
                "best_score": row.get("best_score", row["candidates"][0]["score"]),
                "best_candidate_id": row["candidates"][0]["paper_id"],
                "decision": "error",
                "mapped_paper_id": "",
                "confidence": "",
                "reason": "The batch response omitted this reference_id.",
                "issues": ["missing_result_for_reference"],
            }
        )
    return normalized


def load_completed_batch_ids(raw_output: Path) -> set[str]:
    if not raw_output.is_file():
        return set()
    completed: set[str] = set()
    with raw_output.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            batch_id = str(row.get("batch_id") or "").strip()
            if batch_id:
                if row.get("error"):
                    completed.discard(batch_id)
                else:
                    completed.add(batch_id)
    return completed


async def run_batch(
    client: Any,
    semaphore: asyncio.Semaphore,
    args: argparse.Namespace,
    prompt: str,
    batch: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    user_payload = json.dumps(batch, ensure_ascii=False, indent=2, sort_keys=True)
    raw_text = ""
    last_error = ""
    for attempt in range(1, args.max_retries + 1):
        try:
            async with semaphore:
                response = await client.chat.completions.create(
                    model=args.model,
                    messages=[
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": user_payload},
                    ],
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
            raw_text = response.choices[0].message.content or ""
            payload = extract_json_object(raw_text)
            results = normalize_result(batch, payload)
            if any(row["decision"] == "error" for row in results):
                raise ValueError("Incomplete reference decisions")
            raw = {
                "batch_id": batch["batch_id"],
                "attempt": attempt,
                "raw_response": raw_text,
                "error": "",
            }
            return results, raw
        except Exception as exc:  # noqa: BLE001
            last_error = repr(exc)
            await asyncio.sleep(min(2 * attempt, 10))
    results = []
    for row in batch["references"]:
        results.append(
            {
                "batch_id": batch["batch_id"],
                "citing_paper_id": row["citing_paper_id"],
                "reference_id": row["reference_id"],
                "reference_title": row["reference_title"],
                "retrieval_category": row.get("retrieval_category", ""),
                "best_score": row.get("best_score", row["candidates"][0]["score"]),
                "best_candidate_id": row["candidates"][0]["paper_id"],
                "decision": "error",
                "mapped_paper_id": "",
                "confidence": "",
                "reason": last_error,
                "issues": ["batch_request_failed"],
            }
        )
    raw = {
        "batch_id": batch["batch_id"],
        "attempt": args.max_retries,
        "raw_response": raw_text,
        "error": last_error,
    }
    return results, raw


async def async_main(args: argparse.Namespace) -> int:
    from openai import AsyncOpenAI

    api_key = (os.environ.get(args.api_key_env) or "").strip().lstrip("\ufeff")
    if not api_key:
        raise SystemExit(f"Environment variable {args.api_key_env} is not set")
    run_root = args.run_root.resolve()
    batches_path = args.batches or (run_root / "deepseek_batches.jsonl")
    output = args.output or (run_root / "deepseek_mapping_results.jsonl")
    raw_output = args.raw_output or (run_root / "deepseek_raw_responses.jsonl")
    prompt = args.prompt.read_text(encoding="utf-8-sig").strip()
    completed = set() if args.force else load_completed_batch_ids(raw_output)
    batches: list[dict[str, Any]] = []
    with batches_path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            batch = json.loads(line)
            if batch["batch_id"] in completed:
                continue
            batches.append(batch)
            if args.limit_batches and len(batches) >= args.limit_batches:
                break
    output.parent.mkdir(parents=True, exist_ok=True)
    raw_output.parent.mkdir(parents=True, exist_ok=True)
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=args.timeout,
        max_retries=0,
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    started = time.time()
    done_batches = done_rows = mapped = unmapped = errors = issue_rows = 0
    with output.open("a", encoding="utf-8") as output_handle, raw_output.open(
        "a", encoding="utf-8"
    ) as raw_handle:
        for pool_start in range(0, len(batches), args.request_pool):
            pool = batches[pool_start : pool_start + args.request_pool]
            tasks = [run_batch(client, semaphore, args, prompt, batch) for batch in pool]
            for future in asyncio.as_completed(tasks):
                results, raw = await future
                raw_handle.write(json.dumps(raw, ensure_ascii=False, sort_keys=True) + "\n")
                for result in results:
                    output_handle.write(
                        json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                    done_rows += 1
                    mapped += result["decision"] == "mapped"
                    unmapped += result["decision"] == "unmapped"
                    errors += result["decision"] == "error"
                    issue_rows += bool(result["issues"])
                done_batches += 1
                if done_batches == 1 or done_batches % args.progress_every == 0:
                    output_handle.flush()
                    raw_handle.flush()
                    print(
                        json.dumps(
                            {
                                "event": "progress",
                                "done_batches_this_run": done_batches,
                                "remaining_batches_this_run": len(batches) - done_batches,
                                "done_rows_this_run": done_rows,
                                "mapped": mapped,
                                "unmapped": unmapped,
                                "errors": errors,
                                "issue_rows": issue_rows,
                                "elapsed_seconds": round(time.time() - started, 1),
                            },
                            ensure_ascii=True,
                            sort_keys=True,
                        ),
                        flush=True,
                    )
    summary = {
        "created_unix_time": time.time(),
        "batches": str(batches_path),
        "output": str(output),
        "raw_output": str(raw_output),
        "skipped_completed_batches_before_run": len(completed),
        "processed_batches_this_run": done_batches,
        "processed_rows_this_run": done_rows,
        "mapped_this_run": mapped,
        "unmapped_this_run": unmapped,
        "errors_this_run": errors,
        "issue_rows_this_run": issue_rows,
        "elapsed_seconds": round(time.time() - started, 1),
    }
    (run_root / "deepseek_batch_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True), flush=True)
    return 2 if errors else 0


def main() -> int:
    return asyncio.run(async_main(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
