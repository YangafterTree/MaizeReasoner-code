#!/usr/bin/env python3
"""Run resumable DeepSeek triple extraction across the full database."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import shutil
import time
import uuid
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from triple_format import (
    DEFAULT_MODEL,
    NON_ENGLISH_RE,
    call_deepseek_curl,
    extract_json_object,
    load_entities,
    validate_and_sanitize,
    write_json,
    write_text,
    utc_now,
)


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_DATABASE_ROOT = (
    PROJECT_ROOT / "paper_database"
)
DEFAULT_PROMPT = (
    Path(__file__).resolve().parent / "prompts/extract_relations.md"
)
DEFAULT_RUN_ROOT = PROJECT_ROOT / "runs/relation_extraction"
PAPER_RE = re.compile(r"^A\d{12}$")
PASSAGE_RE = re.compile(r"^(A\d{12})K\d{4}$")
REQUIRED_ENTITY_FILES = {
    "primary_name.txt",
    "aliases.txt",
    "biological_definition.txt",
    "content_type.txt",
    "special_type.txt",
}
TRIPLE_FILES = {
    "active_entity_id.txt",
    "active_entity_name.txt",
    "relation.txt",
    "passive_entity_id.txt",
    "passive_entity_name.txt",
    "polarity.txt",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, default=DEFAULT_DATABASE_ROOT)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--job-manifest", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--request-pool", type=int, default=8)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--limit-passages", type=int)
    parser.add_argument("--transport", choices=("curl", "sdk"), default="curl")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--trust-job-manifest", action="store_true")
    return parser.parse_args()


def read_optional_text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8-sig").strip()


def output_is_complete(point_dir: Path) -> bool:
    triples = point_dir / "triples"
    excluded = point_dir / "excluded_entities.json"
    if not triples.is_dir() or not excluded.is_file():
        return False
    status_path = work_root_for(point_dir) / "status" / f"{point_dir.name}.json"
    try:
        exclusions = json.loads(excluded.read_text(encoding="utf-8-sig"))
        if not isinstance(exclusions, list):
            return False
        records = list(triples.iterdir())
        if any(not t.is_dir() or not all((t / f).is_file() for f in TRIPLE_FILES) for t in records):
            return False
        if not status_path.exists():
            return bool(records)  # Older nonempty outputs may predate status records.
        status = json.loads(status_path.read_text(encoding="utf-8-sig"))
        if (not isinstance(status, dict) or status.get("error")
                or status.get("status") not in {"success", "salvaged"}
                or status.get("passage_id") != point_dir.name
                or status.get("triple_count") != len(records)
                or status.get("excluded_entity_count") != len(exclusions)):
            return False
        if status.get("salvage_strategy") == "empty_prediction_without_candidate_entities":
            return (point_dir / "entities/no_entities_reason.txt").is_file() and not any(
                d.is_dir() for d in (point_dir / "entities").iterdir())
        return status["status"] == "success" or bool(records)
    except (OSError, ValueError):
        return False


def entity_output_is_complete(point_dir: Path) -> bool:
    entities_root = point_dir / "entities"
    if not entities_root.is_dir():
        return False
    if (entities_root / "no_entities_reason.txt").is_file():
        return True
    return any(path.is_dir() for path in entities_root.iterdir())


def request_payload(point_dir: Path, entities: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "passage_id": point_dir.name,
        "unified_passage_point": read_optional_text(point_dir / "unified_passage_point.txt"),
        "passage_point_references": read_optional_text(point_dir / "passage_point_references.txt"),
        "pathway_assignment": read_optional_text(point_dir / "pathway_assignment.txt"),
        "entities": list(entities.values()),
    }


def write_prediction_atomic(
    point_dir: Path,
    passage_id: str,
    triples: list[dict[str, str]],
    exclusions: list[dict[str, str]],
) -> None:
    point_dir.mkdir(parents=True, exist_ok=True)
    temporary = point_dir / f".triples.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    temporary.mkdir()
    try:
        for index, triple in enumerate(triples, start=1):
            triple_dir = temporary / f"{passage_id}T{index:04d}"
            triple_dir.mkdir()
            for filename, key in (
                ("active_entity_id.txt", "active_entity_id"),
                ("active_entity_name.txt", "active_entity_name"),
                ("relation.txt", "relation"),
                ("passive_entity_id.txt", "passive_entity_id"),
                ("passive_entity_name.txt", "passive_entity_name"),
                ("polarity.txt", "polarity"),
            ):
                write_text(triple_dir / filename, triple[key])
        triples_root = point_dir / "triples"
        if triples_root.exists():
            shutil.rmtree(triples_root)
        temporary.replace(triples_root)
        write_json(point_dir / "excluded_entities.json", exclusions)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def point_dir_for(database_root: Path, paper_id: str, passage_id: str) -> Path:
    return database_root / "papers" / paper_id / "passage_points" / passage_id


def work_root_for(point_dir: Path) -> Path:
    return point_dir.parent / ".relation_extraction"


def load_job_manifest(path: Path) -> list[tuple[str, str]]:
    jobs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            paper_id = str(row.get("paper_id") or "")
            passage_id = str(row.get("passage_id") or "")
            match = PASSAGE_RE.fullmatch(passage_id)
            if (
                not PAPER_RE.fullmatch(paper_id)
                or not match
                or match.group(1) != paper_id
            ):
                raise ValueError(f"Invalid job manifest row at line {line_number}")
            key = (paper_id, passage_id)
            if key in seen:
                raise ValueError(f"Duplicate job manifest row at line {line_number}")
            seen.add(key)
            jobs.append(key)
    if not jobs:
        raise ValueError("Job manifest contains no passage jobs")
    return jobs


def iter_database_jobs(database_root: Path) -> Any:
    papers_root = database_root / "papers"
    if not papers_root.is_dir():
        raise FileNotFoundError(papers_root)
    for paper_dir in sorted(path for path in papers_root.iterdir() if path.is_dir()):
        if not PAPER_RE.fullmatch(paper_dir.name):
            continue
        point_root = paper_dir / "passage_points"
        if not point_root.is_dir():
            continue
        for point_dir in sorted(path for path in point_root.iterdir() if path.is_dir()):
            match = PASSAGE_RE.fullmatch(point_dir.name)
            if match and match.group(1) == paper_dir.name:
                yield paper_dir.name, point_dir.name


def collect_jobs(args: argparse.Namespace) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    if args.job_manifest:
        manifest_jobs = load_job_manifest(args.job_manifest)
        if args.trust_job_manifest:
            if args.limit_passages is not None:
                if args.limit_passages <= 0:
                    raise SystemExit("Passage limit must be positive")
                manifest_jobs = manifest_jobs[: args.limit_passages]
            audit = {
                "requested_passage_count": len(manifest_jobs),
                "scheduled_passage_count": len(manifest_jobs),
                "paper_count": len({paper_id for paper_id, _ in manifest_jobs}),
                "scheduled_paper_count": len({paper_id for paper_id, _ in manifest_jobs}),
                "scan_truncated_by_limit": args.limit_passages is not None,
                "counts": {"trusted_manifest_jobs": len(manifest_jobs)},
                "examples": {
                    "missing_passage_point": [],
                    "missing_text": [],
                    "missing_entities": [],
                    "complete_triples": [],
                },
            }
            return manifest_jobs, audit
        requested_iter = iter(manifest_jobs)
    else:
        requested_iter = iter_database_jobs(args.database_root)

    jobs: list[tuple[str, str]] = []
    counts: Counter[str] = Counter()
    requested_papers: set[str] = set()
    scheduled_papers: set[str] = set()
    requested_count = 0
    scan_truncated_by_limit = False
    examples: dict[str, list[str]] = {
        "missing_passage_point": [],
        "missing_text": [],
        "missing_entities": [],
        "complete_triples": [],
    }
    for paper_id, passage_id in requested_iter:
        requested_count += 1
        requested_papers.add(paper_id)
        point_dir = point_dir_for(args.database_root, paper_id, passage_id)
        if not point_dir.is_dir():
            counts["missing_passage_point"] += 1
            if len(examples["missing_passage_point"]) < 10:
                examples["missing_passage_point"].append(str(point_dir))
            continue
        if not (point_dir / "unified_passage_point.txt").is_file() or not (
            point_dir / "passage_point_references.txt"
        ).is_file():
            counts["missing_text"] += 1
            if len(examples["missing_text"]) < 10:
                examples["missing_text"].append(str(point_dir))
            continue
        if not entity_output_is_complete(point_dir):
            counts["missing_entities"] += 1
            if len(examples["missing_entities"]) < 10:
                examples["missing_entities"].append(str(point_dir))
            continue
        if not args.force and output_is_complete(point_dir):
            counts["complete_triples"] += 1
            if len(examples["complete_triples"]) < 10:
                examples["complete_triples"].append(str(point_dir))
            continue
        counts["eligible"] += 1
        jobs.append((paper_id, passage_id))
        scheduled_papers.add(paper_id)
        if args.limit_passages is not None and len(jobs) >= args.limit_passages:
            scan_truncated_by_limit = True
            break

    if args.limit_passages is not None:
        if args.limit_passages <= 0:
            raise SystemExit("Passage limit must be positive")

    audit = {
        "requested_passage_count": requested_count,
        "scheduled_passage_count": len(jobs),
        "paper_count": len(requested_papers),
        "scheduled_paper_count": len(scheduled_papers),
        "scan_truncated_by_limit": scan_truncated_by_limit,
        "counts": dict(counts),
        "examples": examples,
    }
    return jobs, audit


def progress_payload(
    *,
    counts: Counter[str],
    completed: int,
    total: int,
    started: float,
    next_job_index: int,
) -> dict[str, Any]:
    elapsed = time.monotonic() - started
    terminal = counts["success"] + counts["salvaged"] + counts["cached"]
    return {
        "event": "progress",
        "completed": completed,
        "scheduled": next_job_index,
        "total": total,
        "counts": dict(counts),
        "terminal_failure_count": counts["failed"],
        "terminal_failure_rate": counts["failed"] / max(1, completed),
        "completed_per_second": completed / elapsed if elapsed else 0.0,
        "successful_or_salvaged": terminal,
        "elapsed_seconds": round(elapsed, 1),
        "updated_at_utc": utc_now(),
    }


async def run_job(
    *,
    client: Any,
    semaphore: asyncio.Semaphore,
    args: argparse.Namespace,
    prompt: str,
    prompt_sha256: str,
    paper_id: str,
    passage_id: str,
) -> dict[str, Any]:
    point_dir = point_dir_for(args.database_root, paper_id, passage_id)
    work_root = work_root_for(point_dir)
    status_path = work_root / "status" / f"{passage_id}.json"
    if not args.force and output_is_complete(point_dir):
        return {"status": "cached", "paper_id": paper_id, "passage_id": passage_id}
    await asyncio.to_thread(write_json, status_path, {"status": "running", "passage_id": passage_id})
    if not entity_output_is_complete(point_dir):
        status = {"status": "failed", "paper_id": paper_id, "passage_id": passage_id,
                  "attempts": 0, "error": "Missing entity extraction output"}
        await asyncio.to_thread(write_json, status_path, status)
        return status
    raw_root = work_root / "raw_responses" / passage_id
    last_error = ""
    entities: dict[str, dict[str, Any]] = {}
    for attempt in range(1, args.max_retries + 1):
        started = time.monotonic()
        try:
            async with semaphore:
                entities = await asyncio.to_thread(load_entities, point_dir)
                if not entities:
                    await asyncio.to_thread(
                        write_prediction_atomic, point_dir, passage_id, [], []
                    )
                    status = {
                        "status": "salvaged",
                        "paper_id": paper_id,
                        "passage_id": passage_id,
                        "attempts": 0,
                        "triple_count": 0,
                        "excluded_entity_count": 0,
                        "sanitization_issues": ["no candidate entities were available"],
                        "salvage_strategy": "empty_prediction_without_candidate_entities",
                        "prompt_sha256": prompt_sha256,
                        "completed_at_utc": utc_now(),
                    }
                    await asyncio.to_thread(write_json, status_path, status)
                    return status
                input_payload = await asyncio.to_thread(request_payload, point_dir, entities)
                request_text = prompt.rstrip() + "\n\nINPUT_JSON:\n" + json.dumps(
                    input_payload, ensure_ascii=False, separators=(",", ":")
                )
                if args.transport == "curl":
                    curl_args = SimpleNamespace(**vars(args), output_root=work_root)
                    response_record = await asyncio.to_thread(
                        call_deepseek_curl,
                        args=curl_args,
                        api_key=args._api_key,
                        request_text=request_text,
                        paper_id=paper_id,
                        passage_id=passage_id,
                        attempt=attempt,
                    )
                else:
                    response = await client.chat.completions.create(
                        model=args.model,
                        messages=[
                            {
                                "role": "system",
                                "content": "Extract maize biology triples and return only one strict JSON object in English.",
                            },
                            {"role": "user", "content": request_text},
                        ],
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        response_format={"type": "json_object"},
                        extra_body={
                            "thinking": {"type": "disabled"},

                        },
                    )
                    response_record = {
                        "transport": "sdk",
                        "response_id": response.id,
                        "finish_reason": response.choices[0].finish_reason,
                        "usage": response.usage.model_dump() if response.usage else None,
                        "content": response.choices[0].message.content or "",
                        "elapsed_seconds": time.monotonic() - started,
                    }
            if response_record["finish_reason"] == "length":
                raise ValueError("Truncated relation extraction response")
            content = response_record["content"]
            raw_record = {
                "paper_id": paper_id,
                "passage_id": passage_id,
                "attempt": attempt,
                "received_at_utc": utc_now(),
                "elapsed_seconds": response_record["elapsed_seconds"],
                "model": args.model,
                "prompt_sha256": prompt_sha256,
                "transport": response_record["transport"],
                "response_id": response_record["response_id"],
                "finish_reason": response_record["finish_reason"],
                "usage": response_record["usage"],
                "content": content,
            }
            await asyncio.to_thread(
                write_json, raw_root / f"attempt_{attempt:02d}.json", raw_record
            )
            parsed = extract_json_object(content)
            triples, exclusions, issues = validate_and_sanitize(parsed, entities)
            retryable = [
                issue
                for issue in issues
                if "must be an array" in issue or "Response root" in issue
            ]
            if retryable or (issues and not triples):
                raise ValueError("; ".join(issues))
            await asyncio.to_thread(
                write_prediction_atomic, point_dir, passage_id, triples, exclusions
            )
            status = {
                "status": "salvaged" if issues else "success",
                "paper_id": paper_id,
                "passage_id": passage_id,
                "attempts": attempt,
                "triple_count": len(triples),
                "excluded_entity_count": len(exclusions),
                "sanitization_issues": issues,
                "salvage_strategy": "valid_partial_after_sanitization" if issues else "",
                "prompt_sha256": prompt_sha256,
                "completed_at_utc": utc_now(),
            }
            await asyncio.to_thread(write_json, status_path, status)
            return status
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            await asyncio.to_thread(
                write_json,
                raw_root / f"attempt_{attempt:02d}_error.json",
                {
                    "paper_id": paper_id,
                    "passage_id": passage_id,
                    "attempt": attempt,
                    "failed_at_utc": utc_now(),
                    "elapsed_seconds": time.monotonic() - started,
                    "prompt_sha256": prompt_sha256,
                    "error": last_error,
                },
            )
            if attempt < args.max_retries:
                await asyncio.sleep(min(20.0, 1.5 * (2 ** (attempt - 1)) + random.random()))

    status = {
        "status": "failed", "paper_id": paper_id, "passage_id": passage_id,
        "attempts": args.max_retries, "error": last_error, "prompt_sha256": prompt_sha256,
        "completed_at_utc": utc_now(),
    }
    await asyncio.to_thread(write_json, status_path, status)
    return status


async def async_main(args: argparse.Namespace) -> int:
    if args.concurrency <= 0 or args.request_pool < args.concurrency:
        raise SystemExit("Request pool must be at least as large as concurrency")
    if args.max_retries <= 0 or args.timeout <= 0:
        raise SystemExit("Retry and timeout values must be positive")
    prompt = args.prompt.read_text(encoding="utf-8-sig")
    if NON_ENGLISH_RE.search(prompt):
        raise SystemExit("Prompt contains non-English text")
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    args.run_root.mkdir(parents=True, exist_ok=True)
    jobs, preflight = collect_jobs(args)
    config = {
        "started_at_utc": utc_now(),
        "database_root": str(args.database_root.resolve()),
        "job_manifest": str(args.job_manifest.resolve()) if args.job_manifest else None,
        "prompt": str(args.prompt.resolve()),
        "prompt_sha256": prompt_sha256,
        "model": args.model,
        "paper_count": preflight["scheduled_paper_count"],
        "passage_count": len(jobs),
        "preflight": preflight,
        "concurrency": args.concurrency,
        "request_pool": args.request_pool,
        "max_retries": args.max_retries,
        "timeout": args.timeout,
        "max_tokens": args.max_tokens,
        "transport": args.transport,
        "api_url": args.api_url,

        "trust_job_manifest": args.trust_job_manifest,
        "work_cache_layout": "papers/<paper_id>/passage_points/.relation_extraction",
        "output_layout": "papers/<paper_id>/passage_points/<passage_id>/triples/<passage_id>T0001",
    }
    write_json(args.run_root / "run_config.json", config)
    write_json(args.run_root / "preflight.json", preflight)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_complete", **config}, sort_keys=True))
        return 0

    api_key = (os.environ.get(args.api_key_env) or "").strip().lstrip("\ufeff")
    if jobs and not api_key:
        error = f"Environment variable {args.api_key_env} is not set"
        summary = {"status": "failed", "error": error, "scheduled": len(jobs)}
        write_json(args.run_root / "run_summary.json", summary)
        write_json(args.run_root / "progress.json", summary)
        raise SystemExit(error)
    args._api_key = api_key
    client = None
    if jobs and args.transport == "sdk":
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=api_key,
            base_url=args.api_url.rstrip("/").removesuffix("/chat/completions"),
            timeout=args.timeout,
            max_retries=0,
        )

    semaphore = asyncio.Semaphore(args.concurrency)
    started = time.monotonic()
    counts: Counter[str] = Counter()
    pending: set[asyncio.Task[dict[str, Any]]] = set()
    next_job_index = 0
    completed = 0

    def schedule_one(index: int) -> asyncio.Task[dict[str, Any]]:
        paper_id, passage_id = jobs[index]
        return asyncio.create_task(
            run_job(
                client=client,
                semaphore=semaphore,
                args=args,
                prompt=prompt,
                prompt_sha256=prompt_sha256,
                paper_id=paper_id,
                passage_id=passage_id,
            )
        )

    while next_job_index < len(jobs) and len(pending) < args.request_pool:
        pending.add(schedule_one(next_job_index))
        next_job_index += 1

    try:
        while pending:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                result = await task
                counts[str(result["status"])] += 1
                completed += 1
            while next_job_index < len(jobs) and len(pending) < args.request_pool:
                pending.add(schedule_one(next_job_index))
                next_job_index += 1
            if completed % args.progress_every < len(done) or completed == len(jobs):
                progress = progress_payload(
                    counts=counts,
                    completed=completed,
                    total=len(jobs),
                    started=started,
                    next_job_index=next_job_index,
                )
                write_json(args.run_root / "progress.json", progress)
                print(json.dumps(progress, sort_keys=True), flush=True)
    finally:
        if client is not None:
            await client.close()

    missing = sum(preflight["counts"].get(key, 0) for key in ("missing_entities", "missing_text", "missing_passage_point"))
    failed = bool(missing or counts["failed"])
    summary = {
        **progress_payload(
            counts=counts,
            completed=completed,
            total=len(jobs),
            started=started,
            next_job_index=next_job_index,
        ),
        "status": "failed" if failed else "complete",
        "missing_inputs": missing,
        "completed_at_utc": utc_now(),
        "prompt_sha256": prompt_sha256,
    }
    write_json(args.run_root / "run_summary.json", summary)
    write_json(args.run_root / "progress.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 2 if failed else 0


def main() -> int:
    return asyncio.run(async_main(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
