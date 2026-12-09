#!/usr/bin/env python3
"""Run resumable DeepSeek entity extraction across the full database."""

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
from typing import Any

from entity_format import (
    DEFAULT_MODEL,
    NON_ENGLISH_RE,
    extract_json_object,
    output_is_complete,
    read_text,
    utc_now,
    validate_and_sanitize,
    write_json,
)


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_DATABASE_ROOT = (
    PROJECT_ROOT / "paper_database"
)
DEFAULT_PROMPT = (
    Path(__file__).resolve().parent / "prompts/extract_entities.md"
)
DEFAULT_RUN_ROOT = (
    PROJECT_ROOT / "runs/entity_extraction"
)
PAPER_RE = re.compile(r"^A\d{12}$")
PASSAGE_RE = re.compile(r"^(A\d{12})K\d{4}$")
REQUIRED_ENTITY_FILES = {
    "primary_name.txt",
    "aliases.txt",
    "biological_definition.txt",
    "content_type.txt",
    "special_type.txt",
    "library_mapping.txt",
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
    parser.add_argument("--max-tokens", type=int, default=12288)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--failure-threshold", type=float, default=0.05)
    parser.add_argument("--failure-threshold-min-completed", type=int, default=100)
    parser.add_argument("--limit-passages", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def write_text_file(path: Path, value: str) -> None:
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def write_entities_atomic(
    point_dir: Path,
    passage_id: str,
    entities: list[dict[str, Any]],
) -> None:
    entities_root = point_dir / "entities"
    temporary = point_dir / f".entities.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    temporary.mkdir()
    try:
        if not entities:
            write_text_file(
                temporary / "no_entities_reason.txt",
                "No entity noun phrase was identified in this passage point.",
            )
        else:
            for index, entity in enumerate(entities, start=1):
                entity_dir = temporary / f"{passage_id}E{index:04d}"
                entity_dir.mkdir()
                values = {
                    "primary_name.txt": entity["primary_name"],
                    "aliases.txt": "\n".join(entity["aliases"]),
                    "biological_definition.txt": entity["biological_definition"],
                    "content_type.txt": entity["content_type"],
                    "special_type.txt": entity["special_type"],
                    "library_mapping.txt": "no",
                }
                for filename, value in values.items():
                    write_text_file(entity_dir / filename, str(value))
        if entities_root.exists():
            shutil.rmtree(entities_root)
        temporary.replace(entities_root)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
        raise


def validate_existing_output(point_dir: Path, passage_id: str) -> bool:
    if not output_is_complete(point_dir):
        return False
    entities_root = point_dir / "entities"
    reason = entities_root / "no_entities_reason.txt"
    if reason.is_file():
        return bool(reason.read_text(encoding="utf-8-sig").strip())
    entity_dirs = sorted(path for path in entities_root.iterdir() if path.is_dir())
    if not entity_dirs:
        return False
    for index, entity_dir in enumerate(entity_dirs, start=1):
        if entity_dir.name != f"{passage_id}E{index:04d}":
            return False
        files = {path.name for path in entity_dir.iterdir() if path.is_file()}
        if not REQUIRED_ENTITY_FILES.issubset(files):
            return False
        for filename in REQUIRED_ENTITY_FILES - {"aliases.txt"}:
            if not (entity_dir / filename).read_text(encoding="utf-8-sig").strip():
                return False
    return True


def collect_jobs(database_root: Path) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    papers_root = database_root / "papers"
    if not papers_root.is_dir():
        raise FileNotFoundError(papers_root)
    jobs: list[tuple[str, str]] = []
    invalid_point_names: list[str] = []
    missing_inputs: list[str] = []
    empty_inputs: list[str] = []
    paper_count = 0
    existing_entities = 0
    for paper_dir in sorted(path for path in papers_root.iterdir() if path.is_dir()):
        if not PAPER_RE.fullmatch(paper_dir.name):
            continue
        paper_count += 1
        point_root = paper_dir / "passage_points"
        if not point_root.is_dir():
            missing_inputs.append(str(point_root))
            continue
        for point_dir in sorted(path for path in point_root.iterdir() if path.is_dir()):
            match = PASSAGE_RE.fullmatch(point_dir.name)
            if not match or match.group(1) != paper_dir.name:
                if len(invalid_point_names) < 100:
                    invalid_point_names.append(str(point_dir))
                continue
            unified = point_dir / "unified_passage_point.txt"
            references = point_dir / "passage_point_references.txt"
            missing = [path for path in (unified, references) if not path.is_file()]
            if missing:
                if len(missing_inputs) < 100:
                    missing_inputs.extend(str(path) for path in missing)
                continue
            empty = [path for path in (unified, references) if path.stat().st_size == 0]
            if empty:
                if len(empty_inputs) < 100:
                    empty_inputs.extend(str(path) for path in empty)
                continue
            if (point_dir / "entities").is_dir():
                existing_entities += 1
            jobs.append((paper_dir.name, point_dir.name))
    audit = {
        "paper_count": paper_count,
        "passage_count": len(jobs),
        "existing_entities_count": existing_entities,
        "invalid_point_names_count": len(invalid_point_names),
        "invalid_point_name_examples": invalid_point_names[:10],
        "missing_input_examples": missing_inputs[:10],
        "empty_input_examples": empty_inputs[:10],
        "missing_input_count_capped": len(missing_inputs),
        "empty_input_count_capped": len(empty_inputs),
    }
    if missing_inputs or empty_inputs:
        raise RuntimeError(json.dumps(audit, ensure_ascii=True, sort_keys=True))
    return jobs, audit


def load_job_manifest(path: Path) -> tuple[list[tuple[str, str]], dict[str, Any]]:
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
    manifest_paper_count = len({paper_id for paper_id, _ in jobs})
    audit = {
        "paper_count": manifest_paper_count,
        "eligible_paper_count": manifest_paper_count,
        "passage_count": len(jobs),
        "existing_entities_count": None,
        "invalid_point_names_count": None,
        "invalid_point_name_examples": [],
        "missing_input_examples": [],
        "empty_input_examples": [],
        "manifest": str(path.resolve()),
    }
    summary_path = path.with_suffix(".summary.json")
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
        counts = summary.get("counts", {})
        if int(counts.get("passage_count", -1)) != len(jobs):
            raise ValueError("Job manifest summary passage count does not match")
        audit.update(
            {
                "database_paper_count": int(counts.get("paper_count", 0)),
                "eligible_paper_count": manifest_paper_count,
                "zero_passage_paper_count": int(
                    counts.get("zero_passage_paper_count", 0)
                ),
                "unresolved_zero_passage_paper_count": int(
                    counts.get("unresolved_zero_passage_paper_count", 0)
                ),
                "manifest_summary": str(summary_path.resolve()),
            }
        )
        if audit["unresolved_zero_passage_paper_count"]:
            raise ValueError("Manifest contains unresolved zero-passage papers")
    return jobs, audit


def point_paths(
    database_root: Path,
    paper_id: str,
    passage_id: str,
) -> tuple[Path, Path, Path]:
    point_root = database_root / "papers" / paper_id / "passage_points"
    point_dir = point_root / passage_id
    work_root = point_root / ".entity_extraction"
    status_path = work_root / "status" / f"{passage_id}.json"
    raw_root = work_root / "raw_responses" / passage_id
    return point_dir, status_path, raw_root


def request_payload(point_dir: Path) -> dict[str, str]:
    return {
        "passage_id": point_dir.name,
        "unified_passage_point": read_text(point_dir / "unified_passage_point.txt"),
        "passage_point_references": read_text(point_dir / "passage_point_references.txt"),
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
    point_dir, status_path, raw_root = point_paths(
        args.database_root, paper_id, passage_id
    )
    if not args.force and status_path.is_file() and validate_existing_output(
        point_dir, passage_id
    ):
        status = json.loads(status_path.read_text(encoding="utf-8-sig"))
        if (
            status.get("status") in {"success", "salvaged"}
            and status.get("prompt_sha256") == prompt_sha256
        ):
            return {
                "status": "cached",
                "paper_id": paper_id,
                "passage_id": passage_id,
            }

    request_text: str | None = None
    last_error = ""
    for attempt in range(1, args.max_retries + 1):
        started = time.monotonic()
        try:
            async with semaphore:
                if request_text is None:
                    payload = await asyncio.to_thread(request_payload, point_dir)
                    request_text = prompt.rstrip() + "\n\nINPUT_JSON:\n" + json.dumps(
                        payload, ensure_ascii=False, separators=(",", ":")
                    )
                response = await client.chat.completions.create(
                    model=args.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "Extract biological entities and return only one strict JSON object in English.",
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
            content = response.choices[0].message.content or ""
            raw_record = {
                "paper_id": paper_id,
                "passage_id": passage_id,
                "attempt": attempt,
                "received_at_utc": utc_now(),
                "elapsed_seconds": time.monotonic() - started,
                "model": args.model,
                "prompt_sha256": prompt_sha256,
                "response_id": response.id,
                "finish_reason": response.choices[0].finish_reason,
                "usage": response.usage.model_dump() if response.usage else None,
                "content": content,
            }
            await asyncio.to_thread(
                write_json, raw_root / f"attempt_{attempt:02d}.json", raw_record
            )
            parsed = extract_json_object(content)
            entities, issues = validate_and_sanitize(parsed)
            raw_entities = parsed.get("entities")
            retryable_issues = [
                issue
                for issue in issues
                if issue.startswith("entity ")
                or issue.startswith("entities ")
                or "failed structural" in issue
            ]
            unusable = not isinstance(raw_entities, list) or (
                bool(raw_entities) and not entities
            )
            if retryable_issues and (attempt < args.max_retries or unusable):
                raise ValueError("; ".join(retryable_issues))
            await asyncio.to_thread(
                write_entities_atomic, point_dir, passage_id, entities
            )
            status = {
                "status": "salvaged" if retryable_issues else "success",
                "paper_id": paper_id,
                "passage_id": passage_id,
                "attempts": attempt,
                "entity_count": len(entities),
                "sanitization_issues": issues,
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
                await asyncio.sleep(
                    min(20.0, 1.5 * (2 ** (attempt - 1)) + random.random())
                )
    status = {
        "status": "failed",
        "paper_id": paper_id,
        "passage_id": passage_id,
        "attempts": args.max_retries,
        "error": last_error,
        "prompt_sha256": prompt_sha256,
        "completed_at_utc": utc_now(),
    }
    await asyncio.to_thread(write_json, status_path, status)
    return status


def progress_payload(
    *,
    counts: Counter[str],
    completed: int,
    total: int,
    started: float,
    next_job_index: int,
) -> dict[str, Any]:
    terminal = counts["success"] + counts["salvaged"] + counts["failed"]
    failed_rate = counts["failed"] / terminal if terminal else 0.0
    elapsed = time.monotonic() - started
    processed_rate = completed / elapsed if elapsed else 0.0
    return {
        "event": "progress",
        "completed": completed,
        "scheduled": next_job_index,
        "total": total,
        "counts": dict(counts),
        "terminal_failure_rate": failed_rate,
        "elapsed_seconds": round(elapsed, 1),
        "completed_per_second": processed_rate,
        "updated_at_utc": utc_now(),
    }


async def async_main(args: argparse.Namespace) -> int:
    import httpx
    from openai import AsyncOpenAI

    if args.concurrency <= 0 or args.request_pool < args.concurrency:
        raise SystemExit("Request pool must be at least as large as concurrency")
    if args.max_retries <= 0 or args.timeout <= 0:
        raise SystemExit("Retry and timeout values must be positive")
    if not 0.0 < args.failure_threshold < 1.0:
        raise SystemExit("Failure threshold must be between zero and one")
    prompt = args.prompt.read_text(encoding="utf-8-sig")
    if NON_ENGLISH_RE.search(prompt):
        raise SystemExit("Prompt contains non-English text")
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    args.run_root.mkdir(parents=True, exist_ok=True)
    if args.job_manifest:
        jobs, preflight = load_job_manifest(args.job_manifest)
    else:
        jobs, preflight = collect_jobs(args.database_root)
    if args.limit_passages is not None:
        if args.limit_passages <= 0:
            raise SystemExit("Passage limit must be positive")
        jobs = jobs[: args.limit_passages]
    config = {
        "started_at_utc": utc_now(),
        "database_root": str(args.database_root.resolve()),
        "job_manifest": str(args.job_manifest.resolve()) if args.job_manifest else None,
        "prompt": str(args.prompt.resolve()),
        "prompt_sha256": prompt_sha256,
        "model": args.model,
        "paper_count": preflight["paper_count"],
        "passage_count": len(jobs),
        "preflight": preflight,
        "concurrency": args.concurrency,
        "request_pool": args.request_pool,
        "max_retries": args.max_retries,
        "timeout": args.timeout,
        "failure_threshold": args.failure_threshold,
        "failure_threshold_min_completed": args.failure_threshold_min_completed,
        "work_cache_layout": "papers/<paper_id>/passage_points/.entity_extraction",
        "output_layout": "papers/<paper_id>/passage_points/<passage_id>/entities",
    }
    write_json(args.run_root / "run_config.json", config)
    write_json(args.run_root / "preflight.json", preflight)
    if args.preflight_only:
        print(json.dumps({"status": "preflight_complete", **config}, sort_keys=True))
        return 0

    api_key = (os.environ.get(args.api_key_env) or "").strip().lstrip("\ufeff")
    if not api_key:
        raise SystemExit(f"Environment variable {args.api_key_env} is not set")
    http_client = httpx.AsyncClient(
        limits=httpx.Limits(
            max_connections=args.request_pool,
            max_keepalive_connections=args.concurrency,
        ),
        timeout=args.timeout,
    )
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=args.timeout,
        max_retries=0,
        http_client=http_client,
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    started = time.monotonic()
    counts: Counter[str] = Counter()
    pending: set[asyncio.Task[dict[str, Any]]] = set()
    next_job_index = 0
    completed = 0
    halted = False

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
            terminal = counts["success"] + counts["salvaged"] + counts["failed"]
            failed_rate = counts["failed"] / terminal if terminal else 0.0
            if (
                terminal >= args.failure_threshold_min_completed
                and failed_rate > args.failure_threshold
            ):
                halted = True
                break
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
        if halted:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        await client.close()

    final_progress = progress_payload(
        counts=counts,
        completed=completed,
        total=len(jobs),
        started=started,
        next_job_index=next_job_index,
    )
    summary = {
        **final_progress,
        "status": "halted_failure_threshold" if halted else ("failed" if counts["failed"] else "complete"),
        "completed_at_utc": utc_now(),
        "prompt_sha256": prompt_sha256,
    }
    write_json(args.run_root / "run_summary.json", summary)
    write_json(args.run_root / "progress.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    if halted:
        return 3
    return 0 if counts["failed"] == 0 else 2


def main() -> int:
    return asyncio.run(async_main(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
