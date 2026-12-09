#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from polarity_request import now_utc, process_one


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
WORK_DIR = ROOT / "runs/linkages"
FULL_RUN_DIR = WORK_DIR / "full_run"
OUTPUT_DIR = WORK_DIR / "outputs"
LOG_DIR = WORK_DIR / "logs"


def read_latest_status(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if not path.exists():
        return latest
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            request_id = row.get("request_id")
            if request_id:
                latest[request_id] = row
    return latest


def read_available_payloads(path: Path, done: set[str], max_new: int) -> list[dict]:
    payloads: list[dict] = []
    if not path.exists():
        return payloads
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            request_id = payload.get("request_id")
            if not request_id or request_id in done:
                continue
            payloads.append(payload)
            if max_new > 0 and len(payloads) >= max_new:
                break
    return payloads


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_done(summary_path: Path) -> bool:
    if not summary_path.exists():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError:
        return False
    return summary.get("status") == "complete"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", default=str(FULL_RUN_DIR / "full_inputs.jsonl"))
    parser.add_argument("--build-summary-path", default=str(FULL_RUN_DIR / "full_input_build_summary.json"))
    parser.add_argument("--prompt-path", default=str(Path(__file__).resolve().parent / "classify_relation.txt"))
    parser.add_argument("--prompt-extra-path", default=str(Path(__file__).resolve().parent / "relation_conditions.txt"))
    parser.add_argument("--output-prefix", default="full_kg_polarity")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("POLARITY_WORKERS", "64")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("POLARITY_STREAM_BATCH_SIZE", "4096")))
    parser.add_argument("--poll-seconds", type=int, default=int(os.environ.get("POLARITY_STREAM_POLL_SECONDS", "20")))
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("POLARITY_TEMPERATURE", "0.0")))
    parser.add_argument("--max-tokens", type=int, default=int(os.environ.get("POLARITY_MAX_TOKENS", "8192")))
    parser.add_argument("--retries", type=int, default=int(os.environ.get("POLARITY_RETRIES", "3")))
    parser.add_argument("--timeout", type=int, default=int(os.environ.get("DEEPSEEK_CURL_MAX_TIME", "300")))
    parser.add_argument("--connect-timeout", type=int, default=int(os.environ.get("DEEPSEEK_CURL_CONNECT_TIMEOUT", "30")))
    parser.add_argument("--thinking", default=os.environ.get("POLARITY_THINKING_TYPE", "disabled"))
    parser.add_argument("--reasoning-effort", default=os.environ.get("POLARITY_REASONING_EFFORT", "low"))
    args = parser.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set")

    prompt = Path(args.prompt_path).read_text(encoding="utf-8")
    if args.prompt_extra_path:
        prompt += "\n\nAdditional condition rules:\n" + Path(args.prompt_extra_path).read_text(encoding="utf-8")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUTPUT_DIR / f"{args.output_prefix}_results.jsonl"
    progress_path = LOG_DIR / f"{args.output_prefix}_stream_progress.jsonl"
    state_path = Path(args.build_summary_path).parent / f"{args.output_prefix}_stream_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)

    call_args = SimpleNamespace(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        retries=args.retries,
        timeout=args.timeout,
        connect_timeout=args.connect_timeout,
        thinking=args.thinking,
        reasoning_effort=args.reasoning_effort,
    )

    started = time.time()
    failed_this_run = set()
    total_processed = 0
    while True:
        latest = read_latest_status(results_path)
        done = {
            request_id
            for request_id, row in latest.items()
            if row.get("ok")
        }
        payloads = read_available_payloads(Path(args.input_path), done | failed_this_run, args.batch_size)
        if not payloads:
            finished = build_done(Path(args.build_summary_path))
            state = {
                "status": ("failed" if failed_this_run else "complete") if finished else "waiting",
                "failed_points": len(failed_this_run),
                "created_at": now_utc(),
                "elapsed_seconds": round(time.time() - started, 2),
                "done_points": len(done),
                "total_processed_this_run": total_processed,
                "workers": args.workers,
            }
            state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
            if finished:
                if failed_this_run:
                    raise SystemExit(2)
                break
            time.sleep(args.poll_seconds)
            continue

        batch_started = time.time()
        ok_count = 0
        fail_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(process_one, payload, call_args, prompt, api_key): payload for payload in payloads}
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                if not row.get("ok"):
                    failed_this_run.add(futures[future]["request_id"])
                append_jsonl(results_path, row)
                ok_count += 1 if row.get("ok") else 0
                fail_count += 0 if row.get("ok") else 1
                total_processed += 1
                append_jsonl(
                    progress_path,
                    {
                        "created_at": now_utc(),
                        "request_id": row.get("request_id"),
                        "ok": row.get("ok"),
                        "attempt": row.get("attempt"),
                        "retry_exhausted": row.get("retry_exhausted"),
                        "error_type": row.get("error_type", ""),
                        "validation_error_count": len(row.get("validation_errors", []) or []),
                    },
                )
        state = {
            "status": "running",
            "created_at": now_utc(),
            "elapsed_seconds": round(time.time() - started, 2),
            "last_batch_points": len(payloads),
            "last_batch_ok": ok_count,
            "last_batch_failed": fail_count,
            "last_batch_elapsed_seconds": round(time.time() - batch_started, 2),
            "done_points": len(read_latest_status(results_path)),
            "total_processed_this_run": total_processed,
            "workers": args.workers,
        }
        state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
