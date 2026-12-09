#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = DB_DIR / "entities/_work/ds_cluster_merge_full_sharded"

sys.path.insert(0, str(SCRIPT_DIR))
import cluster_identity as cluster_review  # noqa: E402


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def iter_payloads(input_shard: Path, limit: int = 0):
    with input_shard.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if limit and line_number > limit:
                break
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            yield line_number, payload


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def validate_record(payload: dict, parsed: dict) -> list[str]:
    issues = cluster_review.validate_output(payload, parsed)
    for group in parsed.get("merge_groups", []):
        ids = group.get("source_temporary_entity_ids", [])
        if len(ids) >= 2 and not str(group.get("merge_reason", "")).strip():
            issues.append("merge_reason is missing or empty")
    return issues


def process_payload(payload: dict, max_tokens: int, retries: int) -> dict:
    cluster_id = payload.get("cluster_id", "")
    class_id = payload.get("class_id", "")
    record = {
        "created_at": now_utc(),
        "cluster_id": cluster_id,
        "class_id": class_id,
        "entity_count": len(payload.get("entities", [])),
    }
    try:
        raw, parsed = cluster_review.call_deepseek(payload, max_tokens=max_tokens, retries=retries)
        issues = validate_record(payload, parsed)
        record.update(
            {
                "status": "ok" if not issues else "structure_issues",
                "raw": raw,
                "parsed": parsed,
                "issues": issues,
                "merge_group_count": len(parsed.get("merge_groups", [])),
                "merged_temporary_entity_count": sum(
                    len(group.get("source_temporary_entity_ids", [])) for group in parsed.get("merge_groups", [])
                ),
                "do_not_merge_count": len(parsed.get("do_not_merge_entity_ids", [])),
            }
        )
    except Exception as exc:
        record.update(
            {
                "status": "failed",
                "error": str(exc),
                "raw_response": getattr(exc, "raw_response", None),
                "raw_content": getattr(exc, "raw_content", ""),
            }
        )
    return record


def write_result_records(paths: dict[str, Path], result: dict) -> None:
    base = {
        "created_at": result.get("created_at"),
        "cluster_id": result.get("cluster_id"),
        "class_id": result.get("class_id"),
        "entity_count": result.get("entity_count"),
        "status": result.get("status"),
        "issues": result.get("issues", []),
    }
    if result["status"] == "ok":
        append_jsonl(paths["raw"], {**base, "raw": result["raw"]})
        append_jsonl(paths["parsed"], {**base, "parsed": result["parsed"]})
    else:
        append_jsonl(
            paths["failures"],
            {
                **base,
                "error": result.get("error", ""),
                "raw_response": result.get("raw_response"),
                "raw_content": result.get("raw_content", ""),
            },
        )


def output_paths(work_dir: Path, shard_name: str) -> dict[str, Path]:
    stem = shard_name.replace(".jsonl", "")
    return {
        "raw": work_dir / "raw_response_shards" / f"{stem}.raw.jsonl",
        "parsed": work_dir / "parsed_shards" / f"{stem}.parsed.jsonl",
        "failures": work_dir / "failure_shards" / f"{stem}.failures.jsonl",
        "progress": work_dir / "logs" / f"{stem}.progress.jsonl",
    }


def read_cluster_ids(path: Path, key: str = "cluster_id") -> set[str]:
    out: set[str] = set()
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            cluster_id = record.get(key)
            if cluster_id:
                out.add(str(cluster_id))
    return out


def rewrite_jsonl_without_clusters(path: Path, retry_cluster_ids: set[str]) -> int:
    if not path.exists() or not retry_cluster_ids:
        return 0
    kept = []
    removed = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                kept.append(line)
                continue
            if str(record.get("cluster_id", "")) in retry_cluster_ids:
                removed += 1
            else:
                kept.append(line)
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(kept)
    return removed


def prepare_output_files(paths: dict[str, Path], force: bool, resume: bool) -> None:
    for key, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if force and path.exists():
            path.unlink()
        elif resume:
            continue
        elif path.exists() and path.stat().st_size > 0:
            raise FileExistsError(f"output_exists_without_force:{key}:{path}")


def run_shard(input_shard: Path, work_dir: Path, args: argparse.Namespace) -> dict:
    paths = output_paths(work_dir, input_shard.name)
    prepare_output_files(paths, args.force, args.resume)
    payloads = list(iter_payloads(input_shard, args.limit_per_shard))
    skipped_existing = 0
    removed_old_failures = 0
    if args.resume and not args.force:
        parsed_cluster_ids = read_cluster_ids(paths["parsed"])
        original_count = len(payloads)
        payloads = [(line_number, payload) for line_number, payload in payloads if str(payload.get("cluster_id", "")) not in parsed_cluster_ids]
        skipped_existing = original_count - len(payloads)
        retry_cluster_ids = {str(payload.get("cluster_id", "")) for _, payload in payloads}
        removed_old_failures = rewrite_jsonl_without_clusters(paths["failures"], retry_cluster_ids)
    if args.dry_run:
        summary = {
            "created_at": now_utc(),
            "input_shard": str(input_shard),
            "payload_count": len(payloads),
            "skipped_existing": skipped_existing,
            "removed_old_failures": removed_old_failures,
            "dry_run": True,
            "output_paths": {key: str(value) for key, value in paths.items()},
        }
        append_jsonl(paths["progress"], summary)
        return summary

    counts: dict[str, int] = {}
    started_at = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(process_payload, payload, args.max_tokens, args.retries) for _, payload in payloads]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            write_result_records(paths, result)
            status = result["status"]
            counts[status] = counts.get(status, 0) + 1
            progress = {
                "created_at": now_utc(),
                "input_shard": input_shard.name,
                "done": done,
                "total": len(payloads),
                "cluster_id": result.get("cluster_id"),
                "status": status,
                "status_counts": counts,
                "elapsed_seconds": round(time.time() - started_at, 2),
            }
            append_jsonl(paths["progress"], progress)
            if done % args.report_every == 0 or done == len(payloads):
                print(json.dumps(progress, ensure_ascii=False), flush=True)
    return {
        "created_at": now_utc(),
        "input_shard": str(input_shard),
        "payload_count": len(payloads),
        "skipped_existing": skipped_existing,
        "removed_old_failures": removed_old_failures,
        "status_counts": counts,
        "elapsed_seconds": round(time.time() - started_at, 2),
        "output_paths": {key: str(value) for key, value in paths.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--shard", default="")
    parser.add_argument("--shard-start", type=int, default=0)
    parser.add_argument("--shard-end", type=int, default=0)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("DEEPSEEK_MERGE_WORKERS", "64")))
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--limit-per-shard", type=int, default=0)
    parser.add_argument("--report-every", type=int, default=25)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    cluster_review.OUT_DIR = work_dir
    input_dir = work_dir / "inputs_shards"
    if args.shard:
        shards = [input_dir / args.shard]
    else:
        shards = sorted(input_dir.glob("shard_*.jsonl"))
        if args.shard_start or args.shard_end:
            start = args.shard_start or 1
            end = args.shard_end or len(shards)
            shards = [path for path in shards if start <= int(path.stem.split("_")[-1]) <= end]
    if not shards:
        raise SystemExit("No input shards selected")
    if not args.dry_run and not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        raise SystemExit("DEEPSEEK_API_KEY is not set; abort before processing shards")

    run_manifest = {
        "created_at": now_utc(),
        "work_dir": str(work_dir),
        "input_shard_count": len(shards),
        "workers": args.workers,
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"),
        "dry_run": bool(args.dry_run),
        "resume": bool(args.resume),
        "selected_shards": [path.name for path in shards],
    }
    (work_dir / "logs").mkdir(parents=True, exist_ok=True)
    (work_dir / "logs/ds_shard_runner_manifest.json").write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summaries = []
    for shard in shards:
        summaries.append(run_shard(shard, work_dir, args))
    final = dict(run_manifest)
    final.update({"finished_at": now_utc(), "shard_summaries": summaries})
    (work_dir / "logs/ds_shard_runner_summary.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(final, ensure_ascii=False, indent=2), flush=True)
    if any(s.get("status_counts", {}).get("failed") for s in summaries):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
