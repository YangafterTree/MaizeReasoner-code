#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path

from paper_identity import repair_payload
from paper_payload import RawTextParseError, call_deepseek, iter_entity_chunks
from merge_paper_entities import ROOT, PROMPT_PATH, read_json, write_json


DEFAULT_INPUT_CACHE_DIR = (ROOT / "runs/paper_identity/inputs_cache")
DEFAULT_OUTPUT_DIR = (ROOT / "runs/paper_identity/reviews")


def chunked_call(prompt: dict, payload: dict, retries: int) -> tuple[dict, str]:
    paper_id = str(payload.get("paper_id", ""))
    merged_entities: list[dict] = []
    raw_parts: list[str] = []
    chunk_errors: list[dict] = []
    usage_items: list[dict] = []

    chunks = iter_entity_chunks(payload, int(os.environ.get("MAIZE_IDENTITY_CHUNK_SIZE", "120")))
    for chunk_index, chunk_payload in enumerate(chunks, start=1):
        last_error = ""
        for attempt in range(1, retries + 1):
            try:
                parsed, raw_text, usage = call_deepseek(prompt, chunk_payload)
                raw_parts.append(f"\n\n--- chunk {chunk_index} attempt {attempt} ---\n{raw_text}")
                usage_items.append({"chunk": chunk_index, "attempt": attempt, "usage": usage})
                merged_entities.extend(parsed.get("merged_entities", []))
                last_error = ""
                break
            except RawTextParseError as exc:
                raw_parts.append(f"\n\n--- chunk {chunk_index} parse_error attempt {attempt} ---\n{exc.raw_text}")
                last_error = repr(exc)
                time.sleep(5 * attempt)
            except Exception as exc:  # noqa: BLE001
                last_error = repr(exc)
                time.sleep(5 * attempt)
        if last_error:
            raise RuntimeError(f"Review failed for chunk {chunk_index}: {last_error}")

    return (
        {
            "paper_id": paper_id,
            "merged_entities": merged_entities,
            "_chunked": True,
            "_chunk_count": len(chunks),
            "_chunk_errors": chunk_errors,
            "_usage": usage_items,
        },
        "".join(raw_parts),
    )


def output_paths(output_dir: Path, paper_id: str) -> tuple[Path, Path, Path, Path]:
    return (
        output_dir / "ds_outputs" / f"{paper_id}.ds.json",
        output_dir / "repaired" / f"{paper_id}.repaired.json",
        output_dir / "raw" / f"{paper_id}.raw.txt",
        output_dir / "errors" / f"{paper_id}.error.json",
    )


def process_one(prompt: dict, input_cache_dir: Path, output_dir: Path, paper_id: str, retries: int, force: bool) -> dict:
    input_path = input_cache_dir / "inputs" / f"{paper_id}.input.json"
    ds_path, repaired_path, raw_path, error_path = output_paths(output_dir, paper_id)
    if repaired_path.exists() and repaired_path.stat().st_size > 0 and not force:
        return {"paper_id": paper_id, "status": "exists"}
    payload = read_json(input_path)
    parsed, raw_text = chunked_call(prompt, payload, retries)
    repaired = repair_payload(payload, parsed)

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(raw_text, encoding="utf-8")
    write_json(ds_path, parsed)
    write_json(repaired_path, repaired)
    error_path.unlink(missing_ok=True)
    return {
        "paper_id": paper_id,
        "status": "ok_chunked",
        "source_entity_count": len(payload.get("source_entities", [])),
        "merged_entity_count": len(repaired.get("merged_entities", [])),
        "chunk_count": parsed.get("_chunk_count", 0),
        "chunk_error_count": len(parsed.get("_chunk_errors", [])),
    }


def load_paper_ids(args: argparse.Namespace, input_cache_dir: Path, output_dir: Path) -> list[str]:
    selected = list(args.paper_id)
    if args.paper_id_list:
        selected.extend(
            line.strip().split("\t")[0].strip()
            for line in Path(args.paper_id_list).read_text(encoding="utf-8-sig", errors="replace").splitlines()
            if line.strip()
        )
    if selected:
        return sorted(set(selected))

    input_ids = {path.name.replace(".input.json", "") for path in (input_cache_dir / "inputs").glob("A*.input.json")}
    repaired_ids = {path.name.replace(".repaired.json", "") for path in (output_dir / "repaired").glob("A*.repaired.json")}
    return sorted(input_ids - repaired_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-cache-dir", default=str(DEFAULT_INPUT_CACHE_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--paper-id-list", default="")
    parser.add_argument("--workers", type=int, default=int(os.environ.get("MAIZE_IDENTITY_CHUNKED_WORKERS", "4")))
    parser.add_argument("--retries", type=int, default=int(os.environ.get("MAIZE_IDENTITY_PROMPT_RETRIES", "4")))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    input_cache_dir = Path(args.input_cache_dir)
    output_dir = Path(args.output_dir)
    prompt = read_json(PROMPT_PATH)
    paper_ids = load_paper_ids(args, input_cache_dir, output_dir)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_one, prompt, input_cache_dir, output_dir, paper_id, args.retries, args.force): paper_id
            for paper_id in paper_ids
        }
        for future in concurrent.futures.as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001
                result = {"paper_id": futures[future], "status": "failed", "error": repr(exc)}
            results.append(result)
            print(json.dumps(result, ensure_ascii=False), flush=True)

    summary = {
        "paper_count": len(paper_ids),
        "ok_count": sum(1 for item in results if item.get("status") in {"exists", "ok_chunked"}),
        "failed_count": sum(1 for item in results if item.get("status") == "failed"),
        "results": sorted(results, key=lambda item: item.get("paper_id", "")),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if summary["failed_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
