#!/usr/bin/env python3

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from urllib.parse import urlsplit
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from paper_identity import repair_payload, singleton_payload
from paper_payload import compact_payload, extract_json


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
WORK_DIR = (ROOT / "runs/paper_identity")
PROMPT_PATH = Path(__file__).with_name("paper_identity_prompt.json")
PAPERS_DIR = ROOT / "paper_database" / "papers"
DEFAULT_INPUT_CACHE_DIR = (ROOT / "runs/paper_identity/inputs_cache")
DEFAULT_OUTPUT_DIR = (ROOT / "runs/paper_identity/reviews")
API_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"

FATAL_ERROR_PATTERNS = (
    "Insufficient Balance",
    "insufficient balance",
)


class RawTextParseError(RuntimeError):
    def __init__(self, message: str, raw_text: str) -> None:
        super().__init__(message)
        self.raw_text = raw_text


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig", errors="replace"))


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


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
        "max_tokens": int(os.environ.get("MAIZE_IDENTITY_MAX_TOKENS", "32768")),
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(body).encode("utf-8")
    curl_max_time = int(os.environ.get("DEEPSEEK_CURL_MAX_TIME", "900"))
    curl_connect_timeout = int(os.environ.get("DEEPSEEK_CURL_CONNECT_TIMEOUT", "30"))
    resolve_ip = os.environ.get("DEEPSEEK_RESOLVE_IP", "").strip()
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
        Path(body_path).unlink(missing_ok=True)
        if config_path:
            Path(config_path).unlink(missing_ok=True)
    if "error" in response_data:
        raise RuntimeError(f"deepseek_error:{response_data['error']}")
    raw_text = response_data["choices"][0]["message"].get("content", "")
    try:
        parsed = extract_json(raw_text)
    except Exception as exc:  # noqa: BLE001
        raise RawTextParseError(repr(exc), raw_text) from exc
    return parsed, raw_text, response_data.get("usage", {})


def entity_text(value: object) -> str:
    if isinstance(value, list):
        return "\n".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "").strip()


def write_database_entity_mapping(paper_id: str, repaired_payload: dict, overwrite: bool) -> None:
    target_dir = PAPERS_DIR / paper_id / "entity_mapping"
    if target_dir.exists():
        if not overwrite:
            raise RuntimeError(f"database_entity_mapping_exists:{target_dir}")
        backup_dir = PAPERS_DIR / paper_id / f".entity_mapping_backup_before_merge_{int(time.time())}"
        shutil.move(str(target_dir), str(backup_dir))
    target_dir.mkdir(parents=True, exist_ok=True)
    for index, entity in enumerate(repaired_payload.get("merged_entities", []), start=1):
        entity_id = f"{paper_id}E{index:04d}"
        entity_dir = target_dir / entity_id
        entity_dir.mkdir(parents=True, exist_ok=True)
        fields = {
            "entity_name.txt": entity.get("entity_name", ""),
            "aliases.txt": entity.get("aliases", []),
            "biological_definition.txt": entity.get("biological_definition", ""),
            "content_type.txt": entity.get("content_type", ""),
            "special_type.txt": entity.get("special_type", ""),
            "database_mapping.txt": entity.get("database_mapping", ""),
            "source_entity_ids.txt": entity.get("source_entity_ids", []),
            "reference_ids.txt": entity.get("reference_ids", []),
        }
        for filename, value in fields.items():
            (entity_dir / filename).write_text(entity_text(value) + "\n", encoding="utf-8")


def process_one(prompt: dict, input_path: Path, output_dir: Path, retries: int, write_database: bool, overwrite_database: bool) -> dict:
    paper_id = input_path.name.replace(".input.json", "")
    ds_path = output_dir / "ds_outputs" / f"{paper_id}.ds.json"
    repaired_path = output_dir / "repaired" / f"{paper_id}.repaired.json"
    raw_path = output_dir / "raw" / f"{paper_id}.raw.txt"
    error_path = output_dir / "errors" / f"{paper_id}.error.json"

    if repaired_path.exists() and repaired_path.stat().st_size > 0:
        if write_database:
            write_database_entity_mapping(paper_id, read_json(repaired_path), overwrite_database)
        return {"paper_id": paper_id, "status": "exists"}

    payload = read_json(input_path)
    last_error = ""
    for attempt in range(1, retries + 1):
        try:
            parsed, raw_text, usage = call_deepseek(prompt, payload)
            parsed.setdefault("paper_id", paper_id)
            parsed["_usage"] = usage
            repaired = repair_payload(payload, parsed)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(raw_text, encoding="utf-8")
            write_json(ds_path, parsed)
            write_json(repaired_path, repaired)
            error_path.unlink(missing_ok=True)
            if write_database:
                write_database_entity_mapping(paper_id, repaired, overwrite_database)
            return {
                "paper_id": paper_id,
                "status": "ok",
                "attempt": attempt,
                "source_entity_count": len(payload.get("source_entities", [])),
                "merged_entity_count": len(repaired.get("merged_entities", [])),
            }
        except RawTextParseError as exc:
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(exc.raw_text, encoding="utf-8")
            last_error = repr(exc)
            time.sleep(5 * attempt)
        except Exception as exc:  # noqa: BLE001
            last_error = repr(exc)
            time.sleep(5 * attempt)

    error_payload = {"paper_id": paper_id, "error": last_error}
    if any(pattern in last_error for pattern in FATAL_ERROR_PATTERNS):
        error_payload["fatal"] = True
        write_json(error_path, error_payload)
        return {
            "paper_id": paper_id,
            "status": "fatal_error",
            "error": last_error,
            "source_entity_count": len(payload.get("source_entities", [])),
            "merged_entity_count": 0,
        }
    if os.environ.get("MAIZE_IDENTITY_DISABLE_SINGLETON_FALLBACK", "1") == "1":
        write_json(error_path, error_payload)
        return {
            "paper_id": paper_id,
            "status": "failed_no_fallback",
            "error": last_error,
            "source_entity_count": len(payload.get("source_entities", [])),
            "merged_entity_count": 0,
        }
    fallback = singleton_payload(payload)
    fallback["_full_error"] = last_error
    repaired = repair_payload(payload, fallback)
    write_json(ds_path, fallback)
    write_json(repaired_path, repaired)
    write_json(error_path, {"paper_id": paper_id, "error": last_error, "fallback": "singleton"})
    if write_database:
        write_database_entity_mapping(paper_id, repaired, overwrite_database)
    return {
        "paper_id": paper_id,
        "status": "fallback_singleton",
        "error": last_error,
        "source_entity_count": len(payload.get("source_entities", [])),
        "merged_entity_count": len(repaired.get("merged_entities", [])),
    }


def input_paths_from_cache(input_cache_dir: Path, limit: int, paper_ids: set[str] | None) -> list[Path]:
    input_dir = input_cache_dir / "inputs"
    paths = sorted(input_dir.glob("A*.input.json"))
    if paper_ids is not None:
        paths = [path for path in paths if path.name.replace(".input.json", "") in paper_ids]
    return paths[:limit] if limit else paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-cache-dir", default=str(DEFAULT_INPUT_CACHE_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("MAIZE_IDENTITY_FULL_WORKERS", "16")))
    parser.add_argument("--request-pool", type=int, default=int(os.environ.get("MAIZE_IDENTITY_REQUEST_POOL", "0")))
    parser.add_argument("--retries", type=int, default=int(os.environ.get("MAIZE_IDENTITY_PROMPT_RETRIES", "3")))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--paper-id-list", default="")
    parser.add_argument("--write-database", action="store_true")
    parser.add_argument("--overwrite-database", action="store_true")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    selected_ids = set(args.paper_id)
    if args.paper_id_list:
        for line in Path(args.paper_id_list).read_text(encoding="utf-8-sig", errors="replace").splitlines():
            item = line.strip().split("\t")[0].strip()
            if item:
                selected_ids.add(item)
    selected_ids = selected_ids or None

    input_cache_dir = Path(args.input_cache_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = read_json(PROMPT_PATH)
    input_paths = input_paths_from_cache(input_cache_dir, args.limit, selected_ids)
    request_pool = args.request_pool if args.request_pool > 0 else len(input_paths)
    request_pool = max(args.workers, min(request_pool, len(input_paths))) if input_paths else 0
    started = time.time()
    results = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        next_index = 0
        futures = {}

        def submit_until_pool_full() -> None:
            nonlocal next_index
            while next_index < len(input_paths) and len(futures) < request_pool:
                input_path = input_paths[next_index]
                futures[
                    executor.submit(
                        process_one,
                        prompt,
                        input_path,
                        output_dir,
                        args.retries,
                        args.write_database,
                        args.overwrite_database,
                    )
                ] = input_path
                next_index += 1

        submit_until_pool_full()
        while futures:
            done, _ = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                input_path = futures.pop(future)
                paper_id = input_path.name.replace(".input.json", "")
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001
                    result = {"paper_id": paper_id, "status": "worker_error", "error": repr(exc)}
                    write_json(output_dir / "errors" / f"{paper_id}.error.json", result)
                results.append(result)
                if args.progress_every and len(results) % args.progress_every == 0:
                    ok_count = sum(1 for item in results if item.get("status") in {"ok", "exists"})
                    fallback_count = sum(1 for item in results if item.get("status") == "fallback_singleton")
                    failed_count = sum(1 for item in results if item.get("status") in {"failed_no_fallback", "fatal_error", "worker_error"})
                    print(
                        json.dumps(
                            {
                                "processed": len(results),
                                "total": len(input_paths),
                                "ok": ok_count,
                                "fallback": fallback_count,
                                "failed": failed_count,
                                "active_futures": len(futures),
                                "request_pool": request_pool,
                                "elapsed_sec": round(time.time() - started, 1),
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
            submit_until_pool_full()

    results.sort(key=lambda item: item.get("paper_id", ""))
    summary = {
        "prompt_id": "within_paper_identity",
        "input_cache_dir": str(input_cache_dir),
        "output_dir": str(output_dir),
        "paper_count": len(input_paths),
        "workers": args.workers,
        "request_pool": request_pool,
        "ok_count": sum(1 for item in results if item.get("status") in {"ok", "exists"}),
        "fallback_count": sum(1 for item in results if item.get("status") == "fallback_singleton"),
        "failed_no_fallback_count": sum(1 for item in results if item.get("status") == "failed_no_fallback"),
        "fatal_error_count": sum(1 for item in results if item.get("status") == "fatal_error"),
        "worker_error_count": sum(1 for item in results if item.get("status") == "worker_error"),
        "write_database": args.write_database,
        "overwrite_database": args.overwrite_database,
        "elapsed_sec": round(time.time() - started, 1),
        "results": results,
    }
    failed = any(summary[key] for key in ("failed_no_fallback_count", "fatal_error_count", "worker_error_count"))
    summary["status"] = "failed" if failed else ("fallback" if summary["fallback_count"] else "complete")
    write_json(output_dir / "run_summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, indent=2, ensure_ascii=False))

    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
