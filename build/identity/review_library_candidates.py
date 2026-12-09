#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
from urllib.parse import urlsplit
import random
import socket
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path


DEFAULT_API_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
DEFAULT_MODEL = "deepseek-v4-flash"


class ModelResponseParseError(Exception):
    def __init__(self, message: str, raw_response: str, raw_content: str, usage: dict | None = None):
        super().__init__(message)
        self.raw_response = raw_response
        self.raw_content = raw_content
        self.usage = usage or {}


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_done(path: Path) -> set[str]:
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("ok"):
                done.add(row.get("request_id", ""))
    return done


def task_prompt(task: str) -> tuple[str, str]:
    if task == "guess_trustworthiness_review":
        system = (
            "You review maize gene/protein entity-to-library mapping candidates. "
            "Return only a valid json object. Do not include markdown. "
            "Accept a candidate only when the evidence is sufficient and trustworthy. "
            "Reject same-family but different numbered members, generic family-only overlap, broad protein-family overlap, "
            "and candidates supported only by weak sequence similarity. "
            "A gene/protein model version change can be accepted only when the identifiers, symbols, aliases, or definitions support the same biological entity. "
            "Keep the json compact. For accepted candidates, use a reason of 16 words or fewer. For rejected candidates, set reason to an empty string."
        )
        schema = {
            "accepted": [
                {
                    "candidate_id": "C001",
                    "confidence": "high or medium",
                    "reason": "short evidence-based reason",
                }
            ],
            "rejected": [
                {
                    "candidate_id": "C002",
                    "reason": "",
                }
            ],
        }
        user_prefix = (
            "Task: judge whether each candidate has sufficient trustworthy evidence to map the RE entity to the library entity. "
            "Use candidate_id values exactly. Every candidate must appear in either accepted or rejected. "
            "Return json matching this example: "
        )
        return system, user_prefix + json.dumps(schema, ensure_ascii=False)
    if task == "fallback_possibility_review":
        system = (
            "You review maize gene/protein fallback mapping candidates. "
            "Return only a valid json object. Do not include markdown. "
            "This task is permissive: decide whether the candidate is at least biologically or nomenclaturally possible. "
            "Mark impossible when the candidate is clearly unrelated, only shares generic words, conflicts with a numbered family member, "
            "or points to a different species/entity without evidence. "
            "Adding confidence must not make possible/impossible decisions more permissive. "
            "First decide possible or impossible using the rules above. Then assign confidence only for possible candidates. "
            "Use medium for specific but not fully decisive gene/protein name, alias, identifier, or definition evidence. "
            "Use low for weak but meaningful named nomenclature or biological compatibility. "
            "Use very_low only when the candidate barely passes because of a specific name, alias, identifier fragment, or definition fragment. "
            "Do not use very_low to rescue generic-only, broad family-only, or same-family-different-member overlap. "
            "Allowed confidence values for possible candidates are exactly medium, low, and very_low. Never output high, impossible, unknown, or any other confidence value. "
            "Keep the json compact. Set reason to an empty string for every candidate."
        )
        schema = {
            "possible": [
                {
                    "candidate_id": "C001",
                    "confidence": "medium or low or very_low",
                    "reason": "",
                }
            ],
            "impossible": [
                {
                    "candidate_id": "C002",
                    "confidence": "",
                    "reason": "",
                }
            ],
        }
        user_prefix = (
            "Task: judge whether each fallback candidate is at least possibly related to the RE entity. "
            "Use candidate_id values exactly. Every candidate must appear in either possible or impossible. "
            "Return json matching this example: "
        )
        return system, user_prefix + json.dumps(schema, ensure_ascii=False)
    raise ValueError(f"Unsupported task: {task}")


def build_messages(payload: dict) -> list[dict]:
    system, instruction = task_prompt(payload["task"])
    compact = {
        "request_id": payload["request_id"],
        "entity_type": payload["entity_type"],
        "real_entity": payload["real_entity"],
        "candidates": payload["candidates"],
    }
    user = instruction + "\n\nReview input json:\n" + json.dumps(compact, ensure_ascii=False)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_json_content(content: str) -> dict:
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    return json.loads(text)


def call_api(payload: dict, args: argparse.Namespace, api_key: str) -> dict:
    body = {
        "model": args.model,
        "messages": build_messages(payload),
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "response_format": {"type": "json_object"},
    }
    if args.thinking in {"enabled", "disabled"}:
        body["thinking"] = {"type": args.thinking}
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        args.api_url,
        data=data,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        raw = response.read().decode("utf-8", errors="replace")
    elapsed = round(time.time() - started, 3)
    try:
        parsed_response = json.loads(raw)
    except Exception as exc:
        raise ModelResponseParseError(f"api_response_json_parse_error:{repr(exc)}", raw, "", {}) from exc
    content = parsed_response["choices"][0]["message"].get("content") or ""
    try:
        parsed_content = parse_json_content(content)
    except Exception as exc:
        raise ModelResponseParseError(repr(exc), raw, content, parsed_response.get("usage", {})) from exc
    return {
        "request_id": payload["request_id"],
        "ok": True,
        "retry_exhausted": False,
        "created_at": now_utc(),
        "elapsed_seconds": elapsed,
        "task": payload["task"],
        "entity_type": payload["entity_type"],
        "raw_content": content,
        "parsed": parsed_content,
        "usage": parsed_response.get("usage", {}),
    }


def review_one(payload: dict, args: argparse.Namespace, api_key: str) -> dict:
    last_error = ""
    for attempt in range(1, args.retries + 2):
        try:
            result = call_api(payload, args, api_key)
            result["attempt"] = attempt
            return result
        except ModelResponseParseError as exc:
            return {
                "request_id": payload["request_id"],
                "ok": False,
                "retry_exhausted": True,
                "created_at": now_utc(),
                "task": payload["task"],
                "entity_type": payload["entity_type"],
                "error_type": "model_response_parse_error",
                "error": str(exc),
                "raw_response": exc.raw_response,
                "raw_content": exc.raw_content,
                "usage": exc.usage,
            }
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            KeyError,
            ValueError,
            http.client.RemoteDisconnected,
            http.client.HTTPException,
            ConnectionResetError,
            OSError,
            socket.timeout,
            ssl.SSLError,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    error_body = exc.read().decode("utf-8", errors="replace")[:2000]
                except Exception:
                    error_body = ""
                last_error = f"HTTPError {exc.code}: {error_body}"
            else:
                last_error = repr(exc)
            time.sleep(min(args.retry_sleep_max, args.retry_sleep_base * attempt + random.random()))
    return {
        "request_id": payload["request_id"],
        "ok": False,
        "retry_exhausted": True,
        "created_at": now_utc(),
        "task": payload["task"],
        "entity_type": payload["entity_type"],
        "error": last_error,
    }


def wait_for_network(args: argparse.Namespace) -> None:
    if args.network_wait_seconds <= 0:
        return
    deadline = time.time() + args.network_wait_seconds
    last_error = ""
    while time.time() < deadline:
        try:
            endpoint = urlsplit(args.api_url)
            socket.getaddrinfo(args.network_probe_host, endpoint.port or (443 if endpoint.scheme == "https" else 80))
            return
        except OSError as exc:
            last_error = repr(exc)
            print(
                json.dumps(
                    {
                        "created_at": now_utc(),
                        "event": "network_probe_failed",
                        "host": args.network_probe_host,
                        "error": last_error,
                        "sleep_seconds": args.network_probe_interval,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            time.sleep(args.network_probe_interval)
    raise SystemExit(f"network probe failed before run: {args.network_probe_host}: {last_error}")


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1200)
    parser.add_argument("--thinking", choices=["enabled", "disabled", "default"], default="disabled")
    parser.add_argument("--reasoning-effort", choices=["low", "high", "max", ""], default="")
    parser.add_argument("--retry-sleep-base", type=float, default=1.5)
    parser.add_argument("--retry-sleep-max", type=float, default=12.0)
    parser.add_argument("--network-probe-host", default=None)
    parser.add_argument("--network-wait-seconds", type=int, default=900)
    parser.add_argument("--network-probe-interval", type=int, default=30)
    args = parser.parse_args()
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY is not set")
    args.network_probe_host = args.network_probe_host or urlsplit(args.api_url).hostname
    wait_for_network(args)
    input_path = Path(args.input_jsonl)
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payloads = load_jsonl(input_path)
    done = read_done(output_path)
    todo = [payload for payload in payloads if payload["request_id"] not in done]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(json.dumps({"created_at": now_utc(), "input": str(input_path), "output": str(output_path), "already_done": len(done), "todo": len(todo), "concurrency": args.concurrency}, ensure_ascii=False), flush=True)
    failed = 0
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(review_one, payload, args, api_key): payload for payload in todo}
        for future in concurrent.futures.as_completed(futures):
            payload = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "request_id": payload["request_id"],
                    "ok": False,
                    "retry_exhausted": True,
                    "created_at": now_utc(),
                    "task": payload["task"],
                    "entity_type": payload["entity_type"],
                    "error_type": "worker_unhandled_exception",
                    "error": repr(exc),
                }
            append_jsonl(output_path, row)
            failed += not row.get("ok")
            completed += 1
            if completed % 100 == 0:
                print(json.dumps({"created_at": now_utc(), "completed_this_run": completed, "last_request_id": row.get("request_id"), "ok": row.get("ok")}, ensure_ascii=False), flush=True)
    print(json.dumps({"created_at": now_utc(), "completed_this_run": completed, "output": str(output_path), "failed": failed}, ensure_ascii=False), flush=True)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
