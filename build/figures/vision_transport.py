from __future__ import annotations

import asyncio

import base64

import copy

import contextvars

import hashlib

import json

import os

import random

import re

import time

import uuid

from collections import Counter, deque

from dataclasses import dataclass, field

from datetime import datetime, timezone

from pathlib import Path

from typing import Any

from urllib.parse import urlsplit

import httpx

import observation_response as response_format

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode"

DEFAULT_MODEL = "qwen3-vl-8b-instruct"

QWEN35_MODEL = "qwen3.5-397b-a17b"

SUPPORTED_MODELS = frozenset({DEFAULT_MODEL, QWEN35_MODEL})

DEFAULT_API_KEY_ENV = "DASHSCOPE_API_KEY"

DEFAULT_RPM = 600

DEFAULT_TPM = 1_000_000

DEFAULT_TOKEN_RESERVATION = 16_000

DEFAULT_TIMEOUT_SECONDS = 300.0

DEFAULT_MIN_PIXELS = 200_704

DEFAULT_MAX_PIXELS = 1_003_520

NORMALIZATION_PROFILE_ID = "qwen3_vl_local_pixel_budget_v1"

RETRYABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}

AUTH_STATUS_CODES = {401, 403}

TRANSIENT_ERROR_CODES = {
    "Throttling.RateQuota",
    "Throttling.AllocationQuota",
    "Throttling.BurstRate",
}

SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9._-]{12,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{12,}", re.IGNORECASE),
)

RESPONSE_FORMAT_STAGES = {"gate", "extraction", "verification", "remediation"}

_CURRENT_PROVIDER_RESPONSE_CAPTURE: contextvars.ContextVar[
    Any
] = contextvars.ContextVar("qwen3_vl_current_provider_response_capture", default=None)

class ApiTransportError(RuntimeError):
    """An API failure with persisted retry metadata and no secret values."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
        retryable: bool = False,
        attempts: int = 1,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.request_id = request_id
        self.retryable = retryable
        self.attempts = attempts

class AuthenticationConfigurationError(ApiTransportError):
    """A fail-fast authentication, authorization, or endpoint error."""

def redact_text(value: Any, limit: int = 800) -> str:
    """Return bounded ASCII-safe error text with credential-like strings removed."""
    text = str(value or "").replace("\x00", " ").replace("\r", " ").replace("\n", " ")
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text.encode("ascii", errors="backslashreplace").decode("ascii")[:limit]

def normalize_base_url(value: str) -> str:
    """Normalize an OpenAI-compatible endpoint without changing its region or workspace."""
    base = value.strip().rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    parsed = urlsplit(base)
    if parsed.scheme != "https":
        raise ValueError("Alibaba Cloud base URL must use HTTPS")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Alibaba Cloud base URL must not contain credentials, query, or fragment")
    hostname = (parsed.hostname or "").lower()
    if not (hostname == "aliyuncs.com" or hostname.endswith(".aliyuncs.com")):
        raise ValueError("Alibaba Cloud base URL host must end with .aliyuncs.com")
    if "/compatible-mode" not in base:
        raise ValueError("Alibaba Cloud base URL must contain /compatible-mode")
    return base

def extract_error_metadata(response: httpx.Response) -> tuple[str | None, str, str | None]:
    """Extract provider error code, safe message, and request ID."""
    request_id = response.headers.get("x-request-id") or response.headers.get("x-dashscope-request-id")
    code: str | None = None
    message = response.reason_phrase or f"HTTP {response.status_code}"
    try:
        body = response.json()
    except Exception:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        source = error if isinstance(error, dict) else body
        raw_code = source.get("code") if isinstance(source, dict) else None
        raw_message = source.get("message") if isinstance(source, dict) else None
        raw_request_id = source.get("request_id") if isinstance(source, dict) else None
        code = str(raw_code) if raw_code is not None else None
        if raw_message:
            message = str(raw_message)
        if raw_request_id:
            request_id = str(raw_request_id)
    return code, redact_text(message), redact_text(request_id, 200) if request_id else None

def retry_after_seconds(response: httpx.Response, fallback: float) -> float:
    """Parse Retry-After conservatively and fall back to exponential delay."""
    value = response.headers.get("retry-after")
    if value:
        try:
            return max(0.0, min(120.0, float(value)))
        except ValueError:
            pass
    return fallback

def convert_response_format(
    payload: dict[str, Any],
    stage: str,
    *,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> dict[str, Any]:
    """Adapt a local OpenAI-compatible request to audited Model Studio semantics."""
    converted = copy.deepcopy(payload)
    if converted.get("model") == QWEN35_MODEL:
        # Model Studio structured output for Qwen3.5 must use non-thinking mode.
        # Set this at the transport boundary so every supplemental branch follows
        # the same deterministic JSON contract without relying on prompt wording.
        converted["enable_thinking"] = False
    response_format_stage = (
        stage in RESPONSE_FORMAT_STAGES
        or stage.startswith("verification_batch_")
        or stage.startswith("remediation_extraction_")
        or stage.startswith("remediation_verification_")
        or stage.startswith("long_table_row_block_")
        or stage.startswith("full_image_table_remediation_")
        or stage.startswith("diagram_coverage_")
    )
    if response_format_stage and "response_format" in converted:
        converted["response_format"] = {"type": "json_object"}
        # Model Studio recommends leaving max_tokens unset in JSON mode because a
        # token cap can truncate an otherwise successful JSON response.
        converted.pop("max_tokens", None)
    # Pin the same visual pixel budget used by the local Qwen processor.  Without
    # these fields Model Studio applies its larger service default, changing both
    # token accounting and the visual representation used for migration checks.
    for message in converted.get("messages", []):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            part["min_pixels"] = min_pixels
            part["max_pixels"] = max_pixels
    return converted

def extract_figure_id(payload: dict[str, Any]) -> str | None:
    """Extract the controller figure ID from prompt text without storing prompts."""
    for message in payload.get("messages", []):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        parts = content if isinstance(content, list) else [content]
        for part in parts:
            text = part.get("text") if isinstance(part, dict) else part
            match = re.search(r"\bA[0-9]{12}P[0-9]{4}\b", str(text or ""))
            if match:
                return match.group(0)
    return None

def append_ascii_jsonl(path: Path, value: dict[str, Any]) -> None:
    """Append one durable ASCII JSONL record without persisting request content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, ensure_ascii=True, sort_keys=True) + "\n").encode("ascii")
    with path.open("ab", buffering=0) as handle:
        handle.write(encoded)
        os.fsync(handle.fileno())

def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()

def request_fingerprints(
    original_payload: dict[str, Any], request_payload: dict[str, Any]
) -> dict[str, Any]:
    """Hash request evidence while retaining no prompt text or image bytes."""
    prompt_parts: list[dict[str, str]] = []
    image_hashes: list[str] = []
    for message in request_payload.get("messages", []):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        parts = content if isinstance(content, list) else [content]
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "image_url":
                image_url = part.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else None
                if isinstance(url, str) and ";base64," in url:
                    try:
                        raw = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
                        image_hashes.append(hashlib.sha256(raw).hexdigest())
                    except Exception:
                        image_hashes.append(hashlib.sha256(url.encode("utf-8")).hexdigest())
                elif isinstance(url, str):
                    image_hashes.append(hashlib.sha256(url.encode("utf-8")).hexdigest())
                continue
            text = part.get("text") if isinstance(part, dict) else part
            if text is not None:
                prompt_parts.append({"role": str(message.get("role") or ""), "text": str(text)})
    schema = original_payload.get("response_format")
    generation = {
        key: request_payload.get(key)
        for key in ("temperature", "top_p", "seed", "max_tokens", "enable_thinking")
        if key in request_payload
    }
    return {
        "request_payload_sha256": canonical_sha256(request_payload),
        "prompt_sha256": canonical_sha256(prompt_parts),
        "schema_sha256": canonical_sha256(schema) if schema is not None else None,
        "input_image_sha256": image_hashes,
        "generation_parameters": generation,
    }

def normalize_json_mode_contract(parsed: dict[str, Any], stage: str) -> dict[str, Any]:
    """Emulate strict-schema zero-length fields after provider JSON-object mode."""
    normalized = copy.deepcopy(parsed)
    if stage == "extraction" or stage.startswith("remediation_extraction"):
        normalized["visible_structure"] = ""
        normalized["review_notes"] = []
        claims = normalized.get("scientific_claims")
        if isinstance(claims, list):
            for claim in claims:
                if isinstance(claim, dict) and claim.get("evidence_mode") in {
                    "printed_anchor",
                    "visual_structure",
                }:
                    # The response schema sets maxLength=0.  Model Studio
                    # supports JSON object mode rather than strict JSON Schema,
                    # so apply the same constraint before deterministic rules.
                    claim["claim"] = ""
    return normalized

@dataclass
class SlidingWindowRateLimiter:
    """A combined RPM and estimated-TPM limiter with smooth request pacing."""

    rpm: int
    tpm: int
    token_reservation: int
    utilization: float = 0.85
    request_times: deque[float] = field(default_factory=deque)
    token_events: deque[tuple[float, str, int]] = field(default_factory=deque)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    next_request_time: float = 0.0
    total_wait_seconds: float = 0.0
    reservations: int = 0

    def __post_init__(self) -> None:
        if self.rpm <= 0 or self.tpm <= 0 or self.token_reservation <= 0:
            raise ValueError("RPM, TPM, and token reservation must be positive")
        if not 0.0 < self.utilization <= 1.0:
            raise ValueError("Rate-limit utilization must be in (0, 1]")

    @property
    def effective_rpm(self) -> int:
        return max(1, int(self.rpm * self.utilization))

    @property
    def effective_tpm(self) -> int:
        return max(self.token_reservation, int(self.tpm * self.utilization))

    async def acquire(self) -> str:
        while True:
            async with self.lock:
                now = time.monotonic()
                cutoff = now - 60.0
                while self.request_times and self.request_times[0] <= cutoff:
                    self.request_times.popleft()
                while self.token_events and self.token_events[0][0] <= cutoff:
                    self.token_events.popleft()
                wait_values = [max(0.0, self.next_request_time - now)]
                if len(self.request_times) >= self.effective_rpm:
                    wait_values.append(self.request_times[0] + 60.0 - now)
                current_tokens = sum(tokens for _, _, tokens in self.token_events)
                if current_tokens + self.token_reservation > self.effective_tpm:
                    released = current_tokens
                    token_wait = 60.0
                    for timestamp, _, tokens in self.token_events:
                        released -= tokens
                        if released + self.token_reservation <= self.effective_tpm:
                            token_wait = timestamp + 60.0 - now
                            break
                    wait_values.append(token_wait)
                wait_for = max(wait_values)
                if wait_for <= 0.0:
                    reservation_id = str(uuid.uuid4())
                    self.request_times.append(now)
                    self.token_events.append((now, reservation_id, self.token_reservation))
                    self.next_request_time = now + 60.0 / self.effective_rpm
                    self.reservations += 1
                    return reservation_id
            sleep_for = max(0.01, wait_for)
            self.total_wait_seconds += sleep_for
            await asyncio.sleep(sleep_for)

    async def reconcile(self, reservation_id: str, actual_tokens: int) -> None:
        """Reconcile the exact concurrent reservation with observed token usage."""
        if actual_tokens < 0:
            raise ValueError("actual_tokens must be non-negative")
        async with self.lock:
            for index, (timestamp, event_id, _) in enumerate(self.token_events):
                if event_id == reservation_id:
                    self.token_events[index] = (timestamp, event_id, actual_tokens)
                    break

@dataclass
class TransportMetrics:
    requests_started: int = 0
    requests_succeeded: int = 0
    requests_failed: int = 0
    retry_attempts: int = 0
    status_counts: Counter[str] = field(default_factory=Counter)
    error_code_counts: Counter[str] = field(default_factory=Counter)
    stage_counts: Counter[str] = field(default_factory=Counter)
    request_ids: list[str] = field(default_factory=list)
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    started_at: float = field(default_factory=time.monotonic)

    def as_dict(self, limiter: SlidingWindowRateLimiter) -> dict[str, Any]:
        elapsed = max(1e-9, time.monotonic() - self.started_at)
        return {
            "requests_started": self.requests_started,
            "requests_succeeded": self.requests_succeeded,
            "requests_failed": self.requests_failed,
            "retry_attempts": self.retry_attempts,
            "status_counts": dict(sorted(self.status_counts.items())),
            "error_code_counts": dict(sorted(self.error_code_counts.items())),
            "stage_counts": dict(sorted(self.stage_counts.items())),
            "request_id_count": len(self.request_ids),
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed_seconds": elapsed,
            "observed_rpm": self.requests_succeeded / elapsed * 60.0,
            "observed_tpm": self.total_tokens / elapsed * 60.0,
            "rate_limit_wait_seconds": limiter.total_wait_seconds,
            "rate_limit_reservations": limiter.reservations,
            "effective_rpm": limiter.effective_rpm,
            "effective_tpm": limiter.effective_tpm,
            "token_reservation": limiter.token_reservation,
        }

class AliyunTransport:
    """HTTP transport for figure observations."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_MODEL,
        limiter: SlidingWindowRateLimiter,
        max_retries: int,
        timeout_seconds: float,
        wait_timeout_seconds: int,
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        attempt_ledger: Path | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("API key is empty")
        if model not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported audited model ID: {model}")
        if max_retries < 0:
            raise ValueError("max retries must be non-negative")
        self.api_key = api_key.strip()
        self.model = model
        self.limiter = limiter
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.wait_timeout_seconds = wait_timeout_seconds
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.attempt_ledger = attempt_ledger
        self.ledger_lock = asyncio.Lock()
        self.metrics = TransportMetrics()
        self.active_requests = 0
        self.idle_event = asyncio.Event()
        self.idle_event.set()
        self.fatal_error: AuthenticationConfigurationError | None = None

    async def post_json(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        base_url: str,
        payload: dict[str, Any],
        stage: str,
    ) -> tuple[dict[str, Any], str, dict[str, Any]]:
        request_payload = convert_response_format(
            payload,
            stage,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        figure_id = extract_figure_id(payload)
        fingerprints = request_fingerprints(payload, request_payload)
        if self.fatal_error is not None:
            raise self.fatal_error
        endpoint = normalize_base_url(base_url) + "/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Wait-Timeout": str(self.wait_timeout_seconds),
        }
        last_error: ApiTransportError | None = None
        parent_attempt_id: str | None = None
        invalid_complete_response_counts: Counter[str] = Counter()
        for attempt in range(self.max_retries + 1):
            attempt_id = str(uuid.uuid4())
            reservation_id = await self.limiter.acquire()
            attempt_started = time.monotonic()
            self.metrics.requests_started += 1
            self.metrics.stage_counts[stage] += 1
            entered_request = False
            try:
                if self.fatal_error is not None:
                    raise self.fatal_error
                async with semaphore:
                    if self.fatal_error is not None:
                        raise self.fatal_error
                    self.active_requests += 1
                    entered_request = True
                    self.idle_event.clear()
                    response = await client.post(
                        endpoint,
                        headers=headers,
                        json=request_payload,
                        timeout=self.timeout_seconds,
                    )
            except AuthenticationConfigurationError:
                raise
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_error = ApiTransportError(
                    f"{type(exc).__name__}: {redact_text(exc)}",
                    retryable=True,
                    attempts=attempt + 1,
                )
                await self.record_attempt(
                    attempt_id=attempt_id,
                    parent_attempt_id=parent_attempt_id,
                    figure_id=figure_id,
                    stage=stage,
                    attempt=attempt + 1,
                    outcome="network_error",
                    elapsed_seconds=time.monotonic() - attempt_started,
                    retryable=True,
                    error_type=type(exc).__name__,
                    **fingerprints,
                )
                if attempt < self.max_retries:
                    parent_attempt_id = attempt_id
                    self.metrics.retry_attempts += 1
                    await asyncio.sleep(min(60.0, 1.0 * (2**attempt)) + random.random())
                    continue
                break
            finally:
                if entered_request:
                    self.active_requests -= 1
                    if self.active_requests == 0:
                        self.idle_event.set()

            # Failed or malformed responses have no trustworthy usage value.
            # Their conservative reservation remains in the active TPM window;
            # only a successful response reconciles its exact reservation below.
            self.metrics.status_counts[str(response.status_code)] += 1
            code, message, request_id = extract_error_metadata(response)
            response_body = bytes(response.content)
            capture = _CURRENT_PROVIDER_RESPONSE_CAPTURE.get()
            if capture is not None:
                capture.observe(
                    figure_id=figure_id,
                    stage=stage,
                    attempt=attempt + 1,
                    outcome=(
                        "http_success_response"
                        if response.status_code < 400
                        else "http_error_response"
                    ),
                    response_body=response_body,
                    status_code=response.status_code,
                    request_id=request_id,
                    error_code=code,
                    attempt_id=attempt_id,
                )
            if request_id and len(self.metrics.request_ids) < 10_000:
                self.metrics.request_ids.append(request_id)
            if response.status_code < 400:
                choice: dict[str, Any] = {}
                raw_text = ""
                try:
                    body = response.json()
                    choice = body["choices"][0]
                    raw_text = choice["message"].get("content") or ""
                    usage = body.get("usage") or {}
                    if choice.get("finish_reason") == "length":
                        raise response_format.TruncatedResponseError(stage, raw_text, usage)
                    parsed = normalize_json_mode_contract(
                        response_format.parse_json_object(raw_text), stage
                    )
                except response_format.TruncatedResponseError:
                    await self.record_attempt(
                        attempt_id=attempt_id,
                        parent_attempt_id=parent_attempt_id,
                        figure_id=figure_id,
                        stage=stage,
                        attempt=attempt + 1,
                        outcome="truncated",
                        elapsed_seconds=time.monotonic() - attempt_started,
                        status_code=response.status_code,
                        request_id=request_id,
                        retryable=False,
                        finish_reason="length",
                        raw_response_sha256=hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
                        **fingerprints,
                    )
                    raise
                except Exception as exc:
                    complete_response_sha256 = hashlib.sha256(response_body).hexdigest()
                    invalid_complete_response_counts[complete_response_sha256] += 1
                    identical_invalid_response_count = (
                        invalid_complete_response_counts[complete_response_sha256]
                    )
                    repeated_identical_invalid_response = (
                        identical_invalid_response_count >= 2
                    )
                    last_error = ApiTransportError(
                        f"InvalidSuccessResponse: {redact_text(exc)}",
                        status_code=response.status_code,
                        error_code=code,
                        request_id=request_id,
                        retryable=not repeated_identical_invalid_response,
                        attempts=attempt + 1,
                    )
                    await self.record_attempt(
                        attempt_id=attempt_id,
                        parent_attempt_id=parent_attempt_id,
                        figure_id=figure_id,
                        stage=stage,
                        attempt=attempt + 1,
                        outcome="invalid_json",
                        elapsed_seconds=time.monotonic() - attempt_started,
                        status_code=response.status_code,
                        request_id=request_id,
                        retryable=not repeated_identical_invalid_response,
                        error_type=type(exc).__name__,
                        finish_reason=choice.get("finish_reason"),
                        raw_response_sha256=hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
                        complete_response_sha256=complete_response_sha256,
                        identical_invalid_response_count=identical_invalid_response_count,
                        retry_stop_reason=(
                            "repeated_identical_invalid_complete_response"
                            if repeated_identical_invalid_response
                            else None
                        ),
                        **fingerprints,
                    )
                    if (
                        not repeated_identical_invalid_response
                        and attempt < self.max_retries
                    ):
                        parent_attempt_id = attempt_id
                        self.metrics.retry_attempts += 1
                        await asyncio.sleep(min(60.0, 1.0 * (2**attempt)) + random.random())
                        continue
                    break
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                total_tokens = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)
                self.metrics.requests_succeeded += 1
                self.metrics.prompt_tokens += prompt_tokens
                self.metrics.completion_tokens += completion_tokens
                self.metrics.total_tokens += total_tokens
                await self.limiter.reconcile(reservation_id, total_tokens)
                await self.record_attempt(
                    attempt_id=attempt_id,
                    parent_attempt_id=parent_attempt_id,
                    figure_id=figure_id,
                    stage=stage,
                    attempt=attempt + 1,
                    outcome="success",
                    elapsed_seconds=time.monotonic() - attempt_started,
                    status_code=response.status_code,
                    request_id=request_id,
                    retryable=False,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    finish_reason=choice.get("finish_reason"),
                    raw_response_sha256=hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
                    normalized_result_sha256=canonical_sha256(parsed),
                    **fingerprints,
                )
                return parsed, raw_text, usage

            if code:
                self.metrics.error_code_counts[code] += 1
            retryable = response.status_code in RETRYABLE_STATUS_CODES or code in TRANSIENT_ERROR_CODES
            error_type = AuthenticationConfigurationError if response.status_code in AUTH_STATUS_CODES else ApiTransportError
            last_error = error_type(
                f"HTTP {response.status_code} {code or 'unknown'}: {message}",
                status_code=response.status_code,
                error_code=code,
                request_id=request_id,
                retryable=retryable,
                attempts=attempt + 1,
            )
            await self.record_attempt(
                attempt_id=attempt_id,
                parent_attempt_id=parent_attempt_id,
                figure_id=figure_id,
                stage=stage,
                attempt=attempt + 1,
                outcome="http_error",
                elapsed_seconds=time.monotonic() - attempt_started,
                status_code=response.status_code,
                request_id=request_id,
                error_code=code,
                retryable=retryable,
                **fingerprints,
            )
            if response.status_code in AUTH_STATUS_CODES:
                self.fatal_error = last_error
                raise last_error
            if retryable and attempt < self.max_retries:
                parent_attempt_id = attempt_id
                self.metrics.retry_attempts += 1
                fallback = min(60.0, 1.0 * (2**attempt)) + random.random()
                await asyncio.sleep(retry_after_seconds(response, fallback))
                continue
            break

        self.metrics.requests_failed += 1
        assert last_error is not None
        raise last_error

    async def record_attempt(self, **fields: Any) -> None:
        """Persist bounded per-attempt provenance and never store payloads or keys."""
        if self.attempt_ledger is None:
            return
        record = {
            "schema_version": "1.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "provider": "alibaba_cloud_model_studio",
            "model": self.model,
            "normalization_profile_id": NORMALIZATION_PROFILE_ID,
            "min_pixels": self.min_pixels,
            "max_pixels": self.max_pixels,
            **fields,
        }
        async with self.ledger_lock:
            await asyncio.to_thread(append_ascii_jsonl, self.attempt_ledger, record)

    async def validate_endpoint(self, base_url: str) -> dict[str, Any]:
        """Validate credential and endpoint with one bounded model-list request."""
        endpoint = normalize_base_url(base_url) + "/v1/models"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        timeout = min(self.timeout_seconds, 60.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                response = await client.get(endpoint, headers=headers)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                raise AuthenticationConfigurationError(
                    f"EndpointValidationNetworkError: {redact_text(exc)}",
                    retryable=False,
                ) from exc
        code, message, request_id = extract_error_metadata(response)
        if response.status_code >= 400:
            raise AuthenticationConfigurationError(
                f"Endpoint validation failed with HTTP {response.status_code} {code or 'unknown'}: {message}",
                status_code=response.status_code,
                error_code=code,
                request_id=request_id,
                retryable=False,
            )
        try:
            body = response.json()
        except Exception as exc:
            raise AuthenticationConfigurationError(
                f"Endpoint validation returned invalid JSON: {redact_text(exc)}",
                status_code=response.status_code,
                request_id=request_id,
                retryable=False,
            ) from exc
        available = {
            str(item.get("id") or "")
            for item in body.get("data", [])
            if isinstance(item, dict)
        } if isinstance(body, dict) else set()
        return {
            "status_code": response.status_code,
            "request_id": request_id,
            "requested_model_visible": self.model in available,
            "model_count": len(available),
        }

    async def wait_until_idle(self) -> None:
        await self.idle_event.wait()
