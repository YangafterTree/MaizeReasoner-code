#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Review ambiguous JCR Q1 maize articles and write admission decisions."""

from __future__ import annotations

from pathlib import Path
import sys

import argparse
import asyncio
import csv
import html
import json
import os
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable

from openai import AsyncOpenAI


TRUE_VALUES = {"true", "1", "yes", "y", "t"}
HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

VALID_DECISIONS = {"INCLUDED", "EXCLUDED", "UNCERTAIN"}
VALID_TRI = {"YES", "NO", "UNCERTAIN"}
VALID_CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}
VALID_EXCLUSION_CATEGORIES = {
    "NONE",
    "NOT_ORIGINAL_RESEARCH",
    "MAIZE_NOT_PRIMARY_SUBJECT",
    "POSTHARVEST_PROCESSING",
    "FOOD_PROCESSING",
    "ANIMAL_FEEDING",
    "MATERIALS_OR_CHEMICAL_ENGINEERING",
    "ENERGY_OR_BIOREFINERY",
    "MACHINERY_OR_GENERAL_ENGINEERING",
    "TRADE_ECONOMICS_POLICY",
    "MAIZE_ONLY_BACKGROUND_OR_RAW_MATERIAL",
    "INSUFFICIENT_INFORMATION",
    "OTHER",
}

SYSTEM_PROMPT = r"""
You are a plant-science and agricultural-science paper screener. Determine
strictly whether each paper is original research on living maize biology.

Use only the supplied title and abstract. Do not use outside knowledge or infer
missing information. Return valid JSON only, with no Markdown, code fences, or
additional commentary. All natural-language output must be in English.

[All inclusion criteria must be satisfied]
1. The paper reports original research, not a narrative or systematic review,
   meta-analysis, perspective, editorial, commentary, correction, retraction
   notice, or purely bibliometric study.
2. Maize (corn, Zea mays) is one of the primary research subjects, rather than
   being mentioned only as background, a data example, a raw-material item, or
   a minor control.
3. The main findings have biological relevance to living maize.

[In-scope research]
- Maize growth, development, flowering, roots, leaves, stems, tassels, ears,
  silks, or pollen.
- Germination of viable seed; seedlings; embryos; endosperm; kernel formation,
  development, and filling.
- Genetics, genomics, breeding, gene expression, epigenetics, metabolism,
  physiology, or biochemistry.
- Maize biological responses to nitrogen, phosphorus, potassium, water,
  drought, salinity, heat, cold, flooding, shade, pollutants, or similar
  conditions.
- Diseases, pests, weed competition, rhizosphere processes, microbiomes,
  mycorrhizae, and other biological interactions.
- Field or greenhouse management studies when the main outcomes concern maize
  growth, phenotype, physiology, yield formation, or another maize biological
  response.
- Maize phenotyping, image phenotyping, remote-sensing phenotyping, and
  high-throughput phenotyping when maize phenotypes or biological conclusions
  are the primary result.
- Multi-crop studies only when maize is a substantive subject and identifiable
  maize-specific results are reported.

[Research that must be excluded]
- Postharvest storage; processing of mature grain; starch modification; food
  processing; beverages; cooking; extrusion; rheology; or food formulation.
- Animal-feeding studies whose main outcomes are growth, digestion, health, or
  production performance in poultry, pigs, cattle, rodents, fish, or other
  animals.
- Materials, adsorbents, films, plastics, hydrogels, catalysts, electrodes,
  construction materials, or chemical engineering.
- Biofuel, pyrolysis, gasification, biorefinery, ethanol production, or other
  energy processes.
- Agricultural machinery, harvesters, robots, path planning, nozzles, or other
  engineering studies without maize biological responses as the main outcome.
- Maize trade, consumption, markets, prices, supply chains, economics, policy,
  or global production trends.
- Studies using maize only as background, raw material, a data example, or a
  secondary comparator.
- Processing-quality studies on harvested kernels. Kernel development and
  filling on living plants remain in scope.

[Decision rules]
- If the title and abstract provide insufficient information, return UNCERTAIN;
  do not guess.
- A mention of maize, corn, or Zea mays alone does not justify inclusion.
- A mention of growth, yield, or production alone does not justify inclusion;
  verify that the result concerns maize-plant growth, yield formation, or a
  biological response.
- INCLUDED requires maize_primary_subject=YES, living_maize_biology=YES,
  original_research=YES, and exclusion_category=NONE.
- evidence_en must summarize the supporting title or abstract evidence in one
  concise English sentence.
- confidence is a screening-confidence level, not a statistical probability.

Output JSON format:
{
  "items": [
    {
      "record_key": "input record identifier, returned unchanged",
      "decision": "INCLUDED",
      "maize_primary_subject": "YES",
      "living_maize_biology": "YES",
      "original_research": "YES",
      "exclusion_category": "NONE",
      "evidence_en": "The study examines maize root growth and nitrogen uptake under nitrogen deficiency.",
      "confidence": "HIGH"
    }
  ]
}

decision must be one of:
INCLUDED, EXCLUDED, UNCERTAIN

maize_primary_subject, living_maize_biology, and original_research must be one of:
YES, NO, UNCERTAIN

confidence must be one of:
HIGH, MEDIUM, LOW

exclusion_category must be one of:
NONE
NOT_ORIGINAL_RESEARCH
MAIZE_NOT_PRIMARY_SUBJECT
POSTHARVEST_PROCESSING
FOOD_PROCESSING
ANIMAL_FEEDING
MATERIALS_OR_CHEMICAL_ENGINEERING
ENERGY_OR_BIOREFINERY
MACHINERY_OR_GENERAL_ENGINEERING
TRADE_ECONOMICS_POLICY
MAIZE_ONLY_BACKGROUND_OR_RAW_MATERIAL
INSUFFICIENT_INFORMATION
OTHER
"""


def clean_text(value: Any) -> str:
    text = html.unescape(str(value or ""))
    return " ".join(text.replace("\x00", " ").split())


def contains_han(value: str) -> bool:
    return bool(HAN_RE.search(value))


def is_true(value: Any) -> bool:
    return clean_text(value).lower() in TRUE_VALUES


def record_key(row: dict[str, str]) -> str:
    return (
        clean_text(row.get("record_key"))
        or clean_text(row.get("doi"))
        or clean_text(row.get("openalex_id"))
    )


def read_input(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    output: list[dict[str, str]] = []
    seen: set[str] = set()

    for row in rows:
        # The input should already contain only Q1 papers; guard again if the column exists.
        if "jcr_q1_match" in row and not is_true(row.get("jcr_q1_match")):
            continue

        key = record_key(row)
        if not key or key in seen:
            continue

        seen.add(key)
        item = dict(row)
        item["record_key"] = key
        output.append(item)

    return output


def chunked(
    rows: list[dict[str, str]],
    size: int,
) -> Iterable[list[dict[str, str]]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def make_user_prompt(
    batch: list[dict[str, str]],
    max_abstract_chars: int,
) -> str:
    papers: list[dict[str, str]] = []

    for row in batch:
        abstract = clean_text(row.get("abstract"))
        if len(abstract) > max_abstract_chars:
            abstract = abstract[:max_abstract_chars] + " [abstract truncated]"

        papers.append(
            {
                "record_key": row["record_key"],
                "title": clean_text(row.get("title")),
                "abstract": abstract,
            }
        )

    return (
        "Evaluate each paper independently; do not let one paper influence another. "
        "Return one valid JSON object whose items array maps one-to-one to the input. "
        "Return every record_key unchanged, with no missing, duplicate, or added keys.\n\n"
        + json.dumps(papers, ensure_ascii=False)
    )


def normalize_result(item: Any, expected_keys: set[str]) -> dict[str, str]:
    if not isinstance(item, dict):
        raise ValueError("A result item is not a JSON object.")

    result = {
        "record_key": clean_text(item.get("record_key")),
        "decision": clean_text(item.get("decision")).upper(),
        "maize_primary_subject": clean_text(
            item.get("maize_primary_subject")
        ).upper(),
        "living_maize_biology": clean_text(
            item.get("living_maize_biology")
        ).upper(),
        "original_research": clean_text(
            item.get("original_research")
        ).upper(),
        "exclusion_category": clean_text(
            item.get("exclusion_category")
        ).upper(),
        "evidence_en": clean_text(
            item.get("evidence_en") or item.get("evidence_zh")
        ),
        "confidence": clean_text(item.get("confidence")).upper(),
    }

    key = result["record_key"]
    if key not in expected_keys:
        raise ValueError(f"The response contains an unknown record_key: {key!r}")

    if result["decision"] not in VALID_DECISIONS:
        raise ValueError(f"Invalid decision: {result['decision']!r}")

    for field in (
        "maize_primary_subject",
        "living_maize_biology",
        "original_research",
    ):
        if result[field] not in VALID_TRI:
            raise ValueError(f"Invalid {field}: {result[field]!r}")

    if result["confidence"] not in VALID_CONFIDENCE:
        raise ValueError(f"Invalid confidence: {result['confidence']!r}")

    if result["exclusion_category"] not in VALID_EXCLUSION_CATEGORIES:
        raise ValueError(
            f"Invalid exclusion_category: {result['exclusion_category']!r}"
        )

    if not result["evidence_en"]:
        raise ValueError("evidence_en is empty.")
    if contains_han(result["evidence_en"]):
        raise ValueError("evidence_en contains Chinese characters.")

    if result["decision"] == "INCLUDED":
        consistent = (
            result["maize_primary_subject"] == "YES"
            and result["living_maize_biology"] == "YES"
            and result["original_research"] == "YES"
            and result["exclusion_category"] == "NONE"
        )
        if not consistent:
            raise ValueError(f"INCLUDED has inconsistent criteria: {key}")

    if result["decision"] == "UNCERTAIN" and result["confidence"] == "HIGH":
        raise ValueError(f"UNCERTAIN must not have HIGH confidence: {key}")

    return result


def parse_response(
    content: str,
    batch: list[dict[str, str]],
) -> list[dict[str, str]]:
    payload = json.loads(content)

    if not isinstance(payload, dict):
        raise ValueError("The top-level response is not a JSON object.")

    items = payload.get("items")
    if not isinstance(items, list):
        raise ValueError("The JSON response does not contain an items array.")

    expected_order = [row["record_key"] for row in batch]
    expected_keys = set(expected_order)

    normalized = [
        normalize_result(item, expected_keys)
        for item in items
    ]

    returned_keys = [item["record_key"] for item in normalized]

    if len(normalized) != len(batch):
        raise ValueError(
            f"Expected {len(batch)} items, received {len(normalized)}."
        )

    if set(returned_keys) != expected_keys:
        missing = sorted(expected_keys - set(returned_keys))
        extra = sorted(set(returned_keys) - expected_keys)
        raise ValueError(f"record_key mismatch: missing={missing}, extra={extra}")

    if len(returned_keys) != len(set(returned_keys)):
        raise ValueError("The response contains duplicate record_key values.")

    by_key = {item["record_key"]: item for item in normalized}
    return [by_key[key] for key in expected_order]


def append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(obj, ensure_ascii=False) + "\n")
        handle.flush()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # Ignore an incomplete final line after forced shutdown; it will be retried.
                continue
    return rows


def completed_keys(path: Path) -> set[str]:
    return {
        clean_text(row.get("record_key"))
        for row in load_jsonl(path)
        if clean_text(row.get("record_key"))
    }


def usage_dict(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_prompt_tokens": 0,
        }

    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", 0) or 0)

    cached = 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is not None:
        cached = int(getattr(details, "cached_tokens", 0) or 0)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_prompt_tokens": cached,
    }


async def call_deepseek(
    client: AsyncOpenAI,
    model: str,
    batch: list[dict[str, str]],
    max_abstract_chars: int,
    max_tokens: int,
    max_retries: int,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    prompt = make_user_prompt(batch, max_abstract_chars)
    last_error = ""

    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
                extra_body={
                    "thinking": {"type": "disabled"},

                },
            )

            content = response.choices[0].message.content or ""
            if not content.strip():
                raise ValueError("The API returned empty content.")

            finish_reason = response.choices[0].finish_reason
            if finish_reason == "length":
                raise ValueError("The JSON response was truncated by max_tokens.")

            return parse_response(content, batch), usage_dict(response)

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt + 1 >= max_retries:
                break

            delay = min(60.0, (2 ** attempt) + random.random())
            await asyncio.sleep(delay)

    raise RuntimeError(last_error or "Unknown API error.")


async def process_batch_resilient(
    client: AsyncOpenAI,
    model: str,
    batch: list[dict[str, str]],
    max_abstract_chars: int,
    max_tokens: int,
    max_retries: int,
) -> list[
    tuple[
        list[dict[str, str]],
        list[dict[str, str]],
        dict[str, int] | None,
        str | None,
    ]
]:
    """Split repeatedly failing batches and return (input, results, usage, error)."""
    try:
        results, usage = await call_deepseek(
            client=client,
            model=model,
            batch=batch,
            max_abstract_chars=max_abstract_chars,
            max_tokens=max_tokens,
            max_retries=max_retries,
        )
        return [(batch, results, usage, None)]

    except Exception as exc:
        if len(batch) == 1:
            return [(batch, [], None, f"{type(exc).__name__}: {exc}")]

        middle = len(batch) // 2
        left = await process_batch_resilient(
            client,
            model,
            batch[:middle],
            max_abstract_chars,
            max_tokens,
            max_retries,
        )
        right = await process_batch_resilient(
            client,
            model,
            batch[middle:],
            max_abstract_chars,
            max_tokens,
            max_retries,
        )
        return left + right


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def build_final_outputs(
    inputs: list[dict[str, str]],
    output_dir: Path,
    model: str,
) -> None:
    input_by_key = {row["record_key"]: row for row in inputs}
    result_rows = load_jsonl(output_dir / "review_results.jsonl")

    combined: list[dict[str, Any]] = []

    for result in result_rows:
        key = clean_text(result.get("record_key"))
        source = input_by_key.get(key, {})

        row = {
            "record_key": key,
            "openalex_id": source.get("openalex_id", ""),
            "doi": source.get("doi", ""),
            "title": source.get("title", ""),
            "abstract": source.get("abstract", ""),
            "publication_date": source.get("publication_date", ""),
            "work_type": source.get("work_type", ""),
            "language": source.get("language", ""),
            "journal": source.get("journal", ""),
            "issns": source.get("issns", ""),
            "oa_status": source.get("oa_status", ""),
            "jcr_match_type": source.get("jcr_match_type", ""),
            "decision": result.get("decision", ""),
            "maize_primary_subject": result.get(
                "maize_primary_subject", ""
            ),
            "living_maize_biology": result.get(
                "living_maize_biology", ""
            ),
            "original_research": result.get("original_research", ""),
            "exclusion_category": result.get(
                "exclusion_category", ""
            ),
            "evidence_en": result.get("evidence_en", ""),
            "confidence": result.get("confidence", ""),
            "model": result.get("model", model),
            "reviewed_at_utc": result.get("reviewed_at_utc", ""),
        }

        review_reasons: list[str] = []

        if row["decision"] == "UNCERTAIN":
            review_reasons.append("LLM_UNCERTAIN")
        if row["confidence"] != "HIGH":
            review_reasons.append("NOT_HIGH_CONFIDENCE")
        if not clean_text(row["abstract"]):
            review_reasons.append("NO_ABSTRACT")
        if any(
            row[field] == "UNCERTAIN"
            for field in (
                "maize_primary_subject",
                "living_maize_biology",
                "original_research",
            )
        ):
            review_reasons.append("CRITERION_UNCERTAIN")

        row["needs_human_review"] = str(bool(review_reasons))
        row["human_review_reason"] = ";".join(
            sorted(set(review_reasons))
        )
        row["human_final_decision"] = ""
        row["human_review_note"] = ""

        combined.append(row)

    fields = [
        "record_key",
        "openalex_id",
        "doi",
        "title",
        "abstract",
        "publication_date",
        "work_type",
        "language",
        "journal",
        "issns",
        "oa_status",
        "jcr_match_type",
        "decision",
        "maize_primary_subject",
        "living_maize_biology",
        "original_research",
        "exclusion_category",
        "evidence_en",
        "confidence",
        "needs_human_review",
        "human_review_reason",
        "human_final_decision",
        "human_review_note",
        "model",
        "reviewed_at_utc",
    ]

    write_csv(output_dir / "review_results.csv", combined, fields)
    write_csv(
        output_dir / "llm_included.csv",
        [row for row in combined if row["decision"] == "INCLUDED"],
        fields,
    )
    write_csv(
        output_dir / "llm_excluded.csv",
        [row for row in combined if row["decision"] == "EXCLUDED"],
        fields,
    )
    write_csv(
        output_dir / "human_review_queue.csv",
        [
            row
            for row in combined
            if row["needs_human_review"] == "True"
        ],
        fields,
    )

    usages = load_jsonl(output_dir / "api_usage.jsonl")
    prompt_tokens = sum(
        int(row.get("prompt_tokens", 0) or 0)
        for row in usages
    )
    cached_tokens = sum(
        int(row.get("cached_prompt_tokens", 0) or 0)
        for row in usages
    )
    completion_tokens = sum(
        int(row.get("completion_tokens", 0) or 0)
        for row in usages
    )
    uncached_tokens = max(prompt_tokens - cached_tokens, 0)


    failures = load_jsonl(output_dir / "failures.jsonl")
    decision_counts = Counter(
        row["decision"]
        for row in combined
    )
    confidence_counts = Counter(
        row["confidence"]
        for row in combined
    )

    summary = {
        "model": model,
        "input_records": len(inputs),
        "completed_records": len(combined),
        "remaining_records": len(inputs) - len(combined),
        "failed_records": len(({row["record_key"] for row in failures} & {row["record_key"] for row in inputs})
                              - {row["record_key"] for row in combined}),
        "decision_counts": dict(decision_counts),
        "confidence_counts": dict(confidence_counts),
        "human_review_queue_count": sum(
            row["needs_human_review"] == "True"
            for row in combined
        ),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "cached_prompt_tokens": cached_tokens,
            "uncached_prompt_tokens": uncached_tokens,
            "completion_tokens": completion_tokens,

        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning": (
            "LLM results are a semantic prescreen. UNCERTAIN, non-high-confidence, "
            "no-abstract, and randomly sampled records still require human review."
        ),
    }

    with (output_dir / "summary.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


async def run(args: argparse.Namespace) -> int:
    input_path = Path(args.input_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "review_results.jsonl"
    failures_path = output_dir / "failures.jsonl"
    usage_path = output_dir / "api_usage.jsonl"

    if args.restart:
        for path in (
            results_path,
            failures_path,
            usage_path,
            output_dir / "review_results.csv",
            output_dir / "llm_included.csv",
            output_dir / "llm_excluded.csv",
            output_dir / "human_review_queue.csv",
            output_dir / "summary.json",
        ):
            if path.exists():
                path.unlink()

    inputs = read_input(input_path)
    inputs.sort(key=lambda row: row["record_key"])

    if args.limit > 0:
        inputs = inputs[: args.limit]

    done = completed_keys(results_path)
    pending = [
        row
        for row in inputs
        if row["record_key"] not in done
    ]

    print(f"Input records: {len(inputs):,}")
    print(f"Already completed: {len(done):,}")
    print(f"Pending records: {len(pending):,}")
    print(f"Model: {args.model}")
    print(f"Batch size: {args.batch_size}")
    print(f"Concurrency: {args.concurrency}")

    if not pending:
        build_final_outputs(inputs, output_dir, args.model)
        print("No pending records.")
        return 0

    client = AsyncOpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=args.timeout,
        max_retries=0,
    )

    semaphore = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    progress_lock = asyncio.Lock()

    batches = list(chunked(pending, args.batch_size))
    processed = 0
    successful = 0
    failed = 0
    start_time = time.monotonic()

    async def worker(
        batch_number: int,
        batch: list[dict[str, str]],
    ) -> None:
        nonlocal processed, successful, failed

        async with semaphore:
            outcomes = await process_batch_resilient(
                client=client,
                model=args.model,
                batch=batch,
                max_abstract_chars=args.max_abstract_chars,
                max_tokens=args.max_tokens,
                max_retries=args.max_retries,
            )

        async with write_lock:
            for source_batch, results, usage, error in outcomes:
                now = datetime.now(timezone.utc).isoformat()

                if error is None:
                    for result in results:
                        result["model"] = args.model
                        result["reviewed_at_utc"] = now
                        append_jsonl(results_path, result)

                    append_jsonl(
                        usage_path,
                        {
                            "batch_number": batch_number,
                            "record_count": len(source_batch),
                            **(usage or {}),
                            "created_at_utc": now,
                        },
                    )
                else:
                    for row in source_batch:
                        append_jsonl(
                            failures_path,
                            {
                                "record_key": row["record_key"],
                                "title": clean_text(row.get("title")),
                                "error": error,
                                "created_at_utc": now,
                            },
                        )

        batch_success = sum(
            len(results)
            for _, results, _, error in outcomes
            if error is None
        )
        batch_failed = sum(
            len(source_batch)
            for source_batch, _, _, error in outcomes
            if error is not None
        )

        async with progress_lock:
            processed += batch_success + batch_failed
            successful += batch_success
            failed += batch_failed

            elapsed = max(time.monotonic() - start_time, 0.001)
            rate = processed / elapsed
            remaining = len(pending) - processed
            eta_minutes = (
                remaining / rate / 60
                if rate > 0
                else 0
            )

            print(
                f"Processed {processed:,}/{len(pending):,} | "
                f"success={successful:,} | failed={failed:,} | "
                f"{rate:.2f} records/s | ETA={eta_minutes:.1f} min"
            )

    tasks = [
        asyncio.create_task(worker(index, batch))
        for index, batch in enumerate(batches, start=1)
    ]

    await asyncio.gather(*tasks)
    await client.close()

    build_final_outputs(inputs, output_dir, args.model)
    print(f"Finished. Summary: {output_dir / 'summary.json'}")

    return 2 if failed else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use DeepSeek-V4-Flash to review ambiguous JCR Q1 "
            "living-maize paper candidates."
        )
    )
    parser.add_argument(
        "--input-csv",
        default="literature/screening/ambiguous_scope.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="literature/screening/review",
    )
    parser.add_argument(
        "--model",
        default="deepseek-v4-flash",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=12,
    )
    parser.add_argument(
        "--max-abstract-chars",
        type=int,
        default=12000,
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2400,
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="For testing only; 0 processes all records.",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Delete existing review outputs and start over.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not os.environ.get("DEEPSEEK_API_KEY"):
        print(
            "Set DEEPSEEK_API_KEY in the environment.",
            file=sys.stderr,
        )
        return 2

    input_path = Path(args.input_csv)
    if not input_path.exists():
        print(
            f"Input file not found: {input_path}",
            file=sys.stderr,
        )
        return 2

    if not 1 <= args.batch_size <= 32:
        print(
            "--batch-size must be between 1 and 32.",
            file=sys.stderr,
        )
        return 2

    if args.concurrency < 1:
        print(
            "--concurrency must be at least 1.",
            file=sys.stderr,
        )
        return 2

    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
