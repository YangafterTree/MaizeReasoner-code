#!/usr/bin/env python3
"""Build ordered evidence inputs in every maizeKG paper content folder."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_DATABASE_ROOT = (
    PROJECT_ROOT / "paper_database"
)
DEFAULT_REPORT = (
    PROJECT_ROOT / "runs/points/input_summary.json"
)
TEXT_SOURCES = (
    ("title", "title.txt"),
    ("abstract", "abstract.txt"),
    ("full_text", "full_text.txt"),
)
SOURCE_ORDER = tuple(source for source, _ in TEXT_SOURCES) + ("figure",)
PAPER_ID_RE = re.compile(r"^A\d{12}$")
TEXT_SENTENCE_ID_RE = re.compile(r"^A\d{12}L\d{4,}$")
FIGURE_ID_RE = re.compile(r"^A\d{12}P\d{4}$")
FIGURE_EVIDENCE_ID_RE = re.compile(r"^A\d{12}P\d{4}E\d{4,}$")
TEXT_LINE_RE = re.compile(r"^\[([^\]]+)]\s*(.+?)\s*$")
OBSERVATION_SUFFIX = "_qwen35_397b_single_pass_observation.json"
COMMIT_SUFFIX = "_qwen35_397b_single_pass_commit.json"
NON_ENGLISH_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff"
    r"\u0400-\u052f\u0590-\u05ff\u0900-\u0dff"
    r"\u0e00-\u0e7f\u3040-\u30ff\uac00-\ud7af]"
)


@dataclass
class PaperResult:
    paper_id: str
    status: str
    record_count: int = 0
    title_count: int = 0
    abstract_count: int = 0
    full_text_count: int = 0
    figure_count: int = 0
    figure_claim_count: int = 0
    figure_description_fallback_count: int = 0
    not_scientific_figure_count: int = 0
    needs_review_figure_count: int = 0
    non_english_record_count: int = 0
    input_sha256: str = ""
    expected_input_sha256: str = ""
    error: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, default=DEFAULT_DATABASE_ROOT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=250)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--paper-id", action="append", default=[])
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def find_single_file(folder: Path, suffix: str) -> Path:
    matches = sorted(folder.glob(f"*{suffix}"))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one file ending with {suffix} in {folder}; "
            f"found {len(matches)}"
        )
    return matches[0]


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_records(records: Iterable[dict[str, str]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
        digest.update(b"\n")
    return digest.hexdigest()


def parse_text_records(paper_id: str, text_root: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for source, filename in TEXT_SOURCES:
        path = text_root / filename
        if not path.is_file():
            raise ValueError(f"Missing text source: {path}")
        for line_number, raw_line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            line = raw_line.strip()
            if not line:
                continue
            match = TEXT_LINE_RE.fullmatch(line)
            if not match:
                raise ValueError(
                    f"Malformed text record in {path.name}:{line_number}: {line[:160]}"
                )
            sentence_id, text = match.groups()
            if not TEXT_SENTENCE_ID_RE.fullmatch(sentence_id):
                raise ValueError(f"Invalid text sentence ID: {sentence_id}")
            if not sentence_id.startswith(f"{paper_id}L"):
                raise ValueError(f"Text sentence ID belongs to another paper: {sentence_id}")
            if sentence_id in seen:
                raise ValueError(f"Duplicate text sentence ID: {sentence_id}")
            seen.add(sentence_id)
            records.append(
                {
                    "paper_id": paper_id,
                    "sentence_id": sentence_id,
                    "source": source,
                    "text": text,
                }
            )
    if not any(record["source"] == "title" for record in records):
        raise ValueError(f"No title record found for {paper_id}")
    return records


def parse_figure_records(
    paper_id: str, figure_root: Path
) -> tuple[list[dict[str, str]], int, Counter[str]]:
    success_path = figure_root / "_SUCCESS.json"
    if not success_path.is_file():
        raise ValueError(f"Missing figure success marker: {success_path}")
    success = load_json(success_path)
    created_count = int(success.get("created_figures") or 0)
    source_count = int(success.get("source_figures") or 0)
    problem_count = int(success.get("problem_count") or 0)
    if created_count < 0 or source_count != created_count or problem_count != 0:
        raise ValueError(
            f"Incomplete figure success marker: source={source_count}, "
            f"created={created_count}, problems={problem_count}"
        )

    figure_dirs = sorted(
        path
        for path in figure_root.iterdir()
        if path.is_dir() and FIGURE_ID_RE.fullmatch(path.name)
    )
    if len(figure_dirs) != created_count:
        raise ValueError(
            f"Figure directory count mismatch: expected {created_count}, "
            f"found {len(figure_dirs)}"
        )

    records: list[dict[str, str]] = []
    seen: set[str] = set()
    status_counts: Counter[str] = Counter()
    for figure_dir in figure_dirs:
        figure_id = figure_dir.name
        if not figure_id.startswith(f"{paper_id}P"):
            raise ValueError(f"Figure belongs to another paper: {figure_id}")
        png_path = figure_dir / f"{figure_id}.png"
        if not png_path.is_file() or png_path.stat().st_size <= 0:
            raise ValueError(f"Missing or empty figure PNG: {png_path}")

        commit_path = find_single_file(figure_dir, COMMIT_SUFFIX)
        observation_path = find_single_file(figure_dir, OBSERVATION_SUFFIX)
        commit = load_json(commit_path)
        observation = load_json(observation_path)
        if commit.get("status") != "committed_success":
            raise ValueError(f"Figure commit is not successful: {commit_path}")
        if commit.get("paper_id") != paper_id or commit.get("figure_id") != figure_id:
            raise ValueError(f"Figure commit identifiers do not match: {commit_path}")
        analysis_status = str(observation.get("analysis_status") or "")
        if analysis_status not in {"complete", "needs_review", "not_scientific"}:
            raise ValueError(
                f"Unsupported figure analysis status '{analysis_status}': "
                f"{observation_path}"
            )
        status_counts[analysis_status] += 1
        if (
            observation.get("paper_id") != paper_id
            or observation.get("figure_id") != figure_id
        ):
            raise ValueError(
                f"Figure observation identifiers do not match: {observation_path}"
            )
        claims = observation.get("scientific_claims")
        if not isinstance(claims, list):
            raise ValueError(f"Figure scientific_claims is not an array: {observation_path}")
        if analysis_status == "complete" and not claims:
            raise ValueError(f"Complete figure has no scientific claims: {observation_path}")
        if analysis_status == "not_scientific" and claims:
            raise ValueError(
                f"Non-scientific figure unexpectedly has scientific claims: {observation_path}"
            )
        for claim in claims:
            if not isinstance(claim, dict):
                raise ValueError(f"Malformed figure claim: {observation_path}")
            sentence_id = str(claim.get("evidence_id") or "").strip()
            text = str(claim.get("claim") or "").strip()
            if not FIGURE_EVIDENCE_ID_RE.fullmatch(sentence_id):
                raise ValueError(f"Invalid figure evidence ID: {sentence_id}")
            if not sentence_id.startswith(f"{figure_id}E"):
                raise ValueError(f"Figure evidence belongs to another figure: {sentence_id}")
            if not text or sentence_id in seen:
                raise ValueError(f"Empty or duplicate figure evidence: {sentence_id}")
            seen.add(sentence_id)
            records.append(
                {
                    "paper_id": paper_id,
                    "sentence_id": sentence_id,
                    "source": "figure",
                    "figure_id": figure_id,
                    "text": text,
                }
            )
        if analysis_status == "needs_review" and not claims:
            visible_structure = str(observation.get("visible_structure") or "").strip()
            if not visible_structure:
                raise ValueError(
                    f"Needs-review figure has no visible structure: {observation_path}"
                )
            sentence_id = f"{figure_id}E0001"
            if sentence_id in seen:
                raise ValueError(f"Duplicate fallback figure evidence: {sentence_id}")
            seen.add(sentence_id)
            records.append(
                {
                    "paper_id": paper_id,
                    "sentence_id": sentence_id,
                    "source": "figure",
                    "figure_id": figure_id,
                    "figure_text_type": "visible_structure_fallback",
                    "analysis_status": analysis_status,
                    "text": visible_structure,
                }
            )
            status_counts["visible_structure_fallback"] += 1
    return records, created_count, status_counts


def write_jsonl_atomic(path: Path, records: Iterable[dict[str, str]]) -> str:
    temporary = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    )
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                )
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        digest = sha256_path(temporary)
        if path.is_file() and sha256_path(path) == digest:
            temporary.unlink()
            return "unchanged"
        temporary.replace(path)
        return "written"
    finally:
        temporary.unlink(missing_ok=True)


def process_paper(paper_dir: Path, audit_only: bool) -> PaperResult:
    paper_id = paper_dir.name
    try:
        if not PAPER_ID_RE.fullmatch(paper_id):
            raise ValueError(f"Invalid paper directory name: {paper_id}")
        content_root = paper_dir / "content"
        text_records = parse_text_records(paper_id, content_root / "text")
        figure_records, figure_count, figure_status_counts = parse_figure_records(
            paper_id, content_root / "figure"
        )
        records = text_records + figure_records
        sentence_ids = [record["sentence_id"] for record in records]
        if len(sentence_ids) != len(set(sentence_ids)):
            raise ValueError(f"Duplicate sentence IDs across sources for {paper_id}")
        source_counts = Counter(record["source"] for record in records)
        observed_order = [SOURCE_ORDER.index(record["source"]) for record in records]
        if observed_order != sorted(observed_order):
            raise ValueError(f"Source order is invalid for {paper_id}")
        non_english_count = sum(
            bool(NON_ENGLISH_RE.search(record["text"])) for record in records
        )

        input_path = content_root / "point_inputs.jsonl"
        expected_digest = sha256_records(records)
        if audit_only:
            if input_path.is_file():
                digest = sha256_path(input_path)
                status = (
                    "audited_match"
                    if digest == expected_digest
                    else "audited_mismatch"
                )
            else:
                status = "audited_missing"
                digest = ""
        else:
            status = write_jsonl_atomic(input_path, records)
            digest = sha256_path(input_path)
            if digest != expected_digest:
                raise ValueError(f"Point input hash mismatch for {paper_id}")
        return PaperResult(
            paper_id=paper_id,
            status=status,
            record_count=len(records),
            title_count=source_counts["title"],
            abstract_count=source_counts["abstract"],
            full_text_count=source_counts["full_text"],
            figure_count=figure_count,
            figure_claim_count=source_counts["figure"],
            figure_description_fallback_count=figure_status_counts[
                "visible_structure_fallback"
            ],
            not_scientific_figure_count=figure_status_counts["not_scientific"],
            needs_review_figure_count=figure_status_counts["needs_review"],
            non_english_record_count=non_english_count,
            input_sha256=digest,
            expected_input_sha256=expected_digest,
        )
    except Exception as exc:  # noqa: BLE001
        return PaperResult(
            paper_id=paper_id,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )


def build_report(
    args: argparse.Namespace, results: list[PaperResult], started_at: str
) -> dict[str, Any]:
    status_counts = Counter(result.status for result in results)
    source_counts = {
        "title": sum(result.title_count for result in results),
        "abstract": sum(result.abstract_count for result in results),
        "full_text": sum(result.full_text_count for result in results),
        "figure": sum(result.figure_claim_count for result in results),
    }
    failures = [
        {"paper_id": result.paper_id, "error": result.error}
        for result in results
        if result.status == "failed"
    ]
    return {
        "schema_version": "1.1",
        "started_at_utc": started_at,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "audit_only" if args.audit_only else "write",
        "database_root": str(args.database_root.resolve()),
        "paper_count": len(results),
        "successful_paper_count": len(results) - len(failures),
        "failed_paper_count": len(failures),
        "missing_input_paper_count": status_counts["audited_missing"],
        "mismatched_input_paper_count": status_counts["audited_mismatch"],
        "zero_figure_paper_count": sum(
            result.status != "failed" and result.figure_count == 0
            for result in results
        ),
        "figure_description_fallback_count": sum(
            result.figure_description_fallback_count for result in results
        ),
        "not_scientific_figure_count": sum(
            result.not_scientific_figure_count for result in results
        ),
        "needs_review_figure_count": sum(
            result.needs_review_figure_count for result in results
        ),
        "record_count": sum(result.record_count for result in results),
        "source_counts": source_counts,
        "non_english_record_count": sum(
            result.non_english_record_count for result in results
        ),
        "status_counts": dict(sorted(status_counts.items())),
        "failures": failures,
    }


def main() -> int:
    args = parse_args()
    if args.workers <= 0 or args.progress_every <= 0:
        raise SystemExit("workers and progress-every must be positive")
    papers_root = args.database_root / "papers"
    if not papers_root.is_dir():
        raise SystemExit(f"Missing papers root: {papers_root}")
    with os.scandir(papers_root) as entries:
        paper_dirs = sorted(
            Path(entry.path)
            for entry in entries
            if entry.is_dir(follow_symlinks=False)
            and PAPER_ID_RE.fullmatch(entry.name)
        )
    if args.paper_id:
        requested = set(args.paper_id)
        paper_dirs = [path for path in paper_dirs if path.name in requested]
        found = {path.name for path in paper_dirs}
        missing = sorted(requested - found)
        if missing:
            raise SystemExit(f"Requested paper IDs were not found: {missing}")
    if not paper_dirs:
        raise SystemExit("No paper directories selected")
    print(
        f"selected_papers={len(paper_dirs)} workers={args.workers} "
        f"mode={'audit_only' if args.audit_only else 'write'}",
        flush=True,
    )

    started_at = datetime.now(timezone.utc).isoformat()
    results: list[PaperResult] = []
    total_papers = len(paper_dirs)
    paper_iterator = iter(paper_dirs)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures: dict[Future[PaperResult], str] = {}

        def submit_next() -> bool:
            try:
                path = next(paper_iterator)
            except StopIteration:
                return False
            futures[executor.submit(process_paper, path, args.audit_only)] = path.name
            return True

        for _ in range(min(total_papers, args.workers * 2)):
            submit_next()
        print(f"initial_tasks_submitted={len(futures)}", flush=True)
        completed = 0
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                futures.pop(future)
                result = future.result()
                results.append(result)
                completed += 1
                if (
                    completed == 1
                    or completed % args.progress_every == 0
                    or completed == total_papers
                ):
                    failures = sum(item.status == "failed" for item in results)
                    print(
                        f"processed={completed}/{total_papers} failures={failures} "
                        f"paper_id={result.paper_id} status={result.status}",
                        flush=True,
                    )
                submit_next()
    results.sort(key=lambda item: item.paper_id)
    report = build_report(args, results, started_at)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "failures"}, sort_keys=True))
    if report["failed_paper_count"]:
        print(json.dumps({"failures": report["failures"][:20]}, sort_keys=True))
    audit_input_problem_count = 0
    if args.audit_only:
        audit_input_problem_count = (
            report["missing_input_paper_count"]
            + report["mismatched_input_paper_count"]
        )
    return 1 if report["failed_paper_count"] or audit_input_problem_count else 0


if __name__ == "__main__":
    sys.exit(main())
