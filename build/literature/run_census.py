#!/usr/bin/env python3
"""
Build an auditable census from:
1. literature/openalex_raw.jsonl;
2. an English normalized 2026 JCR Q1 journal CSV.

The program refuses to report an exact final count while unresolved scope or
required metadata records remain.
"""

from __future__ import annotations

from pathlib import Path
import sys

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from typing import Any, Iterable


START_DATE = "2016-07-01"
END_DATE = "2026-07-01"
ALLOWED_OA_STATUSES = {"diamond", "gold", "hybrid", "green", "bronze"}

LIVE_BIOLOGY_PATTERNS = [
    r"\bzea\s+mays\b", r"\bmaize\b",
    r"\bplant(?:s)?\b", r"\bcrop(?:s)?\b", r"\bseed(?:s)?\b",
    r"\bseedling(?:s)?\b", r"\bgermin(?:ation|ating|ated)\b",
    r"\broot(?:s|ing)?\b", r"\bleaf\b", r"\bleaves\b",
    r"\bstem(?:s)?\b", r"\bshoot(?:s)?\b", r"\btassel(?:s)?\b",
    r"\bear(?:s)?\b", r"\bsilk(?:s)?\b", r"\bpollen\b",
    r"\bkernel(?:s)?\b", r"\bgrain filling\b", r"\bembryo\b",
    r"\bendosperm\b", r"\bmeristem\b", r"\bgrowth\b",
    r"\bdevelopment\b", r"\bphenotyp(?:e|ic|ing)\b",
    r"\bphysiolog(?:y|ical)\b", r"\bphotosynth", r"\bchlorophyll\b",
    r"\btranspir", r"\bstomata", r"\brespiration\b",
    r"\bmetabol(?:ism|ite|ome|omics)\b", r"\benzyme\b",
    r"\bhormone\b", r"\bauxin\b", r"\babscisic\b", r"\bcytokinin\b",
    r"\bethylen", r"\bgibberell", r"\bredox\b", r"\boxidative\b",
    r"\bnitrogen\b", r"\bphosphorus\b", r"\bpotassium\b",
    r"\bnutrient", r"\bdrought\b", r"\bsalinity\b",
    r"\bheat stress\b", r"\bcold stress\b", r"\bwaterlogging\b",
    r"\bflooding\b", r"\bshade\b", r"\bpathogen\b", r"\bdisease\b",
    r"\bresistance\b", r"\bimmune\b", r"\binsect\b", r"\bpest\b",
    r"\bherbivor", r"\brhizosphere\b", r"\bmicrobiome\b",
    r"\bmycorrhiz", r"\bgene\b", r"\bgenetic\b", r"\bgenom",
    r"\btranscript", r"\bproteom", r"\bepigen", r"\bchromatin\b",
    r"\bcrispr\b", r"\bmutant\b", r"\ballele\b", r"\bqtl\b",
    r"\bgwas\b", r"\bbreeding\b", r"\bheterosis\b", r"\binbred\b",
    r"\bhybrid\b", r"\byield\b", r"\bbiomass\b",
    r"\bplant height\b", r"\bleaf angle\b", r"\bfield trial\b",
    r"\bgreenhouse\b",
]

EXCLUSION_PATTERNS = [
    r"\bpostharvest\b", r"\bpost-harvest\b", r"\bstorage quality\b",
    r"\bfood processing\b", r"\bfood product\b",
    r"\bfood formulation\b", r"\bextrusion\b", r"\bextruded\b",
    r"\bbaking\b", r"\bcooking\b", r"\bmicrowave processing\b",
    r"\bgelatinization\b", r"\brheolog", r"\bstarch modification\b",
    r"\bmodified starch\b", r"\bcorn flour\b", r"\bmaize flour\b",
    r"\bcornmeal\b", r"\bpopcorn quality\b", r"\bcorn flakes\b",
    r"\bbeverage\b", r"\boil refining\b", r"\bprotein isolate\b",
    r"\banimal feeding trial\b", r"\bbroiler\b", r"\bpiglet\b",
    r"\bdairy cow\b", r"\brumen\b",
    r"\bdigestibility in (?:rats|mice|pigs|cattle|chickens)\b",
    r"\bsilage fermentation\b", r"\bfermentation quality\b",
    r"\bpackaging film\b", r"\bbiodegradable film\b",
    r"\bcomposite film\b", r"\bnanocomposite\b", r"\bhydrogel\b",
    r"\badsorbent\b", r"\badsorption\b", r"\bcatalyst\b",
    r"\belectrode\b", r"\bbiochar production\b", r"\bpyrolysis\b",
    r"\bgasification\b", r"\bbioethanol production\b",
    r"\bbiorefinery\b", r"\bcellulose hydrolysis\b", r"\bpulp\b",
    r"\bpaper making\b", r"\bconstruction material\b",
    r"\bmechanical propert(?:y|ies)\b", r"\btensile strength\b",
    r"\bmulch film\b", r"\bplastic film\b", r"\brobot path planning\b",
    r"\bspray nozzle\b", r"\bharvester design\b", r"\bsupply chain\b",
    r"\beconomic analysis\b",
]

LIVE_OVERRIDE_PATTERNS = [
    r"\bseed germination\b", r"\bseedling\b", r"\broot growth\b",
    r"\bplant growth\b", r"\bmaize growth\b", r"\bplant response\b",
    r"\bphysiological response\b", r"\bgene expression\b",
    r"\bfield-grown\b", r"\bgreenhouse-grown\b", r"\bphotosynthesis\b",
    r"\bnutrient uptake\b", r"\bdisease resistance\b",
    r"\binsect resistance\b", r"\bgrain filling\b",
    r"\bkernel development\b",
]

NON_ARTICLE_TITLE_PATTERNS = [
    r"\breview\b", r"\bmeta-analysis\b", r"\bbibliometric\b",
    r"\bperspective\b", r"\bcommentary\b",
]


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).lower()
    return re.sub(r"\s+", " ", text).strip()


def normalize_journal(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", normalize_text(value))


def normalize_issn(value: Any) -> str:
    return re.sub(r"[^0-9X]", "", str(value or "").upper())


def extract_issns(value: Any) -> set[str]:
    if value is None:
        return set()
    found = re.findall(r"\b\d{4}-[\dX]{4}\b", str(value).upper())
    return {normalize_issn(item) for item in found}


def reconstruct_abstract(inverted: Any) -> str:
    if not isinstance(inverted, dict):
        return ""
    positions: list[tuple[int, str]] = []
    for token, indices in inverted.items():
        if not isinstance(indices, list):
            continue
        for index in indices:
            if isinstance(index, int):
                positions.append((index, token))
    positions.sort()
    return " ".join(token for _, token in positions)


def contains_any(text: str, patterns: Iterable[str]) -> bool:
    return any(re.search(pattern, text, flags=re.I) for pattern in patterns)


def classify_scope(title: str, abstract: str) -> tuple[str, str]:
    text = normalize_text(f"{title}. {abstract}")
    species_explicit = bool(re.search(r"\bzea\s+mays\b|\bmaize\b", text))
    corn_explicit = bool(re.search(r"\bcorn\b", text))
    live_hits = [
        pattern
        for pattern in LIVE_BIOLOGY_PATTERNS
        if re.search(pattern, text, flags=re.I)
    ]
    exclusion_hits = [
        pattern
        for pattern in EXCLUSION_PATTERNS
        if re.search(pattern, text, flags=re.I)
    ]
    override = contains_any(text, LIVE_OVERRIDE_PATTERNS)
    non_article_like = contains_any(
        normalize_text(title), NON_ARTICLE_TITLE_PATTERNS
    )

    if non_article_like:
        return "EXCLUDED", "Review, meta-analysis, or perspective title signal."

    if exclusion_hits and not override:
        strong_live = len(live_hits) >= 4 and species_explicit
        if not strong_live:
            return (
                "EXCLUDED",
                "Postharvest, food, feed, material, energy, or engineering main-topic signal.",
            )

    if species_explicit and len(live_hits) >= 2:
        return (
            "INCLUDED",
            "Explicit maize or Zea mays signal with living-biological context.",
        )

    if corn_explicit and len(live_hits) >= 4 and not exclusion_hits:
        return (
            "INCLUDED",
            "Corn signal with strong living-plant biological context.",
        )

    if species_explicit or corn_explicit:
        return (
            "AMBIGUOUS",
            "Maize or corn is present, but the primary biological subject cannot be resolved automatically.",
        )

    return "EXCLUDED", "No explicit maize, Zea mays, or corn subject signal."


def work_key(record: dict[str, Any]) -> str:
    doi = normalize_text(record.get("doi")).replace("https://doi.org/", "")
    if doi:
        return f"doi:{doi}"
    openalex_id = normalize_text(record.get("openalex_id"))
    if openalex_id:
        return f"openalex:{openalex_id.rsplit('/', 1)[-1]}"
    title = normalize_text(record.get("title"))
    year = str(record.get("publication_date", ""))[:4]
    digest = hashlib.sha1(f"{title}|{year}".encode("utf-8")).hexdigest()
    return f"title:{digest}"


def source_metadata(work: dict[str, Any]) -> tuple[str, set[str]]:
    journal = ""
    issns: set[str] = set()

    locations = []
    primary = work.get("primary_location")
    if isinstance(primary, dict):
        locations.append(primary)
    for location in work.get("locations") or []:
        if isinstance(location, dict):
            locations.append(location)
    best = work.get("best_oa_location")
    if isinstance(best, dict):
        locations.append(best)

    for location in locations:
        source = location.get("source") or {}
        if not journal and source.get("display_name"):
            journal = str(source["display_name"])
        issns |= extract_issns(source.get("issn"))
        issn_l = source.get("issn_l")
        if issn_l:
            normalized = normalize_issn(issn_l)
            if normalized:
                issns.add(normalized)

    return journal, issns


def best_oa_url(work: dict[str, Any]) -> str:
    open_access = work.get("open_access") or {}
    if open_access.get("oa_url"):
        return str(open_access["oa_url"])
    best = work.get("best_oa_location") or {}
    return str(best.get("pdf_url") or best.get("landing_page_url") or "")


def load_jcr(path: Path) -> tuple[set[str], set[str]]:
    issns: set[str] = set()
    journal_titles: set[str] = set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "journal_title",
            "issn_normalized",
            "eissn_normalized",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"JCR CSV is missing required columns: {sorted(missing)}"
            )
        for row in reader:
            for column in ("issn_normalized", "eissn_normalized"):
                value = normalize_issn(row.get(column))
                if value:
                    issns.add(value)
            title = normalize_journal(row.get("journal_title"))
            if title:
                journal_titles.add(title)
    return issns, journal_titles


def load_decisions(path: Path | None) -> dict[str, tuple[str, str]]:
    if path is None:
        return {}
    decisions: dict[str, tuple[str, str]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"record_key", "final_scope_decision"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Decision CSV is missing required columns: {sorted(missing)}"
            )
        for row in reader:
            decision = str(row.get("final_scope_decision") or "").strip().upper()
            if not decision:
                continue
            if decision not in {"INCLUDED", "EXCLUDED"}:
                raise ValueError(
                    f"Invalid final_scope_decision: {decision}"
                )
            decisions[str(row["record_key"])] = (
                decision,
                str(row.get("review_note") or ""),
            )
    return decisions


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an auditable living-maize OA and JCR-Q1 census."
    )
    parser.add_argument("--raw-jsonl", required=True)
    parser.add_argument("--jcr-csv", required=True)
    parser.add_argument("--output-dir", default="literature/screening")
    parser.add_argument("--decisions", default="")
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Return a non-zero status while unresolved records remain.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_path = Path(args.raw_jsonl)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    q1_issns, q1_titles = load_jcr(Path(args.jcr_csv))
    decisions = load_decisions(
        Path(args.decisions) if args.decisions else None
    )

    records_by_key: dict[str, dict[str, Any]] = {}
    with raw_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                work = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            title = str(work.get("title") or work.get("display_name") or "")
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
            journal, issns = source_metadata(work)
            open_access = work.get("open_access") or {}
            oa_status = normalize_text(open_access.get("oa_status"))
            scope_auto, scope_reason = classify_scope(title, abstract)

            record: dict[str, Any] = {
                "openalex_id": work.get("id") or "",
                "doi": str(work.get("doi") or "").replace(
                    "https://doi.org/", ""
                ),
                "title": title,
                "abstract": abstract,
                "publication_date": work.get("publication_date") or "",
                "work_type": work.get("type") or "",
                "language": work.get("language") or "",
                "journal": journal,
                "issns": ";".join(sorted(issns)),
                "oa_status": oa_status,
                "oa_url": best_oa_url(work),
                "scope_auto": scope_auto,
                "scope_reason": scope_reason,
            }
            record["record_key"] = work_key(record)

            decision = decisions.get(record["record_key"])
            if decision:
                record["scope_final"] = decision[0]
                record["review_note"] = decision[1]
            else:
                record["scope_final"] = scope_auto
                record["review_note"] = ""

            date_value = str(record["publication_date"])
            record["date_ok"] = (
                len(date_value) == 10
                and START_DATE <= date_value <= END_DATE
            )
            record["type_ok"] = record["work_type"] == "article"
            record["oa_ok"] = oa_status in ALLOWED_OA_STATUSES

            journal_key = normalize_journal(journal)
            jcr_match_type = ""
            if issns & q1_issns:
                jcr_match_type = "ISSN"
            elif journal_key and journal_key in q1_titles:
                jcr_match_type = "JOURNAL_TITLE"

            record["jcr_q1_match"] = bool(jcr_match_type)
            record["jcr_match_type"] = jcr_match_type
            record["source_identifier_ok"] = bool(issns or journal_key)
            record["metadata_resolved"] = bool(
                record["date_ok"]
                and record["type_ok"]
                and record["oa_ok"]
                and record["source_identifier_ok"]
            )

            key = record["record_key"]
            if key not in records_by_key:
                records_by_key[key] = record

    records = list(records_by_key.values())

    included = [
        row
        for row in records
        if row["scope_final"] == "INCLUDED"
        and row["jcr_q1_match"]
        and row["metadata_resolved"]
    ]
    excluded = [
        row for row in records if row["scope_final"] == "EXCLUDED"
    ]
    ambiguous = [
        row for row in records if row["scope_final"] == "AMBIGUOUS"
    ]
    metadata_unresolved = [
        row
        for row in records
        if row["scope_final"] == "INCLUDED"
        and not row["metadata_resolved"]
    ]
    included_not_q1 = [
        row
        for row in records
        if row["scope_final"] == "INCLUDED"
        and row["metadata_resolved"]
        and not row["jcr_q1_match"]
    ]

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
        "oa_url",
        "scope_auto",
        "scope_reason",
        "scope_final",
        "review_note",
        "date_ok",
        "type_ok",
        "oa_ok",
        "source_identifier_ok",
        "metadata_resolved",
        "jcr_q1_match",
        "jcr_match_type",
    ]

    write_csv(output_dir / "all_candidates_audit.csv", records, fields)
    write_csv(output_dir / "included_oa_jcr_q1.csv", included, fields)
    write_csv(output_dir / "excluded_scope.csv", excluded, fields)
    write_csv(output_dir / "ambiguous_scope.csv", ambiguous, fields)
    write_csv(
        output_dir / "metadata_unresolved.csv",
        metadata_unresolved,
        fields,
    )
    write_csv(
        output_dir / "included_not_jcr_q1.csv",
        included_not_q1,
        fields,
    )

    review_fields = [
        "record_key",
        "title",
        "abstract",
        "journal",
        "publication_date",
        "scope_auto",
        "scope_reason",
        "final_scope_decision",
        "review_note",
    ]
    review_rows = []
    for row in ambiguous:
        review_rows.append(
            {
                **row,
                "final_scope_decision": "",
                "review_note": "",
            }
        )
    write_csv(
        output_dir / "scope_review_template.csv",
        review_rows,
        review_fields,
    )

    yearly: dict[str, int] = {}
    for row in included:
        year = str(row["publication_date"])[:4]
        yearly[year] = yearly.get(year, 0) + 1
    yearly_rows = [
        {"year": year, "count": yearly[year]}
        for year in sorted(yearly)
    ]
    write_csv(
        output_dir / "yearly_counts.csv",
        yearly_rows,
        ["year", "count"],
    )

    unresolved_count = len(ambiguous) + len(metadata_unresolved)
    finalizable = unresolved_count == 0
    summary = {
        "method_version": "1.1.1",
        "date_start_inclusive": START_DATE,
        "date_end_inclusive": END_DATE,
        "bibliographic_source": "OpenAlex API",
        "candidate_records_after_deduplication": len(records),
        "included_oa_jcr_q1_current_count": len(included),
        "scope_ambiguous_unresolved": len(ambiguous),
        "metadata_unresolved": len(metadata_unresolved),
        "included_not_jcr_q1": len(included_not_q1),
        "excluded_scope": len(excluded),
        "finalizable": finalizable,
        "exact_final_count": len(included) if finalizable else None,
        "warning": (
            ""
            if finalizable
            else "The result is not final because unresolved records remain."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, indent=2))

    if args.finalize and not finalizable:
        print(
            "Finalization refused. Resolve scope_review_template.csv and "
            "metadata_unresolved.csv first.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
