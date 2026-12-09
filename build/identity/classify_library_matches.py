#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
WORK = ROOT / "paper_database/entities/_work/library_review"

STRONG_CONFIDENCE = {"high", "medium", "middle"}
MEDIUM_CONFIDENCE = {"medium", "middle"}
POSITIVE_DECISIONS = {"accepted", "possible", ""}


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def fieldnames(*row_sets: list[dict[str, str]], extra: list[str] | None = None) -> list[str]:
    out: list[str] = []
    for rows in row_sets:
        for row in rows:
            for key in row:
                if key not in out:
                    out.append(key)
    for key in extra or []:
        if key not in out:
            out.append(key)
    if not out:
        out = ["real_entity_id", "library_entity_id"]
    return out


def write_tsv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def norm(value: str | None) -> str:
    return (value or "").strip().lower()


def group_by_re(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        re_id = row.get("real_entity_id", "")
        if re_id:
            groups[re_id].append(row)
    return groups


def unique_library_ids(rows: list[dict[str, str]]) -> set[str]:
    return {row.get("library_entity_id", "") for row in rows if row.get("library_entity_id", "")}


def is_fallback_medium(row: dict[str, str]) -> bool:
    return norm(row.get("ds_decision")) == "possible" and norm(row.get("ds_confidence")) in MEDIUM_CONFIDENCE


def is_guess_strong(row: dict[str, str]) -> bool:
    decision = norm(row.get("ds_decision"))
    confidence = norm(row.get("ds_confidence"))
    return decision in POSITIVE_DECISIONS and confidence in STRONG_CONFIDENCE


def add_reason(row: dict[str, str], reason: str) -> dict[str, str]:
    out = dict(row)
    out["upgrade_reason"] = reason
    return out


def clear_audit_dir(audit_dir: Path, label_dir: Path) -> None:
    audit_resolved = audit_dir.resolve()
    label_resolved = label_dir.resolve()
    if audit_resolved.name != "layer_upgrade_audit":
        raise RuntimeError(f"refusing to clear unexpected path: {audit_resolved}")
    if label_resolved not in audit_resolved.parents:
        raise RuntimeError(f"refusing to clear path outside label dir: {audit_resolved}")
    if audit_dir.exists():
        shutil.rmtree(audit_dir)


def summarize_groups(rows: list[dict[str, str]]) -> dict[str, object]:
    groups = group_by_re(rows)
    library_dist = Counter(len(unique_library_ids(group_rows)) for group_rows in groups.values())
    return {
        "row_count": len(rows),
        "re_count": len(groups),
        "library_count_distribution": dict(sorted(library_dist.items())),
        "single_library_re_count": library_dist.get(1, 0),
        "multi_library_re_count": sum(count for size, count in library_dist.items() if size > 1),
    }


def audit_disjoint(layer_sets: dict[str, set[str]]) -> dict[str, object]:
    names = list(layer_sets)
    overlaps: dict[str, int] = {}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlaps[f"{left}__{right}"] = len(layer_sets[left] & layer_sets[right])
    return {
        "overlaps": overlaps,
        "all_disjoint": all(value == 0 for value in overlaps.values()),
        "covered_re": len(set().union(*layer_sets.values())) if layer_sets else 0,
        "expected_disjoint_re_sum": sum(len(value) for value in layer_sets.values()),
    }


def rebuild_label(label: str) -> dict[str, object]:
    label_dir = WORK / label
    audit_dir = label_dir / "layer_upgrade_audit"
    clear_audit_dir(audit_dir, label_dir)

    precise = read_tsv(label_dir / "final_precise_mapping.tsv")
    guess = read_tsv(label_dir / "final_guess_mapping.tsv")
    fallback = read_tsv(label_dir / "final_fallback_mapping.tsv")
    no_possible = read_tsv(label_dir / "fallback_no_possible_candidate.tsv")

    precise_re = set(group_by_re(precise))

    fallback_medium_re = {row["real_entity_id"] for row in fallback if is_fallback_medium(row)}
    fallback_promoted = [
        add_reason(row, "fallback_medium_ds_confidence_promoted_to_guess")
        for row in fallback
        if row.get("real_entity_id") in fallback_medium_re and is_fallback_medium(row)
    ]
    fallback_dropped_for_promoted = [
        add_reason(row, "fallback_weak_candidate_removed_because_re_has_medium_candidate")
        for row in fallback
        if row.get("real_entity_id") in fallback_medium_re and not is_fallback_medium(row)
    ]
    fallback_remaining = [
        add_reason(row, "fallback_weak_candidate_retained")
        for row in fallback
        if row.get("real_entity_id") not in fallback_medium_re
    ]

    guess_pool = [add_reason(row, "original_guess_candidate") for row in guess] + fallback_promoted
    guess_pool = [row for row in guess_pool if row.get("real_entity_id") not in precise_re]

    guess_to_precise: list[dict[str, str]] = []
    guess_kept: list[dict[str, str]] = []
    guess_weak_to_fallback: list[dict[str, str]] = []
    guess_weak_dropped_for_strong: list[dict[str, str]] = []

    for re_id, rows in sorted(group_by_re(guess_pool).items()):
        strong_rows = [row for row in rows if is_guess_strong(row)]
        weak_rows = [row for row in rows if not is_guess_strong(row)]
        strong_libraries = unique_library_ids(strong_rows)
        if len(strong_libraries) == 1:
            guess_to_precise.extend(add_reason(row, "single_library_strong_guess_promoted_to_precise") for row in strong_rows)
            guess_weak_dropped_for_strong.extend(add_reason(row, "weak_guess_candidate_removed_because_re_has_strong_candidate") for row in weak_rows)
        elif len(strong_libraries) > 1:
            guess_kept.extend(add_reason(row, "multi_library_strong_guess_retained") for row in strong_rows)
            guess_weak_dropped_for_strong.extend(add_reason(row, "weak_guess_candidate_removed_because_re_has_strong_candidate") for row in weak_rows)
        else:
            guess_weak_to_fallback.extend(add_reason(row, "guess_candidate_demoted_to_fallback_no_strong_evidence") for row in weak_rows)

    recommended_precise = precise + guess_to_precise
    recommended_guess = guess_kept
    recommended_fallback = fallback_remaining + guess_weak_to_fallback

    all_fields = fieldnames(precise, guess, fallback, no_possible, extra=["upgrade_reason"])
    final_fields = fieldnames(precise, guess, fallback, no_possible)
    write_tsv(audit_dir / "fallback_medium_promoted_to_guess.tsv", fallback_promoted, all_fields)
    write_tsv(audit_dir / "fallback_weak_rows_dropped_for_promoted_re.tsv", fallback_dropped_for_promoted, all_fields)
    write_tsv(audit_dir / "fallback_remaining_weak_mapping.tsv", fallback_remaining, all_fields)
    write_tsv(audit_dir / "guess_pool_after_fallback_upgrade.tsv", guess_pool, all_fields)
    write_tsv(audit_dir / "guess_single_strong_promoted_to_precise.tsv", guess_to_precise, all_fields)
    write_tsv(audit_dir / "guess_multi_strong_retained_as_guess.tsv", guess_kept, all_fields)
    write_tsv(audit_dir / "guess_weak_demoted_to_fallback.tsv", guess_weak_to_fallback, all_fields)
    write_tsv(audit_dir / "guess_weak_rows_dropped_for_strong_re.tsv", guess_weak_dropped_for_strong, all_fields)
    write_tsv(audit_dir / "recommended_precise_mapping.tsv", recommended_precise, final_fields)
    write_tsv(audit_dir / "recommended_guess_mapping.tsv", recommended_guess, final_fields)
    write_tsv(audit_dir / "recommended_fallback_mapping.tsv", recommended_fallback, final_fields)
    write_tsv(audit_dir / "recommended_no_possible_candidate.tsv", no_possible, fieldnames(no_possible))

    layer_sets = {
        "precise": set(group_by_re(recommended_precise)),
        "guess": set(group_by_re(recommended_guess)),
        "fallback": set(group_by_re(recommended_fallback)),
        "no_possible": {row.get("real_entity_id", "") for row in no_possible if row.get("real_entity_id")},
    }
    disjoint = audit_disjoint(layer_sets)
    input_layer_sets = {
        "precise": set(group_by_re(precise)),
        "guess": set(group_by_re(guess)),
        "fallback": set(group_by_re(fallback)),
        "no_possible": {row.get("real_entity_id", "") for row in no_possible if row.get("real_entity_id")},
    }
    input_disjoint = audit_disjoint(input_layer_sets)

    report = {
        "label": label,
        "rules": {
            "fallback_upgrade": "fallback rows with ds_confidence medium or middle are promoted to the guess pool first",
            "guess_upgrade": "guess-pool rows with ds_confidence high, medium, or middle are strong evidence",
            "precise": "one RE has exactly one strong library entity",
            "guess": "one RE has multiple strong library entities",
            "fallback": "one RE has only weak library candidates",
        },
        "input": {
            "precise": summarize_groups(precise),
            "guess": summarize_groups(guess),
            "fallback": summarize_groups(fallback),
            "no_possible": summarize_groups(no_possible),
            "input_disjoint_audit": input_disjoint,
        },
        "confidence_counters": {
            "guess_ds_confidence": dict(Counter(norm(row.get("ds_confidence")) for row in guess)),
            "fallback_ds_confidence": dict(Counter(norm(row.get("ds_confidence")) for row in fallback)),
        },
        "fallback_upgrade": {
            "promoted_to_guess": summarize_groups(fallback_promoted),
            "promoted_re_count": len(fallback_medium_re),
            "weak_rows_dropped_for_promoted_re": summarize_groups(fallback_dropped_for_promoted),
            "remaining_fallback": summarize_groups(fallback_remaining),
        },
        "guess_upgrade": {
            "pool_after_fallback_upgrade": summarize_groups(guess_pool),
            "promoted_to_precise": summarize_groups(guess_to_precise),
            "retained_as_guess": summarize_groups(guess_kept),
            "demoted_to_fallback": summarize_groups(guess_weak_to_fallback),
            "weak_rows_dropped_for_strong_re": summarize_groups(guess_weak_dropped_for_strong),
        },
        "recommended": {
            "precise": summarize_groups(recommended_precise),
            "guess": summarize_groups(recommended_guess),
            "fallback": summarize_groups(recommended_fallback),
            "no_possible": summarize_groups(no_possible),
            "disjoint_audit": disjoint,
        },
        "output_dir": str(audit_dir),
    }
    (audit_dir / "layer_upgrade_audit_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = {"gene": rebuild_label("gene"), "protein": rebuild_label("protein")}
    summary_path = WORK / "layer_upgrade_audit_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
