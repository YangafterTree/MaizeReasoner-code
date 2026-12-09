#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
TEMP_DIR = DB_DIR / "temporary_entities"
INDEX_PATH = TEMP_DIR / "temporary_entity_index_full.tsv"
OUT_DIR = Path(os.environ.get("MAIZE_CLUSTER_REVIEW_DIR", str(TEMP_DIR / "cluster_review")))
API_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
ENABLE_SEMANTIC_REPAIR = os.environ.get("DEEPSEEK_ENABLE_SEMANTIC_REPAIR", "0") == "1"
BROAD_ONE_WORD_NAMES = {
    "stability",
    "activity",
    "response",
    "structure",
    "component",
    "ability",
    "production",
    "secretion",
    "regulation",
    "gene",
    "protein",
    "enzyme",
    "trait",
    "parameter",
    "embryo",
    "environment",
    "factor",
    "condition",
    "signal",
    "stain",
    "dye",
}

RELATION_QUALIFIER_TERMS = {
    "immature",
    "mature",
    "zygotic",
    "seedling",
    "explant",
    "tissue",
    "condition",
    "factor",
    "environmental",
    "growing",
    "growth",
    "staining",
    "stained",
    "stain",
    "signal",
    "fluorescence",
    "microscopy",
    "nuclei",
    "nucleus",
    "dye",
    "precursor",
    "isoform",
    "type",
    "related",
    "specific",
    "marker",
    "expressed",
    "predominantly",
    "predominately",
    "explant",
    "winter",
    "summer",
    "spring",
    "season",
    "period",
}


class DeepSeekCallError(RuntimeError):
    def __init__(self, message: str, raw_response: dict | None = None, raw_content: str = "") -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.raw_content = raw_content


SYSTEM_PROMPT = """You are judging whether temporary maize knowledge graph entities in one embedding-similarity cluster should be merged.

Return valid json only.

Task:
- The input cluster may contain entities that are merely related, not identical.
- Critical decision algorithm:
  1. Use primary names and aliases as the only positive evidence for merging.
  2. Use definitions only as negative evidence to reject merges when entity types, scope, stage, process, object, method, measurement, family/member status, or subtype differ.
  3. A merge is allowed only if primary names become the same after harmless normalization, or one primary name is an explicitly listed alias/abbreviation of the other.
  4. Harmless normalization is limited to case, whitespace, hyphenation, punctuation, singular/plural, Greek-letter spelling, and parenthetical abbreviation expansion.
  5. Any added/removal word that changes scope or entity type blocks merging, even if definitions look similar.
  6. If the evidence requires biological knowledge, functional similarity, or rewritten definitions, do not merge.
- Create merge groups only when the entities clearly denote the exact same real concept, same gene/protein, same named organism/line/treatment, same trait, or the same experimental condition.
- A valid merge requires explicit evidence of equivalence, synonymy, spelling variation, abbreviation expansion, or formatting variation. Similarity, biological relatedness, hierarchy, overlap, co-occurrence, or shared context is not enough.
- Do not force a merge. It is valid to return no merge groups.
- Prefer no merge when a cluster contains parent-child terms, related pathway terms, or conceptually adjacent terms.
- Be conservative. The cost of a false merge is higher than the cost of leaving synonyms unmerged.
- The default decision for near matches is no merge unless the evidence proves equality rather than inclusion, subset, superset, stage, part-whole, object-method, object-measurement, object-signal, object-material, class-instance, or process-product relation.
- Never merge a generic class name with a specific proper noun unless the specific name is only a spelling/format variant of the same thing.
- Never merge different genes, different proteins, different cultivars, different treatments, different measurements, or different biological processes.
- Never merge different semantic categories: molecule/substrate, enzyme/protein, gene, biological process, molecular function/activity, phenotype/trait, measurement, method/analysis, treatment, organism, and environment condition must remain separate.
- Never merge a thing with its production, secretion, activity, regulation, analysis, assay, measurement, or response term unless both names and definitions clearly denote the exact same entity type.
- Never merge a biological object with its developmental stage, tissue/material form, explant form, marker form, method, stain, signal, microscopy readout, precursor, isoform, or numbered subtype unless the names are exact synonyms for the same entity.
- Require exact synonymy when comparing a broad name with a qualified name.
- Distinguish numbered subtypes, promoters and products, abbreviations, signed relations, quantities and their units.
- Keep genotype, species, tissue, treatment and measurement qualifications whenever they change identity.
- Use only names, aliases and definitions in the input cluster.

Output schema:
{
  "cluster_id": "...",
  "merge_groups": [
    {
      "merged_entity_name": "short canonical English name",
      "merged_definition": "one concise English definition preserving the shared meaning",
      "source_temporary_entity_ids": ["..."],
      "confidence": "high|medium",
      "evidence": "brief evidence type, such as exact name, spelling variant, or abbreviation",
      "merge_reason": "one brief English sentence explaining why these entities are equivalent and not merely related"
    }
  ],
  "do_not_merge_entity_ids": ["..."],
  "notes": "brief English note"
}

Output constraints:
- Each merge_groups item must contain at least two source_temporary_entity_ids.
- Never create a single-entity merge group.
- Put every input entity that is not included in a valid merge group into do_not_merge_entity_ids.
- The same temporary_entity_id must appear at most once across all merge_groups and do_not_merge_entity_ids.
- Every merge group must include merge_reason in json. The reason must be short and must state the equivalence evidence, not a general biological explanation.
"""


def clean_text(value: object) -> str:
    return " ".join(str(value or "").split())


def split_semicolon(value: str, limit: int) -> list[str]:
    out = []
    seen = set()
    for item in str(value or "").split(";"):
        text = clean_text(item)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
        if len(out) >= limit:
            break
    return out


def truncate_text(text: str, max_chars: int) -> str:
    text = clean_text(text)
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0].rstrip()
    return cut + " ..."


def load_index() -> dict[str, dict]:
    lookup = {}
    with INDEX_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            lookup[row["temporary_entity_id"]] = row
    return lookup


def entity_payload(row: dict, max_definition_chars: int, max_aliases: int) -> dict:
    return {
        "temporary_entity_id": row["temporary_entity_id"],
        "name": clean_text(row["entity_name"]),
        "aliases": split_semicolon(row.get("aliases", ""), max_aliases),
        "definition": truncate_text(row.get("definition", ""), max_definition_chars),
        "source_entity_count": int(row.get("source_entity_count") or 1),
    }


def build_input(cluster_id: str, class_id: str, ids: list[str], index: dict[str, dict], max_definition_chars: int, max_aliases: int) -> dict:
    return {
        "cluster_id": cluster_id,
        "class_id": class_id,
        "task": "decide high-confidence entity merges within this one cluster",
        "entities": [entity_payload(index[entity_id], max_definition_chars, max_aliases) for entity_id in ids if entity_id in index],
    }


def extract_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def run_curl(body_path: str, config_path: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "curl",
            "-sS",
            "--connect-timeout",
            "30",
            "--max-time",
            "180",
            "--config",
            config_path,
            "--data-binary",
            f"@{body_path}",
            API_URL,
        ],
        capture_output=True,
        text=True,
        timeout=210,
        check=False,
    )


def call_deepseek(payload: dict, max_tokens: int, retries: int) -> tuple[dict, dict]:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    body = {
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Input json:\n" + json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": 0,
        "stream": False,
        "thinking": {"type": "disabled"},
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    last_error = None
    last_raw = None
    last_content = ""
    tmp_dir = OUT_DIR / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", dir=tmp_dir) as body_file:
            json.dump(body, body_file, ensure_ascii=False)
            body_path = body_file.name
        with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", dir=tmp_dir) as config_file:
            config_file.write(f'header = "Authorization: Bearer {api_key}"\n')
            config_file.write('header = "Content-Type: application/json"\n')
            config_path = config_file.name
        try:
            completed = run_curl(body_path, config_path)
            if completed.returncode != 0:
                raise RuntimeError(f"curl_failed:{completed.returncode}:{completed.stderr[:300]}")
            raw = json.loads(completed.stdout)
            last_raw = raw
            content = raw["choices"][0]["message"].get("content") or ""
            last_content = content
            parsed = repair_output(payload, extract_json(content))
            return raw, parsed
        except Exception as exc:
            last_error = exc
            time.sleep(min(30, attempt * 3))
        finally:
            Path(body_path).unlink(missing_ok=True)
            Path(body_path).with_suffix(".response.json").unlink(missing_ok=True)
            Path(config_path).unlink(missing_ok=True)
    raise DeepSeekCallError(f"deepseek_failed_after_retries:{last_error}", last_raw, last_content)


def validate_output(payload: dict, result: dict) -> list[str]:
    issues = []
    input_ids = {x["temporary_entity_id"] for x in payload.get("entities", [])}
    seen = set()
    groups = result.get("merge_groups", [])
    if not isinstance(groups, list):
        return ["merge_groups is not a list"]
    for group in groups:
        ids = group.get("source_temporary_entity_ids", [])
        if not isinstance(ids, list):
            issues.append("source_temporary_entity_ids is not a list")
            continue
        ids = [str(x) for x in ids]
        if len(ids) < 2:
            issues.append(f"merge group has fewer than 2 ids: {ids}")
        for item in ids:
            if item not in input_ids:
                issues.append(f"unknown source id: {item}")
            if item in seen:
                issues.append(f"duplicate merged id across groups: {item}")
            seen.add(item)
        if str(group.get("confidence", "")).lower() not in {"high", "medium"}:
            issues.append("confidence must be high or medium")
    do_not = result.get("do_not_merge_entity_ids", [])
    if do_not is not None and not isinstance(do_not, list):
        issues.append("do_not_merge_entity_ids is not a list")
    return issues


def repair_output(payload: dict, result: dict) -> dict:
    input_ids = [x["temporary_entity_id"] for x in payload.get("entities", [])]
    input_id_set = set(input_ids)
    entity_by_id = {x["temporary_entity_id"]: x for x in payload.get("entities", [])}
    repaired = dict(result)
    valid_groups = []
    assigned = set()
    do_not = []
    groups = result.get("merge_groups", [])
    if isinstance(groups, list):
        for group in groups:
            if not isinstance(group, dict):
                continue
            ids = []
            raw_ids = group.get("source_temporary_entity_ids", [])
            if isinstance(raw_ids, list):
                for item in raw_ids:
                    item = str(item)
                    if item in input_id_set and item not in assigned and item not in ids:
                        ids.append(item)
            if ENABLE_SEMANTIC_REPAIR:
                filtered_ids = []
                removed_ids = []
                group_names = [clean_text(entity_by_id.get(item, {}).get("name", "")).casefold() for item in ids]
                has_qualified_name = any(bool(re.search(r"[\s/-]", name)) for name in group_names)
                for item, name in zip(ids, group_names):
                    if name in BROAD_ONE_WORD_NAMES and has_qualified_name:
                        removed_ids.append(item)
                    else:
                        filtered_ids.append(item)
                ids = filter_qualifier_conflicts(filtered_ids, entity_by_id, removed_ids)
                do_not.extend(removed_ids)
            if len(ids) >= 2:
                fixed_group = dict(group)
                fixed_group["source_temporary_entity_ids"] = ids
                if ENABLE_SEMANTIC_REPAIR:
                    fixed_group["merged_entity_name"] = repair_merged_name(fixed_group.get("merged_entity_name", ""), ids, entity_by_id)
                valid_groups.append(fixed_group)
                assigned.update(ids)
            else:
                do_not.extend(ids)
    raw_do_not = result.get("do_not_merge_entity_ids", [])
    if isinstance(raw_do_not, list):
        do_not.extend(str(x) for x in raw_do_not if str(x) in input_id_set)
    do_not.extend(x for x in input_ids if x not in assigned)
    do_not_set = set(do_not)
    repaired["merge_groups"] = valid_groups
    repaired["do_not_merge_entity_ids"] = [x for x in input_ids if x in do_not_set and x not in assigned]
    return repaired


def name_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", clean_text(text).casefold()))


def repair_merged_name(name: str, ids: list[str], entity_by_id: dict[str, dict]) -> str:
    source_names = [clean_text(entity_by_id.get(item, {}).get("name", "")) for item in ids]
    source_token_sets = [name_tokens(text) for text in source_names if text]
    if not source_token_sets:
        return clean_text(name)
    common_relation_terms = set.intersection(*source_token_sets) & RELATION_QUALIFIER_TERMS
    merged_tokens = name_tokens(name)
    if common_relation_terms and not common_relation_terms <= merged_tokens:
        candidates = [text for text in source_names if common_relation_terms <= name_tokens(text)]
        if candidates:
            return sorted(candidates, key=lambda text: (len(text), text.casefold()))[0]
    return clean_text(name)


def filter_qualifier_conflicts(ids: list[str], entity_by_id: dict[str, dict], removed_ids: list[str]) -> list[str]:
    if len(ids) < 2:
        return ids
    signatures = {}
    for item in ids:
        name = entity_by_id.get(item, {}).get("name", "")
        tokens = name_tokens(name)
        signatures[item] = tokens & RELATION_QUALIFIER_TERMS
        if re.search(r"(?:^|[\s_-])[a-z]*\d+[a-z]*(?:$|[\s_-])", clean_text(name).casefold()):
            signatures[item] = set(signatures[item]) | {"numbered_subtype"}
    nonempty = [sig for sig in signatures.values() if sig]
    if not nonempty:
        return ids
    groups = defaultdict(list)
    for item, sig in signatures.items():
        groups[frozenset(sig)].append(item)
    if len(groups) == 1:
        return ids
    if len(groups.get(frozenset(), [])) >= 2:
        kept = groups[frozenset()]
    else:
        candidates = [(len(members), sig, members) for sig, members in groups.items() if len(members) >= 2]
        kept = sorted(candidates, key=lambda x: (-x[0], sorted(x[1])))[0][2] if candidates else []
    kept_set = set(kept)
    for item in ids:
        if item not in kept_set:
            removed_ids.append(item)
    return kept
