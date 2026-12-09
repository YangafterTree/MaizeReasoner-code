#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from functools import cache
import math
import os
import re
import shutil
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


csv.field_size_limit(sys.maxsize)

ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
OLD_EMB_DIR = DB_DIR / "embedding"
OLD_CLUSTER_DIR = DB_DIR / "clusters"
PREMERGE_DIR = OLD_CLUSTER_DIR / "mechanical_premerge_by_class"
TEMP_DIR = DB_DIR / "temporary_entities"
TEMP_EMB_DIR = TEMP_DIR / "embedding"
TEMP_CLUSTER_DIR = TEMP_DIR / "clusters"
MODEL_DIR = Path(os.environ.get("MAIZE_ENTITY_EMBEDDING_MODEL", ROOT / "inputs/models/entity_embedding"))

OLD_INDEX = OLD_EMB_DIR / "entity_embedding_index_full.tsv"
OLD_CODES = OLD_CLUSTER_DIR / "entity_final_class_codes.npy"
TEMP_INDEX = TEMP_DIR / "temporary_entity_index_full.tsv"
TEMP_MAP = TEMP_DIR / "original_to_temporary_entity_map.tsv"
TEMP_MANIFEST = TEMP_DIR / "temporary_entity_manifest.json"
TEMP_STATUS = TEMP_DIR / "temporary_entity_status.json"
SHARD_SIZE = 100_000
RULES = [
    "primary_name_exact",
    "name_or_alias_exact",
    "punctuation_or_spacing_variant",
    "singular_plural_variant",
]
CLASS_IDS = [f"s{i:02d}" for i in range(1, 11)]
@cache
def load_class_names():
    path = (OLD_CLUSTER_DIR) / "semantic_class_definitions.json"
    definitions = json.loads(path.read_text(encoding="utf-8"))
    return {key: value["name"] if isinstance(value, dict) else value for key, value in definitions.items()}


def write_status(stage: str, **extra: object) -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    payload.update(extra)
    TEMP_STATUS.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def clean_text(value: object) -> str:
    return " ".join(str(value or "").replace("\t", " ").split())


def split_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        raw = value
    else:
        raw = str(value).replace("|", ";").split(";")
    output = []
    seen = set()
    for item in raw:
        text = clean_text(item)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            output.append(text)
    return output


def unique_preserve(values: list[str]) -> list[str]:
    output = []
    seen = set()
    for value in values:
        text = clean_text(value)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            output.append(text)
    return output


def normalize_name(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "")
    text = text.replace("\u9225?", "-")
    text = re.sub(r"[\u2018\u2019\u201c\u201d]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def simple_name_key(value: str) -> str:
    text = normalize_name(value).casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_unsafe_short_alnum_code(value: str) -> bool:
    return bool(re.fullmatch(r"[a-z][0-9]s?", simple_name_key(value)))


def is_plural_like(value: str) -> bool:
    key = simple_name_key(value)
    if not key:
        return True
    last = key.split()[-1]
    invariant_or_singular = {
        "species",
        "photosynthesis",
        "analysis",
        "synthesis",
        "basis",
        "thesis",
        "osmosis",
        "diagnosis",
        "hypothesis",
        "genesis",
        "stress",
    }
    if last in invariant_or_singular or last.endswith("sis"):
        return False
    if not last.isalpha():
        return False
    if len(last) <= 3:
        return False
    if last in {"leaves", "selves"}:
        return True
    if last.endswith("ss"):
        return False
    if len(last) > 4 and last.endswith("ies"):
        return True
    if len(last) > 4 and last.endswith(("ches", "shes", "xes", "zes", "ses")):
        return True
    if len(last) > 4 and last.endswith("s") and not last.endswith(("us", "is")):
        return True
    return False


def singularize_surface(value: str) -> str:
    text = normalize_name(value)
    if not is_plural_like(text):
        return text
    words = text.split()
    if not words:
        return text
    last = words[-1]
    if re.search(r"[A-Z0-9]", last):
        return text
    lower = last.casefold()
    if lower == "leaves":
        words[-1] = "leaf"
    elif lower == "selves":
        words[-1] = "self"
    elif len(lower) > 4 and lower.endswith("ies"):
        words[-1] = last[:-3] + "y"
    elif len(lower) > 4 and lower.endswith(("ches", "shes", "xes", "zes", "ses")):
        words[-1] = last[:-2]
    elif len(lower) > 4 and lower.endswith("s") and not lower.endswith(("us", "is")):
        words[-1] = last[:-1]
    return " ".join(words)


def name_quality_score(value: str) -> tuple[int, int, int, str]:
    text = normalize_name(value)
    key = simple_name_key(text)
    weird = 0
    if not text:
        weird += 1000
    if len(text) > 120:
        weird += 200
    if re.search(r"\b(source context|denotes|figure|table)\b", text, re.I):
        weird += 200
    if re.search(r"[{}<>\\]", text):
        weird += 100
    if is_plural_like(text):
        weird += 20
    return (weird, len(key.split()), len(text), text.casefold())


def choose_primary_name(records: list[dict]) -> str:
    candidates = []
    for record in records:
        candidates.append(record.get("entity_name", ""))
    candidates = [normalize_name(x) for x in candidates if simple_name_key(x)]
    if not candidates:
        for record in records:
            candidates.extend(split_list(record.get("aliases", "")))
        candidates = [
            normalize_name(x)
            for x in candidates
            if simple_name_key(x) and len(simple_name_key(x).replace(" ", "")) >= 3
        ]
    if not candidates:
        return ""
    best = sorted(candidates, key=name_quality_score)[0]
    return singularize_surface(best)


def too_similar(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a.casefold() == b.casefold():
        return True
    ak = re.sub(r"[^a-z0-9]+", " ", a.casefold()).strip()
    bk = re.sub(r"[^a-z0-9]+", " ", b.casefold()).strip()
    if ak == bk:
        return True
    if min(len(ak), len(bk)) < 80:
        return False
    if ak in bk or bk in ak:
        return True
    try:
        from difflib import SequenceMatcher

        return SequenceMatcher(None, ak, bk).ratio() >= 0.97
    except Exception:
        return False


def merge_definitions(records: list[dict]) -> str:
    max_chars = int(os.environ.get("TEMP_ENTITY_MAX_DEFINITION_CHARS", "50000"))
    output = []
    seen = set()
    total = 0
    for record in records:
        definition = clean_text(record.get("definition", ""))
        if not definition:
            continue
        key = re.sub(r"[^a-z0-9]+", " ", definition.casefold()).strip()
        if key in seen:
            continue
        seen.add(key)
        if total + len(definition) + 1 > max_chars:
            output.append(
                f"[Definition concatenation truncated after {len(output)} unique definitions; "
                f"{len(records)} source entities are preserved in source_entity_ids.]"
            )
            break
        output.append(definition)
        total += len(definition) + 1
    return " ".join(output)


def old_embedding_path(shard_id: int) -> Path:
    return OLD_EMB_DIR / f"entity_embeddings_{shard_id:05d}.float16.npy"


def temp_embedding_path(shard_id: int) -> Path:
    return TEMP_EMB_DIR / f"temporary_entity_embeddings_{shard_id:05d}.float16.npy"


def temp_ids_path(shard_id: int) -> Path:
    return TEMP_EMB_DIR / f"temporary_entity_embedding_ids_{shard_id:05d}.txt"


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.size: dict[str, int] = {}

    def add(self, item: str) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.size[item] = 1

    def find(self, item: str) -> str:
        self.add(item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            parent = self.parent[item]
            self.parent[item] = root
            item = parent
        return root

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for item in self.parent:
            out[self.find(item)].append(item)
        return out


def read_old_index(class_filter: str) -> tuple[dict[str, dict], list[str]]:
    codes = np.load(OLD_CODES, mmap_mode="r")
    wanted_code = int(class_filter[1:])
    records: dict[str, dict] = {}
    class_members: list[str] = []
    with OLD_INDEX.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            row_id = int(row["row_id"])
            code = int(codes[row_id])
            if code != wanted_code:
                continue
            entity_id = row["entity_id"]
            row["row_id"] = row_id
            row["class_id"] = class_filter
            records[entity_id] = row
            class_members.append(entity_id)
            if len(records) % 200_000 == 0:
                write_status("old_index_loaded", class_id=class_filter, records=len(records))
    return records, class_members


def primary_name_keys(value: str) -> list[tuple[str, str]]:
    if is_unsafe_short_alnum_code(value):
        return []
    exact = simple_name_key(value)
    compact = exact.replace(" ", "")
    singular = simple_name_key(singularize_surface(value))
    keys = []
    if exact:
        keys.append(("primary_name_exact", exact))
    if compact and compact != exact:
        keys.append(("primary_name_punctuation_or_spacing_variant", compact))
    if singular and singular != exact:
        keys.append(("primary_name_singular_plural_variant", singular))
    return keys


def union_premerge_groups(class_id: str, uf: UnionFind, old_records: dict[str, dict]) -> Counter:
    stats = Counter()
    buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
    for entity_id, record in old_records.items():
        for rule, key in primary_name_keys(record.get("entity_name", "")):
            if len(key) >= 2:
                buckets[(rule, key)].append(entity_id)
    for (rule, _key), ids in buckets.items():
        if len(ids) < 2:
            continue
        ids.sort()
        first = ids[0]
        uf.add(first)
        for entity_id in ids[1:]:
            uf.union(first, entity_id)
        stats[f"{rule}_groups"] += 1
        stats[f"{rule}_mentions"] += len(ids)
    return stats


def merged_record(temp_id: str, class_id: str, source_ids: list[str], old_records: dict[str, dict]) -> dict:
    source_records = [old_records[x] for x in source_ids]
    source_records.sort(key=lambda row: row["entity_id"])
    name = choose_primary_name(source_records)
    aliases = []
    paper_ids = []
    row_ids = []
    content_types = []
    special_types = []
    database_mappings = []
    for record in source_records:
        aliases.append(record.get("entity_name", ""))
        aliases.extend(split_list(record.get("aliases", "")))
        paper_ids.append(record.get("paper_id", ""))
        row_ids.append(str(record.get("row_id", "")))
        content_types.append(record.get("content_type", ""))
        special_types.append(record.get("special_type", ""))
        database_mappings.append(record.get("database_mapping", ""))
    definition = merge_definitions(source_records)
    if name:
        aliases = [item for item in aliases if simple_name_key(item) != simple_name_key(name)]
    aliases = unique_preserve(aliases)
    content_type = "; ".join(unique_preserve(content_types))
    special_type = "; ".join(unique_preserve(special_types))
    database_mapping = "; ".join(unique_preserve(database_mappings))
    if "yes" in {x.casefold() for x in database_mapping.split("; ")}:
        database_mapping = "yes"
    embedding_text = f"{name}. {definition}" if definition else name
    return {
        "temporary_entity_id": temp_id,
        "class_id": class_id,
        "class_name": load_class_names()[class_id],
        "entity_name": name,
        "aliases": aliases,
        "biological_definition": definition,
        "content_type": content_type,
        "special_type": special_type,
        "database_mapping": database_mapping,
        "source_entity_ids": source_ids,
        "source_row_ids": [int(x) for x in row_ids if x],
        "paper_ids": unique_preserve(paper_ids),
        "source_entity_count": len(source_ids),
        "embedding_text": embedding_text,
        "merge_input_char_div_3": max(1, math.ceil(len(temp_id + name + definition + ";".join(aliases)) / 3)),
    }


def reset_temp_outputs() -> None:
    if TEMP_DIR.exists():
        resolved = TEMP_DIR.resolve()
        allowed = (DB_DIR / "temporary_entities").resolve()
        if resolved != allowed:
            raise RuntimeError(f"Refusing to remove unexpected path: {resolved}")
        shutil.rmtree(TEMP_DIR)


def build_temporary_entities(class_filter: str | None = None, overwrite: bool = False) -> None:
    if overwrite:
        reset_temp_outputs()
    if TEMP_MANIFEST.exists() and TEMP_INDEX.exists() and TEMP_MAP.exists():
        write_status("temporary_entities_exist", manifest=str(TEMP_MANIFEST))
        return
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    classes = [class_filter] if class_filter else CLASS_IDS
    tmp_index = TEMP_INDEX.with_suffix(".tmp")
    tmp_map = TEMP_MAP.with_suffix(".tmp")
    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "mechanical_premerge_by_class",
        "scope": class_filter or "all",
        "duplicate_fields_removed": ["mapping_source", "reference_sentence_ids"],
        "retained_source_field": "source_entity_ids",
        "reference_field_note": (
            "reference_ids are not materialized in the temporary clustering index because the upstream embedding index "
            "does not contain them; they remain resolvable through source_entity_ids in per-paper entity_records.jsonl."
        ),
        "classes": {},
    }
    row_id = 0
    with tmp_index.open("w", encoding="utf-8", newline="") as index_handle, tmp_map.open(
        "w", encoding="utf-8", newline=""
    ) as map_handle:
        index_writer = csv.writer(index_handle, delimiter="\t", lineterminator="\n")
        map_writer = csv.writer(map_handle, delimiter="\t", lineterminator="\n")
        index_writer.writerow(
            [
                "row_id",
                "temporary_entity_id",
                "class_id",
                "class_name",
                "entity_name",
                "aliases",
                "definition",
                "content_type",
                "special_type",
                "database_mapping",
                "source_entity_ids",
                "source_row_ids",
                "source_entity_count",
                "embedding_text",
                "merge_input_char_div_3",
            ]
        )
        map_writer.writerow(["original_entity_id", "temporary_entity_id", "class_id"])
        for class_id in classes:
            write_status("class_index_scan_start", class_id=class_id)
            old_records, members = read_old_index(class_id)
            write_status("class_premerge_start", class_id=class_id, old_entity_count=len(members))
            uf = UnionFind()
            premerge_stats = union_premerge_groups(class_id, uf, old_records)
            grouped = uf.groups()
            assigned = set()
            temp_class_dir = TEMP_DIR / class_id
            temp_class_dir.mkdir(parents=True, exist_ok=True)
            jsonl_path = temp_class_dir / "entities.jsonl"
            class_summary = Counter(premerge_stats)
            class_summary["old_entity_count"] = len(members)
            class_summary["mechanical_component_count"] = 0
            class_summary["mechanically_merged_old_entity_count"] = 0
            class_summary["singleton_count"] = 0
            class_summary["temporary_entity_count"] = 0
            with jsonl_path.open("w", encoding="utf-8") as jsonl_handle:
                components = [sorted(v) for v in grouped.values() if len(v) >= 2]
                components.sort(key=lambda ids: (-len(ids), ids[0]))
                singletons = []
                for component in components:
                    assigned.update(component)
                for entity_id in members:
                    if entity_id not in assigned:
                        singletons.append([entity_id])
                all_units = components + [[x[0]] for x in singletons]
                for index, source_ids in enumerate(all_units, start=1):
                    temp_id = f"{class_id}TE{index:08d}"
                    record = merged_record(temp_id, class_id, source_ids, old_records)
                    jsonl_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    index_writer.writerow(
                        [
                            row_id,
                            temp_id,
                            class_id,
                            load_class_names()[class_id],
                            record["entity_name"],
                            "; ".join(record["aliases"]),
                            record["biological_definition"],
                            record["content_type"],
                            record["special_type"],
                            record["database_mapping"],
                            ";".join(record["source_entity_ids"]),
                            ";".join(str(x) for x in record["source_row_ids"]),
                            record["source_entity_count"],
                            record["embedding_text"],
                            record["merge_input_char_div_3"],
                        ]
                    )
                    for source_entity_id in source_ids:
                        map_writer.writerow([source_entity_id, temp_id, class_id])
                    row_id += 1
                    class_summary["temporary_entity_count"] += 1
                    if len(source_ids) >= 2:
                        class_summary["mechanical_component_count"] += 1
                        class_summary["mechanically_merged_old_entity_count"] += len(source_ids)
                    else:
                        class_summary["singleton_count"] += 1
            summary["classes"][class_id] = dict(class_summary)
            write_status("class_premerge_done", class_id=class_id, stats=summary["classes"][class_id])
            del old_records
    os.replace(tmp_index, TEMP_INDEX)
    os.replace(tmp_map, TEMP_MAP)
    summary["temporary_entity_count"] = row_id
    TEMP_MANIFEST.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_status("temporary_entities_complete", temporary_entity_count=row_id)


def load_model():
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(str(MODEL_DIR), trust_remote_code=True, local_files_only=True)
    device = "cuda"
    model.to(device)
    model.eval()
    return tokenizer, model, device


def mean_pool(last_hidden_state, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    pooled = torch.sum(last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
    return torch.nn.functional.normalize(pooled, p=2, dim=1)


def embed_batch(tokenizer, model, device, texts: list[str], max_length: int = 512) -> np.ndarray:
    import torch

    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        output = model(**encoded)
        pooled = mean_pool(output.last_hidden_state, encoded["attention_mask"])
    return pooled.detach().cpu().numpy().astype(np.float16)


def iter_temp_index(class_id: str | None = None):
    with TEMP_INDEX.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if class_id and row["class_id"] != class_id:
                continue
            row["row_id"] = int(row["row_id"])
            row["source_entity_count"] = int(row["source_entity_count"])
            row["source_row_ids"] = [int(x) for x in row["source_row_ids"].split(";") if x]
            yield row


def load_old_vector(row_id: int, cache: dict[int, np.ndarray]) -> np.ndarray:
    shard_id = row_id // SHARD_SIZE
    offset = row_id % SHARD_SIZE
    if shard_id not in cache:
        cache.clear()
        cache[shard_id] = np.load(old_embedding_path(shard_id), mmap_mode="r")
    return np.asarray(cache[shard_id][offset], dtype=np.float16)


def write_embedding_shard(shard_id: int, vectors: list[np.ndarray], ids: list[str]) -> None:
    if not vectors:
        return
    TEMP_EMB_DIR.mkdir(parents=True, exist_ok=True)
    np.save(temp_embedding_path(shard_id), np.stack(vectors).astype(np.float16))
    temp_ids_path(shard_id).write_text("\n".join(ids) + "\n", encoding="utf-8")
    write_status("embedding_shard_written", shard=shard_id, rows=len(ids))


def build_temp_embeddings(class_id: str | None, batch_size: int) -> None:
    if not TEMP_INDEX.exists():
        build_temporary_entities()
    TEMP_EMB_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(iter_temp_index(class_id))
    if not rows:
        raise RuntimeError(f"No temporary rows for class_id={class_id}")
    if class_id:
        row_ids = [row["row_id"] for row in rows]
        if row_ids != list(range(len(rows))):
            all_done = TEMP_EMB_DIR / "all_embedding_complete.json"
            if all_done.exists():
                write_status("using_existing_all_embeddings", class_id=class_id)
                return
            raise RuntimeError(
                f"Class-specific embedding is only supported for a class-only temporary index. "
                f"Build all embeddings for the full index before clustering {class_id}."
            )
    existing = TEMP_EMB_DIR / f"{class_id or 'all'}_embedding_complete.json"
    if existing.exists():
        write_status("embeddings_exist", class_id=class_id or "all")
        return
    tokenizer = model = device = None
    old_cache: dict[int, np.ndarray] = {}
    batch_rows: list[int] = []
    batch_texts: list[str] = []
    row_to_new_vector: dict[int, np.ndarray] = {}
    last_reported_merged = 0
    merged_count = sum(1 for row in rows if row["source_entity_count"] > 1)
    if merged_count:
        tokenizer, model, device = load_model()
        write_status("embedding_model_loaded", class_id=class_id or "all", merged_count=merged_count, device=device)

    def flush_batch() -> None:
        nonlocal batch_rows, batch_texts, row_to_new_vector, last_reported_merged
        if not batch_texts:
            return
        vectors = embed_batch(tokenizer, model, device, batch_texts)
        for rid, vec in zip(batch_rows, vectors, strict=False):
            row_to_new_vector[rid] = vec
        if len(row_to_new_vector) - last_reported_merged >= 10_000 or len(row_to_new_vector) == merged_count:
            last_reported_merged = len(row_to_new_vector)
            write_status(
                "merged_embedding_running",
                class_id=class_id or "all",
                embedded_merged=len(row_to_new_vector),
                merged_total=merged_count,
            )
        batch_rows = []
        batch_texts = []

    for row in rows:
        if row["source_entity_count"] > 1:
            batch_rows.append(row["row_id"])
            batch_texts.append(row["embedding_text"] or row["entity_name"])
            if len(batch_texts) >= batch_size:
                flush_batch()
    flush_batch()

    shard_id = None
    shard_vectors: list[np.ndarray] = []
    shard_ids: list[str] = []
    for row in rows:
        wanted_shard = row["row_id"] // SHARD_SIZE
        if shard_id is None:
            shard_id = wanted_shard
        if wanted_shard != shard_id:
            write_embedding_shard(shard_id, shard_vectors, shard_ids)
            shard_id = wanted_shard
            shard_vectors = []
            shard_ids = []
        if row["source_entity_count"] == 1:
            vector = load_old_vector(row["source_row_ids"][0], old_cache)
        else:
            vector = row_to_new_vector[row["row_id"]]
        shard_vectors.append(vector)
        shard_ids.append(row["temporary_entity_id"])
    if shard_id is not None:
        write_embedding_shard(shard_id, shard_vectors, shard_ids)
    manifest = {
        "class_id": class_id or "all",
        "row_count": len(rows),
        "merged_entity_count": merged_count,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": "singleton vectors copied from original Qwen3 embedding; mechanically merged vectors recomputed from merged name and definition with Qwen3-Embedding-0.6B",
    }
    existing.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_status("embeddings_complete", **manifest)


def load_temp_vectors(class_id: str) -> tuple[list[int], list[str], np.ndarray]:
    rows = [row for row in iter_temp_index(class_id)]
    if not rows:
        return [], [], np.empty((0, 0), dtype=np.float16)
    vectors = []
    ids = []
    shard_cache: dict[int, np.ndarray] = {}
    for row in rows:
        shard_id = row["row_id"] // SHARD_SIZE
        offset = row["row_id"] % SHARD_SIZE
        path = temp_embedding_path(shard_id)
        if not path.exists():
            raise RuntimeError(f"Missing temporary embedding shard: {path}")
        if shard_id not in shard_cache:
            shard_cache[shard_id] = np.load(path, mmap_mode="r")
        shard = shard_cache[shard_id]
        vectors.append(np.asarray(shard[offset], dtype=np.float16))
        ids.append(row["temporary_entity_id"])
    return [row["row_id"] for row in rows], ids, np.stack(vectors).astype(np.float16)


def choose_threshold(x_np: np.ndarray, method: str, sample_size: int = 20_000, topk: int = 20) -> tuple[float, dict]:
    import torch

    n = x_np.shape[0]
    if n < 2:
        return 1.0, {"n": n, "threshold_method": method, "threshold": 1.0}
    rng = np.random.default_rng(20260819)
    sample_idx = rng.choice(n, size=min(sample_size, n), replace=False)
    device = "cuda"
    x = torch.as_tensor(x_np, device=device, dtype=torch.float16)
    sims = []
    k = min(topk + 1, n)
    for start in range(0, len(sample_idx), 512):
        q_idx = sample_idx[start : start + 512]
        scores = x[q_idx] @ x.T
        vals, inds = torch.topk(scores, k=k, dim=1)
        vals = vals.float().cpu().numpy()
        inds = inds.cpu().numpy()
        for i, global_idx in enumerate(q_idx):
            for val, idx in zip(vals[i], inds[i], strict=False):
                if int(idx) != int(global_idx):
                    sims.append(float(val))
    arr = np.asarray(sims, dtype=np.float32)
    q1, q3 = np.percentile(arr, [25, 75])
    p90, p95, p99 = np.percentile(arr, [90, 95, 99])
    thresholds = {"q3": q3, "q90": p90, "q95": p95, "q99": p99}
    threshold = float(thresholds[method])
    return threshold, {
        "sample_pairs": int(len(arr)),
        "q1": float(q1),
        "q3": float(q3),
        "q90": float(p90),
        "q95": float(p95),
        "q99": float(p99),
        "threshold": threshold,
        "threshold_method": method,
    }


class IntUnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def build_similarity_clusters(class_id: str, ids: list[str], x_np: np.ndarray, threshold: float, method: str, topk: int = 20) -> dict:
    import torch

    n = x_np.shape[0]
    class_dir = TEMP_CLUSTER_DIR / class_id / method
    class_dir.mkdir(parents=True, exist_ok=True)
    uf = IntUnionFind(n)
    device = "cuda"
    x = torch.as_tensor(x_np, device=device, dtype=torch.float16)
    k = min(topk + 1, n)
    edge_count = 0
    for start in range(0, n, 512):
        stop = min(start + 512, n)
        scores = x[start:stop] @ x.T
        vals, inds = torch.topk(scores, k=k, dim=1)
        vals = vals.float().cpu().numpy()
        inds = inds.cpu().numpy()
        for i in range(stop - start):
            a = start + i
            for val, b in zip(vals[i], inds[i], strict=False):
                b = int(b)
                if b != a and float(val) >= threshold:
                    uf.union(a, b)
                    edge_count += 1
        if start and start % 25_600 == 0:
            write_status("cluster_graph_running", class_id=class_id, method=method, processed=start, total=n, edges=edge_count)
    comps: dict[int, list[str]] = defaultdict(list)
    for i, entity_id in enumerate(ids):
        comps[uf.find(i)].append(entity_id)
    clusters = [members for members in comps.values() if len(members) >= 2]
    clusters.sort(key=lambda members: (-len(members), members[0]))
    out_path = class_dir / f"{class_id}_clusters.tsv"
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["cluster_id", "temporary_entity_ids"])
        for index, members in enumerate(clusters, start=1):
            writer.writerow([f"{class_id}c{index:08d}", ";".join(members)])
    sizes = [len(x) for x in clusters]
    clustered = sum(sizes)
    stats = {
        "class_id": class_id,
        "threshold_method": method,
        "threshold": threshold,
        "entity_count": n,
        "cluster_count": len(clusters),
        "clustered_entity_count": clustered,
        "clustered_entity_ratio": clustered / n if n else 0,
        "unclustered_entity_count": n - clustered,
        "unclustered_entity_ratio": (n - clustered) / n if n else 0,
        "mean_cluster_size": float(np.mean(sizes)) if sizes else 0,
        "median_cluster_size": float(np.median(sizes)) if sizes else 0,
        "max_cluster_size": max(sizes) if sizes else 0,
        "binary_cluster_count": sum(1 for size in sizes if size == 2),
        "binary_cluster_ratio": sum(1 for size in sizes if size == 2) / len(sizes) if sizes else 0,
        "large_cluster_count_over_5000": sum(1 for size in sizes if size > 5000),
        "top_cluster_sizes": sizes[:10],
        "edge_count": edge_count,
        "clusters_path": str(out_path),
    }
    (class_dir / f"{class_id}_cluster_manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def cluster_class(class_id: str, threshold_mode: str) -> dict:
    all_done = TEMP_EMB_DIR / "all_embedding_complete.json"
    if not all_done.exists():
        build_temp_embeddings(class_id, batch_size=int(os.environ.get("TEMP_ENTITY_EMBED_BATCH_SIZE", "128")))
    _, ids, vectors = load_temp_vectors(class_id)
    methods = [threshold_mode] if threshold_mode != "auto" else ["q3", "q90", "q95", "q99"]
    attempts = []
    for method in methods:
        threshold, threshold_stats = choose_threshold(vectors, method)
        threshold_dir = TEMP_CLUSTER_DIR / class_id / method
        threshold_dir.mkdir(parents=True, exist_ok=True)
        (threshold_dir / f"{class_id}_threshold.json").write_text(json.dumps(threshold_stats, ensure_ascii=False, indent=2), encoding="utf-8")
        write_status("cluster_class_start", class_id=class_id, method=method, entity_count=len(ids), threshold=threshold)
        stats = build_similarity_clusters(class_id, ids, vectors, threshold, method)
        attempts.append(stats)
        write_status("cluster_class_done", class_id=class_id, method=method, stats=stats)
        if threshold_mode != "auto" or stats["max_cluster_size"] <= 5000:
            accepted = dict(stats)
            accepted["accepted_threshold_method"] = method
            (TEMP_CLUSTER_DIR / class_id / "accepted_cluster_manifest.json").write_text(
                json.dumps({"accepted": accepted, "attempts": attempts}, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return accepted
    accepted = dict(attempts[-1])
    accepted["accepted_threshold_method"] = attempts[-1]["threshold_method"]
    accepted["warning"] = "max_cluster_size remains above 5000 after q99"
    (TEMP_CLUSTER_DIR / class_id / "accepted_cluster_manifest.json").write_text(
        json.dumps({"accepted": accepted, "attempts": attempts}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return accepted


def cluster_all(threshold_mode: str) -> None:
    build_temp_embeddings(None, batch_size=int(os.environ.get("TEMP_ENTITY_EMBED_BATCH_SIZE", "128")))
    summary = {}
    for class_id in CLASS_IDS:
        summary[class_id] = cluster_class(class_id, threshold_mode)
    path = TEMP_CLUSTER_DIR / "temporary_similarity_cluster_statistics.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_status("cluster_all_complete", output=str(path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build-temp-entities", "embed-class", "embed-all", "cluster-class", "cluster-all"])
    parser.add_argument("--class-id", choices=CLASS_IDS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threshold-mode", choices=["auto", "q3", "q90", "q95", "q99"], default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.command == "build-temp-entities":
        build_temporary_entities(args.class_id, args.overwrite)
    elif args.command == "embed-class":
        if not args.class_id:
            raise SystemExit("--class-id is required")
        build_temp_embeddings(args.class_id, args.batch_size)
    elif args.command == "embed-all":
        build_temp_embeddings(None, args.batch_size)
    elif args.command == "cluster-class":
        if not args.class_id:
            raise SystemExit("--class-id is required")
        cluster_class(args.class_id, args.threshold_mode)
    elif args.command == "cluster-all":
        cluster_all(args.threshold_mode)


if __name__ == "__main__":
    main()
