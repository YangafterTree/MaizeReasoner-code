#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


csv.field_size_limit(sys.maxsize)

ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
TEMP_DIR = DB_DIR / "temporary_entities"
TEMP_INDEX = TEMP_DIR / "temporary_entity_index_full.tsv"
TEMP_EMB_DIR = TEMP_DIR / "embedding"
TEMP_CLUSTER_DIR = TEMP_DIR / "clusters"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = DB_DIR / "entities/_work/ds_cluster_merge_large_iterative"
MODEL_DIR = Path(os.environ.get("MAIZE_ENTITY_EMBEDDING_MODEL", ROOT / "inputs/models/entity_embedding"))
SHARD_SIZE = 100_000


sys.path.insert(0, str(SCRIPT_DIR))


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clean_text(value: object) -> str:
    return " ".join(str(value or "").replace("\t", " ").split())


def split_list(value: object) -> list[str]:
    if isinstance(value, list):
        raw = value
    else:
        raw = str(value or "").replace("|", ";").split(";")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = clean_text(item)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def unique_preserve(values: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = clean_text(value)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def simple_name_key(value: str) -> str:
    text = clean_text(value).casefold()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def name_quality(value: str) -> tuple[int, int, int, str]:
    text = clean_text(value)
    key = simple_name_key(text)
    penalty = 0
    if not key:
        penalty += 1000
    if len(text) > 120:
        penalty += 100
    if re.search(r"\b(source context|denotes|figure|table)\b", text, re.I):
        penalty += 200
    if text.endswith("s") and not text.endswith(("ss", "us", "is")):
        penalty += 5
    return (penalty, len(key.split()), len(text), text.casefold())


def choose_primary_name(units: list[dict]) -> str:
    names = [clean_text(unit.get("name")) for unit in units if simple_name_key(clean_text(unit.get("name")))]
    if not names:
        for unit in units:
            names.extend(split_list(unit.get("aliases")))
    names = [name for name in names if simple_name_key(name)]
    return sorted(names, key=name_quality)[0] if names else ""


def merge_definitions(units: list[dict], max_chars: int = 50_000) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    total = 0
    for unit in units:
        text = clean_text(unit.get("definition"))
        if not text:
            continue
        key = re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()
        if key in seen:
            continue
        seen.add(key)
        if total + len(text) + 1 > max_chars:
            parts.append(f"[Definition concatenation truncated after {len(parts)} unique definitions.]")
            break
        parts.append(text)
        total += len(text) + 1
    return " ".join(parts)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def load_temp_index(class_ids: set[str] | None = None) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with TEMP_INDEX.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if class_ids and row["class_id"] not in class_ids:
                continue
            row["row_id"] = int(row["row_id"])
            row["source_entity_count"] = int(row.get("source_entity_count") or 1)
            rows[row["temporary_entity_id"]] = row
    return rows


def read_q95_members(class_id: str, cluster_id: str) -> list[str]:
    path = TEMP_CLUSTER_DIR / class_id / "q95" / f"{class_id}_clusters.tsv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row["cluster_id"] == cluster_id:
                return [item for item in row["temporary_entity_ids"].split(";") if item]
    raise KeyError(f"missing q95 cluster: {class_id}/{cluster_id}")


def class_threshold(class_id: str, key: str) -> float:
    path = TEMP_CLUSTER_DIR / class_id / "q95" / f"{class_id}_threshold.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data[key])


def load_original_vectors(ids: list[str], index: dict[str, dict]) -> np.ndarray:
    cache: dict[int, np.ndarray] = {}
    vectors: list[np.ndarray] = []
    for entity_id in ids:
        row_id = int(index[entity_id]["row_id"])
        shard_id = row_id // SHARD_SIZE
        offset = row_id % SHARD_SIZE
        if shard_id not in cache:
            cache[shard_id] = np.load(TEMP_EMB_DIR / f"temporary_entity_embeddings_{shard_id:05d}.float16.npy", mmap_mode="r")
        vectors.append(np.asarray(cache[shard_id][offset], dtype=np.float16))
    return np.stack(vectors).astype(np.float16)


def unit_from_temp(row: dict) -> dict:
    source_ids = [item for item in str(row.get("source_entity_ids", "")).split(";") if item]
    return {
        "unit_id": row["temporary_entity_id"],
        "source_temporary_entity_ids": [row["temporary_entity_id"]],
        "source_entity_ids": source_ids,
        "name": clean_text(row.get("entity_name")),
        "aliases": split_list(row.get("aliases")),
        "definition": clean_text(row.get("definition")),
        "source_entity_count": int(row.get("source_entity_count") or 1),
        "embedding_text": clean_text(row.get("embedding_text")) or clean_text(row.get("entity_name")),
        "unit_kind": "original_temporary_entity",
    }


def ds_entity_payload(unit: dict, max_definition_chars: int, max_aliases: int) -> dict:
    definition = clean_text(unit.get("definition"))
    if len(definition) > max_definition_chars:
        definition = definition[:max_definition_chars].rsplit(" ", 1)[0].rstrip() + " ..."
    return {
        "temporary_entity_id": unit["unit_id"],
        "name": clean_text(unit.get("name")),
        "aliases": split_list(unit.get("aliases"))[:max_aliases],
        "definition": definition,
        "source_entity_count": int(unit.get("source_entity_count") or 1),
    }


def load_units(path: Path) -> list[dict]:
    units: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                units.append(json.loads(line))
    return units


def write_units(path: Path, units: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for unit in units:
            handle.write(json.dumps(unit, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_vectors(path: Path) -> np.ndarray:
    return np.load(path)


def write_vectors(path: Path, ids_path: Path, vectors: np.ndarray, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors.astype(np.float16))
    ids_path.write_text("\n".join(ids) + "\n", encoding="utf-8")


def cluster_vectors(
    ids: list[str],
    vectors: np.ndarray,
    threshold: float,
    topk: int,
    blocked_pairs: set[tuple[str, str]] | None = None,
) -> tuple[list[list[str]], int]:
    import torch

    n = len(ids)
    if n < 2:
        return [], 0
    blocked_pairs = blocked_pairs or set()
    uf = UnionFind(n)
    device = "cuda"
    x = torch.as_tensor(vectors, device=device, dtype=torch.float16)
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
            ida = ids[a]
            for val, b in zip(vals[i], inds[i], strict=False):
                b = int(b)
                if b == a or float(val) < threshold:
                    continue
                pair = (ida, ids[b]) if ida < ids[b] else (ids[b], ida)
                if pair in blocked_pairs:
                    continue
                uf.union(a, b)
                edge_count += 1
    comps: dict[int, list[str]] = defaultdict(list)
    for index, entity_id in enumerate(ids):
        comps[uf.find(index)].append(entity_id)
    clusters = [members for members in comps.values() if len(members) >= 2]
    clusters.sort(key=lambda members: (-len(members), members[0]))
    return clusters, edge_count


def summarize_clusters(clusters: list[list[str]], total: int) -> dict:
    sizes = [len(item) for item in clusters]
    clustered = sum(sizes)
    return {
        "cluster_count": len(clusters),
        "clustered_entity_count": clustered,
        "unclustered_entity_count": total - clustered,
        "max_cluster_size": max(sizes) if sizes else 0,
        "top10_sizes": sizes[:10],
        "mean_cluster_size": float(np.mean(sizes)) if sizes else 0.0,
        "binary_cluster_count": sum(1 for size in sizes if size == 2),
        "binary_cluster_ratio": (sum(1 for size in sizes if size == 2) / len(sizes)) if sizes else 0.0,
    }


def round_dir(work_dir: Path, target_cluster_id: str, round_index: int) -> Path:
    return work_dir / target_cluster_id / f"round_{round_index:02d}"


def initial_state(work_dir: Path, target: tuple[str, str], index: dict[str, dict]) -> tuple[list[dict], np.ndarray]:
    class_id, cluster_id = target
    rdir = round_dir(work_dir, cluster_id, 1)
    units_path = rdir / "active_units.jsonl"
    vectors_path = rdir / "active_vectors.float16.npy"
    ids_path = rdir / "active_vector_ids.txt"
    if units_path.exists() and vectors_path.exists():
        units = load_units(units_path)
        return units, load_vectors(vectors_path)
    members = read_q95_members(class_id, cluster_id)
    units = [unit_from_temp(index[entity_id]) for entity_id in members]
    vectors = load_original_vectors(members, index)
    write_units(units_path, units)
    write_vectors(vectors_path, ids_path, vectors, [unit["unit_id"] for unit in units])
    return units, vectors


def load_round_state(work_dir: Path, target: tuple[str, str], round_index: int, index: dict[str, dict]) -> tuple[list[dict], np.ndarray]:
    if round_index == 1:
        return initial_state(work_dir, target, index)
    class_id, cluster_id = target
    prev = round_dir(work_dir, cluster_id, round_index - 1)
    units_path = prev / "next_active_units.jsonl"
    vectors_path = prev / "next_active_vectors.float16.npy"
    if not units_path.exists() or not vectors_path.exists():
        raise FileNotFoundError(f"previous round state missing for {cluster_id} round {round_index}")
    return load_units(units_path), load_vectors(vectors_path)


def write_input_shards(rdir: Path, payloads: list[dict], clusters_per_shard: int) -> None:
    input_dir = rdir / "inputs_shards"
    input_dir.mkdir(parents=True, exist_ok=True)
    for old in input_dir.glob("shard_*.jsonl"):
        old.unlink()
    shard_summaries = []
    shard_index_path = rdir / "shard_index.tsv"
    index_handle = shard_index_path.open("w", encoding="utf-8", newline="")
    index_writer = csv.writer(index_handle, delimiter="\t", lineterminator="\n")
    index_writer.writerow(["cluster_id", "class_id", "entity_count", "shard_file", "line_number"])
    for shard_index, start in enumerate(range(0, len(payloads), clusters_per_shard), start=1):
        part = payloads[start : start + clusters_per_shard]
        path = input_dir / f"shard_{shard_index:06d}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for line_number, payload in enumerate(part, start=1):
                handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
                index_writer.writerow(
                    [
                        payload.get("cluster_id", ""),
                        payload.get("class_id", ""),
                        len(payload.get("entities", [])),
                        path.name,
                        line_number,
                    ]
                )
        shard_summaries.append({"shard_file": path.name, "cluster_count": len(part)})
    index_handle.close()
    (rdir / "input_shard_manifest.json").write_text(
        json.dumps(
            {
                "created_at": now_utc(),
                "payload_count": len(payloads),
                "shard_index": str(shard_index_path),
                "shards": shard_summaries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def prepare_round(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    class_ids = {args.cluster_id[:3]}
    index = load_temp_index(class_ids)
    if not re.fullmatch(r"s\d{2}c\d{8}", args.cluster_id):
        raise ValueError("Invalid cluster identifier")
    targets = [(args.cluster_id[:3], args.cluster_id)]
    if not targets:
        raise SystemExit(f"unknown target cluster: {args.cluster_id}")
    summary = {"created_at": now_utc(), "round": args.round, "targets": []}
    for target in targets:
        class_id, cluster_id = target
        units, vectors = load_round_state(work_dir, target, args.round, index)
        unit_ids = [unit["unit_id"] for unit in units]
        rdir = round_dir(work_dir, cluster_id, args.round)
        rdir.mkdir(parents=True, exist_ok=True)
        if args.from_previous_q95:
            if args.round <= 1:
                raise SystemExit("--from-previous-q95 requires --round greater than 1")
            prev_q95 = round_dir(work_dir, cluster_id, args.round - 1) / "q95_recluster_after_round.tsv"
            previous = load_subclusters(prev_q95)
            q95_clusters = list(previous.values())
            q95_clusters.sort(key=lambda members: (-len(members), members[0]))
            if args.split_oversize_from_previous_q95:
                unit_index = {unit_id: index_number for index_number, unit_id in enumerate(unit_ids)}
                q99_threshold = class_threshold(class_id, "q99")
                clusters = []
                edge_count = 0
                for q95_members in q95_clusters:
                    if len(q95_members) <= args.max_ds_cluster_size:
                        continue
                    subset_vectors = np.stack([vectors[unit_index[unit_id]] for unit_id in q95_members]).astype(np.float16)
                    split_clusters, split_edges = cluster_vectors(q95_members, subset_vectors, q99_threshold, args.topk)
                    clusters.extend(split_clusters)
                    edge_count += split_edges
                clusters.sort(key=lambda members: (-len(members), members[0]))
                threshold = q99_threshold
                source_mode = "oversize_previous_q95_split_by_q99"
            else:
                clusters = q95_clusters
                threshold = class_threshold(class_id, "q95")
                edge_count = 0
                source_mode = "previous_round_q95_recluster"
        else:
            threshold = class_threshold(class_id, "q99")
            clusters, edge_count = cluster_vectors(unit_ids, vectors, threshold, args.topk)
            source_mode = "q99_split"
        cluster_path = rdir / "q99_subclusters.tsv"
        with cluster_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["subcluster_id", "unit_ids"])
            for index_number, members in enumerate(clusters, start=1):
                writer.writerow([f"{cluster_id}r{args.round:02d}q99c{index_number:08d}", ";".join(members)])
        unit_lookup = {unit["unit_id"]: unit for unit in units}
        payloads = []
        for index_number, members in enumerate(clusters, start=1):
            payloads.append(
                {
                    "cluster_id": f"{cluster_id}r{args.round:02d}q99c{index_number:08d}",
                    "parent_cluster_id": cluster_id,
                    "class_id": class_id,
                    "task": "decide high-confidence entity merges within this one q99 subcluster from a former giant cluster",
                    "entities": [
                        ds_entity_payload(unit_lookup[unit_id], args.max_definition_chars, args.max_aliases)
                        for unit_id in members
                    ],
                    "input_policy": {
                        "source": "large_cluster_iterative_q99_split",
                        "round": args.round,
                        "source_mode": source_mode,
                        "threshold": threshold,
                    },
                }
            )
        write_input_shards(rdir, payloads, args.clusters_per_shard)
        stats = summarize_clusters(clusters, len(units))
        stats.update(
            {
                "cluster_id": cluster_id,
                "class_id": class_id,
                "round": args.round,
                "source_mode": source_mode,
                "threshold": threshold,
                "edge_count": edge_count,
                "q99_subclusters_path": str(cluster_path),
                "input_shards": str(rdir / "inputs_shards"),
            }
        )
        (rdir / "prepare_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["targets"].append(stats)
        print(json.dumps(stats, ensure_ascii=False), flush=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / f"prepare_round_{args.round:02d}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def iter_parsed_records(parsed_dir: Path):
    for path in sorted(parsed_dir.glob("shard_*.parsed.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                yield json.loads(line)


def load_subclusters(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            cluster_id = row.get("subcluster_id") or row.get("cluster_id")
            if not cluster_id:
                continue
            out[cluster_id] = [item for item in row["unit_ids"].split(";") if item]
    return out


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


def embed_texts(texts: list[str], batch_size: int) -> np.ndarray:
    import torch

    tokenizer, model, device = load_model()
    output: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            result = model(**encoded)
            pooled = mean_pool(result.last_hidden_state, encoded["attention_mask"])
        output.append(pooled.detach().cpu().numpy().astype(np.float16))
    return np.concatenate(output, axis=0).astype(np.float16) if output else np.zeros((0, 1024), dtype=np.float16)


def make_merged_unit(parent_cluster_id: str, round_index: int, serial: int, source_units: list[dict], group: dict) -> dict:
    name = clean_text(group.get("merged_entity_name")) or choose_primary_name(source_units)
    definition = clean_text(group.get("merged_definition")) or merge_definitions(source_units)
    aliases = []
    source_temp_ids = []
    source_entity_ids = []
    source_count = 0
    for unit in source_units:
        aliases.append(clean_text(unit.get("name")))
        aliases.extend(split_list(unit.get("aliases")))
        source_temp_ids.extend(unit.get("source_temporary_entity_ids") or [unit["unit_id"]])
        source_entity_ids.extend(unit.get("source_entity_ids") or [])
        source_count += int(unit.get("source_entity_count") or 1)
    aliases = [item for item in unique_preserve(aliases) if simple_name_key(item) != simple_name_key(name)]
    return {
        "unit_id": f"{parent_cluster_id}RM{round_index:02d}_{serial:08d}",
        "source_temporary_entity_ids": unique_preserve(source_temp_ids),
        "source_entity_ids": unique_preserve(source_entity_ids),
        "name": name,
        "aliases": aliases,
        "definition": definition,
        "source_entity_count": source_count,
        "embedding_text": f"{name}. {definition}" if definition else name,
        "unit_kind": "ds_merged_iterative_unit",
    }


def load_blocked_pairs(path: Path) -> set[tuple[str, str]]:
    blocked: set[tuple[str, str]] = set()
    if not path.exists():
        return blocked
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                a, b = parts[:2]
                blocked.add((a, b) if a < b else (b, a))
    return blocked


def write_blocked_pairs(path: Path, blocked: set[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for a, b in sorted(blocked):
            handle.write(f"{a}\t{b}\n")


def apply_round(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    class_ids = {args.cluster_id[:3]}
    index = load_temp_index(class_ids)
    if not re.fullmatch(r"s\d{2}c\d{8}", args.cluster_id):
        raise ValueError("Invalid cluster identifier")
    targets = [(args.cluster_id[:3], args.cluster_id)]
    summary = {"created_at": now_utc(), "round": args.round, "targets": []}
    for target in targets:
        class_id, cluster_id = target
        rdir = round_dir(work_dir, cluster_id, args.round)
        units, vectors = load_round_state(work_dir, target, args.round, index)
        unit_lookup = {unit["unit_id"]: unit for unit in units}
        vector_lookup = {unit["unit_id"]: vectors[index_number] for index_number, unit in enumerate(units)}
        subclusters = load_subclusters(rdir / "q99_subclusters.tsv")
        parsed_dir = rdir / "parsed_shards"
        parsed_records = list(iter_parsed_records(parsed_dir))
        parsed_ids = {record["cluster_id"] for record in parsed_records}
        missing = sorted(set(subclusters) - parsed_ids)
        if missing:
            raise RuntimeError(f"{cluster_id} round {args.round} has {len(missing)} missing parsed subclusters")

        consumed: set[str] = set()
        added_next: set[str] = set()
        next_units: list[dict] = []
        merge_serial = 0
        blocked = load_blocked_pairs(work_dir / cluster_id / "blocked_pairs.tsv")
        merge_map_rows: list[dict] = []
        for record in parsed_records:
            parsed = record.get("parsed") or record
            subcluster_id = parsed.get("cluster_id") or record.get("cluster_id")
            members = subclusters[subcluster_id]
            representatives: list[str] = []
            merged_source_unit_ids: set[str] = set()
            for group in parsed.get("merge_groups", []):
                ids = [item for item in group.get("source_temporary_entity_ids", []) if item in unit_lookup]
                if len(ids) < 2:
                    continue
                merge_serial += 1
                merged_source_unit_ids.update(ids)
                source_units = [unit_lookup[item] for item in ids]
                merged_unit = make_merged_unit(cluster_id, args.round, merge_serial, source_units, group)
                next_units.append(merged_unit)
                added_next.add(merged_unit["unit_id"])
                representatives.append(merged_unit["unit_id"])
                merge_map_rows.append(
                    {
                        "new_unit_id": merged_unit["unit_id"],
                        "source_unit_ids": ids,
                        "source_temporary_entity_ids": merged_unit["source_temporary_entity_ids"],
                        "subcluster_id": subcluster_id,
                    }
                )
            for unit_id in members:
                if unit_id in merged_source_unit_ids:
                    continue
                if unit_id not in added_next:
                    next_units.append(unit_lookup[unit_id])
                    added_next.add(unit_id)
                representatives.append(unit_id)
            for i, a in enumerate(representatives):
                for b in representatives[i + 1 :]:
                    blocked.add((a, b) if a < b else (b, a))
            consumed.update(members)

        for unit in units:
            if unit["unit_id"] not in consumed and unit["unit_id"] not in added_next:
                next_units.append(unit)
                added_next.add(unit["unit_id"])
        new_merge_units = [unit for unit in next_units if unit["unit_kind"] == "ds_merged_iterative_unit" and unit["unit_id"].startswith(f"{cluster_id}RM{args.round:02d}_")]
        if new_merge_units:
            new_vectors = embed_texts([unit["embedding_text"] for unit in new_merge_units], args.embed_batch_size)
            new_vector_by_id = {unit["unit_id"]: new_vectors[index_number] for index_number, unit in enumerate(new_merge_units)}
        else:
            new_vector_by_id = {}
        next_vectors: list[np.ndarray] = []
        for unit in next_units:
            if unit["unit_id"] in new_vector_by_id:
                next_vectors.append(new_vector_by_id[unit["unit_id"]])
            elif unit["unit_id"] in vector_lookup:
                next_vectors.append(vector_lookup[unit["unit_id"]])
        if len(next_units) != len(next_vectors):
            raise RuntimeError(f"unit/vector count mismatch for {cluster_id}: {len(next_units)} vs {len(next_vectors)}")

        next_ids = [unit["unit_id"] for unit in next_units]
        next_array = np.stack(next_vectors).astype(np.float16)
        q95_threshold = class_threshold(class_id, "q95")
        q95_clusters, edge_count = cluster_vectors(next_ids, next_array, q95_threshold, args.topk, blocked)
        q95_path = rdir / "q95_recluster_after_round.tsv"
        with q95_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["cluster_id", "unit_ids"])
            for index_number, members in enumerate(q95_clusters, start=1):
                writer.writerow([f"{cluster_id}r{args.round:02d}q95c{index_number:08d}", ";".join(members)])
        write_units(rdir / "next_active_units.jsonl", next_units)
        write_vectors(rdir / "next_active_vectors.float16.npy", rdir / "next_active_vector_ids.txt", next_array, next_ids)
        write_blocked_pairs(work_dir / cluster_id / "blocked_pairs.tsv", blocked)
        with (rdir / "merge_unit_map.jsonl").open("w", encoding="utf-8") as handle:
            for row in merge_map_rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stats = summarize_clusters(q95_clusters, len(next_units))
        stats.update(
            {
                "cluster_id": cluster_id,
                "class_id": class_id,
                "round": args.round,
                "input_unit_count": len(units),
                "next_unit_count": len(next_units),
                "merge_group_count": len(merge_map_rows),
                "q95_threshold": q95_threshold,
                "q95_edge_count": edge_count,
                "blocked_pair_count": len(blocked),
                "q95_recluster_path": str(q95_path),
                "needs_another_split": stats["max_cluster_size"] > args.giant_limit,
            }
        )
        (rdir / "apply_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["targets"].append(stats)
        print(json.dumps(stats, ensure_ascii=False), flush=True)
    (work_dir / f"apply_round_{args.round:02d}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare-round")
    prep.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    prep.add_argument("--round", type=int, default=1)
    prep.add_argument("--cluster-id", required=True)
    prep.add_argument("--topk", type=int, default=20)
    prep.add_argument("--clusters-per-shard", type=int, default=250)
    prep.add_argument("--max-definition-chars", type=int, default=450)
    prep.add_argument("--max-aliases", type=int, default=5)
    prep.add_argument("--from-previous-q95", action="store_true")
    prep.add_argument("--split-oversize-from-previous-q95", action="store_true")
    prep.add_argument("--max-ds-cluster-size", type=int, default=500)
    app = sub.add_parser("apply-round")
    app.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    app.add_argument("--round", type=int, default=1)
    app.add_argument("--cluster-id", required=True)
    app.add_argument("--topk", type=int, default=20)
    app.add_argument("--embed-batch-size", type=int, default=128)
    app.add_argument("--giant-limit", type=int, default=5000)
    args = parser.parse_args()
    if args.command == "prepare-round":
        prepare_round(args)
    elif args.command == "apply-round":
        apply_round(args)


if __name__ == "__main__":
    main()
