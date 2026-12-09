#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_ENTITY_INDEX = ROOT / "KG/Entity/entity_index.jsonl"
DEFAULT_OUT_DIR = ROOT / "other/entity_similarity_qwen3_0_6b_q95_topk"
DEFAULT_MODEL_DIR = Path(os.environ.get("MAIZE_ENTITY_EMBEDDING_MODEL", ROOT / "inputs/models/entity_embedding"))
CLASS_IDS = [f"s{i:02d}" for i in range(1, 11)]
DEFAULT_SHARD_SIZE = 100_000

csv.field_size_limit(sys.maxsize)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clean_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = "; ".join(str(item).strip() for item in value if str(item).strip())
    return " ".join(str(value).replace("\t", " ").split())


def embedding_text(obj: dict) -> str:
    name = clean_text(obj.get("entity_name") or obj.get("name") or obj.get("primary_name"))
    definition = clean_text(obj.get("definition") or obj.get("biological_definition"))
    return f"{name}. {definition}" if definition else name


def json_line(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json_line(obj))


def out_paths(out_dir: Path) -> dict[str, Path]:
    return {
        "index": out_dir / "entity_embedding_index.tsv",
        "manifest": out_dir / "manifest.json",
        "status": out_dir / "run_status.json",
        "status_log": out_dir / "logs/status.jsonl",
        "emb_dir": out_dir / "embeddings",
        "member_dir": out_dir / "class_members",
        "threshold_dir": out_dir / "thresholds",
        "similar_dir": out_dir / "similar_entities",
        "cluster_dir": out_dir / "clusters",
        "audit_dir": out_dir / "audit",
    }


def write_status(out_dir: Path, stage: str, **extra: object) -> None:
    paths = out_paths(out_dir)
    payload = {"stage": stage, "updated_at": now_utc()}
    payload.update(extra)
    write_json(paths["status"], payload)
    append_jsonl(paths["status_log"], payload)
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def ensure_dirs(out_dir: Path) -> None:
    paths = out_paths(out_dir)
    for key in ["emb_dir", "member_dir", "threshold_dir", "similar_dir", "cluster_dir", "audit_dir"]:
        paths[key].mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)


def iter_entities(entity_index: Path):
    with entity_index.open("r", encoding="utf-8") as handle:
        for row_id, line in enumerate(handle):
            if not line.strip():
                continue
            obj = json.loads(line)
            yield row_id, obj


def build_index(entity_index: Path, out_dir: Path, force: bool = False) -> dict:
    ensure_dirs(out_dir)
    paths = out_paths(out_dir)
    if paths["index"].exists() and not force:
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        write_status(out_dir, "index_exists", total_entities=manifest.get("total_entities"))
        return manifest

    write_status(out_dir, "index_start", source=str(entity_index))
    for path in paths["member_dir"].glob("*.tsv"):
        path.unlink()

    class_handles: dict[str, object] = {}
    class_writers: dict[str, csv.writer] = {}
    missing_path = paths["audit_dir"] / "index_unresolved.tsv"
    tmp_index = paths["index"].with_suffix(".tsv.tmp")
    counts = Counter()
    class_names: dict[str, str] = {}
    missing_count = 0
    total = 0

    try:
        with tmp_index.open("w", encoding="utf-8", newline="") as index_handle, missing_path.open(
            "w", encoding="utf-8", newline=""
        ) as missing_handle:
            index_writer = csv.writer(index_handle, delimiter="\t", lineterminator="\n")
            missing_writer = csv.writer(missing_handle, delimiter="\t", lineterminator="\n")
            index_writer.writerow(
                ["row_id", "entity_id", "class_id", "class_name", "entity_name", "embedding_text_sha1", "embedding_char_div_3"]
            )
            missing_writer.writerow(["row_id", "entity_id", "reason"])
            for row_id, obj in iter_entities(entity_index):
                entity_id = clean_text(obj.get("entity_id"))
                class_id = clean_text(obj.get("class_id"))
                class_name = clean_text(obj.get("class_name"))
                name = clean_text(obj.get("entity_name"))
                text = embedding_text(obj)
                reasons = []
                if not entity_id:
                    reasons.append("missing_entity_id")
                if not class_id:
                    reasons.append("missing_class_id")
                if class_id and class_id not in CLASS_IDS:
                    reasons.append("unexpected_class_id")
                if not name:
                    reasons.append("missing_entity_name")
                if not text:
                    reasons.append("missing_embedding_text")
                if reasons:
                    missing_count += 1
                    missing_writer.writerow([row_id, entity_id, ";".join(reasons)])
                    continue

                digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
                index_writer.writerow([row_id, entity_id, class_id, class_name, name, digest, max(1, math.ceil(len(text) / 3))])
                if class_id not in class_writers:
                    member_path = paths["member_dir"] / f"{class_id}_members.tsv"
                    handle = member_path.open("w", encoding="utf-8", newline="")
                    class_handles[class_id] = handle
                    writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
                    writer.writerow(["row_id", "entity_id"])
                    class_writers[class_id] = writer
                class_writers[class_id].writerow([row_id, entity_id])
                counts[class_id] += 1
                class_names.setdefault(class_id, class_name)
                total += 1
                if total % 100_000 == 0:
                    write_status(out_dir, "index_running", indexed_entities=total, missing_count=missing_count)
    finally:
        for handle in class_handles.values():
            handle.close()

    os.replace(tmp_index, paths["index"])
    manifest = {
        "created_at": now_utc(),
        "source_entity_index": str(entity_index),
        "output_dir": str(out_dir),
        "model_dir": str(DEFAULT_MODEL_DIR),
        "total_entities": total,
        "missing_index_rows": missing_count,
        "class_counts": {cid: {"class_name": class_names.get(cid, ""), "count": counts.get(cid, 0)} for cid in CLASS_IDS},
        "method": {
            "embedding_text": "entity_name + period + definition",
            "embedding_model": "Qwen3-Embedding-0.6B",
            "pooling": "attention-mask mean pooling followed by L2 normalization",
            "similarity": "cosine similarity from normalized vector dot product",
            "threshold": "per-class Q95 over sampled top-k similarities",
        },
    }
    write_json(paths["manifest"], manifest)
    write_status(out_dir, "index_complete", total_entities=total, missing_count=missing_count)
    return manifest


def import_embedding_runtime():
    import torch
    from transformers import AutoModel, AutoTokenizer

    return torch, AutoModel, AutoTokenizer


def load_model(model_dir: Path):
    torch, AutoModel, AutoTokenizer = import_embedding_runtime()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    device = "cuda"
    model.to(device)
    model.eval()
    return torch, tokenizer, model, device


def mean_pool(torch, last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    pooled = torch.sum(last_hidden_state * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
    return torch.nn.functional.normalize(pooled, p=2, dim=1)


def embed_batch(torch, tokenizer, model, device: str, texts: list[str], max_length: int) -> np.ndarray:
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        output = model(**encoded)
        pooled = mean_pool(torch, output.last_hidden_state, encoded["attention_mask"])
    return pooled.detach().cpu().numpy().astype(np.float16)


def shard_paths(out_dir: Path, shard_id: int) -> tuple[Path, Path]:
    emb_dir = out_paths(out_dir)["emb_dir"]
    return emb_dir / f"entity_embeddings_{shard_id:05d}.float16.npy", emb_dir / f"entity_embedding_ids_{shard_id:05d}.txt"


def shard_done(out_dir: Path, shard_id: int) -> bool:
    emb_path, ids_path = shard_paths(out_dir, shard_id)
    return emb_path.exists() and ids_path.exists() and emb_path.stat().st_size > 0 and ids_path.stat().st_size > 0


def write_embedding_shard(out_dir: Path, shard_id: int, vectors: list[np.ndarray], entity_ids: list[str]) -> None:
    if not vectors:
        return
    emb_path, ids_path = shard_paths(out_dir, shard_id)
    tmp_emb = emb_path.with_suffix(".npy.tmp")
    tmp_ids = ids_path.with_suffix(".txt.tmp")
    array = np.concatenate(vectors, axis=0)
    np.save(tmp_emb, array)
    tmp_ids.write_text("\n".join(entity_ids) + "\n", encoding="utf-8")
    final_tmp = Path(str(tmp_emb) + ".npy") if not tmp_emb.exists() and Path(str(tmp_emb) + ".npy").exists() else tmp_emb
    os.replace(final_tmp, emb_path)
    os.replace(tmp_ids, ids_path)


def run_embedding(entity_index: Path, out_dir: Path, model_dir: Path, batch_size: int, max_length: int, shard_size: int) -> None:
    ensure_dirs(out_dir)
    build_index(entity_index, out_dir)
    write_status(out_dir, "embedding_model_load_start", model_dir=str(model_dir), batch_size=batch_size, max_length=max_length)
    torch, tokenizer, model, device = load_model(model_dir)
    write_status(out_dir, "embedding_start", device=device, batch_size=batch_size, max_length=max_length)

    shard_id = 0
    shard_vectors: list[np.ndarray] = []
    shard_ids: list[str] = []
    batch_texts: list[str] = []
    batch_ids: list[str] = []
    rows_done = 0
    rows_embedded = 0
    last_status = 0

    def flush_batch() -> None:
        nonlocal batch_texts, batch_ids, rows_embedded
        if not batch_texts:
            return
        shard_vectors.append(embed_batch(torch, tokenizer, model, device, batch_texts, max_length))
        shard_ids.extend(batch_ids)
        rows_embedded += len(batch_texts)
        batch_texts = []
        batch_ids = []

    def flush_shard(done_shard_id: int) -> None:
        nonlocal shard_vectors, shard_ids
        if shard_vectors and not shard_done(out_dir, done_shard_id):
            write_embedding_shard(out_dir, done_shard_id, shard_vectors, shard_ids)
            write_status(out_dir, "embedding_shard_written", shard=done_shard_id, shard_rows=len(shard_ids), rows_done=rows_done)
        shard_vectors = []
        shard_ids = []

    for row_id, obj in iter_entities(entity_index):
        wanted_shard = row_id // shard_size
        if wanted_shard != shard_id:
            flush_batch()
            flush_shard(shard_id)
            shard_id = wanted_shard
        rows_done += 1
        if shard_done(out_dir, wanted_shard):
            if rows_done - last_status >= 100_000:
                last_status = rows_done
                write_status(out_dir, "embedding_skip_existing", rows_done=rows_done, current_shard=wanted_shard)
            continue
        entity_id = clean_text(obj.get("entity_id"))
        text = embedding_text(obj)
        if not entity_id or not text:
            continue
        batch_texts.append(text)
        batch_ids.append(entity_id)
        if len(batch_texts) >= batch_size:
            flush_batch()
            if rows_done - last_status >= 10_000:
                last_status = rows_done
                write_status(out_dir, "embedding_running", rows_done=rows_done, rows_embedded=rows_embedded, current_shard=shard_id)

    flush_batch()
    flush_shard(shard_id)
    write_status(out_dir, "embedding_complete", rows_done=rows_done, rows_embedded=rows_embedded)


def load_class_members(out_dir: Path, class_id: str) -> tuple[list[int], list[str]]:
    path = out_paths(out_dir)["member_dir"] / f"{class_id}_members.tsv"
    row_ids: list[int] = []
    entity_ids: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            row_ids.append(int(row["row_id"]))
            entity_ids.append(row["entity_id"])
    return row_ids, entity_ids


def load_class_vectors(out_dir: Path, class_id: str, shard_size: int) -> tuple[list[str], np.ndarray]:
    row_ids, entity_ids = load_class_members(out_dir, class_id)
    if not row_ids:
        return [], np.empty((0, 0), dtype=np.float16)
    grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for pos, row_id in enumerate(row_ids):
        grouped[row_id // shard_size].append((pos, row_id % shard_size))
    vectors_by_pos: list[np.ndarray | None] = [None] * len(row_ids)
    for shard_id in sorted(grouped):
        emb_path, _ = shard_paths(out_dir, shard_id)
        if not emb_path.exists():
            raise RuntimeError(f"Missing embedding shard: {emb_path}")
        shard = np.load(emb_path, mmap_mode="r")
        offsets = [offset for _, offset in grouped[shard_id]]
        arr = np.asarray(shard[offsets], dtype=np.float16)
        for local, (pos, _) in enumerate(grouped[shard_id]):
            vectors_by_pos[pos] = arr[local]
    vectors = np.stack([vec for vec in vectors_by_pos if vec is not None]).astype(np.float16)
    return entity_ids, vectors


def choose_threshold(x_np: np.ndarray, method: str, sample_size: int, topk: int, query_batch_size: int) -> tuple[float, dict]:
    import torch

    n = x_np.shape[0]
    if n < 2:
        return 1.0, {"n": n, "threshold_method": method, "threshold": 1.0, "sample_pairs": 0}
    rng = np.random.default_rng(20260819)
    sample_idx = rng.choice(n, size=min(sample_size, n), replace=False)
    device = "cuda"
    x = torch.as_tensor(x_np, device=device, dtype=torch.float16)
    sims: list[float] = []
    k = min(topk + 1, n)
    for start in range(0, len(sample_idx), query_batch_size):
        q_idx = sample_idx[start : start + query_batch_size]
        scores = x[q_idx] @ x.T
        vals, inds = torch.topk(scores, k=k, dim=1)
        vals = vals.float().cpu().numpy()
        inds = inds.cpu().numpy()
        for i, global_idx in enumerate(q_idx):
            for value, idx in zip(vals[i], inds[i], strict=False):
                if int(idx) != int(global_idx):
                    sims.append(float(value))
    arr = np.asarray(sims, dtype=np.float32)
    q1, q3 = np.percentile(arr, [25, 75])
    p90, p95, p99 = np.percentile(arr, [90, 95, 99])
    thresholds = {"q3": q3, "q90": p90, "q95": p95, "q99": p99}
    threshold = float(thresholds[method])
    return threshold, {
        "sample_entities": int(len(sample_idx)),
        "sample_pairs": int(len(arr)),
        "topk": int(topk),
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


def process_class(
    out_dir: Path,
    class_id: str,
    threshold_method: str,
    threshold_sample_size: int,
    topk: int,
    query_batch_size: int,
    shard_size: int,
    force: bool,
) -> dict:
    import torch

    paths = out_paths(out_dir)
    similar_path = paths["similar_dir"] / f"{class_id}_similar_entities.tsv"
    counts_path = paths["similar_dir"] / f"{class_id}_similar_counts.tsv"
    cluster_path = paths["cluster_dir"] / f"{class_id}_clusters.tsv"
    manifest_path = paths["cluster_dir"] / f"{class_id}_cluster_manifest.json"
    threshold_path = paths["threshold_dir"] / f"{class_id}_threshold.json"
    if manifest_path.exists() and similar_path.exists() and cluster_path.exists() and not force:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        write_status(out_dir, "class_exists", class_id=class_id, edge_count=manifest.get("edge_count"))
        return manifest

    write_status(out_dir, "class_load_start", class_id=class_id)
    entity_ids, vectors = load_class_vectors(out_dir, class_id, shard_size)
    n = len(entity_ids)
    if n == 0:
        manifest = {"class_id": class_id, "entity_count": 0, "edge_count": 0, "cluster_count": 0}
        write_json(manifest_path, manifest)
        return manifest
    write_status(out_dir, "class_loaded", class_id=class_id, entity_count=n, vector_dim=int(vectors.shape[1]))

    if threshold_path.exists() and not force:
        threshold_stats = json.loads(threshold_path.read_text(encoding="utf-8"))
        threshold = float(threshold_stats["threshold"])
    else:
        threshold, threshold_stats = choose_threshold(vectors, threshold_method, threshold_sample_size, topk, query_batch_size)
        write_json(threshold_path, threshold_stats)
    write_status(out_dir, "class_threshold_ready", class_id=class_id, threshold=threshold, method=threshold_method)

    device = "cuda"
    x = torch.as_tensor(vectors, device=device, dtype=torch.float16)
    k = min(topk + 1, n)
    uf = IntUnionFind(n)
    similar_counts = [0] * n
    edge_count = 0
    processed = 0

    tmp_similar = similar_path.with_suffix(".tsv.tmp")
    with tmp_similar.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["entity_id", "similar_entity_id", "class_id", "similarity", "rank"])
        for start in range(0, n, query_batch_size):
            stop = min(start + query_batch_size, n)
            scores = x[start:stop] @ x.T
            vals, inds = torch.topk(scores, k=k, dim=1)
            vals = vals.float().cpu().numpy()
            inds = inds.cpu().numpy()
            for i in range(stop - start):
                a = start + i
                rank = 0
                for value, b in zip(vals[i], inds[i], strict=False):
                    b = int(b)
                    if b == a:
                        continue
                    rank += 1
                    sim = float(value)
                    if sim >= threshold:
                        writer.writerow([entity_ids[a], entity_ids[b], class_id, f"{sim:.6f}", rank])
                        uf.union(a, b)
                        similar_counts[a] += 1
                        edge_count += 1
            processed = stop
            if processed % 25_600 == 0 or processed == n:
                write_status(
                    out_dir,
                    "class_similarity_running",
                    class_id=class_id,
                    processed=processed,
                    total=n,
                    edge_count=edge_count,
                )
    os.replace(tmp_similar, similar_path)

    tmp_counts = counts_path.with_suffix(".tsv.tmp")
    with tmp_counts.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["entity_id", "class_id", "similar_entity_count"])
        for entity_id, count in zip(entity_ids, similar_counts, strict=False):
            writer.writerow([entity_id, class_id, count])
    os.replace(tmp_counts, counts_path)

    comps: dict[int, list[str]] = defaultdict(list)
    for i, entity_id in enumerate(entity_ids):
        comps[uf.find(i)].append(entity_id)
    clusters = [members for members in comps.values() if len(members) >= 2]
    clusters.sort(key=lambda members: (-len(members), members[0]))

    tmp_cluster = cluster_path.with_suffix(".tsv.tmp")
    with tmp_cluster.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["cluster_id", "class_id", "entity_count", "entity_ids"])
        for index, members in enumerate(clusters, start=1):
            writer.writerow([f"{class_id}c{index:08d}", class_id, len(members), ";".join(members)])
    os.replace(tmp_cluster, cluster_path)

    sizes = [len(members) for members in clusters]
    manifest = {
        "created_at": now_utc(),
        "class_id": class_id,
        "entity_count": n,
        "threshold_method": threshold_method,
        "threshold": threshold,
        "topk": topk,
        "query_batch_size": query_batch_size,
        "edge_count": edge_count,
        "cluster_count": len(clusters),
        "clustered_entity_count": int(sum(sizes)),
        "unclustered_entity_count": int(n - sum(sizes)),
        "mean_cluster_size": float(np.mean(sizes)) if sizes else 0.0,
        "median_cluster_size": float(np.median(sizes)) if sizes else 0.0,
        "max_cluster_size": int(max(sizes)) if sizes else 0,
        "top_cluster_sizes": sizes[:10],
        "outputs": {
            "threshold": str(threshold_path),
            "similar_entities": str(similar_path),
            "similar_counts": str(counts_path),
            "clusters": str(cluster_path),
        },
    }
    write_json(manifest_path, manifest)
    write_status(out_dir, "class_complete", class_id=class_id, edge_count=edge_count, cluster_count=len(clusters))
    return manifest


def write_threshold_table(out_dir: Path) -> None:
    paths = out_paths(out_dir)
    table_path = paths["threshold_dir"] / "class_thresholds.tsv"
    tmp = table_path.with_suffix(".tsv.tmp")
    fields = ["class_id", "threshold_method", "threshold", "sample_entities", "sample_pairs", "topk", "q1", "q3", "q90", "q95", "q99"]
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for class_id in CLASS_IDS:
            path = paths["threshold_dir"] / f"{class_id}_threshold.json"
            if not path.exists():
                continue
            row = json.loads(path.read_text(encoding="utf-8"))
            row["class_id"] = class_id
            writer.writerow(row)
    os.replace(tmp, table_path)


def process_classes(
    out_dir: Path,
    classes: list[str],
    threshold_method: str,
    threshold_sample_size: int,
    topk: int,
    query_batch_size: int,
    shard_size: int,
    force: bool,
) -> None:
    ensure_dirs(out_dir)
    manifests = []
    for class_id in classes:
        manifests.append(
            process_class(out_dir, class_id, threshold_method, threshold_sample_size, topk, query_batch_size, shard_size, force)
        )
        write_threshold_table(out_dir)
    summary = {
        "created_at": now_utc(),
        "classes": classes,
        "class_count": len(classes),
        "total_entity_count": int(sum(item.get("entity_count", 0) for item in manifests)),
        "total_edge_count": int(sum(item.get("edge_count", 0) for item in manifests)),
        "total_cluster_count": int(sum(item.get("cluster_count", 0) for item in manifests)),
        "class_manifests": manifests,
    }
    write_json(out_paths(out_dir)["cluster_dir"] / "cluster_summary.json", summary)
    write_status(out_dir, "classes_complete", total_edge_count=summary["total_edge_count"], total_cluster_count=summary["total_cluster_count"])


def parse_classes(value: str) -> list[str]:
    if value == "all":
        return CLASS_IDS
    classes = [item.strip() for item in value.split(",") if item.strip()]
    bad = [item for item in classes if item not in CLASS_IDS]
    if bad:
        raise SystemExit(f"Unexpected class ids: {','.join(bad)}")
    return classes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build-index", "embed", "process-classes", "all"])
    parser.add_argument("--entity-index", type=Path, default=DEFAULT_ENTITY_INDEX)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--classes", default="all")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--shard-size", type=int, default=DEFAULT_SHARD_SIZE)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--threshold-method", choices=["q3", "q90", "q95", "q99"], default="q95")
    parser.add_argument("--threshold-sample-size", type=int, default=20_000)
    parser.add_argument("--query-batch-size", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    classes = parse_classes(args.classes)
    if args.command == "build-index":
        build_index(args.entity_index, args.out_dir, args.force)
    elif args.command == "embed":
        run_embedding(args.entity_index, args.out_dir, args.model_dir, args.batch_size, args.max_length, args.shard_size)
    elif args.command == "process-classes":
        build_index(args.entity_index, args.out_dir)
        process_classes(
            args.out_dir,
            classes,
            args.threshold_method,
            args.threshold_sample_size,
            args.topk,
            args.query_batch_size,
            args.shard_size,
            args.force,
        )
    elif args.command == "all":
        build_index(args.entity_index, args.out_dir, args.force)
        run_embedding(args.entity_index, args.out_dir, args.model_dir, args.batch_size, args.max_length, args.shard_size)
        process_classes(
            args.out_dir,
            classes,
            args.threshold_method,
            args.threshold_sample_size,
            args.topk,
            args.query_batch_size,
            args.shard_size,
            args.force,
        )


if __name__ == "__main__":
    main()
