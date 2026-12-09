#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans


csv.field_size_limit(sys.maxsize)

ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
EMB_DIR = DB_DIR / "embedding"
CLUSTER_DIR = DB_DIR / "clusters"
AUDIT_DIR = (ROOT / "runs/paper_identity")
INDEX_PATH = EMB_DIR / "entity_embedding_index_full.tsv"
MANIFEST_PATH = EMB_DIR / "entity_embedding_manifest.json"
PIPELINE_STATUS = CLUSTER_DIR / "cluster_pipeline_status.json"
SHARD_SIZE = 100_000

CLASS_NAMES = {
    "s01": "gene proper",
    "s02": "gene generic",
    "s03": "protein proper",
    "s04": "protein generic",
}


def write_status(stage, **extra):
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    data = {"stage": stage, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    data.update(extra)
    PIPELINE_STATUS.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False), flush=True)


def load_manifest():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def expected_shards(total):
    return math.ceil(total / SHARD_SIZE)


def wait_embeddings():
    while not MANIFEST_PATH.exists():
        write_status("waiting_for_manifest")
        time.sleep(60)
    total = int(load_manifest()["total_entities"])
    n_shards = expected_shards(total)
    while True:
        missing = []
        for shard_id in range(n_shards):
            vec = EMB_DIR / f"entity_embeddings_{shard_id:05d}.float16.npy"
            ids = EMB_DIR / f"entity_embedding_ids_{shard_id:05d}.txt"
            if not vec.exists() or not ids.exists():
                missing.append(shard_id)
        if not missing:
            write_status("embeddings_ready", total_entities=total, shards=n_shards)
            return total, n_shards
        write_status("waiting_for_embeddings", total_entities=total, shards=n_shards, missing_count=len(missing), first_missing=missing[:5])
        time.sleep(300)


def iter_index_rows():
    with INDEX_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            row["row_id"] = int(row["row_id"])
            yield row


def build_codes(total):
    codes_path = CLUSTER_DIR / "entity_initial_class_codes.npy"
    if codes_path.exists():
        return np.load(codes_path, mmap_mode="r")
    codes = np.zeros(total, dtype=np.int8)
    counts = Counter()
    for row in iter_index_rows():
        content = row["content_type"]
        special = row["special_type"]
        code = 0
        if special == "gene" and content == "proper_noun":
            code = 1
        elif special == "gene" and content == "generic_name":
            code = 2
        elif special == "protein" and content == "proper_noun":
            code = 3
        elif special == "protein" and content == "generic_name":
            code = 4
        codes[row["row_id"]] = code
        counts[str(code)] += 1
    np.save(codes_path, codes)
    (CLUSTER_DIR / "entity_initial_class_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return np.load(codes_path, mmap_mode="r")


def shard_path(shard_id):
    return EMB_DIR / f"entity_embeddings_{shard_id:05d}.float16.npy"


def iter_shard_vectors(n_shards):
    for shard_id in range(n_shards):
        vectors = np.load(shard_path(shard_id), mmap_mode="r")
        start = shard_id * SHARD_SIZE
        end = start + vectors.shape[0]
        yield shard_id, start, end, vectors


def run_none_16_kmeans(total, n_shards, codes):
    labels_path = CLUSTER_DIR / "none_16_labels.int16.npy"
    model_path = CLUSTER_DIR / "none_16_kmeans_centers.float32.npy"
    if labels_path.exists() and model_path.exists():
        return np.load(labels_path, mmap_mode="r")
    write_status("none_16_kmeans_training")
    model = MiniBatchKMeans(
        n_clusters=16,
        random_state=20260818,
        batch_size=8192,
        n_init=3,
        max_iter=200,
        reassignment_ratio=0.01,
    )
    fitted = False
    for epoch in range(2):
        seen = 0
        for shard_id, start, end, vectors in iter_shard_vectors(n_shards):
            mask = np.asarray(codes[start:end] == 0)
            if not np.any(mask):
                continue
            x = np.asarray(vectors[mask], dtype=np.float32)
            model.partial_fit(x)
            fitted = True
            seen += x.shape[0]
        write_status("none_16_kmeans_epoch_done", epoch=epoch + 1, none_seen=seen)
    if not fitted:
        raise RuntimeError("No special_type=none vectors found")
    labels = np.full(total, -1, dtype=np.int16)
    for shard_id, start, end, vectors in iter_shard_vectors(n_shards):
        mask = np.asarray(codes[start:end] == 0)
        if not np.any(mask):
            continue
        pred = model.predict(np.asarray(vectors[mask], dtype=np.float32)).astype(np.int16)
        rows = np.arange(start, end, dtype=np.int64)[mask]
        labels[rows] = pred
        if shard_id % 5 == 0:
            write_status("none_16_kmeans_predicting", shard=shard_id)
    np.save(labels_path, labels)
    np.save(model_path, model.cluster_centers_.astype(np.float32))
    counts = Counter(str(int(x)) for x in labels[labels >= 0])
    (CLUSTER_DIR / "none_16_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return np.load(labels_path, mmap_mode="r")


def reservoir_add(samples, key, item, limit=10):
    bucket = samples.setdefault(key, {"n": 0, "items": []})
    bucket["n"] += 1
    if len(bucket["items"]) < limit:
        bucket["items"].append(item)
    else:
        j = random.randint(0, bucket["n"] - 1)
        if j < limit:
            bucket["items"][j] = item


def build_none_16_samples(labels):
    path = CLUSTER_DIR / "none_16_cluster_samples.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    random.seed(20260818)
    samples = {}
    for row in iter_index_rows():
        label = int(labels[row["row_id"]])
        if label < 0:
            continue
        item = {
            "entity_id": row["entity_id"],
            "name": row["entity_name"],
            "definition": row["definition"][:1200],
        }
        reservoir_add(samples, str(label), item, 10)
    result = {k: v["items"] for k, v in sorted(samples.items(), key=lambda kv: int(kv[0]))}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def ds_json(messages, max_tokens=4096, retries=12):
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY is not set")
    payload = {
        "model": os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash"),
        "messages": messages,
        "thinking": {"type": "disabled"},
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    body = json.dumps(payload).encode("utf-8")
    last_error = None
    for attempt in range(retries):
        req = urllib.request.Request(
            os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                data = json.loads(response.read().decode("utf-8"))
            content = data["choices"][0]["message"].get("content") or ""
            if not content.strip():
                raise RuntimeError("empty DS content")
            return json.loads(content)
        except Exception as exc:
            last_error = exc
            message = str(exc)
            if "Temporary failure in name resolution" in message or "Name or service not known" in message:
                write_status("ds_network_wait", attempt=attempt + 1, error=message[:180])
                time.sleep(min(300, 30 + attempt * 30))
            else:
                write_status("ds_retry_wait", attempt=attempt + 1, error=message[:180])
                time.sleep(2 + attempt * 4)
    raise RuntimeError(f"DS failed after retries: {last_error}")


def mostly_english(text):
    if not text:
        return False
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return non_ascii / max(1, len(text)) < 0.03


def sentence_count(text):
    return len([x for x in re.split(r"[.!?]+", text.strip()) if x.strip()])


def audit_none_16_names(result):
    issues = []
    clusters = result.get("clusters")
    if not isinstance(clusters, list):
        return ["missing clusters list"]
    ids = [str(x.get("cluster_id", "")).strip() for x in clusters if isinstance(x, dict)]
    expected = [str(i) for i in range(16)]
    if sorted(ids, key=lambda x: int(x) if x.isdigit() else 999) != expected:
        issues.append("cluster ids must cover 0-15 exactly once")
    for item in clusters:
        if not isinstance(item, dict):
            issues.append("cluster item is not an object")
            continue
        cid = str(item.get("cluster_id", "")).strip()
        name = str(item.get("name", "")).strip()
        definition = str(item.get("definition", "")).strip()
        words = re.findall(r"[A-Za-z0-9-]+", name)
        if not (2 <= len(words) <= 6):
            issues.append(f"cluster {cid}: name must be 2-6 words")
        if len(name) > 60:
            issues.append(f"cluster {cid}: name is too long")
        if re.search(r"\b(cluster|miscellaneous|various|general|things|entities)\b", name, re.I):
            issues.append(f"cluster {cid}: name is too generic")
        if not (40 <= len(definition) <= 240):
            issues.append(f"cluster {cid}: definition length should be 40-240 characters")
        if sentence_count(definition) > 1:
            issues.append(f"cluster {cid}: definition should be one sentence")
        if not mostly_english(name + " " + definition):
            issues.append(f"cluster {cid}: output must be English")
    return issues


def audit_other_6_classes(result):
    issues = []
    classes = result.get("classes")
    if not isinstance(classes, list):
        return ["missing classes list"]
    if len(classes) != 6:
        issues.append("must contain exactly 6 classes")
    seen = []
    for cls in classes:
        if not isinstance(cls, dict):
            issues.append("class item is not an object")
            continue
        cid = str(cls.get("class_id", "")).strip()
        name = str(cls.get("name", "")).strip()
        definition = str(cls.get("definition", "")).strip()
        source_ids = [str(x) for x in cls.get("source_cluster_ids", [])]
        seen.extend(source_ids)
        words = re.findall(r"[A-Za-z0-9-]+", name)
        if not (2 <= len(words) <= 6):
            issues.append(f"{cid or name}: name must be 2-6 words")
        if len(definition) > 260 or len(definition) < 45:
            issues.append(f"{cid or name}: definition length should be 45-260 characters")
        if sentence_count(definition) > 1:
            issues.append(f"{cid or name}: definition should be one sentence")
        if re.search(r"\b(gene|protein)\b", name, re.I):
            issues.append(f"{cid or name}: other classes must not be gene/protein classes")
        if not mostly_english(name + " " + definition):
            issues.append(f"{cid or name}: output must be English")
    if sorted(seen, key=lambda x: int(x) if str(x).isdigit() else 999) != [str(i) for i in range(16)]:
        issues.append("source_cluster_ids must cover 0-15 exactly once")
    return issues


def save_review(prefix, attempt, result, issues, prompt):
    review_dir = CLUSTER_DIR / "ds_review"
    review_dir.mkdir(parents=True, exist_ok=True)
    (review_dir / f"{prefix}_attempt_{attempt:02d}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (review_dir / f"{prefix}_attempt_{attempt:02d}_issues.json").write_text(
        json.dumps({"issues": issues, "accepted": not issues}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (review_dir / f"{prefix}_attempt_{attempt:02d}_prompt.txt").write_text(prompt, encoding="utf-8")


def name_none_16_clusters(samples):
    out_path = CLUSTER_DIR / "none_16_cluster_names.json"
    prompt_path = CLUSTER_DIR / "none_16_cluster_naming_prompt.txt"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    base_prompt = (
        "You are naming semantic clusters of maize knowledge graph entities. "
        "Return concise JSON only. For each cluster, create a short English name and one precise English definition. "
        "Names must be 2-6 words and must not include words like cluster, miscellaneous, various, general, or entities. "
        "Definitions must be one English sentence, 40-240 characters, and should describe the common biological or agronomic meaning of the sampled entities. "
        "Use only the sampled entity names and definitions. Do not invent database facts. "
        "The word json is required and the output must be valid json.\n\n"
        "Output JSON schema example: {\"clusters\":[{\"cluster_id\":\"0\",\"name\":\"Stress Response Traits\",\"definition\":\"Entities describing maize responses to environmental or biological stress.\"}]}"
    )
    user = {"samples": samples}
    issues = []
    result = None
    for attempt in range(1, 4):
        prompt = base_prompt
        if issues:
            prompt += "\n\nPrevious output failed these checks; fix all of them:\n- " + "\n- ".join(issues[:25])
        prompt_path.write_text(prompt, encoding="utf-8")
        write_status("ds_none_16_naming", attempt=attempt)
        result = ds_json([
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
        ], max_tokens=4096)
        issues = audit_none_16_names(result)
        save_review("none_16_naming", attempt, result, issues, prompt)
        if not issues:
            break
    if issues:
        raise RuntimeError("none_16 cluster naming failed quality checks: " + "; ".join(issues[:12]))
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def compress_16_to_6(named):
    out_path = CLUSTER_DIR / "none_16_to_6_other_classes.json"
    prompt_path = CLUSTER_DIR / "none_16_to_6_prompt.txt"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    base_prompt = (
        "Compress 16 semantic clusters of maize knowledge graph entities into exactly 6 broad English other-entity classes. "
        "Return concise JSON only. Each class needs a short 2-6 word English name, one English sentence definition, and the source 16-cluster ids assigned to it. "
        "Every source cluster id must appear exactly once. Do not create gene or protein classes here; gene and protein proper/generic classes already exist. "
        "Definitions must be 45-260 characters and should be specific enough for knowledge graph entity typing. "
        "The word json is required and the output must be valid json.\n\n"
        "Output JSON schema example: {\"classes\":[{\"class_id\":\"s05\",\"name\":\"Stress Response Traits\",\"definition\":\"Entities describing maize biological responses to abiotic or biotic stress.\",\"source_cluster_ids\":[\"0\",\"3\"]}]}"
    )
    issues = []
    result = None
    for attempt in range(1, 4):
        prompt = base_prompt
        if issues:
            prompt += "\n\nPrevious output failed these checks; fix all of them:\n- " + "\n- ".join(issues[:25])
        prompt_path.write_text(prompt, encoding="utf-8")
        write_status("ds_none_16_to_6_compression", attempt=attempt)
        result = ds_json([
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(named, ensure_ascii=False)},
        ], max_tokens=4096)
        issues = audit_other_6_classes(result)
        save_review("none_16_to_6", attempt, result, issues, prompt)
        if not issues:
            break
    if issues:
        raise RuntimeError("16-to-6 compression failed quality checks: " + "; ".join(issues[:12]))
    classes = result.get("classes", [])
    for i, cls in enumerate(classes, start=5):
        cls["class_id"] = f"s{i:02d}"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def build_final_class_codes(total, initial_codes, none_labels, compressed):
    path = CLUSTER_DIR / "entity_final_class_codes.npy"
    class_def_path = CLUSTER_DIR / "semantic_class_definitions.json"
    if path.exists() and class_def_path.exists():
        return np.load(path, mmap_mode="r")
    codes = np.asarray(initial_codes, dtype=np.int8).copy()
    cluster_to_code = {}
    class_defs = dict(CLASS_NAMES)
    for cls in compressed["classes"]:
        code = int(cls["class_id"][1:])
        class_defs[cls["class_id"]] = {
            "name": cls["name"],
            "definition": cls["definition"],
            "source_cluster_ids": cls["source_cluster_ids"],
        }
        for cluster_id in cls["source_cluster_ids"]:
            cluster_to_code[int(cluster_id)] = code
    none_rows = np.where(none_labels >= 0)[0]
    for row_id in none_rows:
        codes[row_id] = cluster_to_code[int(none_labels[row_id])]
    np.save(path, codes)
    class_def_path.write_text(json.dumps(class_defs, ensure_ascii=False, indent=2), encoding="utf-8")
    return np.load(path, mmap_mode="r")


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def load_class_vectors(class_code, final_codes, n_shards):
    rows = np.where(final_codes == class_code)[0].astype(np.int64)
    vectors = np.empty((len(rows), np.load(shard_path(0), mmap_mode="r").shape[1]), dtype=np.float16)
    cursor = 0
    row_to_local = {}
    for local, row_id in enumerate(rows):
        row_to_local[int(row_id)] = local
    for shard_id, start, end, shard in iter_shard_vectors(n_shards):
        mask = (rows >= start) & (rows < end)
        if not np.any(mask):
            continue
        selected = rows[mask] - start
        count = len(selected)
        vectors[cursor:cursor + count] = np.asarray(shard[selected], dtype=np.float16)
        cursor += count
    return rows, vectors


def choose_threshold_torch(x_np, sample_size=20000, topk=20):
    import torch

    n = x_np.shape[0]
    if n < 2:
        return 1.0, {"n": n}
    rng = np.random.default_rng(20260818)
    sample_idx = rng.choice(n, size=min(sample_size, n), replace=False)
    device = "cuda"
    x = torch.as_tensor(x_np, device=device, dtype=torch.float16)
    sims = []
    k = min(topk + 1, n)
    for start in range(0, len(sample_idx), 512):
        q_idx = sample_idx[start:start + 512]
        q = x[q_idx]
        scores = q @ x.T
        vals, inds = torch.topk(scores, k=k, dim=1)
        vals = vals.float().cpu().numpy()
        inds = inds.cpu().numpy()
        for i, global_idx in enumerate(q_idx):
            for val, idx in zip(vals[i], inds[i]):
                if int(idx) != int(global_idx):
                    sims.append(float(val))
    arr = np.asarray(sims, dtype=np.float32)
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = q3 - q1
    iqr_thr = q3 + 1.5 * iqr
    p95 = np.percentile(arr, 95)
    p99 = np.percentile(arr, 99)
    threshold = float(q3)
    method = "q3_similarity_threshold"
    return threshold, {
        "sample_pairs": int(len(arr)),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "iqr_upper_fence": float(iqr_thr),
        "p95": float(p95),
        "p99": float(p99),
        "threshold": float(threshold),
        "threshold_method": method,
    }


def build_class_similarity_clusters(class_id, rows, x_np, threshold, topk=20, block_size=512):
    import torch

    n = x_np.shape[0]
    class_dir = CLUSTER_DIR / class_id
    class_dir.mkdir(parents=True, exist_ok=True)
    out_path = class_dir / f"{class_id}_clusters.tsv"
    if out_path.exists():
        return
    if n < 2:
        out_path.write_text("cluster_id\tentity_ids\n", encoding="utf-8")
        return
    ids = []
    row_to_entity = {}
    wanted = set(int(x) for x in rows)
    for row in iter_index_rows():
        rid = row["row_id"]
        if rid in wanted:
            row_to_entity[rid] = row["entity_id"]
            if len(row_to_entity) == len(wanted):
                break
    for rid in rows:
        ids.append(row_to_entity[int(rid)])
    uf = UnionFind(n)
    device = "cuda"
    x = torch.as_tensor(x_np, device=device, dtype=torch.float16)
    k = min(topk + 1, n)
    edge_count = 0
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        scores = x[start:stop] @ x.T
        vals, inds = torch.topk(scores, k=k, dim=1)
        vals = vals.float().cpu().numpy()
        inds = inds.cpu().numpy()
        for i in range(stop - start):
            a = start + i
            for val, b in zip(vals[i], inds[i]):
                b = int(b)
                if b == a:
                    continue
                if float(val) >= threshold:
                    uf.union(a, b)
                    edge_count += 1
        if start and start % (block_size * 50) == 0:
            write_status("class_graph_running", class_id=class_id, processed=start, total=n, edges=edge_count)
    comps = defaultdict(list)
    for i, entity_id in enumerate(ids):
        comps[uf.find(i)].append(entity_id)
    cluster_no = 0
    with out_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["cluster_id", "entity_ids"])
        for members in comps.values():
            if len(members) < 2:
                continue
            cluster_no += 1
            writer.writerow([f"{class_id}c{cluster_no:08d}", ";".join(members)])
    manifest = {
        "class_id": class_id,
        "entity_count": n,
        "threshold": threshold,
        "topk": topk,
        "edge_count": edge_count,
        "cluster_count": cluster_no,
    }
    (class_dir / f"{class_id}_cluster_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run_similarity_clusters(total, n_shards, final_codes):
    for code in range(1, 11):
        class_id = f"s{code:02d}"
        write_status("class_loading", class_id=class_id)
        rows, vectors = load_class_vectors(code, final_codes, n_shards)
        threshold_path = CLUSTER_DIR / class_id / f"{class_id}_threshold.json"
        (CLUSTER_DIR / class_id).mkdir(parents=True, exist_ok=True)
        if threshold_path.exists():
            threshold = json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"]
        else:
            threshold, stats = choose_threshold_torch(vectors)
            stats["class_id"] = class_id
            threshold_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        write_status("class_graph_start", class_id=class_id, entity_count=len(rows), threshold=threshold)
        build_class_similarity_clusters(class_id, rows, vectors, threshold)


def run_similarity_class(total, n_shards, final_codes, class_id):
    code = int(class_id[1:])
    write_status("class_loading", class_id=class_id)
    rows, vectors = load_class_vectors(code, final_codes, n_shards)
    class_dir = CLUSTER_DIR / class_id
    threshold_path = class_dir / f"{class_id}_threshold.json"
    class_dir.mkdir(parents=True, exist_ok=True)
    threshold, stats = choose_threshold_torch(vectors)
    stats["class_id"] = class_id
    threshold_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    write_status("class_graph_start", class_id=class_id, entity_count=len(rows), threshold=threshold)
    build_class_similarity_clusters(class_id, rows, vectors, threshold)


def run_all():
    total, n_shards = wait_embeddings()
    codes = build_codes(total)
    none_labels = run_none_16_kmeans(total, n_shards, codes)
    samples = build_none_16_samples(none_labels)
    named = name_none_16_clusters(samples)
    compressed = compress_16_to_6(named)
    final_codes = build_final_class_codes(total, codes, none_labels, compressed)
    run_similarity_clusters(total, n_shards, final_codes)
    write_status("complete")


def run_class(class_id):
    total, n_shards = wait_embeddings()
    final_codes = np.load(CLUSTER_DIR / "entity_final_class_codes.npy", mmap_mode="r")
    run_similarity_class(total, n_shards, final_codes, class_id)
    write_status("class_complete", class_id=class_id)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["run-all", "run-class"])
    parser.add_argument("--class-id", choices=[f"s{i:02d}" for i in range(1, 11)])
    args = parser.parse_args()
    if args.command == "run-all":
        run_all()
    elif args.command == "run-class":
        if not args.class_id:
            raise SystemExit("--class-id is required for run-class")
        run_class(args.class_id)


if __name__ == "__main__":
    main()
