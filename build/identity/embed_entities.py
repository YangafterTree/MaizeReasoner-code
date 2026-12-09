#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
PAPERS_DIR = DB_DIR / "papers"
EMB_DIR = DB_DIR / "embedding"
CLUSTER_DIR = DB_DIR / "clusters"
AUDIT_DIR = (ROOT / "runs/paper_identity")
MODEL_DIR = Path(os.environ.get("MAIZE_ENTITY_EMBEDDING_MODEL", ROOT / "inputs/models/entity_embedding"))

INDEX_PATH = EMB_DIR / "entity_embedding_index_full.tsv"
MANIFEST_PATH = EMB_DIR / "entity_embedding_manifest.json"
STATUS_PATH = EMB_DIR / "entity_embedding_status.json"
SHARD_SIZE = 100_000


def norm_text(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(str(x).strip() for x in value if str(x).strip())
    return str(value).strip()


def entity_text(obj):
    name = norm_text(obj.get("entity_name") or obj.get("name") or obj.get("primary_name"))
    definition = norm_text(obj.get("biological_definition") or obj.get("definition"))
    if definition:
        return f"{name}. {definition}"
    return name


def iter_entity_records():
    paper_dirs = sorted(p for p in PAPERS_DIR.iterdir() if p.is_dir())
    for paper_dir in paper_dirs:
        records_path = paper_dir / "entity_mapping/entity_records.jsonl"
        if not records_path.exists():
            continue
        with records_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                obj = json.loads(line)
                yield paper_dir.name, obj


def build_index():
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = INDEX_PATH.with_suffix(".tmp")
    counts = Counter()
    total = 0
    with tmp_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow([
            "row_id",
            "entity_id",
            "paper_id",
            "entity_name",
            "aliases",
            "definition",
            "content_type",
            "special_type",
            "database_mapping",
            "embedding_text",
            "merge_input_char_div_3",
        ])
        for row_id, (paper_id, obj) in enumerate(iter_entity_records()):
            entity_id = norm_text(obj.get("entity_id") or obj.get("new_entity_id") or obj.get("id"))
            name = norm_text(obj.get("entity_name") or obj.get("name") or obj.get("primary_name"))
            aliases = norm_text(obj.get("aliases"))
            definition = norm_text(obj.get("biological_definition") or obj.get("definition"))
            content_type = norm_text(obj.get("content_type")).lower() or "unknown"
            special_type = norm_text(obj.get("special_type")).lower() or "none"
            database_mapping = norm_text(obj.get("database_mapping") or obj.get("library_mapping")).lower()
            text = entity_text(obj)
            merge_text = f"{entity_id}\n{name}\n{aliases}\n{definition}"
            writer.writerow([
                row_id,
                entity_id,
                paper_id,
                name,
                aliases,
                definition,
                content_type,
                special_type,
                database_mapping,
                text,
                max(1, math.ceil(len(merge_text) / 3)),
            ])
            counts[f"{content_type}|{special_type}"] += 1
            total += 1
            if total % 100_000 == 0:
                print(f"[index] rows={total}", flush=True)
    os.replace(tmp_path, INDEX_PATH)
    manifest = {
        "index_path": str(INDEX_PATH),
        "total_entities": total,
        "content_special_counts": dict(counts),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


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


def embed_batch(tokenizer, model, device, texts, max_length=512):
    import torch

    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        output = model(**encoded)
        pooled = mean_pool(output.last_hidden_state, encoded["attention_mask"])
    return pooled.detach().cpu().numpy().astype(np.float16)


def current_shard_done(shard_id):
    shard_path = EMB_DIR / f"entity_embeddings_{shard_id:05d}.float16.npy"
    ids_path = EMB_DIR / f"entity_embedding_ids_{shard_id:05d}.txt"
    return shard_path.exists() and ids_path.exists()


def run_embedding(batch_size):
    if not INDEX_PATH.exists():
        build_index()
    tokenizer, model, device = load_model()
    print(f"[embedding] device={device} batch_size={batch_size}", flush=True)
    status = {
        "status": "running",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "updated_at": None,
        "rows_done": 0,
        "current_shard": 0,
    }
    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
    shard_id = 0
    shard_vectors = []
    shard_ids = []
    batch_texts = []
    batch_ids = []
    rows_seen = 0

    def flush_batch():
        nonlocal batch_texts, batch_ids, rows_seen, shard_vectors, shard_ids
        if not batch_texts:
            return
        shard_vectors.append(embed_batch(tokenizer, model, device, batch_texts))
        shard_ids.extend(batch_ids)
        rows_seen += len(batch_texts)
        batch_texts = []
        batch_ids = []

    def write_shard(done_shard_id):
        if not shard_vectors:
            return
        vectors = np.concatenate(shard_vectors, axis=0)
        np.save(EMB_DIR / f"entity_embeddings_{done_shard_id:05d}.float16.npy", vectors)
        (EMB_DIR / f"entity_embedding_ids_{done_shard_id:05d}.txt").write_text("\n".join(shard_ids) + "\n", encoding="utf-8")
        print(f"[embedding] wrote shard={done_shard_id} rows={len(shard_ids)}", flush=True)

    with INDEX_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            row_id = int(row["row_id"])
            wanted_shard = row_id // SHARD_SIZE
            if wanted_shard != shard_id:
                flush_batch()
                if shard_vectors and not current_shard_done(shard_id):
                    write_shard(shard_id)
                shard_id = wanted_shard
                shard_vectors = []
                shard_ids = []
            if current_shard_done(wanted_shard):
                rows_seen += 1
                continue
            batch_texts.append(row["embedding_text"] or row["entity_name"])
            batch_ids.append(row["entity_id"])
            if len(batch_texts) >= batch_size:
                flush_batch()
                if rows_seen % 10_000 < batch_size:
                    status.update({
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "rows_done": rows_seen,
                        "current_shard": shard_id,
                    })
                    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    print(f"[embedding] rows_seen={rows_seen} shard={shard_id}", flush=True)
        if batch_texts:
            flush_batch()
        if shard_vectors and not current_shard_done(shard_id):
            write_shard(shard_id)
    status.update({
        "status": "complete",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rows_done": rows_seen,
    })
    STATUS_PATH.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print("[embedding] complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build-index", "embed"])
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.command == "build-index":
        build_index()
    elif args.command == "embed":
        run_embedding(args.batch_size)


if __name__ == "__main__":
    main()
