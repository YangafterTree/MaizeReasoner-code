#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
SCRIPT_DIR = Path(__file__).resolve().parent
TEMP_DIR = DB_DIR / "temporary_entities"
CLUSTER_STATS = TEMP_DIR / "clusters/temporary_similarity_cluster_statistics.json"
DEFAULT_OUT_DIR = DB_DIR / "entities/_work/ds_cluster_merge_full_sharded"

sys.path.insert(0, str(SCRIPT_DIR))
import cluster_identity as cluster_review  # noqa: E402
from cluster_payload import build_payload  # noqa: E402


csv.field_size_limit(sys.maxsize)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def accepted_cluster_path(class_id: str) -> tuple[str, Path]:
    stats = load_json(CLUSTER_STATS)
    info = stats[class_id]
    accepted = info.get("accepted") if isinstance(info.get("accepted"), dict) else info
    method = accepted.get("accepted_threshold_method") or accepted.get("threshold_method") or "q95"
    return method, TEMP_DIR / "clusters" / class_id / method / f"{class_id}_clusters.tsv"


def iter_clusters(class_ids: list[str]):
    for class_id in class_ids:
        method, path = accepted_cluster_path(class_id)
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                ids = [item for item in row.get("temporary_entity_ids", "").split(";") if item]
                if len(ids) >= 2:
                    yield {
                        "class_id": class_id,
                        "cluster_id": row["cluster_id"],
                        "threshold_method": method,
                        "temporary_entity_ids": ids,
                    }


def open_shard(out_dir: Path, shard_number: int):
    shard_path = out_dir / "inputs_shards" / f"shard_{shard_number:06d}.jsonl"
    handle = shard_path.open("w", encoding="utf-8")
    return shard_path, handle


def write_manifest(out_dir: Path, manifest: dict) -> None:
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", default="s01,s02,s03,s04,s05,s06,s07,s08,s09,s10")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--clusters-per-shard", type=int, default=500)
    parser.add_argument("--max-definition-chars", type=int, default=900)
    parser.add_argument("--max-aliases", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    inputs_dir = out_dir / "inputs_shards"
    logs_dir = out_dir / "logs"
    if out_dir.exists() and not args.force:
        raise SystemExit(f"Output directory already exists; use --force to overwrite manifest-compatible outputs: {out_dir}")
    inputs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    class_ids = [item.strip() for item in args.classes.split(",") if item.strip()]
    index = cluster_review.load_index()
    shard_number = 1
    shard_item_count = 0
    total_cluster_count = 0
    total_entity_count = 0
    class_counts: dict[str, dict[str, int]] = {}
    shard_summaries: list[dict] = []
    shard_path, shard_handle = open_shard(out_dir, shard_number)

    shard_index_path = out_dir / "shard_index.tsv"
    with shard_index_path.open("w", encoding="utf-8", newline="") as index_handle:
        index_writer = csv.DictWriter(
            index_handle,
            fieldnames=["cluster_id", "class_id", "threshold_method", "entity_count", "shard_file", "line_number"],
            delimiter="\t",
        )
        index_writer.writeheader()
        try:
            for cluster in iter_clusters(class_ids):
                if args.limit and total_cluster_count >= args.limit:
                    break
                payload = build_payload(
                    cluster["class_id"],
                    cluster["cluster_id"],
                    cluster["temporary_entity_ids"],
                    index,
                    args.max_definition_chars,
                    args.max_aliases,
                )
                payload["threshold_method"] = cluster["threshold_method"]
                entity_count = len(payload.get("entities", []))
                shard_handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
                shard_item_count += 1
                total_cluster_count += 1
                total_entity_count += entity_count
                class_info = class_counts.setdefault(cluster["class_id"], {"cluster_count": 0, "entity_count": 0})
                class_info["cluster_count"] += 1
                class_info["entity_count"] += entity_count
                index_writer.writerow(
                    {
                        "cluster_id": cluster["cluster_id"],
                        "class_id": cluster["class_id"],
                        "threshold_method": cluster["threshold_method"],
                        "entity_count": entity_count,
                        "shard_file": shard_path.name,
                        "line_number": shard_item_count,
                    }
                )
                if total_cluster_count % 1000 == 0:
                    progress = {
                        "created_at": now_utc(),
                        "cluster_count": total_cluster_count,
                        "entity_count": total_entity_count,
                        "current_shard": shard_path.name,
                    }
                    (logs_dir / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(json.dumps(progress, ensure_ascii=False), flush=True)
                if shard_item_count >= args.clusters_per_shard:
                    shard_handle.close()
                    shard_summaries.append({"shard_file": shard_path.name, "cluster_count": shard_item_count})
                    shard_number += 1
                    shard_item_count = 0
                    shard_path, shard_handle = open_shard(out_dir, shard_number)
        finally:
            shard_handle.close()

    if shard_item_count:
        shard_summaries.append({"shard_file": shard_path.name, "cluster_count": shard_item_count})
    elif shard_path.exists() and shard_path.stat().st_size == 0:
        shard_path.unlink()

    manifest = {
        "created_at": now_utc(),
        "classes": class_ids,
        "cluster_count": total_cluster_count,
        "entity_reference_count": total_entity_count,
        "cluster_count_per_shard": args.clusters_per_shard,
        "shard_count": len(shard_summaries),
        "class_counts": class_counts,
        "outputs": {
            "inputs_shards": str(inputs_dir),
            "shard_index": str(shard_index_path),
            "progress": str(logs_dir / "progress.json"),
        },
        "shards": shard_summaries,
    }
    write_manifest(out_dir, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
