#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


csv.field_size_limit(sys.maxsize)

MODEL_NAME = "Qwen3-Embedding-0.6B"
VECTOR_DIM = 1024
DTYPE = "float16"
NORMALIZED = "true"
TOPK = 20
THRESHOLD_METHOD = "q95"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def atomic_replace_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8", newline="")
    tmp_path.replace(path)


def atomic_copy(src: Path, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    tmp_path = dst.with_name(dst.name + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()
    shutil.copy2(src, tmp_path)
    tmp_path.replace(dst)


def write_tsv(path: Path, fieldnames: list[str], rows) -> int:
    tmp_path = path.with_name(path.name + ".tmp")
    count = 0
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    tmp_path.replace(path)
    return count


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def count_data_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle) - 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_class_names(source_root: Path) -> dict[str, str]:
    manifest = json.loads((source_root / "manifest.json").read_text(encoding="utf-8"))
    return {class_id: data["class_name"] for class_id, data in manifest["class_counts"].items()}


def load_thresholds(source_root: Path, class_names: dict[str, str]) -> dict[str, dict[str, str]]:
    thresholds = {}
    for row in read_tsv(source_root / "thresholds" / "class_thresholds.tsv"):
        row = dict(row)
        row["class_name"] = class_names[row["class_id"]]
        thresholds[row["class_id"]] = row
    return thresholds


def copy_embedding_files(source_root: Path, kg_other: Path) -> dict[str, dict[str, str]]:
    src_dir = source_root / "embeddings"
    dst_dir = kg_other / "embedding"
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for src_path in sorted(src_dir.glob("entity_embeddings_*.float16.npy")):
        shard_id = src_path.name.replace("entity_embeddings_", "").replace(".float16.npy", "")
        dst_path = dst_dir / src_path.name
        atomic_copy(src_path, dst_path)
        copied[shard_id] = {
            "source_file": str(src_path),
            "embedding_file": f"embedding/{dst_path.name}",
            "size_bytes": str(dst_path.stat().st_size),
            "sha256": file_sha256(dst_path),
        }
    for src_path in sorted(src_dir.glob("entity_embedding_ids_*.txt")):
        dst_path = dst_dir / src_path.name
        atomic_copy(src_path, dst_path)
    return copied


def build_embedding_locations(source_root: Path) -> dict[str, tuple[str, str, int]]:
    locations = {}
    src_dir = source_root / "embeddings"
    for ids_path in sorted(src_dir.glob("entity_embedding_ids_*.txt")):
        shard_id = ids_path.name.replace("entity_embedding_ids_", "").replace(".txt", "")
        embedding_file = f"embedding/entity_embeddings_{shard_id}.float16.npy"
        with ids_path.open("r", encoding="utf-8") as handle:
            for offset, line in enumerate(handle):
                entity_id = line.strip()
                if not entity_id:
                    continue
                if entity_id in locations:
                    raise ValueError(f"duplicate entity id in embedding ids: {entity_id}")
                locations[entity_id] = (shard_id, embedding_file, offset)
    return locations


def write_embedding_index(source_root: Path, kg_other: Path) -> int:
    locations = build_embedding_locations(source_root)
    source_index = source_root / "entity_embedding_index.tsv"
    output_path = kg_other / "entity_embedding_index.tsv"
    fields = [
        "entity_id",
        "class_id",
        "class_name",
        "embedding_shard_id",
        "embedding_file",
        "embedding_row_offset",
        "vector_dim",
        "dtype",
        "normalized",
        "embedding_text_sha1",
    ]

    def rows():
        seen = set()
        with source_index.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                entity_id = row["entity_id"]
                if entity_id not in locations:
                    raise ValueError(f"missing embedding location for {entity_id}")
                shard_id, embedding_file, offset = locations[entity_id]
                seen.add(entity_id)
                yield {
                    "entity_id": entity_id,
                    "class_id": row["class_id"],
                    "class_name": row["class_name"],
                    "embedding_shard_id": shard_id,
                    "embedding_file": embedding_file,
                    "embedding_row_offset": str(offset),
                    "vector_dim": str(VECTOR_DIM),
                    "dtype": DTYPE,
                    "normalized": NORMALIZED,
                    "embedding_text_sha1": row["embedding_text_sha1"],
                }
        if len(seen) != len(locations):
            raise ValueError(f"embedding location count mismatch: index={len(seen)} ids={len(locations)}")

    return write_tsv(output_path, fields, rows())


def iter_similarity_source_rows(source_root: Path):
    for class_id in [f"s{i:02d}" for i in range(1, 11)]:
        path = source_root / "similar_entities" / f"{class_id}_similar_entities.tsv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                yield path, row


def write_entity_similarities(
    source_root: Path, kg_other: Path, kg_audit: Path, thresholds: dict[str, dict[str, str]]
) -> dict[str, int]:
    pair_data: dict[tuple[str, str], dict[str, object]] = {}
    directed_seen: set[tuple[str, str]] = set()
    duplicate_edges = 0
    source_rows = 0
    mismatch_rows = []

    for _, row in iter_similarity_source_rows(source_root):
        a = row["entity_id"]
        b = row["similar_entity_id"]
        if a == b:
            raise ValueError(f"self similarity edge found: {a}")
        class_id = row["class_id"]
        directed = (a, b)
        if directed in directed_seen:
            duplicate_edges += 1
            continue
        directed_seen.add(directed)
        key = (a, b) if a < b else (b, a)
        sim = float(row["similarity"])
        if key not in pair_data:
            pair_data[key] = {
                "class_id": class_id,
                "similarity": sim,
                "directions": set(),
            }
        else:
            existing = pair_data[key]
            if existing["class_id"] != class_id:
                raise ValueError(f"class mismatch for pair {key}")
            if abs(float(existing["similarity"]) - sim) > 1e-6:
                previous_similarity = float(existing["similarity"])
                chosen_similarity = max(previous_similarity, sim)
                mismatch_rows.append(
                    {
                        "entity_id_1": key[0],
                        "entity_id_2": key[1],
                        "class_id": class_id,
                        "previous_similarity": f"{previous_similarity:.6f}",
                        "new_similarity": f"{sim:.6f}",
                        "chosen_similarity": f"{chosen_similarity:.6f}",
                        "status": "chosen_max_similarity",
                    }
                )
                existing["similarity"] = chosen_similarity
        pair_data[key]["directions"].add(directed)
        source_rows += 1

    fields = [
        "entity_id",
        "similar_entity_id",
        "class_id",
        "similarity",
        "class_threshold",
        "threshold_method",
        "topk",
        "model_name",
        "edge_status",
    ]

    def rows():
        for a, b in sorted(pair_data):
            data = pair_data[(a, b)]
            class_id = str(data["class_id"])
            similarity = f"{float(data['similarity']):.6f}"
            for src, dst in [(a, b), (b, a)]:
                status = "original" if (src, dst) in data["directions"] else "completed_reverse"
                yield {
                    "entity_id": src,
                    "similar_entity_id": dst,
                    "class_id": class_id,
                    "similarity": similarity,
                    "class_threshold": thresholds[class_id]["threshold"],
                    "threshold_method": THRESHOLD_METHOD,
                    "topk": str(TOPK),
                    "model_name": MODEL_NAME,
                    "edge_status": status,
                }

    output_rows = write_tsv(kg_other / "entity_similarities.tsv", fields, rows())
    mismatch_fields = [
        "entity_id_1",
        "entity_id_2",
        "class_id",
        "previous_similarity",
        "new_similarity",
        "chosen_similarity",
        "status",
    ]
    write_tsv(kg_audit / "entity_similarity_reciprocal_similarity_mismatches.tsv", mismatch_fields, mismatch_rows)
    reciprocal_pairs = sum(1 for data in pair_data.values() if len(data["directions"]) == 2)
    oneway_pairs = len(pair_data) - reciprocal_pairs
    return {
        "source_directed_rows": source_rows,
        "output_directed_rows": output_rows,
        "unordered_pairs": len(pair_data),
        "reciprocal_pairs": reciprocal_pairs,
        "completed_reverse_rows": oneway_pairs,
        "duplicate_edges": duplicate_edges,
        "reciprocal_similarity_mismatches": len(mismatch_rows),
    }


def write_blocks(source_root: Path, kg_other: Path, kg_audit: Path, class_names: dict[str, str]) -> dict[str, int]:
    blocks_path = kg_other / "entity_similarity_blocks.tsv"
    members_path = kg_other / "entity_similarity_block_members.tsv"
    mapping_path = kg_audit / "entity_similarity_cluster_id_mapping.tsv"

    block_fields = ["block_id", "class_id", "class_name", "entity_count", "entity_ids"]
    member_fields = ["block_id", "entity_id", "class_id", "member_rank"]
    mapping_fields = [
        "cluster_id",
        "source_cluster_id",
        "class_id",
        "source_file",
        "source_row_number",
        "entity_count",
        "status",
    ]

    blocks_tmp = blocks_path.with_name(blocks_path.name + ".tmp")
    members_tmp = members_path.with_name(members_path.name + ".tmp")
    mapping_tmp = mapping_path.with_name(mapping_path.name + ".tmp")

    block_count = 0
    member_count = 0
    with blocks_tmp.open("w", encoding="utf-8", newline="") as block_handle, members_tmp.open(
        "w", encoding="utf-8", newline=""
    ) as member_handle, mapping_tmp.open("w", encoding="utf-8", newline="") as mapping_handle:
        block_writer = csv.DictWriter(block_handle, fieldnames=block_fields, delimiter="\t", lineterminator="\n")
        member_writer = csv.DictWriter(member_handle, fieldnames=member_fields, delimiter="\t", lineterminator="\n")
        mapping_writer = csv.DictWriter(mapping_handle, fieldnames=mapping_fields, delimiter="\t", lineterminator="\n")
        block_writer.writeheader()
        member_writer.writeheader()
        mapping_writer.writeheader()

        for class_id in [f"s{i:02d}" for i in range(1, 11)]:
            source_path = source_root / "clusters" / f"{class_id}_clusters.tsv"
            with source_path.open("r", encoding="utf-8", newline="") as source_handle:
                reader = csv.DictReader(source_handle, delimiter="\t")
                for source_data_row_number, row in enumerate(reader, start=2):
                    block_count += 1
                    block_id = f"B{block_count:08d}"
                    entity_ids = row["entity_ids"].split(";") if row["entity_ids"] else []
                    entity_count = int(row["entity_count"])
                    if len(entity_ids) != entity_count:
                        raise ValueError(f"entity count mismatch for {row['cluster_id']}")
                    block_writer.writerow(
                        {
                            "block_id": block_id,
                            "class_id": class_id,
                            "class_name": class_names[class_id],
                            "entity_count": str(entity_count),
                            "entity_ids": row["entity_ids"],
                        }
                    )
                    for member_rank, entity_id in enumerate(entity_ids, start=1):
                        member_count += 1
                        member_writer.writerow(
                            {
                                "block_id": block_id,
                                "entity_id": entity_id,
                                "class_id": class_id,
                                "member_rank": str(member_rank),
                            }
                        )
                    mapping_writer.writerow(
                        {
                            "cluster_id": block_id,
                            "source_cluster_id": row["cluster_id"],
                            "class_id": class_id,
                            "source_file": str(source_path),
                            "source_row_number": str(source_data_row_number),
                            "entity_count": str(entity_count),
                            "status": "ok",
                        }
                    )

    blocks_tmp.replace(blocks_path)
    members_tmp.replace(members_path)
    mapping_tmp.replace(mapping_path)
    return {"block_count": block_count, "block_member_count": member_count}


def write_thresholds(kg_audit: Path, thresholds: dict[str, dict[str, str]]) -> int:
    fields = [
        "class_id",
        "class_name",
        "threshold_method",
        "threshold",
        "sample_entities",
        "sample_pairs",
        "topk",
        "q1",
        "q3",
        "q90",
        "q95",
        "q99",
    ]

    def rows():
        for class_id in sorted(thresholds):
            row = thresholds[class_id]
            yield {field: row[field] for field in fields}

    return write_tsv(kg_audit / "class_similarity_thresholds.tsv", fields, rows())


def validate_outputs(kg_other: Path, kg_audit: Path, summary: dict[str, object]) -> dict[str, int]:
    errors = []
    embedding_rows = count_data_rows(kg_other / "entity_embedding_index.tsv")
    similarity_rows = count_data_rows(kg_other / "entity_similarities.tsv")
    block_rows = count_data_rows(kg_other / "entity_similarity_blocks.tsv")
    member_rows = count_data_rows(kg_other / "entity_similarity_block_members.tsv")
    mapping_rows = count_data_rows(kg_audit / "entity_similarity_cluster_id_mapping.tsv")
    threshold_rows = count_data_rows(kg_audit / "class_similarity_thresholds.tsv")

    if embedding_rows != int(summary["entity_count"]):
        errors.append(f"embedding index rows {embedding_rows} != {summary['entity_count']}")
    if similarity_rows != int(summary["similarity_output_rows"]):
        errors.append(f"similarity rows {similarity_rows} != {summary['similarity_output_rows']}")
    if block_rows != int(summary["block_count"]):
        errors.append(f"block rows {block_rows} != {summary['block_count']}")
    if mapping_rows != block_rows:
        errors.append(f"mapping rows {mapping_rows} != block rows {block_rows}")
    if member_rows != int(summary["block_member_count"]):
        errors.append(f"member rows {member_rows} != {summary['block_member_count']}")
    if threshold_rows != 10:
        errors.append(f"threshold rows {threshold_rows} != 10")

    seen_blocks = set()
    expected = 1
    with (kg_other / "entity_similarity_blocks.tsv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            block_id = row["block_id"]
            if block_id != f"B{expected:08d}":
                errors.append(f"unexpected block id {block_id}, expected B{expected:08d}")
                break
            seen_blocks.add(block_id)
            expected += 1

    directed = set()
    completed_reverse = 0
    with (kg_other / "entity_similarities.tsv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            edge = (row["entity_id"], row["similar_entity_id"])
            if edge in directed:
                errors.append(f"duplicate similarity edge {edge}")
                break
            directed.add(edge)
            if row["edge_status"] == "completed_reverse":
                completed_reverse += 1
    for a, b in directed:
        if (b, a) not in directed:
            errors.append(f"missing reverse edge for {a}->{b}")
            break
    if completed_reverse != int(summary["completed_reverse_rows"]):
        errors.append(f"completed reverse rows {completed_reverse} != {summary['completed_reverse_rows']}")

    for shard_id in sorted(summary["embedding_files"]):
        rel_file = summary["embedding_files"][shard_id]["embedding_file"]
        path = kg_other / rel_file
        if not path.exists():
            errors.append(f"missing embedding file {path}")
        ids_path = kg_other / "embedding" / f"entity_embedding_ids_{shard_id}.txt"
        if not ids_path.exists():
            errors.append(f"missing embedding id file {ids_path}")

    if errors:
        for error in errors:
            print(f"ERROR {error}", file=sys.stderr)
        raise SystemExit(1)

    return {
        "embedding_index_rows": embedding_rows,
        "similarity_rows": similarity_rows,
        "block_rows": block_rows,
        "block_member_rows": member_rows,
        "mapping_rows": mapping_rows,
        "threshold_rows": threshold_rows,
    }


def main() -> None:
    repo_root = Path.cwd()
    source_root = repo_root / "other" / "entity_similarity_qwen3_0_6b_q95_topk"
    kg_other = repo_root / "KG" / "other"
    kg_audit = repo_root / "KG_audit"
    kg_other.mkdir(parents=True, exist_ok=True)
    kg_audit.mkdir(parents=True, exist_ok=True)

    source_summary = json.loads((source_root / "clusters" / "cluster_summary.json").read_text(encoding="utf-8"))
    class_names = load_class_names(source_root)
    thresholds = load_thresholds(source_root, class_names)

    embedding_files = copy_embedding_files(source_root, kg_other)
    embedding_index_rows = write_embedding_index(source_root, kg_other)
    similarity_summary = write_entity_similarities(source_root, kg_other, kg_audit, thresholds)
    block_summary = write_blocks(source_root, kg_other, kg_audit, class_names)
    threshold_rows = write_thresholds(kg_audit, thresholds)

    summary = {
        "created_at": utc_now(),
        "source_root": str(source_root),
        "kg_other": str(kg_other),
        "kg_audit": str(kg_audit),
        "entity_count": embedding_index_rows,
        "embedding_files": embedding_files,
        "similarity_source_rows": similarity_summary["source_directed_rows"],
        "similarity_output_rows": similarity_summary["output_directed_rows"],
        "similarity_unordered_pairs": similarity_summary["unordered_pairs"],
        "similarity_reciprocal_pairs": similarity_summary["reciprocal_pairs"],
        "completed_reverse_rows": similarity_summary["completed_reverse_rows"],
        "duplicate_similarity_edges": similarity_summary["duplicate_edges"],
        "reciprocal_similarity_mismatches": similarity_summary["reciprocal_similarity_mismatches"],
        "block_count": block_summary["block_count"],
        "block_member_count": block_summary["block_member_count"],
        "threshold_rows": threshold_rows,
        "method": {
            "embedding_model": MODEL_NAME,
            "vector_dim": VECTOR_DIM,
            "dtype": DTYPE,
            "normalized": True,
            "similarity": "cosine similarity from normalized vector dot product",
            "threshold": "per-class Q95 over sampled top-k similarities",
            "kg_similarity_direction": "bidirectional expansion of unordered equivalent similarity pairs",
        },
        "source_cluster_summary": {
            "total_entity_count": source_summary["total_entity_count"],
            "total_edge_count": source_summary["total_edge_count"],
            "total_cluster_count": source_summary["total_cluster_count"],
        },
    }
    validation = validate_outputs(kg_other, kg_audit, summary)
    summary["validation"] = validation
    atomic_replace_text(kg_other / "entity_similarity_manifest.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
