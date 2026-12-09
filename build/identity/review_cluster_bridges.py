#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import csv
import json
import sys
import time
from collections import defaultdict
import os
from pathlib import Path

import numpy as np


csv.field_size_limit(sys.maxsize)

ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB_DIR = ROOT / "paper_database"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORK_DIR = DB_DIR / "entities/_work/ds_cluster_merge_large_iterative"

sys.path.insert(0, str(SCRIPT_DIR))
import refine_large_clusters as large  # noqa: E402


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def latest_completed_round(cluster_dir: Path) -> int:
    rounds = []
    for path in cluster_dir.glob("round_*"):
        if not path.is_dir():
            continue
        try:
            index = int(path.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if (path / "apply_summary.json").exists() and (path / "next_active_units.jsonl").exists():
            rounds.append(index)
    if not rounds:
        raise FileNotFoundError(f"no completed round found in {cluster_dir}")
    return max(rounds)


def load_q99_component_map(rdir: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    subclusters = large.load_subclusters(rdir / "q99_subclusters.tsv")
    component_by_unit: dict[str, str] = {}
    for subcluster_id, members in subclusters.items():
        for unit_id in members:
            component_by_unit[unit_id] = subcluster_id
    merge_map = rdir / "merge_unit_map.jsonl"
    if merge_map.exists():
        with merge_map.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                new_unit_id = str(row.get("new_unit_id", ""))
                subcluster_id = str(row.get("subcluster_id", ""))
                if new_unit_id and subcluster_id:
                    component_by_unit[new_unit_id] = subcluster_id
    return component_by_unit, subclusters


def load_blocked_pairs(path: Path) -> set[tuple[str, str]]:
    return large.load_blocked_pairs(path)


def pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def bridge_edges_for_members(
    ids: list[str],
    vectors: np.ndarray,
    threshold: float,
    topk: int,
    component_by_unit: dict[str, str],
    blocked_pairs: set[tuple[str, str]],
) -> list[tuple[str, str, float, str, str]]:
    import torch

    n = len(ids)
    if n < 2:
        return []
    device = "cuda"
    x = torch.as_tensor(vectors, device=device, dtype=torch.float16)
    k = min(topk + 1, n)
    seen: set[tuple[str, str]] = set()
    edges: list[tuple[str, str, float, str, str]] = []
    for start in range(0, n, 512):
        stop = min(start + 512, n)
        scores = x[start:stop] @ x.T
        vals, inds = torch.topk(scores, k=k, dim=1)
        vals = vals.float().cpu().numpy()
        inds = inds.cpu().numpy()
        for local_index in range(stop - start):
            a_index = start + local_index
            a = ids[a_index]
            a_component = component_by_unit.get(a, "")
            if not a_component:
                continue
            for score, b_index in zip(vals[local_index], inds[local_index], strict=False):
                b_index = int(b_index)
                if b_index == a_index or float(score) < threshold:
                    continue
                b = ids[b_index]
                b_component = component_by_unit.get(b, "")
                if not b_component or a_component == b_component:
                    continue
                key = pair_key(a, b)
                if key in seen or key in blocked_pairs:
                    continue
                seen.add(key)
                edges.append((key[0], key[1], float(score), component_by_unit[key[0]], component_by_unit[key[1]]))
    edges.sort(key=lambda item: (-item[2], item[0], item[1]))
    return edges


def connected_components_from_edges(edges: list[tuple[str, str, float, str, str]]) -> list[list[str]]:
    index: dict[str, int] = {}
    for a, b, *_ in edges:
        if a not in index:
            index[a] = len(index)
        if b not in index:
            index[b] = len(index)
    uf = large.UnionFind(len(index))
    for a, b, *_ in edges:
        uf.union(index[a], index[b])
    comps: dict[int, list[str]] = defaultdict(list)
    for unit_id, idx in index.items():
        comps[uf.find(idx)].append(unit_id)
    out = [sorted(members) for members in comps.values() if len(members) >= 2]
    out.sort(key=lambda members: (-len(members), members[0]))
    return out


def write_input_shards(rdir: Path, payloads: list[dict], clusters_per_shard: int) -> None:
    large.write_input_shards(rdir, payloads, clusters_per_shard)


def load_bridge_components(path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            cluster_id = row.get("bridge_cluster_id") or row.get("cluster_id") or row.get("subcluster_id")
            if not cluster_id:
                continue
            out[cluster_id] = [item for item in row.get("unit_ids", "").split(";") if item]
    return out


def iter_parsed_records(parsed_dir: Path):
    for path in sorted(parsed_dir.glob("shard_*.parsed.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def make_bridge_merged_unit(parent_cluster_id: str, source_round: int, serial: int, source_units: list[dict], group: dict) -> dict:
    unit = large.make_merged_unit(parent_cluster_id, source_round, serial, source_units, group)
    unit["unit_id"] = f"{parent_cluster_id}BM{source_round:02d}_{serial:08d}"
    unit["unit_kind"] = "ds_merged_bridge_unit"
    return unit


def apply(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    if not re.fullmatch(r"s\d{2}c\d{8}", args.cluster_id):
        raise ValueError("Invalid cluster identifier")
    targets = [(args.cluster_id[:3], args.cluster_id)]
    if not targets:
        raise SystemExit(f"unknown target cluster: {args.cluster_id}")
    summary = {"created_at": now_utc(), "targets": []}
    for class_id, cluster_id in targets:
        cluster_dir = work_dir / cluster_id
        round_index = args.round or latest_completed_round(cluster_dir)
        source_dir = large.round_dir(work_dir, cluster_id, round_index)
        bridge_dir = cluster_dir / f"bridge_round_{round_index:02d}"
        units = large.load_units(source_dir / "next_active_units.jsonl")
        vectors = large.load_vectors(source_dir / "next_active_vectors.float16.npy")
        unit_by_id = {unit["unit_id"]: unit for unit in units}
        vector_by_id = {unit["unit_id"]: vectors[index] for index, unit in enumerate(units)}
        bridge_components = load_bridge_components(bridge_dir / "bridge_components.tsv")
        parsed_records = list(iter_parsed_records(bridge_dir / "parsed_shards"))
        parsed_by_cluster = {str(record.get("cluster_id", "")): record for record in parsed_records}
        missing = sorted(set(bridge_components) - set(parsed_by_cluster))
        if missing:
            raise RuntimeError(f"{cluster_id} bridge round {round_index} has {len(missing)} missing parsed components")

        consumed: set[str] = set()
        added_next: set[str] = set()
        next_units: list[dict] = []
        source_to_rep: dict[str, str] = {}
        bridge_merge_rows: list[dict] = []
        merge_serial = 0
        for bridge_cluster_id, members in bridge_components.items():
            record = parsed_by_cluster[bridge_cluster_id]
            parsed = record.get("parsed") or record
            merged_ids: set[str] = set()
            for group in parsed.get("merge_groups", []):
                ids = [item for item in group.get("source_temporary_entity_ids", []) if item in unit_by_id and item in members and item not in merged_ids]
                if len(ids) < 2:
                    continue
                merge_serial += 1
                source_units = [unit_by_id[item] for item in ids]
                merged_unit = make_bridge_merged_unit(cluster_id, round_index, merge_serial, source_units, group)
                next_units.append(merged_unit)
                added_next.add(merged_unit["unit_id"])
                for item in ids:
                    merged_ids.add(item)
                    consumed.add(item)
                    source_to_rep[item] = merged_unit["unit_id"]
                bridge_merge_rows.append(
                    {
                        "new_unit_id": merged_unit["unit_id"],
                        "source_unit_ids": ids,
                        "source_temporary_entity_ids": merged_unit["source_temporary_entity_ids"],
                        "bridge_cluster_id": bridge_cluster_id,
                    }
                )
            for item in members:
                if item in merged_ids:
                    continue
                source_to_rep[item] = item

        for unit in units:
            if unit["unit_id"] in consumed:
                continue
            if unit["unit_id"] not in added_next:
                next_units.append(unit)
                added_next.add(unit["unit_id"])

        new_units = [unit for unit in next_units if unit.get("unit_kind") == "ds_merged_bridge_unit" and unit["unit_id"].startswith(f"{cluster_id}BM{round_index:02d}_")]
        if new_units:
            new_vectors = large.embed_texts([unit["embedding_text"] for unit in new_units], args.embed_batch_size)
            new_vector_by_id = {unit["unit_id"]: new_vectors[index] for index, unit in enumerate(new_units)}
        else:
            new_vector_by_id = {}
        next_vectors: list[np.ndarray] = []
        for unit in next_units:
            if unit["unit_id"] in new_vector_by_id:
                next_vectors.append(new_vector_by_id[unit["unit_id"]])
            elif unit["unit_id"] in vector_by_id:
                next_vectors.append(vector_by_id[unit["unit_id"]])
        if len(next_units) != len(next_vectors):
            raise RuntimeError(f"unit/vector count mismatch for {cluster_id}: {len(next_units)} vs {len(next_vectors)}")

        blocked = large.load_blocked_pairs(cluster_dir / "blocked_pairs.tsv")
        added_blocked: set[tuple[str, str]] = set()
        edge_path = bridge_dir / "q95_cross_q99_bridge_edges.tsv"
        total_bridge_edges = 0
        with edge_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                total_bridge_edges += 1
                a = row["unit_id_a"]
                b = row["unit_id_b"]
                rep_a = source_to_rep.get(a, a)
                rep_b = source_to_rep.get(b, b)
                if rep_a == rep_b:
                    continue
                key = pair_key(rep_a, rep_b)
                blocked.add(key)
                added_blocked.add(key)
        large.write_blocked_pairs(cluster_dir / "blocked_pairs.tsv", blocked)
        with (bridge_dir / "bridge_blocked_pairs_added.tsv").open("w", encoding="utf-8") as handle:
            for a, b in sorted(added_blocked):
                handle.write(f"{a}\t{b}\n")
        with (bridge_dir / "bridge_merge_unit_map.jsonl").open("w", encoding="utf-8") as handle:
            for row in bridge_merge_rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

        next_ids = [unit["unit_id"] for unit in next_units]
        next_array = np.stack(next_vectors).astype(np.float16)
        q95_threshold = large.class_threshold(class_id, "q95")
        q95_clusters, edge_count = large.cluster_vectors(next_ids, next_array, q95_threshold, args.topk, blocked)
        q95_path = bridge_dir / "q95_recluster_after_bridge.tsv"
        with q95_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["cluster_id", "unit_ids"])
            for index_number, members in enumerate(q95_clusters, start=1):
                writer.writerow([f"{cluster_id}bridgeq95c{index_number:08d}", ";".join(members)])
        large.write_units(bridge_dir / "next_active_units.jsonl", next_units)
        large.write_vectors(bridge_dir / "next_active_vectors.float16.npy", bridge_dir / "next_active_vector_ids.txt", next_array, next_ids)
        stats = large.summarize_clusters(q95_clusters, len(next_units))
        stats.update(
            {
                "cluster_id": cluster_id,
                "class_id": class_id,
                "source_round": round_index,
                "input_unit_count": len(units),
                "next_unit_count": len(next_units),
                "bridge_component_count": len(bridge_components),
                "bridge_merge_group_count": len(bridge_merge_rows),
                "total_bridge_edge_count": total_bridge_edges,
                "bridge_edge_block_count": len(added_blocked),
                "blocked_pair_count": len(blocked),
                "q95_threshold": q95_threshold,
                "q95_edge_count": edge_count,
                "q95_recluster_path": str(q95_path),
                "needs_another_split": stats["max_cluster_size"] > args.giant_limit,
            }
        )
        (bridge_dir / "apply_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(stats, ensure_ascii=False), flush=True)
        summary["targets"].append(stats)
    (work_dir / "apply_bridge_adjudication_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(args: argparse.Namespace) -> None:
    work_dir = Path(args.work_dir)
    if not re.fullmatch(r"s\d{2}c\d{8}", args.cluster_id):
        raise ValueError("Invalid cluster identifier")
    targets = [(args.cluster_id[:3], args.cluster_id)]
    if not targets:
        raise SystemExit(f"unknown target cluster: {args.cluster_id}")
    summary = {"created_at": now_utc(), "targets": []}
    for class_id, cluster_id in targets:
        cluster_dir = work_dir / cluster_id
        round_index = args.round or latest_completed_round(cluster_dir)
        source_dir = large.round_dir(work_dir, cluster_id, round_index)
        bridge_dir = cluster_dir / f"bridge_round_{round_index:02d}"
        bridge_dir.mkdir(parents=True, exist_ok=True)

        units = large.load_units(source_dir / "next_active_units.jsonl")
        vectors = large.load_vectors(source_dir / "next_active_vectors.float16.npy")
        unit_by_id = {unit["unit_id"]: unit for unit in units}
        vector_by_id = {unit["unit_id"]: vectors[index] for index, unit in enumerate(units)}
        component_by_unit, q99_subclusters = load_q99_component_map(source_dir)
        q95_clusters = large.load_subclusters(source_dir / "q95_recluster_after_round.tsv")
        q95_threshold = large.class_threshold(class_id, "q95")
        blocked_pairs = load_blocked_pairs(cluster_dir / "blocked_pairs.tsv")

        payloads: list[dict] = []
        edge_rows: list[list[object]] = []
        component_rows: list[list[object]] = []
        q95_stats: list[dict] = []
        bridge_serial = 0
        for q95_cluster_id, members in sorted(q95_clusters.items(), key=lambda item: (-len(item[1]), item[0])):
            if len(members) < args.min_q95_cluster_size:
                continue
            present = [unit_id for unit_id in members if unit_id in unit_by_id and unit_id in component_by_unit]
            if len(present) < 2:
                continue
            member_vectors = np.stack([vector_by_id[unit_id] for unit_id in present]).astype(np.float16)
            edges = bridge_edges_for_members(present, member_vectors, q95_threshold, args.topk, component_by_unit, blocked_pairs)
            bridge_components = connected_components_from_edges(edges)
            edge_component_by_unit: dict[str, str] = {}
            for members_in_component in bridge_components:
                bridge_serial += 1
                bridge_cluster_id = f"{cluster_id}r{round_index:02d}bridge{bridge_serial:08d}"
                for unit_id in members_in_component:
                    edge_component_by_unit[unit_id] = bridge_cluster_id
                component_rows.append([bridge_cluster_id, q95_cluster_id, len(members_in_component), ";".join(members_in_component)])
                payloads.append(
                    {
                        "cluster_id": bridge_cluster_id,
                        "parent_cluster_id": cluster_id,
                        "parent_q95_cluster_id": q95_cluster_id,
                        "class_id": class_id,
                        "task": "decide high-confidence entity merges only for entities connected by cross-q99 q95 bridge edges",
                        "entities": [
                            large.ds_entity_payload(unit_by_id[unit_id], args.max_definition_chars, args.max_aliases)
                            for unit_id in members_in_component
                        ],
                        "input_policy": {
                            "source": "q95_cross_q99_bridge_edges",
                            "source_round": round_index,
                            "q95_threshold": q95_threshold,
                            "q99_subcluster_count": len(q99_subclusters),
                            "decision_rule": "if bridge-connected entities are not merged by DS, their q95 bridge edge is treated as broken",
                        },
                    }
                )
            for a, b, score, a_component, b_component in edges:
                edge_rows.append([q95_cluster_id, edge_component_by_unit.get(a, ""), a, b, f"{score:.6f}", a_component, b_component])
            sizes = [len(item) for item in bridge_components]
            q95_stats.append(
                {
                    "q95_cluster_id": q95_cluster_id,
                    "q95_cluster_size": len(members),
                    "bridge_edge_count": len(edges),
                    "bridge_component_count": len(bridge_components),
                    "bridge_entity_count": sum(sizes),
                    "max_bridge_component_size": max(sizes) if sizes else 0,
                    "top10_bridge_component_sizes": sizes[:10],
                }
            )

        with (bridge_dir / "q95_cross_q99_bridge_edges.tsv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["parent_q95_cluster_id", "bridge_cluster_id", "unit_id_a", "unit_id_b", "similarity", "q99_component_a", "q99_component_b"])
            writer.writerows(edge_rows)
        with (bridge_dir / "bridge_components.tsv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["bridge_cluster_id", "parent_q95_cluster_id", "unit_count", "unit_ids"])
            writer.writerows(component_rows)
        write_input_shards(bridge_dir, payloads, args.clusters_per_shard)
        sizes = [len(payload["entities"]) for payload in payloads]
        stats = {
            "cluster_id": cluster_id,
            "class_id": class_id,
            "source_round": round_index,
            "bridge_dir": str(bridge_dir),
            "q95_threshold": q95_threshold,
            "min_q95_cluster_size": args.min_q95_cluster_size,
            "payload_count": len(payloads),
            "bridge_edge_count": len(edge_rows),
            "bridge_entity_count": sum(sizes),
            "max_bridge_component_size": max(sizes) if sizes else 0,
            "top10_bridge_component_sizes": sorted(sizes, reverse=True)[:10],
            "mean_bridge_component_size": float(np.mean(sizes)) if sizes else 0.0,
            "q95_cluster_stats": q95_stats,
            "input_shards": str(bridge_dir / "inputs_shards"),
        }
        (bridge_dir / "prepare_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(stats, ensure_ascii=False), flush=True)
        summary["targets"].append(stats)
    (work_dir / "prepare_bridge_adjudication_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    prep.add_argument("--cluster-id", required=True)
    prep.add_argument("--round", type=int, default=0)
    prep.add_argument("--topk", type=int, default=20)
    prep.add_argument("--min-q95-cluster-size", type=int, default=500)
    prep.add_argument("--clusters-per-shard", type=int, default=250)
    prep.add_argument("--max-definition-chars", type=int, default=450)
    prep.add_argument("--max-aliases", type=int, default=5)
    app = sub.add_parser("apply")
    app.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    app.add_argument("--cluster-id", required=True)
    app.add_argument("--round", type=int, default=0)
    app.add_argument("--topk", type=int, default=20)
    app.add_argument("--embed-batch-size", type=int, default=128)
    app.add_argument("--giant-limit", type=int, default=5000)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "apply":
        apply(args)


if __name__ == "__main__":
    main()
