#!/usr/bin/env python3
from __future__ import annotations


import cluster_identity as cluster_review  # noqa: E402


def input_limits(entity_count: int, base_definition_chars: int, base_aliases: int) -> tuple[int, int]:
    if entity_count <= 80:
        return base_definition_chars, base_aliases
    if entity_count <= 300:
        return min(base_definition_chars, 450), min(base_aliases, 5)
    if entity_count <= 1000:
        return min(base_definition_chars, 220), min(base_aliases, 3)
    return min(base_definition_chars, 120), min(base_aliases, 2)


def build_payload(class_id: str, cluster_id: str, ids: list[str], index: dict[str, dict], base_definition_chars: int, base_aliases: int) -> dict:
    max_definition_chars, max_aliases = input_limits(len(ids), base_definition_chars, base_aliases)
    payload = cluster_review.build_input(cluster_id, class_id, ids, index, max_definition_chars, max_aliases)
    payload["input_policy"] = {
        "max_definition_chars": max_definition_chars,
        "max_aliases": max_aliases,
        "large_cluster_compaction": len(ids) > 80,
    }
    return payload
