#!/usr/bin/env python3
"""Run full Qwen embedding retrieval and candidate filtering."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from collections import defaultdict
import os
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DEFAULT_RUN_ROOT = (
    PROJECT_ROOT / "runs/reference_mapping"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--model", required=True, help="Path to the reference embedding model directory")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--likely-score", type=float, default=0.80)
    parser.add_argument("--review-score", type=float, default=0.72)
    parser.add_argument("--candidate-score", type=float, default=0.85)
    parser.add_argument("--max-candidates", type=int, default=20)
    parser.add_argument("--limit-references", type=int)
    parser.add_argument("--progress-every", type=int, default=5000)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def iter_jsonl_batches(path: Path, batch_size: int, limit: int | None = None):
    batch: list[dict[str, Any]] = []
    yielded = 0
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            if limit is not None and yielded >= limit:
                break
            batch.append(json.loads(line))
            yielded += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def normalize_for_match(value: str) -> str:
    value = value.lower().replace("corn", "maize").replace("zea mays l", "zea mays")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value).split())


def format_query(title: str) -> str:
    return (
        "Instruct: Given a cited reference title, retrieve the exact same paper title "
        "from a maize literature database if it exists.\n"
        f"Query: {title}"
    )


def import_qwen_runtime() -> tuple[Any, Any, Any, Any]:
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModel, AutoTokenizer

    return torch, functional, AutoModel, AutoTokenizer


def last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[range(batch_size), sequence_lengths]


def load_embedding_model(model_name: str) -> tuple[Any, Any, Any, Any, str]:
    model_path = Path(model_name).expanduser()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local embedding model directory required: {model_path}")
    model_name = str(model_path.resolve())
    torch, functional, AutoModel, AutoTokenizer = import_qwen_runtime()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        padding_side="left",
        local_files_only=True,
        trust_remote_code=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for reference embedding.")
    dtype = torch.float16
    model = AutoModel.from_pretrained(
        model_name,
        torch_dtype=dtype,
        local_files_only=True,
        trust_remote_code=True,
    )
    device = "cuda"
    model.to(device)
    model.eval()
    return torch, functional, tokenizer, model, device


def embed_batch(
    texts: list[str],
    *,
    torch: Any,
    functional: Any,
    tokenizer: Any,
    model: Any,
    device: str,
    max_length: int,
    is_query: bool,
) -> np.ndarray:
    source_texts = [format_query(text) for text in texts] if is_query else texts
    with torch.no_grad():
        inputs = tokenizer(
            source_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        outputs = model(**inputs)
        embeddings = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
        embeddings = functional.normalize(embeddings, p=2, dim=1)
        return embeddings.detach().float().cpu().numpy()


def build_candidates_for_batch(
    scores: np.ndarray,
    references: list[dict[str, Any]],
    papers: list[dict[str, Any]],
    exact_title_index: dict[str, list[int]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[list[str]]]:
    candidate_records: list[dict[str, Any]] = []
    review_rows: list[list[str]] = []
    retrieval_count = min(scores.shape[1], max(args.top_k, args.max_candidates))
    partial = np.argpartition(-scores, kth=retrieval_count - 1, axis=1)[:, :retrieval_count]
    partial_scores = np.take_along_axis(scores, partial, axis=1)
    order = np.argsort(-partial_scores, axis=1)
    ordered_indices = np.take_along_axis(partial, order, axis=1)
    ordered_scores = np.take_along_axis(partial_scores, order, axis=1)

    for row_index, reference in enumerate(references):
        best_index = int(ordered_indices[row_index, 0])
        best_score = float(ordered_scores[row_index, 0])
        exact_indices = exact_title_index.get(reference["normalized_reference_title"], [])
        category = "no_candidate"
        should_send = False
        if exact_indices:
            category = "exact_title_candidate"
            should_send = True
        elif best_score >= args.likely_score:
            category = "likely_embedding_candidate"
            should_send = True
        elif best_score >= args.review_score:
            category = "borderline_review_only"

        candidate_indices: list[int] = []
        for index in exact_indices:
            if index not in candidate_indices:
                candidate_indices.append(index)
        for rank_position, index in enumerate(ordered_indices[row_index]):
            score = float(ordered_scores[row_index, rank_position])
            if rank_position < args.top_k or score >= args.candidate_score:
                index = int(index)
                if index not in candidate_indices:
                    candidate_indices.append(index)
            if len(candidate_indices) >= args.max_candidates:
                break

        candidates = []
        for rank, paper_index in enumerate(candidate_indices, start=1):
            paper = papers[paper_index]
            score = float(scores[row_index, paper_index])
            candidates.append(
                {
                    "rank": rank,
                    "score": round(score, 6),
                    "paper_id": paper["paper_id"],
                    "title": paper["title"],
                    "publication_year": paper["publication_year"],
                    "doi": paper["doi"],
                    "journal": paper["journal"],
                    "exact_title_match": paper_index in exact_indices,
                }
            )

        best_paper = papers[best_index]
        review_rows.append(
            [
                reference["citing_paper_id"],
                reference["reference_id"],
                reference["reference_title"],
                f"{best_score:.6f}",
                category,
                str(len(candidate_indices)),
                best_paper["paper_id"],
                best_paper["title"],
            ]
        )
        if should_send:
            candidate_records.append(
                {
                    "citing_paper_id": reference["citing_paper_id"],
                    "reference_id": reference["reference_id"],
                    "reference_title": reference["reference_title"],
                    "raw_citation_statement": reference["raw_citation_statement"],
                    "retrieval_category": category,
                    "best_score": round(best_score, 6),
                    "candidates": candidates,
                }
            )
    return candidate_records, review_rows


def main() -> int:
    args = parse_args()
    run_root = args.run_root.resolve()
    papers = load_jsonl(run_root / "paper_titles.jsonl")
    inventory_summary = json.loads(
        (run_root / "inventory_summary.json").read_text(encoding="utf-8-sig")
    )
    reference_count = int(inventory_summary["reference_with_title_count"])
    if args.limit_references:
        reference_count = min(reference_count, args.limit_references)
    if not papers or reference_count <= 0:
        raise RuntimeError("Missing paper or reference inventory")

    exact_title_index: dict[str, list[int]] = defaultdict(list)
    for index, paper in enumerate(papers):
        exact_title_index[paper["normalized_title"]].append(index)

    torch, functional, tokenizer, model, device = load_embedding_model(args.model)
    print(
        json.dumps(
            {
                "event": "model_loaded",
                "device": device,
                "paper_titles": len(papers),
                "reference_titles": reference_count,
                "model": args.model,
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )

    paper_embeddings = []
    for start in range(0, len(papers), args.batch_size):
        batch = papers[start : start + args.batch_size]
        paper_embeddings.append(
            embed_batch(
                [row["title"] for row in batch],
                torch=torch,
                functional=functional,
                tokenizer=tokenizer,
                model=model,
                device=device,
                max_length=args.max_length,
                is_query=False,
            )
        )
    paper_embedding_array = np.vstack(paper_embeddings).astype(np.float32)
    np.save(run_root / "paper_title_embeddings.float32.npy", paper_embedding_array)

    reference_embedding_path = run_root / "reference_title_embeddings.float16.npy"
    reference_embedding_array = np.lib.format.open_memmap(
        reference_embedding_path,
        mode="w+",
        dtype=np.float16,
        shape=(reference_count, paper_embedding_array.shape[1]),
    )

    candidate_path = run_root / "qwen_candidate_pool.jsonl"
    review_path = run_root / "qwen_reference_review.tsv"
    started = time.time()
    category_counts: dict[str, int] = defaultdict(int)
    candidate_count = 0
    with candidate_path.open("w", encoding="utf-8") as candidate_handle, review_path.open(
        "w", encoding="utf-8", newline=""
    ) as review_handle:
        review_writer = csv.writer(review_handle, delimiter="\t", lineterminator="\n")
        review_writer.writerow(
            [
                "citing_paper_id",
                "reference_id",
                "reference_title",
                "best_score",
                "retrieval_category",
                "candidate_pool_size",
                "best_candidate_paper_id",
                "best_candidate_title",
            ]
        )
        total_batches = math.ceil(reference_count / args.batch_size)
        start = 0
        for batch_number, batch in enumerate(
            iter_jsonl_batches(
                run_root / "reference_titles.jsonl",
                args.batch_size,
                args.limit_references,
            ),
            start=1,
        ):
            batch_embeddings = embed_batch(
                [row["reference_title"] for row in batch],
                torch=torch,
                functional=functional,
                tokenizer=tokenizer,
                model=model,
                device=device,
                max_length=args.max_length,
                is_query=True,
            )
            reference_embedding_array[start : start + len(batch)] = batch_embeddings.astype(np.float16)
            scores = batch_embeddings @ paper_embedding_array.T
            candidate_records, review_rows = build_candidates_for_batch(
                scores=scores,
                references=batch,
                papers=papers,
                exact_title_index=exact_title_index,
                args=args,
            )
            for review_row in review_rows:
                review_writer.writerow(review_row)
                category_counts[review_row[4]] += 1
            for record in candidate_records:
                candidate_count += 1
                candidate_handle.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                )
            if batch_number == 1 or batch_number % max(1, args.progress_every // args.batch_size) == 0:
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "batch": batch_number,
                            "total_batches": total_batches,
                            "references_done": start + len(batch),
                            "candidate_count": candidate_count,
                            "elapsed_seconds": round(time.time() - started, 1),
                        },
                        ensure_ascii=True,
                        sort_keys=True,
                    ),
                    flush=True,
                )
            start += len(batch)
    reference_embedding_array.flush()
    summary = {
        "created_unix_time": time.time(),
        "elapsed_seconds": round(time.time() - started, 1),
        "paper_title_count": len(papers),
        "reference_title_count": reference_count,
        "candidate_count": candidate_count,
        "category_counts": dict(sorted(category_counts.items())),
        "likely_score": args.likely_score,
        "review_score": args.review_score,
        "candidate_score": args.candidate_score,
        "top_k": args.top_k,
        "max_candidates": args.max_candidates,
        "paper_embeddings_path": str(run_root / "paper_title_embeddings.float32.npy"),
        "reference_embeddings_path": str(reference_embedding_path),
        "candidate_pool_path": str(candidate_path),
        "review_path": str(review_path),
    }
    (run_root / "qwen_candidate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=True, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
