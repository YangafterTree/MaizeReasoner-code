#!/usr/bin/env python3
import argparse
import csv
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import transfer_articles_to_kg as base


def json_line(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def process_article(task):
    ordinal, row, source_to_article = task
    paper_id = row["paper_id"]
    article_id = source_to_article[paper_id]
    out_dir = base.KG_ARTICLE / article_id
    fig_out_dir = out_dir / "figure"
    content_dir = base.PAPERS / paper_id / "content"

    result = {
        "article_id": article_id,
        "source_paper_id": paper_id,
        "article_index": "",
        "content_index": [],
        "reference_index": [],
        "figure_index": [],
        "article_map": [article_id, paper_id],
        "content_map": [],
        "reference_map": [],
        "figure_map": [],
        "counts": {
            "articles": 0,
            "content_units": 0,
            "references": 0,
            "figures": 0,
            "missing_content_dirs": 0,
            "errors": 0,
        },
        "error": "",
    }

    try:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        fig_out_dir.mkdir(parents=True, exist_ok=True)

        if not content_dir.exists():
            result["counts"]["missing_content_dirs"] += 1

        meta = {field: (row.get(field) or "") for field in base.META_FIELDS}
        meta["article_id"] = article_id
        base.write_json(out_dir / "meta.json", meta)

        source_figure_to_kg = {}
        for fidx, (source_figure_id, source_path) in enumerate(base.discover_figures(content_dir), start=1):
            figure_id = f"{article_id}F{fidx:04d}"
            target = fig_out_dir / f"{figure_id}.png"
            shutil.copy2(source_path, target)
            source_figure_to_kg[source_figure_id] = figure_id
            result["figure_index"].append(
                json_line(
                    {
                        "article_id": article_id,
                        "figure_id": figure_id,
                        "figure_path": base.as_rel(target, base.KG_ARTICLE),
                    }
                )
            )
            result["figure_map"].append([article_id, figure_id, paper_id, source_figure_id, base.source_path_label(source_path)])
            result["counts"]["figures"] += 1

        content_items = []
        for cidx, unit in enumerate(base.load_content_units(content_dir), start=1):
            content_id = f"{article_id}C{cidx:04d}"
            source_figure_id = unit["source_figure_id"]
            figure_id = source_figure_to_kg.get(source_figure_id, "") if source_figure_id else ""
            figures = [figure_id] if figure_id else "none"
            content_items.append(
                {
                    "content_id": content_id,
                    "source_type": unit["source_type"],
                    "text": unit["text"],
                    "figures": figures,
                }
            )
            result["content_index"].append(
                json_line(
                    {
                        "article_id": article_id,
                        "content_id": content_id,
                        "source_type": unit["source_type"],
                        "figure_ids": [figure_id] if figure_id else [],
                    }
                )
            )
            result["content_map"].append([article_id, content_id, paper_id, unit["source_sentence_id"], unit["source_type"]])
            result["counts"]["content_units"] += 1

        base.write_json(out_dir / "content.json", {"article_id": article_id, "content": content_items})

        ref_dir = content_dir / "references"
        source_ref_to_mapped_article = base.load_reference_mapping(ref_dir, source_to_article)
        refs_out = []
        for ridx, ref in enumerate(base.load_references(ref_dir), start=1):
            reference_id = f"{article_id}R{ridx:04d}"
            mapped_source = ref["mapped_source_paper_id"]
            mapped_article_id = source_to_article.get(mapped_source, "none") if mapped_source else source_ref_to_mapped_article.get(ref["source_reference_id"], "none")
            refs_out.append(
                {
                    "reference_id": reference_id,
                    "reference_content": {
                        "reference_title": ref["reference_title"],
                        "raw_citation_statement": ref["raw_citation_statement"],
                    },
                    "mapped_article_id": mapped_article_id,
                }
            )
            result["reference_index"].append(json_line({"article_id": article_id, "reference_id": reference_id, "mapped_article_id": mapped_article_id}))
            result["reference_map"].append([article_id, reference_id, paper_id, ref["source_reference_id"], mapped_source or "none"])
            result["counts"]["references"] += 1

        base.write_json(out_dir / "relations.json", {"article_id": article_id, "references": refs_out, "points": [], "entities": []})
        result["article_index"] = json_line(
            {
                "article_id": article_id,
                "meta_path": f"{article_id}/meta.json",
                "content_path": f"{article_id}/content.json",
                "relations_path": f"{article_id}/relations.json",
                "figure_dir": f"{article_id}/figure",
            }
        )
        result["counts"]["articles"] = 1
        return result
    except Exception as exc:
        result["counts"]["errors"] = 1
        result["error"] = repr(exc)
        return result


def write_progress(done, total, start_time, article_id="", paper_id="", status="running", errors=0):
    elapsed = max(time.time() - start_time, 0.001)
    rate = done / elapsed
    remaining = max(total - done, 0)
    obj = {
        "status": status,
        "done": done,
        "total": total,
        "errors": errors,
        "article_id": article_id,
        "source_paper_id": paper_id,
        "articles_per_second": rate,
        "eta_seconds": remaining / rate if rate > 0 else None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    base.write_json(base.PROGRESS_PATH, obj)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    rows = base.load_master_rows(args.limit)
    total = len(rows)
    source_to_article = {r["paper_id"]: f"A{i:08d}" for i, r in enumerate(rows, start=1)}

    base.safe_clean_article_dir()
    base.KG_AUDIT.mkdir(parents=True, exist_ok=True)
    base.PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)

    article_index_path = base.KG_ARTICLE / "article_index.jsonl"
    content_index_path = base.KG_ARTICLE / "content_index.jsonl"
    reference_index_path = base.KG_ARTICLE / "reference_index.jsonl"
    figure_index_path = base.KG_ARTICLE / "figure_index.jsonl"
    error_path = base.KG_AUDIT / "article_transfer_errors.jsonl"
    if error_path.exists():
        error_path.unlink()

    article_map_path = base.KG_AUDIT / "article_id_mapping.tsv"
    content_map_path = base.KG_AUDIT / "content_id_mapping.tsv"
    figure_map_path = base.KG_AUDIT / "figure_id_mapping.tsv"
    reference_map_path = base.KG_AUDIT / "reference_id_mapping.tsv"

    counts = {
        "articles": 0,
        "content_units": 0,
        "references": 0,
        "figures": 0,
        "missing_content_dirs": 0,
        "errors": 0,
    }
    done = 0
    start_time = time.time()
    write_progress(0, total, start_time)

    with article_index_path.open("w", encoding="utf-8") as article_index, \
        content_index_path.open("w", encoding="utf-8") as content_index, \
        reference_index_path.open("w", encoding="utf-8") as reference_index, \
        figure_index_path.open("w", encoding="utf-8") as figure_index, \
        article_map_path.open("w", encoding="utf-8", newline="") as article_map_f, \
        content_map_path.open("w", encoding="utf-8", newline="") as content_map_f, \
        figure_map_path.open("w", encoding="utf-8", newline="") as figure_map_f, \
        reference_map_path.open("w", encoding="utf-8", newline="") as reference_map_f:

        article_map = csv.writer(article_map_f, delimiter="\t", lineterminator="\n")
        content_map = csv.writer(content_map_f, delimiter="\t", lineterminator="\n")
        figure_map = csv.writer(figure_map_f, delimiter="\t", lineterminator="\n")
        reference_map = csv.writer(reference_map_f, delimiter="\t", lineterminator="\n")

        article_map.writerow(["article_id", "source_paper_id"])
        content_map.writerow(["article_id", "content_id", "source_paper_id", "source_sentence_id", "source_type"])
        figure_map.writerow(["article_id", "figure_id", "source_paper_id", "source_figure_id", "source_path"])
        reference_map.writerow(["article_id", "reference_id", "source_paper_id", "source_reference_id", "mapped_source_paper_id"])

        tasks = [(i, row, source_to_article) for i, row in enumerate(rows, start=1)]
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            future_map = {pool.submit(process_article, task): task for task in tasks}
            for future in as_completed(future_map):
                res = future.result()
                done += 1
                for key in counts:
                    counts[key] += res["counts"][key]

                if res["error"]:
                    with error_path.open("a", encoding="utf-8") as ef:
                        ef.write(json_line({"article_id": res["article_id"], "source_paper_id": res["source_paper_id"], "error": res["error"]}))
                else:
                    article_index.write(res["article_index"])
                    article_map.writerow(res["article_map"])
                    for line in res["content_index"]:
                        content_index.write(line)
                    for row in res["content_map"]:
                        content_map.writerow(row)
                    for line in res["reference_index"]:
                        reference_index.write(line)
                    for row in res["reference_map"]:
                        reference_map.writerow(row)
                    for line in res["figure_index"]:
                        figure_index.write(line)
                    for row in res["figure_map"]:
                        figure_map.writerow(row)

                if done % 25 == 0 or done == total:
                    article_index.flush()
                    content_index.flush()
                    reference_index.flush()
                    figure_index.flush()
                    write_progress(done, total, start_time, res["article_id"], res["source_paper_id"], errors=counts["errors"])

    manifest = {
        "dataset": "Article",
        "version": "article_transfer_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "article_count": counts["articles"],
        "index_files": {
            "article_index": "article_index.jsonl",
            "content_index": "content_index.jsonl",
            "reference_index": "reference_index.jsonl",
            "figure_index": "figure_index.jsonl",
        },
    }
    base.write_json(base.KG_ARTICLE / "manifest.json", manifest)
    base.write_json(base.SUMMARY_PATH, counts | {"total_rows": total, "workers": args.workers, "completed_at": datetime.now(timezone.utc).isoformat()})
    write_progress(total, total, start_time, status="complete", errors=counts["errors"])


if __name__ == "__main__":
    main()
