#!/usr/bin/env python3
import argparse
import csv
import json
import re
import shutil
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import os
from pathlib import Path

ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB = ROOT / "paper_database"
PAPERS = DB / "papers"
KG_ARTICLE = ROOT / "KG/Article"
KG_POINT = ROOT / "KG/Point"
KG_AUDIT = ROOT / "KG_audit"
WORK_DIR = ROOT / "runs/point_transfer"
PROGRESS_PATH = WORK_DIR / "point_transfer_progress.json"
SUMMARY_PATH = WORK_DIR / "point_transfer_summary.json"
CONTENT_MAPPING_FILE = KG_AUDIT / "content_id_mapping.tsv"
FIGURE_MAPPING_FILE = KG_AUDIT / "figure_id_mapping.tsv"

POINT_DIR_RE = re.compile(r"^A\d{12}K\d{4}$")
REFERENCE_RE = re.compile(r"^\[([^\]]+)\]\s*:\s*(?:\[([^\]]+)\])?\s*(.*)$")
LEGACY_ID_RE = re.compile(r"A20\d{10,}(?:[A-Z]\d+)?")
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'/-]*")

ALLOWED_PATHWAYS = {
    "root_uptake",
    "root_assimilation",
    "xylem_transport",
    "leaf_c4_assimilation",
    "phloem_transport",
    "sink_utilization",
    "remobilization",
}

BRIEF_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
}

CONTENT_MAP_BY_PAPER: dict[str, dict[str, tuple[str, str]]] = {}
FIGURE_SOURCE_BY_ARTICLE: dict[str, dict[str, str]] = {}


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text("utf-8", errors="replace").strip()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def json_line(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n"


def scrub_legacy_ids(text: str) -> str:
    return LEGACY_ID_RE.sub("", text).strip()


def make_point_brief(text: str) -> str:
    words = [w for w in WORD_RE.findall(text) if w.lower() not in BRIEF_STOPWORDS]
    if not words:
        words = WORD_RE.findall(text)
    if not words:
        return ""
    return " ".join(words[:5]) + "..."


def load_article_mapping():
    source_to_article = {}
    article_to_source = {}
    path = KG_AUDIT / "article_id_mapping.tsv"
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            article_id = row["article_id"]
            source_paper_id = row["source_paper_id"]
            source_to_article[source_paper_id] = article_id
            article_to_source[article_id] = source_paper_id
    ordered = sorted(source_to_article.items(), key=lambda x: x[1])
    return source_to_article, article_to_source, ordered


def load_content_id_mapping() -> dict[str, dict[str, tuple[str, str]]]:
    out: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    with CONTENT_MAPPING_FILE.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            source_paper_id = (row.get("source_paper_id") or "").strip()
            source_sentence_id = (row.get("source_sentence_id") or "").strip()
            content_id = (row.get("content_id") or "").strip()
            source_type = (row.get("source_type") or "").strip()
            if source_paper_id and source_sentence_id and content_id and source_sentence_id not in out[source_paper_id]:
                out[source_paper_id][source_sentence_id] = (content_id, source_type)
    return dict(out)


def load_figure_id_mapping() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = defaultdict(dict)
    with FIGURE_MAPPING_FILE.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            article_id = (row.get("article_id") or "").strip()
            figure_id = (row.get("figure_id") or "").strip()
            source_figure_id = (row.get("source_figure_id") or "").strip()
            if article_id and figure_id and figure_id not in out[article_id]:
                out[article_id][figure_id] = source_figure_id
    return dict(out)


def load_article_content_figures(article_id: str) -> dict[str, list[str]]:
    path = KG_ARTICLE / article_id / "content.json"
    if not path.exists():
        return {}
    obj = json.loads(path.read_text("utf-8", errors="replace"))
    out: dict[str, list[str]] = {}
    for item in obj.get("content") or []:
        content_id = str(item.get("content_id") or "").strip()
        figures = item.get("figures")
        if not content_id:
            continue
        if isinstance(figures, list):
            out[content_id] = [str(figure_id).strip() for figure_id in figures if str(figure_id).strip()]
        else:
            out[content_id] = []
    return out


def build_local_content_maps(source_paper_id: str, article_id: str):
    content_rows = CONTENT_MAP_BY_PAPER.get(source_paper_id, {})
    sentence_to_content = {source_sentence_id: values[0] for source_sentence_id, values in content_rows.items()}
    sentence_to_source_type = {source_sentence_id: values[1] for source_sentence_id, values in content_rows.items()}
    content_to_figures = load_article_content_figures(article_id)
    figure_id_to_source = FIGURE_SOURCE_BY_ARTICLE.get(article_id, {})
    return sentence_to_content, sentence_to_source_type, content_to_figures, figure_id_to_source


def parse_reference_sentence_ids(path: Path):
    ids = []
    if not path.exists():
        return ids
    for line in path.read_text("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        match = REFERENCE_RE.match(line)
        if match:
            ids.append(match.group(1).strip())
    return ids


def parse_pathways(text: str):
    raw = re.split(r"[+,\n;\s]+", text.strip())
    seen = set()
    out = []
    for item in raw:
        value = item.strip()
        if value in ALLOWED_PATHWAYS and value not in seen:
            seen.add(value)
            out.append(value)
    return out


def read_point_text(point_dir: Path):
    text = read_text(point_dir / "unified_passage_point.txt")
    if not text:
        text = read_text(point_dir / "original_passage_point.txt")
    return scrub_legacy_ids(text)


def list_source_point_dirs(source_paper_id: str):
    base = PAPERS / source_paper_id / "passage_points"
    if not base.exists():
        return []
    return sorted([p for p in base.iterdir() if p.is_dir() and POINT_DIR_RE.fullmatch(p.name)])


def prepare_tasks(ordered_articles):
    tasks = []
    next_point = 1
    for source_paper_id, article_id in ordered_articles:
        point_dirs = list_source_point_dirs(source_paper_id)
        assignments = []
        for point_dir in point_dirs:
            point_id = f"P{next_point:08d}"
            assignments.append((point_id, point_dir.name))
            next_point += 1
        tasks.append(
            {
                "article_id": article_id,
                "source_paper_id": source_paper_id,
                "assignments": assignments,
            }
        )
    return tasks, next_point - 1


def process_article_points(task):
    article_id = task["article_id"]
    source_paper_id = task["source_paper_id"]
    assignments = task["assignments"]
    source_point_root = PAPERS / source_paper_id / "passage_points"
    result = {
        "article_id": article_id,
        "source_paper_id": source_paper_id,
        "article_points": [],
        "point_index": [],
        "point_evidence_index": [],
        "point_pathway_index": [],
        "point_id_mapping": [],
        "point_evidence_mapping": [],
        "point_figure_mapping": [],
        "unmatched_evidence": [],
        "counts": {
            "points": 0,
            "evidence_links": 0,
            "figure_links": 0,
            "pathway_links": 0,
            "unmatched_evidence": 0,
            "errors": 0,
        },
        "error": "",
    }
    if not assignments:
        return result

    try:
        sentence_to_content, sentence_to_source_type, content_to_figures, figure_id_to_source = build_local_content_maps(source_paper_id, article_id)
        for point_id, source_point_id in assignments:
            point_dir = source_point_root / source_point_id
            point_text = read_point_text(point_dir)
            point_brief = make_point_brief(point_text)
            pathways = parse_pathways(read_text(point_dir / "pathway_assignment.txt"))

            evidence_content_ids = []
            evidence_figure_ids = []
            seen_content = set()
            seen_figures = set()
            source_sentence_ids = parse_reference_sentence_ids(point_dir / "passage_point_references.txt")
            for source_sentence_id in source_sentence_ids:
                content_id = sentence_to_content.get(source_sentence_id)
                source_type = sentence_to_source_type.get(source_sentence_id, "")
                if content_id:
                    if content_id not in seen_content:
                        seen_content.add(content_id)
                        evidence_content_ids.append(content_id)
                        result["point_evidence_index"].append(json_line({"point_id": point_id, "article_id": article_id, "content_id": content_id}))
                        result["point_evidence_mapping"].append([point_id, article_id, content_id, source_paper_id, source_sentence_id, source_type])
                        result["counts"]["evidence_links"] += 1
                else:
                    result["unmatched_evidence"].append([point_id, article_id, source_paper_id, source_point_id, source_sentence_id])
                    result["counts"]["unmatched_evidence"] += 1

                for figure_id in content_to_figures.get(content_id, []):
                    if figure_id and figure_id not in seen_figures:
                        seen_figures.add(figure_id)
                        evidence_figure_ids.append(figure_id)
                        source_figure_id = figure_id_to_source.get(figure_id, "")
                        result["point_figure_mapping"].append([point_id, article_id, figure_id, source_paper_id, source_figure_id])
                        result["counts"]["figure_links"] += 1

            point_obj = {
                "point_id": point_id,
                "article_id": article_id,
                "point_brief": point_brief,
                "point_text": point_text,
                "pathways": pathways,
                "evidence_content_ids": evidence_content_ids,
                "evidence_figure_ids": evidence_figure_ids,
            }
            out_dir = KG_POINT / point_id
            out_dir.mkdir(parents=True, exist_ok=True)
            write_json(out_dir / "point.json", point_obj)

            result["article_points"].append({"point_id": point_id, "point_brief": point_brief})
            result["point_index"].append(
                json_line(
                    {
                        "point_id": point_id,
                        "article_id": article_id,
                        "point_path": f"{point_id}/point.json",
                        "point_brief": point_brief,
                    }
                )
            )
            for pathway in pathways:
                result["point_pathway_index"].append(json_line({"point_id": point_id, "article_id": article_id, "pathway": pathway}))
                result["counts"]["pathway_links"] += 1
            result["point_id_mapping"].append([point_id, article_id, source_paper_id, source_point_id])
            result["counts"]["points"] += 1
        return result
    except Exception as exc:
        result["counts"]["errors"] = 1
        result["error"] = repr(exc)
        return result


def safe_clean_point_dir():
    KG_POINT.mkdir(parents=True, exist_ok=True)
    for child in KG_POINT.iterdir():
        if child.is_dir() and re.fullmatch(r"P\d{8}", child.name):
            shutil.rmtree(child)
        elif child.is_file() and child.name in {
            "manifest.json",
            "point_index.jsonl",
            "point_evidence_index.jsonl",
            "point_pathway_index.jsonl",
        }:
            child.unlink()


def write_progress(done_articles, total_articles, done_points, total_points, start_time, errors=0, status="running", scan_complete=False):
    elapsed = max(time.time() - start_time, 0.001)
    rate = done_articles / elapsed
    obj = {
        "status": status,
        "done_articles": done_articles,
        "total_articles": total_articles,
        "done_points": done_points,
        "total_points": total_points,
        "point_scan_complete": scan_complete,
        "errors": errors,
        "articles_per_second": rate,
        "eta_seconds": (total_articles - done_articles) / rate if rate > 0 else None,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(PROGRESS_PATH, obj)


def update_article_relations(article_id: str, article_points):
    path = KG_ARTICLE / article_id / "relations.json"
    if not path.exists():
        return False
    obj = json.loads(path.read_text("utf-8"))
    obj["points"] = article_points
    write_json(path, obj)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit-articles", type=int, default=None)
    args = parser.parse_args()

    global CONTENT_MAP_BY_PAPER, FIGURE_SOURCE_BY_ARTICLE
    _source_to_article, _article_to_source, ordered_articles = load_article_mapping()
    CONTENT_MAP_BY_PAPER = load_content_id_mapping()
    FIGURE_SOURCE_BY_ARTICLE = load_figure_id_mapping()
    if args.limit_articles is not None:
        ordered_articles = ordered_articles[: args.limit_articles]
    total_articles = len(ordered_articles)

    safe_clean_point_dir()
    KG_AUDIT.mkdir(parents=True, exist_ok=True)
    for name in [
        "point_id_mapping.tsv",
        "point_evidence_mapping.tsv",
        "point_figure_mapping.tsv",
        "point_transfer_unmatched_evidence.tsv",
        "point_transfer_errors.jsonl",
    ]:
        p = KG_AUDIT / name
        if p.exists():
            p.unlink()

    start_time = time.time()
    counts = {
        "points": 0,
        "evidence_links": 0,
        "figure_links": 0,
        "pathway_links": 0,
        "unmatched_evidence": 0,
        "errors": 0,
        "article_relations_updated": 0,
    }
    done_articles = 0
    planned_points = 0
    next_point_number = 1
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    write_progress(0, total_articles, 0, planned_points, start_time)

    with (KG_POINT / "point_index.jsonl").open("w", encoding="utf-8") as point_index, \
        (KG_POINT / "point_evidence_index.jsonl").open("w", encoding="utf-8") as point_evidence_index, \
        (KG_POINT / "point_pathway_index.jsonl").open("w", encoding="utf-8") as point_pathway_index, \
        (KG_AUDIT / "point_id_mapping.tsv").open("w", encoding="utf-8", newline="") as point_id_f, \
        (KG_AUDIT / "point_evidence_mapping.tsv").open("w", encoding="utf-8", newline="") as point_evidence_f, \
        (KG_AUDIT / "point_figure_mapping.tsv").open("w", encoding="utf-8", newline="") as point_figure_f, \
        (KG_AUDIT / "point_transfer_unmatched_evidence.tsv").open("w", encoding="utf-8", newline="") as unmatched_f:

        point_id_w = csv.writer(point_id_f, delimiter="\t", lineterminator="\n")
        point_evidence_w = csv.writer(point_evidence_f, delimiter="\t", lineterminator="\n")
        point_figure_w = csv.writer(point_figure_f, delimiter="\t", lineterminator="\n")
        unmatched_w = csv.writer(unmatched_f, delimiter="\t", lineterminator="\n")

        point_id_w.writerow(["point_id", "article_id", "source_paper_id", "source_point_id"])
        point_evidence_w.writerow(["point_id", "article_id", "content_id", "source_paper_id", "source_sentence_id", "source_type"])
        point_figure_w.writerow(["point_id", "article_id", "figure_id", "source_paper_id", "source_figure_id"])
        unmatched_w.writerow(["point_id", "article_id", "source_paper_id", "source_point_id", "source_sentence_id"])

        def handle_result(future):
            nonlocal done_articles
            res = future.result()
            done_articles += 1
            for key in ["points", "evidence_links", "figure_links", "pathway_links", "unmatched_evidence", "errors"]:
                counts[key] += res["counts"][key]

            if res["error"]:
                with (KG_AUDIT / "point_transfer_errors.jsonl").open("a", encoding="utf-8") as ef:
                    ef.write(json_line({"article_id": res["article_id"], "source_paper_id": res["source_paper_id"], "error": res["error"]}))
            else:
                if update_article_relations(res["article_id"], res["article_points"]):
                    counts["article_relations_updated"] += 1
                for line in res["point_index"]:
                    point_index.write(line)
                for line in res["point_evidence_index"]:
                    point_evidence_index.write(line)
                for line in res["point_pathway_index"]:
                    point_pathway_index.write(line)
                for row in res["point_id_mapping"]:
                    point_id_w.writerow(row)
                for row in res["point_evidence_mapping"]:
                    point_evidence_w.writerow(row)
                for row in res["point_figure_mapping"]:
                    point_figure_w.writerow(row)
                for row in res["unmatched_evidence"]:
                    unmatched_w.writerow(row)

            if done_articles % 25 == 0 or done_articles == total_articles:
                point_index.flush()
                point_evidence_index.flush()
                point_pathway_index.flush()
                write_progress(done_articles, total_articles, counts["points"], planned_points, start_time, counts["errors"], scan_complete=False)

        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            pending = set()
            max_pending = max(1, args.workers) * 4
            for article_number, (source_paper_id, article_id) in enumerate(ordered_articles, start=1):
                assignments = []
                for point_dir in list_source_point_dirs(source_paper_id):
                    point_id = f"P{next_point_number:08d}"
                    assignments.append((point_id, point_dir.name))
                    next_point_number += 1
                    planned_points += 1
                task = {
                    "article_id": article_id,
                    "source_paper_id": source_paper_id,
                    "assignments": assignments,
                }
                pending.add(pool.submit(process_article_points, task))
                if len(pending) >= max_pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        handle_result(future)
                if article_number % 250 == 0:
                    write_progress(done_articles, total_articles, counts["points"], planned_points, start_time, counts["errors"], scan_complete=False)

            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    handle_result(future)

            point_index.flush()
            point_evidence_index.flush()
            point_pathway_index.flush()
            write_progress(done_articles, total_articles, counts["points"], planned_points, start_time, counts["errors"], scan_complete=True)

    manifest = {
        "dataset": "Point",
        "version": "point_transfer_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "point_count": counts["points"],
        "index_files": {
            "point_index": "point_index.jsonl",
            "point_evidence_index": "point_evidence_index.jsonl",
            "point_pathway_index": "point_pathway_index.jsonl",
        },
    }
    write_json(KG_POINT / "manifest.json", manifest)
    write_json(SUMMARY_PATH, counts | {"total_articles": total_articles, "total_points_planned": planned_points, "workers": args.workers, "completed_at": datetime.now(timezone.utc).isoformat()})
    write_progress(total_articles, total_articles, counts["points"], planned_points, start_time, counts["errors"], status="complete", scan_complete=True)


if __name__ == "__main__":
    main()
