#!/usr/bin/env python3
import argparse
import csv
import json
import re
import shutil
from datetime import datetime, timezone
import os
from pathlib import Path


ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
DB = ROOT / "paper_database"
PAPERS = DB / "papers"
MASTER = DB / "admitted_articles.csv"
KG_ARTICLE = ROOT / "KG/Article"
KG_AUDIT = ROOT / "KG_audit"
PROGRESS_PATH = ROOT / "runs/article_transfer/progress.json"
SUMMARY_PATH = ROOT / "runs/article_transfer/summary.json"

META_FIELDS = [
    "article_id",
    "title",
    "doi",
    "journal",
    "publication_year",
    "publication_date",
    "authors",
    "jcr_quartile",
    "jif",
]

INDEX_FILES = [
    "manifest.json",
    "article_index.jsonl",
    "content_index.jsonl",
    "reference_index.jsonl",
    "figure_index.jsonl",
]


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text("utf-8", errors="replace").strip()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def as_rel(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def source_path_label(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def safe_clean_article_dir() -> None:
    KG_ARTICLE.mkdir(parents=True, exist_ok=True)
    for child in KG_ARTICLE.iterdir():
        if child.is_dir() and re.fullmatch(r"A\d{8}", child.name):
            shutil.rmtree(child)
        elif child.is_file() and child.name in INDEX_FILES:
            child.unlink()


def load_master_rows(limit: int | None):
    with MASTER.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: r.get("paper_id", ""))
    if limit is not None:
        rows = rows[:limit]
    return rows


def load_reference_mapping(ref_dir: Path, source_to_article: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    p = ref_dir / "reference_mapping_list.csv"
    if not p.exists():
        return out
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            source_ref = (row.get("original_reference_id") or "").strip()
            mapped_source = (row.get("mapped_paper_id") or "").strip()
            if source_ref:
                out[source_ref] = source_to_article.get(mapped_source, "none") if mapped_source else "none"
    return out


def discover_figures(content_dir: Path):
    figure_dir = content_dir / "figure"
    manifest = figure_dir / "manifest.jsonl"
    seen: set[str] = set()
    figures = []
    if manifest.exists():
        for line in manifest.read_text("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            source_figure_id = str(item.get("figure_id") or "").strip()
            if not source_figure_id or source_figure_id in seen:
                continue
            png_name = str(item.get("png_file") or f"{source_figure_id}.png")
            source_path = figure_dir / source_figure_id / png_name
            if not source_path.exists():
                alt = figure_dir / source_figure_id / f"{source_figure_id}.png"
                source_path = alt if alt.exists() else source_path
            if source_path.exists():
                seen.add(source_figure_id)
                figures.append((source_figure_id, source_path))
    for base_name in ["figure", "images"]:
        base = content_dir / base_name
        if not base.exists():
            continue
        for p in sorted(base.glob("*/*.png")):
            source_figure_id = p.parent.name
            if source_figure_id not in seen:
                seen.add(source_figure_id)
                figures.append((source_figure_id, p))
    return figures


def load_content_units(content_dir: Path):
    point_inputs = content_dir / "point_inputs.jsonl"
    units = []
    if point_inputs.exists():
        for line in point_inputs.read_text("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(item.get("text") or "").strip()
            source_sentence_id = str(item.get("sentence_id") or "").strip()
            source_type = str(item.get("source") or "").strip() or "full_text"
            source_figure_id = str(item.get("figure_id") or "").strip()
            if text:
                units.append(
                    {
                        "source_sentence_id": source_sentence_id,
                        "source_type": source_type,
                        "source_figure_id": source_figure_id,
                        "text": text,
                    }
                )
        return units

    pattern = re.compile(r"^\[([^\]]+)\]\s*(.*)$")
    for source_type, rel in [
        ("title", "text/title.txt"),
        ("abstract", "text/abstract.txt"),
        ("keywords", "text/keywords.txt"),
        ("full_text", "text/full_text.txt"),
    ]:
        p = content_dir / rel
        if not p.exists():
            continue
        for line in p.read_text("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            m = pattern.match(line)
            if m:
                source_sentence_id, text = m.group(1).strip(), m.group(2).strip()
            else:
                source_sentence_id, text = "", line
            if text:
                units.append(
                    {
                        "source_sentence_id": source_sentence_id,
                        "source_type": source_type,
                        "source_figure_id": "",
                        "text": text,
                    }
                )
    return units


def load_references(ref_dir: Path):
    refs = []
    if not ref_dir.exists():
        return refs
    rows = []
    mapping_list = ref_dir / "reference_mapping_list.csv"
    if mapping_list.exists():
        with mapping_list.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                source_reference_id = (row.get("original_reference_id") or "").strip()
                if source_reference_id:
                    rows.append(row)
    if rows:
        for row in rows:
            source_reference_id = (row.get("original_reference_id") or "").strip()
            refs.append(
                {
                    "source_reference_id": source_reference_id,
                    "reference_title": (row.get("reference_title") or "").strip(),
                    "raw_citation_statement": (row.get("raw_citation_statement") or "").strip(),
                    "mapped_source_paper_id": (row.get("mapped_paper_id") or "").strip(),
                }
            )
        return refs

    for d in sorted([p for p in ref_dir.iterdir() if p.is_dir()]):
        refs.append(
            {
                "source_reference_id": d.name,
                "reference_title": read_text(d / "reference_title.txt"),
                "raw_citation_statement": read_text(d / "raw_citation_statement.txt"),
                "mapped_source_paper_id": "",
            }
        )
    return refs


def write_progress(done, total, article_id="", paper_id="", status="running", errors=0):
    obj = {
        "status": status,
        "done": done,
        "total": total,
        "errors": errors,
        "article_id": article_id,
        "source_paper_id": paper_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(PROGRESS_PATH, obj)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    rows = load_master_rows(args.limit)
    total = len(rows)
    source_to_article = {r["paper_id"]: f"A{i:08d}" for i, r in enumerate(rows, start=1)}

    safe_clean_article_dir()
    KG_AUDIT.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)

    article_index_path = KG_ARTICLE / "article_index.jsonl"
    content_index_path = KG_ARTICLE / "content_index.jsonl"
    reference_index_path = KG_ARTICLE / "reference_index.jsonl"
    figure_index_path = KG_ARTICLE / "figure_index.jsonl"

    article_map_path = KG_AUDIT / "article_id_mapping.tsv"
    content_map_path = KG_AUDIT / "content_id_mapping.tsv"
    figure_map_path = KG_AUDIT / "figure_id_mapping.tsv"
    reference_map_path = KG_AUDIT / "reference_id_mapping.tsv"

    counts = {
        "articles": 0,
        "content_units": 0,
        "references": 0,
        "figures": 0,
        "missing_content_dirs": 0,
        "errors": 0,
    }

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

        write_progress(0, total)

        for i, row in enumerate(rows, start=1):
            paper_id = row["paper_id"]
            article_id = source_to_article[paper_id]
            out_dir = KG_ARTICLE / article_id
            fig_out_dir = out_dir / "figure"
            out_dir.mkdir(parents=True, exist_ok=True)
            fig_out_dir.mkdir(parents=True, exist_ok=True)

            content_dir = PAPERS / paper_id / "content"
            if not content_dir.exists():
                counts["missing_content_dirs"] += 1

            try:
                meta = {field: (row.get(field) or "") for field in META_FIELDS}
                meta["article_id"] = article_id
                write_json(out_dir / "meta.json", meta)

                source_figures = discover_figures(content_dir)
                source_figure_to_kg = {}
                for fidx, (source_figure_id, source_path) in enumerate(source_figures, start=1):
                    figure_id = f"{article_id}F{fidx:04d}"
                    target = fig_out_dir / f"{figure_id}.png"
                    shutil.copy2(source_path, target)
                    source_figure_to_kg[source_figure_id] = figure_id
                    figure_index.write(
                        json.dumps(
                            {
                                "article_id": article_id,
                                "figure_id": figure_id,
                                "figure_path": as_rel(target, KG_ARTICLE),
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    figure_map.writerow([article_id, figure_id, paper_id, source_figure_id, source_path_label(source_path)])
                    counts["figures"] += 1

                content_items = []
                units = load_content_units(content_dir)
                for cidx, unit in enumerate(units, start=1):
                    content_id = f"{article_id}C{cidx:04d}"
                    source_figure_id = unit["source_figure_id"]
                    figure_id = source_figure_to_kg.get(source_figure_id, "") if source_figure_id else ""
                    figures = [figure_id] if figure_id else "none"
                    item = {
                        "content_id": content_id,
                        "source_type": unit["source_type"],
                        "text": unit["text"],
                        "figures": figures,
                    }
                    content_items.append(item)
                    content_index.write(
                        json.dumps(
                            {
                                "article_id": article_id,
                                "content_id": content_id,
                                "source_type": unit["source_type"],
                                "figure_ids": [figure_id] if figure_id else [],
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    content_map.writerow([article_id, content_id, paper_id, unit["source_sentence_id"], unit["source_type"]])
                    counts["content_units"] += 1

                write_json(out_dir / "content.json", {"article_id": article_id, "content": content_items})

                ref_dir = content_dir / "references"
                source_ref_to_mapped_article = load_reference_mapping(ref_dir, source_to_article)
                refs_out = []
                refs = load_references(ref_dir)
                for ridx, ref in enumerate(refs, start=1):
                    reference_id = f"{article_id}R{ridx:04d}"
                    mapped_source = ref["mapped_source_paper_id"]
                    mapped_article_id = source_to_article.get(mapped_source, "none") if mapped_source else source_ref_to_mapped_article.get(ref["source_reference_id"], "none")
                    ref_item = {
                        "reference_id": reference_id,
                        "reference_content": {
                            "reference_title": ref["reference_title"],
                            "raw_citation_statement": ref["raw_citation_statement"],
                        },
                        "mapped_article_id": mapped_article_id,
                    }
                    refs_out.append(ref_item)
                    reference_index.write(
                        json.dumps(
                            {
                                "article_id": article_id,
                                "reference_id": reference_id,
                                "mapped_article_id": mapped_article_id,
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    reference_map.writerow([article_id, reference_id, paper_id, ref["source_reference_id"], mapped_source or "none"])
                    counts["references"] += 1

                relations = {
                    "article_id": article_id,
                    "references": refs_out,
                    "points": [],
                    "entities": [],
                }
                write_json(out_dir / "relations.json", relations)

                article_index.write(
                    json.dumps(
                        {
                            "article_id": article_id,
                            "meta_path": f"{article_id}/meta.json",
                            "content_path": f"{article_id}/content.json",
                            "relations_path": f"{article_id}/relations.json",
                            "figure_dir": f"{article_id}/figure",
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                article_map.writerow([article_id, paper_id])
                counts["articles"] += 1

            except Exception as exc:
                counts["errors"] += 1
                problem_path = KG_AUDIT / "article_transfer_errors.jsonl"
                with problem_path.open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps({"article_id": article_id, "source_paper_id": paper_id, "error": repr(exc)}, ensure_ascii=False) + "\n")

            if i % 25 == 0 or i == total:
                write_progress(i, total, article_id, paper_id, errors=counts["errors"])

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
    write_json(KG_ARTICLE / "manifest.json", manifest)
    write_json(SUMMARY_PATH, counts | {"total_rows": total, "completed_at": datetime.now(timezone.utc).isoformat()})
    write_progress(total, total, status="complete", errors=counts["errors"])


if __name__ == "__main__":
    main()
