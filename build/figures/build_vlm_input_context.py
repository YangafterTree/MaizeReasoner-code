#!/usr/bin/env python3
"""Build per-figure VLM input context files.

For every figure folder created by materialize_content_figure.py, write:

    <figure_id>_vlm_input_context.json
    <figure_id>_vlm_input_context.md

These files contain the non-image inputs that should be sent together with the
PNG to a multimodal model: caption, MinerU table/chart content, nearby text,
same-page text, approximate section text, and front matter.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


CAPTION_KEYS = ("image_caption", "chart_caption", "table_caption", "caption", "title")
CONTENT_KEYS = ("content", "table_body", "text")
BODY_TYPES = {"text", "list", "equation"}
NOISE_TYPES = {"header", "footer", "page_number"}
HEADING_RE = re.compile(
    r"^\s*((\d+(\.\d+)*\.?\s+)?"
    r"(abstract|introduction|materials?|methods?|results?|discussion|conclusions?|"
    r"references?|acknowledg(e)?ments?|supplementary|author contributions?|funding)"
    r"|[A-Z][A-Za-z0-9 ,:/&()\\-]{0,80})\s*$",
    re.IGNORECASE,
)
REFERENCE_RE = re.compile(r"^\s*(references?|bibliography|acknowledg(e)?ments?)\s*$", re.IGNORECASE)


@dataclass
class TextBlock:
    idx: int
    page_idx: int | None
    item_type: str
    text: str
    bbox: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_idx": self.idx,
            "page_idx": self.page_idx,
            "type": self.item_type,
            "text": self.text,
            "bbox": self.bbox,
        }


def flatten_text(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(flatten_text(item))
        return out
    if isinstance(value, dict):
        out: list[str] = []
        for item in value.values():
            out.extend(flatten_text(item))
        return out
    text = str(value).strip()
    return [text] if text else []


def text_from_keys(item: dict[str, Any], keys: Iterable[str], max_chars: int | None = None) -> str:
    parts: list[str] = []
    for key in keys:
        parts.extend(flatten_text(item.get(key)))
    text = clean_text(" ".join(parts))
    if max_chars and len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


def clean_text(text: str) -> str:
    text = text.replace("\u0000", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_noise_text(text: str) -> bool:
    if not text:
        return True
    low = text.lower().strip()
    if low in {"crossmark", "elsevier", "available online at www.sciencedirect.com"}:
        return True
    if low.startswith("journal of ") and len(text) < 140:
        return True
    if low.startswith("http://") or low.startswith("https://"):
        return True
    if REFERENCE_RE.match(text):
        return True
    return False


def block_text(item: dict[str, Any]) -> str:
    if "text" in item:
        return text_from_keys(item, ("text",))
    if "content" in item:
        return text_from_keys(item, ("content",))
    return text_from_keys(item, CONTENT_KEYS)


def load_content_items(paper_dir: Path) -> list[dict[str, Any]]:
    content_path = paper_dir / "mineru_result" / "normalized" / "content_list.json"
    data = json.loads(content_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"content_list is not a list: {content_path}")
    return [x if isinstance(x, dict) else {} for x in data]


def make_text_blocks(items: list[dict[str, Any]]) -> list[TextBlock]:
    blocks: list[TextBlock] = []
    for idx, item in enumerate(items):
        item_type = str(item.get("type", "")).lower()
        if item_type in NOISE_TYPES:
            continue
        if item_type not in BODY_TYPES:
            continue
        text = block_text(item)
        if is_noise_text(text):
            continue
        blocks.append(
            TextBlock(
                idx=idx,
                page_idx=item.get("page_idx"),
                item_type=item_type,
                text=text,
                bbox=item.get("bbox"),
            )
        )
    return blocks


def char_limited(blocks: list[TextBlock], max_chars: int) -> list[TextBlock]:
    out: list[TextBlock] = []
    used = 0
    for block in blocks:
        if used >= max_chars:
            break
        text_len = len(block.text)
        if used + text_len > max_chars and out:
            break
        out.append(block)
        used += text_len
    return out


def nearest_blocks(
    blocks: list[TextBlock],
    source_idx: int,
    before_n: int,
    after_n: int,
    before_chars: int,
    after_chars: int,
) -> tuple[list[TextBlock], list[TextBlock]]:
    before = [b for b in blocks if b.idx < source_idx]
    after = [b for b in blocks if b.idx > source_idx]
    before = before[-before_n:]
    after = after[:after_n]

    before_rev = list(reversed(before))
    before_limited = list(reversed(char_limited(before_rev, before_chars)))
    after_limited = char_limited(after, after_chars)
    return before_limited, after_limited


def same_page_blocks(blocks: list[TextBlock], source_idx: int, page_idx: int | None, max_chars: int) -> list[TextBlock]:
    if page_idx is None:
        return []
    page_blocks = [b for b in blocks if b.page_idx == page_idx and b.idx != source_idx]
    # Preserve reading order and cap.
    return char_limited(page_blocks, max_chars)


def looks_like_heading(text: str) -> bool:
    if len(text) > 120:
        return False
    if len(text.split()) > 12:
        return False
    return bool(HEADING_RE.match(text))


def section_blocks(blocks: list[TextBlock], source_idx: int, max_chars: int) -> tuple[str, list[TextBlock]]:
    prior_headings = [b for b in blocks if b.idx < source_idx and looks_like_heading(b.text)]
    current_heading = prior_headings[-1] if prior_headings else None
    next_heading = None
    for b in blocks:
        if b.idx > source_idx and looks_like_heading(b.text):
            next_heading = b
            break
    start = current_heading.idx if current_heading else max(0, source_idx - 20)
    end = next_heading.idx if next_heading else source_idx + 20
    section = [b for b in blocks if start <= b.idx <= end and b.idx != source_idx]
    heading = current_heading.text if current_heading else ""
    return heading, char_limited(section, max_chars)


def extract_front_matter(items: list[dict[str, Any]], blocks: list[TextBlock], max_abstract_chars: int) -> dict[str, Any]:
    title = ""
    abstract = ""
    keywords = ""

    # Title: first substantial text block on first page before Abstract, excluding article-type/author-like lines.
    for b in blocks[:30]:
        low = b.text.lower()
        if "abstract" == low:
            break
        if b.page_idx not in (0, None):
            break
        if low in {"research article", "article", "original article"}:
            continue
        if "@" in b.text or re.search(r"\d,\d|\$\\|\\\^", b.text):
            continue
        if len(b.text) >= 25:
            title = b.text
            break

    # Abstract: concatenate text after a block exactly named Abstract until Keywords or Introduction.
    abstract_parts: list[str] = []
    in_abstract = False
    for b in blocks[:80]:
        low = b.text.lower().strip()
        if low == "abstract":
            in_abstract = True
            continue
        if in_abstract and (low.startswith("keywords") or low.endswith("keywords") or "introduction" == low or low.startswith("1. introduction")):
            break
        if in_abstract:
            abstract_parts.append(b.text)
    abstract = clean_text(" ".join(abstract_parts))
    if len(abstract) > max_abstract_chars:
        abstract = abstract[: max_abstract_chars - 3].rstrip() + "..."

    for b in blocks[:100]:
        low = b.text.lower()
        if low.startswith("keywords"):
            keywords = b.text
            break

    return {"title": title, "abstract": abstract, "keywords": keywords}


def build_context_for_figure(
    paper_id: str,
    fig_id: str,
    fig_dir: Path,
    items: list[dict[str, Any]],
    blocks: list[TextBlock],
    front_matter: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], str]:
    meta_path = fig_dir / "source_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    source_idx = int(meta["source_idx"])
    if source_idx < 0 or source_idx >= len(items):
        raise IndexError(f"source_idx out of range: {source_idx}")
    fig_item = items[source_idx]
    page_idx = fig_item.get("page_idx")

    caption = text_from_keys(fig_item, CAPTION_KEYS, args.max_caption_chars)
    if not caption:
        caption = clean_text(str(meta.get("caption") or ""))
    figure_content = text_from_keys(fig_item, ("content", "table_body"), args.max_figure_content_chars)
    before, after = nearest_blocks(
        blocks,
        source_idx,
        args.before_blocks,
        args.after_blocks,
        args.before_chars,
        args.after_chars,
    )
    same_page = same_page_blocks(blocks, source_idx, page_idx, args.same_page_chars)
    section_heading, section = section_blocks(blocks, source_idx, args.section_chars)

    image_path = fig_dir / f"{fig_id}.png"
    context = {
        "paper_id": paper_id,
        "figure_id": fig_id,
        "image_file": str(image_path),
        "source_metadata_file": str(meta_path),
        "source_idx": source_idx,
        "page_idx": page_idx,
        "figure_type": fig_item.get("type") or meta.get("type"),
        "figure_sub_type": fig_item.get("sub_type") or meta.get("sub_type"),
        "caption": caption,
        "mineru_figure_content": figure_content,
        "front_matter": front_matter,
        "nearby_text_before": [b.to_dict() for b in before],
        "nearby_text_after": [b.to_dict() for b in after],
        "same_page_text": [b.to_dict() for b in same_page],
        "section_heading": section_heading,
        "section_text": [b.to_dict() for b in section],
        "vlm_input_policy": {
            "send_image_file_with_this_context": True,
            "preferred_order": [
                "image_file",
                "caption",
                "mineru_figure_content",
                "front_matter.title",
                "front_matter.abstract",
                "nearby_text_before",
                "nearby_text_after",
                "same_page_text",
                "section_text",
            ],
            "note": "Do not treat context text as visual evidence; use it to interpret the image.",
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    md = render_markdown(context)
    return context, md


def render_blocks(title: str, blocks: list[dict[str, Any]]) -> list[str]:
    lines = [f"## {title}", ""]
    if not blocks:
        lines.extend(["(empty)", ""])
        return lines
    for b in blocks:
        lines.append(f"- [{b.get('source_idx')}; page={b.get('page_idx')}; type={b.get('type')}] {b.get('text')}")
    lines.append("")
    return lines


def render_markdown(context: dict[str, Any]) -> str:
    fm = context.get("front_matter") or {}
    lines = [
        f"# {context['figure_id']} VLM input context",
        "",
        "## Image file",
        "",
        str(context["image_file"]),
        "",
        "## Basic metadata",
        "",
        f"- paper_id: {context.get('paper_id')}",
        f"- figure_id: {context.get('figure_id')}",
        f"- source_idx: {context.get('source_idx')}",
        f"- page_idx: {context.get('page_idx')}",
        f"- figure_type: {context.get('figure_type')}",
        f"- figure_sub_type: {context.get('figure_sub_type')}",
        "",
        "## Caption",
        "",
        context.get("caption") or "(empty)",
        "",
        "## MinerU figure/table content",
        "",
        context.get("mineru_figure_content") or "(empty)",
        "",
        "## Paper front matter",
        "",
        f"### Title\n\n{fm.get('title') or '(empty)'}",
        "",
        f"### Keywords\n\n{fm.get('keywords') or '(empty)'}",
        "",
        f"### Abstract\n\n{fm.get('abstract') or '(empty)'}",
        "",
    ]
    lines.extend(render_blocks("Nearby text before figure", context.get("nearby_text_before") or []))
    lines.extend(render_blocks("Nearby text after figure", context.get("nearby_text_after") or []))
    lines.extend(render_blocks("Same-page text", context.get("same_page_text") or []))
    lines.append("## Detected section")
    lines.append("")
    lines.append(context.get("section_heading") or "(not detected)")
    lines.append("")
    lines.extend(render_blocks("Section text excerpt", context.get("section_text") or []))
    return "\n".join(lines).rstrip() + "\n"


def write_context(fig_dir: Path, fig_id: str, context: dict[str, Any], md: str, args: argparse.Namespace) -> None:
    json_path = fig_dir / f"{fig_id}_vlm_input_context.json"
    md_path = fig_dir / f"{fig_id}_vlm_input_context.md"
    if not args.replace and (json_path.exists() or md_path.exists()):
        return
    if args.execute:
        json_path.write_text(json.dumps(context, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        md_path.write_text(md, encoding="utf-8")


def process_paper(paper_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    paper_id = paper_dir.name
    figure_dir = paper_dir / args.content_name / args.figure_name
    manifest_path = figure_dir / "manifest.jsonl"
    summary: dict[str, Any] = {
        "paper_id": paper_id,
        "status": "started",
        "figures": 0,
        "written": 0,
        "errors": 0,
        "dry_run": not args.execute,
    }
    if not manifest_path.exists():
        summary["status"] = "missing_content_figure_manifest"
        return summary
    try:
        items = load_content_items(paper_dir)
        blocks = make_text_blocks(items)
        front_matter = extract_front_matter(items, blocks, args.max_abstract_chars)
        fig_dirs = sorted([p for p in figure_dir.iterdir() if p.is_dir()])
        if args.max_figures_per_paper:
            fig_dirs = fig_dirs[: args.max_figures_per_paper]
        summary["figures"] = len(fig_dirs)
        problems: list[dict[str, Any]] = []
        for fig_dir in fig_dirs:
            fig_id = fig_dir.name
            try:
                context, md = build_context_for_figure(paper_id, fig_id, fig_dir, items, blocks, front_matter, args)
                write_context(fig_dir, fig_id, context, md, args)
                summary["written"] += 1
            except Exception as exc:
                summary["errors"] += 1
                problems.append({"figure_id": fig_id, "error": str(exc)})
        if args.execute:
            (figure_dir / "vlm_context_problems.jsonl").write_text(
                "".join(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in problems),
                encoding="utf-8",
            )
        summary["status"] = "done" if not problems else "done_with_problems"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        summary["errors"] = 1
    summary["elapsed_sec"] = round(time.time() - started, 3)
    return summary


def candidate_paper_dirs(args: argparse.Namespace) -> list[Path]:
    papers_dir = args.papers_dir or (args.database_root / "papers")
    if args.paper_id:
        return [papers_dir / pid for pid in args.paper_id]
    dirs: list[Path] = []
    for p in sorted(papers_dir.iterdir()):
        if not p.is_dir():
            continue
        if (p / args.content_name / args.figure_name / "manifest.jsonl").exists():
            dirs.append(p)
            if args.limit and len(dirs) >= args.limit:
                break
    return dirs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, required=True)
    parser.add_argument("--papers-dir", type=Path, default=None)
    parser.add_argument("--content-name", default="content")
    parser.add_argument("--figure-name", default="figure")
    parser.add_argument("--paper-id", action="append")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--max-figures-per-paper", type=int, default=0)

    parser.add_argument("--before-blocks", type=int, default=10)
    parser.add_argument("--after-blocks", type=int, default=10)
    parser.add_argument("--before-chars", type=int, default=5000)
    parser.add_argument("--after-chars", type=int, default=5000)
    parser.add_argument("--same-page-chars", type=int, default=5000)
    parser.add_argument("--section-chars", type=int, default=8000)
    parser.add_argument("--max-caption-chars", type=int, default=4000)
    parser.add_argument("--max-figure-content-chars", type=int, default=12000)
    parser.add_argument("--max-abstract-chars", type=int, default=3000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.database_root = args.database_root.resolve()
    if args.papers_dir:
        args.papers_dir = args.papers_dir.resolve()
    papers = candidate_paper_dirs(args)
    totals = {
        "papers_selected": len(papers),
        "papers_processed": 0,
        "done": 0,
        "skipped": 0,
        "failed": 0,
        "figures": 0,
        "written": 0,
        "errors": 0,
        "dry_run": not args.execute,
    }
    status_counts: dict[str, int] = {}
    workers = max(1, args.workers)
    if workers == 1:
        iterator = (process_paper(p, args) for p in papers)
    else:
        executor = ThreadPoolExecutor(max_workers=workers)
        futures = [executor.submit(process_paper, p, args) for p in papers]
        iterator = (f.result() for f in as_completed(futures))
    try:
        for i, summary in enumerate(iterator, start=1):
            status = str(summary.get("status", "unknown"))
            status_counts[status] = status_counts.get(status, 0) + 1
            totals["papers_processed"] += 1
            totals["figures"] += int(summary.get("figures") or 0)
            totals["written"] += int(summary.get("written") or 0)
            totals["errors"] += int(summary.get("errors") or 0)
            if status in {"done", "done_with_problems"}:
                totals["done"] += 1
            elif "missing" in status or "skipped" in status:
                totals["skipped"] += 1
            else:
                totals["failed"] += 1
            if i % 100 == 0 or i == len(papers):
                snapshot = dict(totals)
                snapshot["status_counts"] = status_counts
                print(json.dumps(snapshot, ensure_ascii=False), flush=True)
    finally:
        if workers != 1:
            executor.shutdown(wait=True, cancel_futures=False)
    totals["status_counts"] = status_counts
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    return 0 if totals["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
