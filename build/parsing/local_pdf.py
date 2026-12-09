"""Parse cataloged PDFs with a locally installed MinerU and local model weights."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ARTIFACTS = {
    "full.md": ("full.md", "*.md"),
    "content_list.json": ("content_list.json", "*_content_list.json"),
    "content_list_v2.json": ("content_list_v2.json", "*_content_list_v2.json"),
    "middle.json": ("middle.json", "*_middle.json", "layout.json"),
    "model.json": ("model.json", "*_model.json"),
}


def normalize_local(raw, normalized):
    normalized.mkdir()
    for name, patterns in ARTIFACTS.items():
        for pattern in patterns:
            matches = sorted(raw.rglob(pattern))
            if matches:
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous {pattern} in {raw}")
                shutil.copyfile(matches[0], normalized / name)
                break
    markdown = normalized / "full.md"
    if not markdown.is_file() or not markdown.stat().st_size:
        raise ValueError("MinerU did not produce Markdown")
    if not any((normalized / p).is_file() for p in ("content_list.json", "content_list_v2.json")):
        raise ValueError("MinerU did not produce a content list for figure processing")
    images = [p for p in raw.rglob("images") if p.is_dir()]
    if len(images) > 1:
        raise ValueError("Ambiguous MinerU image directories")
    if images:
        shutil.copytree(images[0], normalized / "images")


def parse_one(row, database, model_dir, executable):
    paper_id = row["paper_id"]
    if not re.fullmatch(r"A\d{12}", paper_id):
        raise ValueError(f"Invalid paper ID: {paper_id}")
    pdf = (database / row["original_pdf"]).resolve(strict=True)
    folder = database / "papers" / paper_id
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "mineru_result"
    with pdf.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if target.exists():
        marker = target / "_SUCCESS.json"
        if (marker.is_file() and json.loads(marker.read_text(encoding="utf-8")).get("source_sha256") == digest
                and (target / "normalized/full.md").is_file()):
            return
        raise ValueError(f"Existing parser output requires review: {target}")
    with tempfile.TemporaryDirectory(dir=folder, prefix=".parse-") as name:
        temp = Path(name)
        config = temp / "mineru.json"
        config.write_text(json.dumps({"models-dir": {"vlm": str(model_dir)}}), encoding="utf-8")
        stage = temp / "result"
        raw = stage / "raw" / "extracted"
        raw.mkdir(parents=True)
        env = dict(os.environ, MINERU_MODEL_SOURCE="local", MINERU_TOOLS_CONFIG_JSON=str(config),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        subprocess.run([executable, "-p", str(pdf), "-o", str(raw), "-b", "vlm-engine"],
                       check=True, env=env)
        normalize_local(raw, stage / "normalized")
        (stage / "_SUCCESS.json").write_text(json.dumps(
            {"paper_id": paper_id, "source_sha256": digest, "provider": "local"}
        ) + "\n", encoding="utf-8")
        stage.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-root", type=Path, default=Path("paper_database"))
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("MAIZE_MINERU_MODEL_DIR") or None)
    parser.add_argument("--paper-id", action="append")
    args = parser.parse_args()
    if args.model_dir is None or not args.model_dir.is_dir():
        parser.error("Supply an existing local MinerU VLM model directory with --model-dir or MAIZE_MINERU_MODEL_DIR")
    executable = shutil.which("mineru")
    if not executable:
        parser.error("The local mineru executable is required")
    db = args.database_root.resolve()
    with (db / "database_catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = set(args.paper_id or [])
    if selected - {row["paper_id"] for row in rows}:
        parser.error("Unknown paper ID")
    for row in rows:
        if not selected or row["paper_id"] in selected:
            parse_one(row, db, args.model_dir.resolve(), executable)


if __name__ == "__main__":
    main()

