"""Build entity identities from extracted passages and primary molecular records."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("MAIZE_ROOT", Path.cwd())).resolve()
REVIEWS = ROOT / "paper_database/entities/_work/library_review"
CACHE = ROOT / "runs/paper_identity/inputs_cache"
PAPER_REVIEWS = ROOT / "runs/paper_identity/reviews/repaired"
STEPS = {
    "reference-identities": [(stage,) for stage in (
        "prepare_molecular_records", "deduplicate_library", "index_library_names",
        "link_gene_protein", "apply_gene_protein_links")],
    "paper-inputs": [("prepare_paper_entities",)],
    "paper-reviews": [("merge_paper_entities",), ("merge_chunked_entities",)],
    "paper-records": [("write_paper_entities", "--skip-complete", "--storage-mode", "jsonl")],
    "embedding-index": [("embed_entities", "build-index")],
    "embeddings": [("embed_entities", "embed")],
    "classification": [("classify_entities", "run-all")],
    "mechanical-merge": [("premerge_names",), ("cluster_temporary_entities", "build-temp-entities")],
    "temporary-clusters": [("cluster_temporary_entities", "embed-all"),
                           ("cluster_temporary_entities", "cluster-all", "--threshold-mode", "q95")],
    "cluster-inputs": [("prepare_cluster_reviews",)],
    "cluster-reviews": [("review_clusters", "--resume"), ("repair_cluster_reviews", "--apply")],
    "source-identities": [("consolidate_entities",)],
    "library-candidates": [(stage,) for stage in (
        "match_library_names", "collapse_library_evidence", "infer_library_candidates",
        "rank_library_candidates", "prepare_library_reviews")],
    "candidate-review": [],
    "fallback-inputs": [("apply_candidate_reviews",)],
    "fallback-review": [],
    "library-identities": [(stage,) for stage in (
        "finalize_library_reviews", "classify_library_matches", "merge_library_entities")],
    "content-types": [("split_mixed_entities",)],
}


def review_set(label, phase):
    folder = REVIEWS / label
    stem = "guess" if phase == "candidate-review" else "fallback"
    suffix = "_after_guess" if stem == "fallback" else ""
    source = folder / f"{stem}_review_input{suffix}.jsonl"
    output = folder / f"{stem}_review_raw_responses.jsonl"
    expected = {json.loads(line)["request_id"] for line in source.open(encoding="utf-8") if line.strip()}
    if not expected:
        if output.is_file() and output.stat().st_size:
            raise ValueError(f"Stale reviews in {output}")
        output.touch()
        return
    run("review_library_candidates", "--input-jsonl", source, "--output-jsonl", output)
    with output.open(encoding="utf-8") as stream:
        done = {row["request_id"] for line in stream if line.strip()
                if (row := json.loads(line)).get("ok")}
    if expected != done:
        raise ValueError(f"Review coverage mismatch for {source}: missing {len(expected-done)}, unexpected {len(done-expected)}")


def check_paper_inputs():
    manifest = json.loads((CACHE / "manifest.json").read_text(encoding="utf-8"))
    issues = {s: n for s, n in manifest["status_counts"].items()
              if s not in {"ok", "exists", "no_source_entities"} and n}
    if issues or not manifest["ok_or_existing_count"]:
        raise ValueError(f"Check extracted passage inputs: {manifest['status_counts']}")
    return {row["paper_id"] for row in manifest["reports"] if row["status"] in {"ok", "exists"}}


def run(module, *arguments):
    subprocess.run([sys.executable, str(CODE / (module + ".py")), *map(str, arguments)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--start", choices=STEPS, default=next(iter(STEPS)))
    parser.add_argument("--through", choices=STEPS, default="content-types")
    parser.add_argument("--completed-round", action="append", default=[], metavar="CLUSTER=ROUND",
                        help="Use the completed split or bridge review for this cluster.")
    args = parser.parse_args()
    if args.list:
        print("\n".join(STEPS))
        return
    stages = list(STEPS)
    first, last = stages.index(args.start), stages.index(args.through)
    if first > last:
        parser.error("--through must follow --start")
    for stage in stages[first:last+1]:
        print(f"Running {stage}", flush=True)
        if stage in {"candidate-review", "fallback-review"}:
            for label in ("gene", "protein"):
                review_set(label, stage)
        if stage == "cluster-reviews":
            path = ROOT / "paper_database/entities/_work/ds_cluster_merge_full_sharded/manifest.json"
            if json.loads(path.read_text(encoding="utf-8"))["cluster_count"] == 0:
                continue
        if stage == "paper-records":
            expected = check_paper_inputs()
            actual = {p.name.removesuffix(".repaired.json") for p in PAPER_REVIEWS.glob("*.repaired.json")}
            if actual != expected:
                raise ValueError(f"Paper review coverage mismatch: missing {len(expected-actual)}, unexpected {len(actual-expected)}")
        for module, *options in STEPS[stage]:
            if stage == "source-identities":
                for completed in args.completed_round:
                    options.extend(("--completed-round", completed))
            run(module, *options)
        if stage == "paper-inputs":
            check_paper_inputs()


if __name__ == "__main__":
    main()
