"""List production stages or run one from a separate data workspace."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

BUILD = Path(__file__).resolve().parent
STAGES = {
    "journals": "literature/normalize_jcr.py",
    "screen": "literature/run_census.py",
    "screen-closed": "literature/run_closed_census.py",
    "review": "literature/deepseek_ambiguous_q1_review.py",
    "admit": "literature/admit.py",
    "catalog": "literature/catalog.py",
    "parse": "parsing/local_pdf.py",
    "normalize": "parsing/normalize_papers.py",
    "dispatch": "parsing/dispatch_cleaned_json_to_content.py",
    "xml-figures": "figures/materialize_xml_content_figures.py",
    "filter-figures": "figures/build_figurefiltered.py",
    "figure-records": "figures/materialize_content_figure.py",
    "figure-context": "figures/build_vlm_input_context.py",
    "figure-manifest": "figures/prepare_figure_manifest.py",
    "observe-figures": "figures/observe_figures.py",
    "prepare-points": "extraction/prepare_point_inputs.py",
    "extract-points": "extraction/extract_points.py",
    "extract-entities": "extraction/extract_entities.py",
    "extract-relations": "extraction/extract_relations.py",
    "reference-inventory": "references/inventory_references.py",
    "reference-candidates": "references/retrieve_reference_candidates.py",
    "reference-batches": "references/prepare_reference_batches.py",
    "resolve-references": "references/match_references.py",
    "consolidate-references": "references/merge_reference_matches.py",
    "filter-references": "references/filter_self_matches.py",
    "attach-references": "references/attach_reference_matches.py",
    "articles": "article/transfer_articles_to_kg_parallel.py",
    "points": "point/transfer_points_to_kg.py",
    "identity": "identity/pipeline.py",
    "refine-cluster": "identity/refine_large_clusters.py",
    "review-bridges": "identity/review_cluster_bridges.py",
    "review-shards": "identity/review_clusters.py",
    "entities": "entity/transfer_entities_to_kg.py",
    "attach-entities": "entity/backfill_point_article_entities.py",
    "libraries": "library/transfer_libraries_to_kg.py",
    "library-mappings": "library/fix_entity_library_mapping_ids.py",
    "transcripts": "enrichment/build_transcript_library.py",
    "transcript-proteins": "enrichment/map_transcript_proteins.py",
    "protein-sequences": "enrichment/attach_protein_sequences.py",
    "prepare-linkages": "linkage/build_kg_polarity_full_inputs.py",
    "polarity": "linkage/run_polarity_streaming_full.py",
    "linkages": "linkage/materialize_kg_linkage_from_polarity.py",
    "attach-linkages": "linkage/attach_linkages.py",
    "similarity": "similarity/compute.py",
    "similarity-records": "similarity/materialize.py",
    "attach-similarity": "similarity/attach.py",
    "index": "index.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--work", type=Path, default=os.environ.get("MAIZE_ROOT") or None)
    parser.add_argument("stage", choices=STAGES, nargs="?")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.list:
        for name, path in STAGES.items():
            print(f"{name:23} {path}")
        return 0
    if args.stage is None or args.work is None:
        parser.error("Select a stage and supply --work or MAIZE_ROOT.")
    if args.stage in {"attach-entities", "libraries", "library-mappings", "similarity-records", "attach-similarity"} and args.arguments:
        if args.arguments in (["--help"], ["-h"]):
            print(f"{args.stage} takes its inputs from the data workspace and environment.")
            return 0
        parser.error(f"{args.stage} takes no positional arguments or options.")
    work = args.work.expanduser().resolve()
    repo = BUILD.parent
    if work == repo or repo in work.parents or work in repo.parents:
        parser.error("Choose a separate data workspace outside the source tree.")
    work.mkdir(parents=True, exist_ok=True)
    return subprocess.call([sys.executable, str(BUILD / STAGES[args.stage]), *args.arguments],
                           cwd=work, env=dict(os.environ, MAIZE_ROOT=str(work), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"))


if __name__ == "__main__":
    sys.exit(main())
