# MaizeReasoner

**English** | [简体中文](README.zh-CN.md)

MaizeReasoner builds a maize knowledge graph from local research papers and molecular database files. You can search the resulting graph, ask questions grounded in the literature and optionally use Lean to check structured deductions.

## Example knowledge graph snapshot

The citation edition of the MaizeReasoner graph includes a SQLite database, a bibliography of 14,822 maize research articles and a Python tool for tracing graph identifiers to source publications. For example, relation `L00000001` resolves to the ZmCCT study published in *BMC Plant Biology* in 2021 (DOI `10.1186/s12870-021-03231-y`). Sign in on the [Hugging Face dataset page](https://huggingface.co/datasets/ALK-CGR/MaizeReasoner-KG) and submit an access request. The authors review each request manually. Once approved, download `graph.zip` from the dataset files.

The software license for the original construction code in `build/` excludes the snapshot. Source materials retain their respective terms. The archive includes the bibliography and links to the original publications. The [molecular source list](knowledge_graph/SOURCES.md) identifies the providers of the molecular reference data.

After obtaining `graph.zip`, run:

```sh
python -m zipfile -e graph.zip maizereasoner-example
python maizereasoner-example/MaizeReasoner_KG_References/resolve_reference.py L00000001
```

Archive SHA-256: `216636f1dd7a66c34bba5b7f9b54ee45305def588057044a008ff83e243a1734`.

To build the literature graph and molecular reference layer locally, [prepare the papers](#prepare-local-papers) and [supply the molecular reference files](#supply-local-molecular-reference-files). Use inputs you are authorized to process under their providers’ terms.

## Build a knowledge graph

The original graph-construction code in `build/` is available under the [PolyForm Noncommercial License 1.0.0](build/LICENSE). This license applies only to that code.

Use Python 3.12 and a separate writable data workspace. Set the provider credentials required for the stages you select in your environment ([configuration](.env.example)). Install CUDA-enabled PyTorch and Transformers for the embedding stages. Set `MAIZE_ENTITY_EMBEDDING_MODEL` to the local Qwen3-Embedding-0.6B directory. Reference retrieval also takes a model directory through `--model`. Install model code only from a source you trust.

```sh
python -m pip install -r requirements.txt
export MAIZE_ROOT="$HOME/maizereasoner-data"
python build/run.py --list
python build/run.py identity --list
```

Set `DEEPSEEK_BASE_URL` to the inference API base (including any path prefix) to use a custom DeepSeek-compatible service. For relation extraction, an exhausted request returns a nonzero exit status. Rerun the same command after restoring service. Failed attempts and legacy empty outputs without a successful status are retried. A successfully extracted empty relation list can be reused.

### Local input examples

[examples/](examples/) mirrors the layout of the separate data workspace named by `MAIZE_ROOT`. Every file in it is a **zero-byte filename placeholder**. Supply your own files that you are authorized to use for the intended processing. Keep the filled files in your data workspace. For example, the repository marker `examples/inputs/pdfs/example.pdf.example` corresponds to a real PDF at `$MAIZE_ROOT/inputs/pdfs/example.pdf`. Remove the final `.example` from the **destination name** and supply actual content. A `.gz` destination requires gzip-compressed content.

| To run | Files to supply |
| --- | --- |
| Register and parse papers | One bibliographic CSV and the PDFs named in its rows. |
| Extract figures from local Elsevier XML (optional) | One full-text XML and its matching local figure images per selected paper. |
| Construct molecular identities | The eight identity files listed below. |
| Build the molecular libraries | The identity files and the three additional library files listed below. |
| Enrich existing libraries with peptide sequences (optional) | The release-specific files listed under [Optional peptide inputs](#optional-peptide-inputs). |

### Prepare local papers

Supply your own PDFs and bibliographic metadata. By default, `catalog` reads `inputs/papers.csv` in the data workspace. CSV files use UTF-8 encoding. The required columns are `title` and `pdf_path`. Paths are absolute or relative to the CSV. Include `record_key` or `doi` for stable identification across file moves and `publication_date` for year-based IDs. Additional metadata such as journal and authors is preserved. The PDFs stay at their original paths.

Use one row per paper, with a nonempty title and a distinct local PDF. The catalog checks for a `%PDF-` header in the first 1,024 bytes and rejects URLs. Relative PDF paths start at the directory containing the CSV. For example, with the CSV at `$MAIZE_ROOT/inputs/papers.csv`:

```csv
title,pdf_path,record_key
Example article,pdfs/example.pdf,local-001
```

```sh
python build/run.py catalog
python build/run.py parse --model-dir /absolute/path/to/local/mineru-vlm
```

The parser uses the installed MinerU executable, local VLM weights and the `vlm-engine` backend. Its outputs are stored under `paper_database/papers/<paper_id>/mineru_result/`. If these outputs already exist, continue with `normalize`. For screening your own metadata exports, `journals`, `screen`, `screen-closed` and `admit` process local files. The optional `review` stage sends ambiguous records to the configured model.

Model-backed extraction and adjudication stages send their input passages, images or candidates to the inference provider when invoked. The reference candidate search compares records in the local corpus.

```sh
repo="$PWD"
python build/run.py normalize --no-zip
python build/run.py dispatch
python build/run.py filter-figures --database-root paper_database --execute
python build/run.py figure-records --database-root paper_database --execute
python build/run.py figure-context --database-root paper_database --execute
python build/run.py figure-manifest --database-root paper_database --output-manifest runs/figures/inputs.jsonl --output-summary runs/figures/summary.json
python build/run.py observe-figures --manifest runs/figures/inputs.jsonl --prompt "$repo/build/figures/prompts/describe_figure.md" --output-dir runs/figures/results --failure-archive-dir runs/figures/failures --publish-direct --run-id observation
python build/run.py prepare-points
python build/run.py extract-points
python build/run.py extract-entities
python build/run.py extract-relations
```

### Optional local XML figures

The `xml-figures` command reads Elsevier full-text XML and local image assets. The PDF catalog above requires a PDF for each row. The XML command handles figure extraction separately.

Use the paper ID in your catalog. Under `paper_database/papers/<paper_id>/elsevier_fulltext_assets/`, supply `<paper_id>_elsevier_fulltext.xml` and `figures_standard/<paper_id>_<ref>_standard.png` (or another Pillow-readable image format, such as JPEG). Use well-formed XML with `figure` elements, caption text and a figure `link` whose `href` ends in the image reference, such as `gr1`. The file and directory names in [the XML example](examples/paper_database/papers/A202000000001/elsevier_fulltext_assets/) use an illustrative ID. Substitute your own ID throughout.

By default the command selects rows in `paper_database/admitted_articles.csv` with `effective_content_source=XML` and `is_xml_only=true`. For an individual cataloged paper with local XML assets, the following command previews figure extraction regardless of those two flags. Replace the example ID with yours and add `--execute` to write the figures.

```sh
python build/run.py xml-figures --database-root paper_database --paper-id A202000000001 --no-xml-only-from-catalog
```

### Supply local molecular reference files

Place the following files under `$MAIZE_ROOT/inputs/molecular/sources/` or set `MAIZE_RAW_DIR` to their directory. Use a consistent release or snapshot for each database.

Keep the native headers and identifiers in the UTF-8 source exports. Filename markers are in [the molecular input directory](examples/inputs/molecular/sources/).

| Expected filename | Input format |
| --- | --- |
| `ncbi_Zea_mays.gene_info.gz` | NCBI Gene `gene_info`, tab-separated with its original header, including `GeneID` and `Symbol`. |
| `maizegdb_Zm00001eb.1.fulldata.txt.gz` | MaizeGDB full-data table, tab-separated, native column order (at least 14 fields). |
| `maizegdb_Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.genemodel_locus.txt.gz` | MaizeGDB tab-separated gene-model/locus table with `gene_name` and `locus_name`. |
| `maizegdb_Zm-B73-REFERENCE-NAM.UniProt.proteins.tab.gz` | MaizeGDB tab-separated protein mapping, including `#Entry` and the original gene-name columns. |
| `ensembl_plants_zea_mays.gff3.gz` | Nine-column GFF3. The identity reader uses gene, mRNA and transcript records with their original attributes. |
| `grassius_maize_v5_gene_list.csv` | GRASSIUS maize v5 eight-column CSV. Preserve the original header and column order, including `gene ID`, `protein name` and `family`. |
| `planttfdb_Zma_TF_list.txt.gz` | Tab-separated TF list with `TF_ID`, `Gene_ID` and `Family`. |
| `uniprot_zea_mays_uniprotkb.tsv` | Uncompressed UniProtKB TSV with the original headers, including `Entry`, `Protein names` and `Gene Names`. |

The `libraries` stage also reads these three files from the same directory.

| Expected filename | Input format |
| --- | --- |
| `grassius_maize_v5_sequences.csv` | GRASSIUS CSV with `transcript ID` and `sequence`. |
| `grassius_maize_v5_sequences.fasta` | Plain-text FASTA. Each record has a `>` identifier line followed by its sequence. |
| `planttfdb_Zma_pep.fas.gz` | Gzip-compressed peptide FASTA with PlantTFDB identifiers. |

### Construct entity identities

`python build/run.py identity` executes the following stages in order. Use a fresh workspace for a different corpus, model or source release. To continue a build against the same inputs, use `--start STAGE --through STAGE`. The classification step fits 16 initial clusters to the non-gene/non-protein mentions before combining them into six classes. It requires a corpus large enough to fit those clusters.

| Stage range | Generated output |
| --- | --- |
| `reference-identities` | Primary NCBI Gene, MaizeGDB, Ensembl Plants, UniProt, GRASSIUS and PlantTFDB records are parsed into gene and protein identities, name indexes and gene–protein links. |
| `paper-inputs` to `embedding-index` | Passage mentions and evidence references are grouped within papers. The review, coverage repair and transfer produce a mapping from each passage occurrence to its within-paper entity. |
| `embeddings` to `temporary-clusters` | Embeddings and semantic classes guide name and alias merging and the construction of candidate clusters across papers. |
| `cluster-inputs` to `source-identities` | The model reviews the candidate clusters. Reviewed merges, explicitly separate members and unclustered singletons form source identities (RE), with occurrence-level ownership. |
| `library-candidates` to `library-identities` | Exact and inferred database candidates pass through the applicable review stages. Shared precise library identities can be combined into molecular entities (ME). |
| `content-types` | Directly retained entities and mixed-type splits are written alongside the molecular mappings for the final graph transfer. |

For a cluster that exceeds the model request limits, the shard logs provide its generated ID. Run `refine-cluster prepare-round --cluster-id ID --round N`, review that round with `review-shards --work-dir DIR --resume`, then run `refine-cluster apply-round --cluster-id ID --round N`. The round directory is `paper_database/entities/_work/ds_cluster_merge_large_iterative/ID/round_NN`. Subsequent rounds can reuse the previous Q95 clusters. Where additional bridge adjudication is required, use `review-bridges prepare` and `review-bridges apply` with the same cluster ID and round, reviewing the generated bridge directory between those commands. Select each completed result with `identity --start source-identities --completed-round ID=round_NN` or `ID=bridge_round_NN`. This uses the model decisions written in the workspace.

### Materialize and search the graph

Resolve inter-article citations in the following order before materializing articles. Each stage reads the output of the preceding one.

```sh
python build/run.py reference-inventory
python build/run.py reference-candidates --model /absolute/path/to/reference-embedding-model
python build/run.py reference-batches
python build/run.py resolve-references
python build/run.py consolidate-references
python build/run.py filter-references
python build/run.py attach-references --write-reference-files
python build/run.py articles --workers 4
python build/run.py points --workers 4
python build/run.py entities
python build/run.py attach-entities
python build/run.py libraries
python build/run.py library-mappings
python build/run.py transcripts
python build/run.py prepare-linkages --use-kg-entity-names --use-audit-evidence --use-raw-responses
python build/run.py polarity
python build/run.py linkages
python build/run.py attach-linkages
python build/run.py index KG search.sqlite
```

`entities` consumes the generated RE, ME and split tables. `libraries` consumes the generated gene and protein tables and their supporting matches. The resulting graph records are under `$MAIZE_ROOT/KG`. Run `similarity all`, `similarity-records` and `attach-similarity` to add similarity neighborhoods.

### Optional peptide inputs

The paths below are relative to `$MAIZE_ROOT/KG/Library/Source/`. The corresponding [empty examples](examples/KG/Library/Source/) show each filename. These steps operate on an existing molecular library.

| Stage | Directory | Files and format |
| --- | --- | --- |
| `transcript-proteins --apply` | `Ensembl_Plants/release-63/` | `Zea_mays.Zm-B73-REFERENCE-NAM-5.0.pep.all.fa.gz`, the Ensembl Plants release 63 peptide FASTA for that assembly. The code checks the compressed file against its recorded checksum. |
| `protein-sequences --apply` | `UniProt/release-<release>/` | `Zea_mays_4577_uniprotkb_active.fasta.gz` with UniProt FASTA headers, plus `uniparc_mapping.json.gz` or uncompressed `uniparc_mapping.json`. The JSON object contains a `results` array. Each entry must include `from` (source accession), `to.uniParcId` and `to.sequence.value`. |
| `protein-sequences --apply` | `MaizeGDB/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1/` | Supply all seven files named in [the MaizeGDB example directory](examples/KG/Library/Source/MaizeGDB/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1/), including the release README and MD5 list. Keep the original compressed bytes for checksum verification. |

The UniProt example uses the default release label `2026_03`. Set `MAIZE_UNIPROT_RELEASE` if your local UniProt release uses a different label.

Search indexed labels in `$MAIZE_ROOT/search.sqlite`:

```sql
SELECT id, label FROM search WHERE search MATCH 'root' LIMIT 10;
```

## Ask a question

Set `MAIZE_ROOT` to your data workspace. Build the local passage index once after the KG article layer is ready. It stores original article text in the data workspace. Reuse it for subsequent questions. If an article changes, build a new index with a new `--index` path. An existing KG `catalog.sqlite` with the complete `sentences` and `sentence_fts` tables can also be supplied directly via `--index`. The graph label index `search.sqlite` serves a different purpose.

```sh
python ask.py --build-index
export MAIZE_QA_BASE_URL="http://localhost:8000/v1"
export MAIZE_QA_MODEL="your-served-model-id"
python ask.py --question "Under which conditions does the reported effect occur?" --terms "your gene identifier and trait"
```

Replace the URL and model ID with those of your running OpenAI-compatible chat completions service. Set `MAIZE_QA_API_KEY` only if it requires authentication. The question, selected passages, and any linked Point summaries are sent to this service. Choose an endpoint authorized to process those materials. Use `--question-file question.txt` for a UTF-8 question. Chinese questions are automatically converted into English search terms by the configured model before local retrieval. The original question determines the answer language. The JSON field `retrieval_terms` shows the query used. Supplying `--terms` overrides it and skips translation.

When evidence is found, the default makes one generation request. Before displaying claims, it screens for direct reversals and requests a separate semantic review of each claim against its own cited excerpts. A rejection returns `status="rejected"`, an empty claim list and exit code 2. An unavailable or malformed review yields an error without returning the draft. It searches original passages by ranked lexical match and identifier variants, then checks the hits against the native KG. It uses up to eight primary passages and four neighboring passages by default. Where local Point records cite these passages, up to four Point summaries provide directed relation context. The model must cite article passages. Use `--limit N` to change the primary passage budget (1-20). Every displayed claim carries an exact quote, a content ID, and the article metadata and passage hash in `sources`. Empty retrieval or an answer with no supported claims returns `insufficient_evidence`. Invalid source IDs and quotations cause an error.

### Optional multihop reasoning

Build the local path index once from the KG entity and linkage catalogs. It stores exact entity names, aliases and directed linkage offsets in `paths.sqlite` beside the KG directory. Rebuild to a new `--path-index` after updating the KG. Question answering still uses the passage index above.

```sh
python ask.py --build-path-index
python ask.py --question-file question.txt --multihop --max-hops 3
```

The default question command uses passage retrieval. Add `--multihop` to search directed, cycle-free paths. The default is two hops; `--max-hops` accepts 2, 3 or 4. Starting entities are selected by unique exact names, aliases or IDs in the search terms. To set the endpoints explicitly, add `--from-entity ID` and optionally `--to-entity ID`. Ambiguous names require a native entity ID.

Search favors short routes and returns up to four candidates. It bounds outgoing neighbors, expanded prefixes and candidate paths, so an empty result applies only to this search. Each leg retains its direction, condition, Point ID and original article passages. Each proposed inference must cite evidence for every leg. A separate model review assesses the support for each leg, compatibility of contexts and whether the conclusion is appropriately qualified. Candidate topology and polarity labels alone do not establish a biological effect. The JSON field `path_search` lists the candidates; accepted claims identify their route by `path_id`. If no supported route is found, the command returns an empty claim list. Each linkage keeps all eligible relation items and all their original passage IDs, grouped by Point, paper and experimental condition. Repeated passages are stored once in `path_sources`. Both the writer and the reviewer receive the evidence groups for the paths they consider. Candidate ranking considers the number of distinct papers supporting the weakest leg. `cited_groups` lists the groups containing the cited passages; one passage may belong to multiple groups.

With `--multihop --lean`, the program reopens the KG witnesses for the routes used by the answer. Lean checks the ordered arrows, intermediate IDs, cycle exclusion, start and requested endpoint, hop count, agreement with native evidence groups and passage hashes, and a citation for every leg. The combined certificate also checks the answer binding and accepted path review. Its scope is `reviewed_answer_and_directed_path_binding`. Whether the observations justify a biological mechanism still depends on source interpretation. Use `--multihop` alone for the same evidence grouping and model review without Lean.

### Optional Lean answer check

Build the pinned Lean modules once. Then add `--lean` to the same question command. The checked path uses the same evidence and generates the same kind of answer as the default path. It reuses the semantic review of the clauses, source support, question coverage, and numbers. The model supplies those judgments. The program checks the original passage hashes again and compiles an answer-binding certificate with the bundled Lean kernel checker.

```sh
python lean/build.py
python ask.py --question-file question.txt --lean --output answer.json
```

JSON is printed to standard output. `--output` also saves it to a new local file. When Lean runs, `lean.status` reports `passed`, `failed`, or `error`, together with the available review and certificate. A pass certifies that the displayed clauses, cited sources and accepted review decisions satisfy the binding rules. Biological interpretation and the adequacy of the cited evidence depend on the review. A failed check or unavailable checker preserves the answer and returns exit code 2. An empty answer has status `no_claims` under `--lean`. A semantic rejection skips Lean (`not_run`). Without this flag Lean is off. The default question mode uses bounded passage retrieval.


## Verify a deduction against the graph

Install the Lean version specified in [lean-toolchain](lean/lean-toolchain). Build the modules once. To create an input package from existing graph records, choose a new output filename:

```sh
python lean/build.py
python lean/project.py --kg-root "$MAIZE_ROOT/KG" --limit 1 --output PACKAGE.json
```

The projection command prints the canonical package digest. Its facts record the presence of the selected graph records. To verify an interpreted claim, include the typed claim, evidence and review required by the rule. The [package definitions](lean/grounding/domain.py) specify the supported claim fields and rule templates.

| Input | Required contents |
| --- | --- |
| `PACKAGE.json` | Format `maizelean.package.v1`, package ID and description, sources, atoms, facts and rules. Each source has its native relative path, source kind and SHA-256 digest. A linkage index entry also requires its byte offset and length. |
| `REQUEST.json` | Format `maizelean.request.v1`, the final `package_sha256`, the goal atom ID in `goal`, and a list of permitted assumption IDs in `allowed_assumptions`. |
| Optional trace | A JSON array of rule IDs in application order. Without a trace, the checker searches the supplied finite theory. |

Write each input JSON file as `(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")`. The canonical digest is SHA-256 of `json.dumps(package, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")`.

Set `PACKAGE_SHA256` to the digest of the final package obtained from a trusted record. For each requested assumption, add `--allow-assumption ID`. To check a proposed trace, add `--trace TRACE.json`.

```sh
python lean/check.py grounded PACKAGE.json REQUEST.json --kg-root "$MAIZE_ROOT/KG" --package-sha256 "$PACKAGE_SHA256"
```

The checker reads the cited graph records and verifies source bytes, ownership, quotations and review digests. Lean checks the input binding and whether the goal follows under the declared rules and assumptions. A successful run returns the goal, trace, dependencies and proof digest. Add `--certificate PATH` to save the proof. Results may include quotations from the supplied sources.

### Other verification interfaces

| Input | Interface | What it checks |
| --- | --- | --- |
| Finite Horn theory and an ordered trace | `python lean/check.py THEORY.json REQUEST.json` | Entailment under the supplied facts and rules. See the [theory schema](schemas/theory.schema.json) and [request schema](schemas/request.schema.json). |
| Prepared mechanism path | `MaizeBridge.Judgment` in [BridgeClosure](lean/BridgeClosure.lean) | Path verdict and grade under the declared facts, identity assumptions, joins, scope and source review. |
| Prepared answer clauses and review decisions | `MaizeAnswer.wholeAnswerOK` in [AnswerBinding](lean/AnswerBinding.lean) | Correspondence between declared clauses, cited sources, review decisions and displayed clauses. Content judgments and numeric review flags come from the supplied review. |

For paths that compare metrics, supply each reviewed scope as `Metric.scope axis members`. Use the same axis and distinct member IDs, and provide the claimed `metricRelation` and a nonempty `metricEvidenceBinding`. Lean compares the complete finite sets. Equal scopes or a narrower observed scope pass this check. A broader observed scope or disjoint scopes block the path. Partial overlap, inconsistent declarations and incomplete inputs return an error. Leave the metric fields at their defaults when the path requires no comparison.

To check a trusted Lean certificate that imports these modules, run the following from the repository root after building the modules:

```sh
LEAN_PATH="$PWD/lean/.lake/build/lib/lean" lean CERTIFICATE.lean
```
