# MaizeReasoner

[English](README.md) | **简体中文**

MaizeReasoner 使用本地论文和分子数据库文件构建玉米知识图谱。构建完成后，可以检索图谱、基于文献证据提问，也可以选择使用 Lean 检验结构化推导。

## 示例知识图谱快照

MaizeReasoner 知识图谱的引用版包含 SQLite 数据库、14,822 篇玉米研究论文的书目，以及按图谱标识查询来源论文的 Python 工具。例如，关系 `L00000001` 可追溯到 2021 年发表于 *BMC Plant Biology* 的 ZmCCT 研究（DOI `10.1186/s12870-021-03231-y`）。请登录 [Hugging Face 数据集页面](https://huggingface.co/datasets/ALK-CGR/MaizeReasoner-KG) 并提交访问申请。作者逐一审核；获批后可在数据集的文件页面下载 `graph.zip`。

`build/` 目录中原创构图代码的软件许可证不适用于该快照。来源材料适用各自的使用条款。压缩包内的书目提供原文链接，[分子数据库清单](knowledge_graph/SOURCES.md)列出分子参考数据的来源。

获得 `graph.zip` 后，可以运行以下命令查询示例。

```sh
python -m zipfile -e graph.zip maizereasoner-example
python maizereasoner-example/MaizeReasoner_KG_References/resolve_reference.py L00000001
```

压缩包 SHA-256 为 `216636f1dd7a66c34bba5b7f9b54ee45305def588057044a008ff83e243a1734`。

如需在本地构建文献图谱和分子参考层，请先[准备论文](#准备本地论文)和[分子参考文件](#准备本地分子参考文件)，并按各来源的使用条款使用已获授权的资料。

## 构建知识图谱

`build/` 目录中的原创构图代码采用 [PolyForm Noncommercial License 1.0.0](build/LICENSE)，供非商业使用。此许可仅适用于该目录中的原创代码。

使用 Python 3.12，并在代码仓库之外建立一个可写的数据工作目录。按所选阶段设置模型服务凭据。运行嵌入计算时，安装支持 CUDA 的 PyTorch 和 Transformers，将 `MAIZE_ENTITY_EMBEDDING_MODEL` 指向本地 Qwen3-Embedding-0.6B 目录。检索参考文献候选项时，通过 `--model` 指定模型目录。请从可信来源安装模型代码。[环境变量配置](.env.example)

```sh
python -m pip install -r requirements.txt
export MAIZE_ROOT="$HOME/maizereasoner-data"
python build/run.py --list
python build/run.py identity --list
```

如需使用自定义的 DeepSeek 兼容服务，将 `DEEPSEEK_BASE_URL` 设为接口根地址，并保留所需的路径前缀。关系抽取用尽重试次数后返回非零退出码。恢复服务后重新执行原命令，即可重试失败项，以及旧版中无法确认成功的空结果。成功抽取且确认关系数为零的结果可继续复用。

### 本地输入文件示例

仓库中的示例目录与 `MAIZE_ROOT` 指定的数据工作目录结构一致，其中每个文件都是 **零字节占位文件**。请将有权用于相应处理的真实文件放在自己的数据工作目录中。例如，`examples/inputs/pdfs/example.pdf.example` 对应实际文件 `$MAIZE_ROOT/inputs/pdfs/example.pdf`。实际文件名应去掉末尾的 `.example`，扩展名为 `.gz` 的文件须使用 gzip 压缩。[示例目录](examples/)

| 任务 | 需准备的文件 |
| --- | --- |
| 登记并解析论文 | 一份书目 CSV，以及各行指向的 PDF。 |
| 从本地 Elsevier XML 提取图片（可选） | 每篇选中论文的全文 XML 和对应的本地图片。 |
| 识别基因和蛋白质实体 | 下文列出的 8 个分子参考文件。 |
| 构建分子文库 | 上述 8 个文件，以及文库所需的另外 3 个文件。 |
| 为已有文库补充肽序列（可选） | 与数据库发布版本对应的文件，见[可选的肽序列输入](#可选的肽序列输入)。 |

### 准备本地论文

自行准备 PDF 和书目信息。`catalog` 默认读取数据工作目录中的 `inputs/papers.csv`。CSV 使用 UTF-8 编码，必填列为 `title` 和 `pdf_path`。如需移动文件后仍能识别同一篇论文，可填写 `record_key` 或 `doi`。填写 `publication_date` 可按年份生成标识符。期刊、作者等附加信息也会保留。原始 PDF 保存在原位置。

每行登记一篇论文，标题不能为空，每行须指向不同的本地 PDF。路径可以是绝对路径，也可以相对于 CSV 所在目录。`catalog` 会检查文件前 1,024 字节中是否有 `%PDF-` 标记，并拒绝网址。例如，若 CSV 位于 `$MAIZE_ROOT/inputs/papers.csv`，可按以下格式填写。

```csv
title,pdf_path,record_key
Example article,pdfs/example.pdf,local-001
```

```sh
python build/run.py catalog
python build/run.py parse --model-dir /absolute/path/to/local/mineru-vlm
```

解析器调用已安装的 MinerU、本地视觉语言模型权重及 `vlm-engine` 后端。结果写入 `paper_database/papers/<paper_id>/mineru_result/`。已有解析结果时，可从 `normalize` 继续。筛选自行导出的书目时，`journals`、`screen`、`screen-closed` 和 `admit` 读取本地文件。可选的 `review` 阶段会将难以判定的记录发送给配置的模型。

运行使用模型的抽取或判定阶段时，相关段落、图片或候选项会发送给推理服务。参考文献候选检索则在本地语料库中比对记录。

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

### 从本地 XML 提取图片（可选）

`xml-figures` 读取 Elsevier 全文 XML 和本地图片。上面的 PDF 登记流程要求每行提供一份 PDF。XML 图片提取可以单独运行。

使用目录中已登记的论文 ID，在 `paper_database/papers/<paper_id>/elsevier_fulltext_assets/` 下放入 `<paper_id>_elsevier_fulltext.xml` 和 `figures_standard/<paper_id>_<ref>_standard.png`。图片也可使用 JPEG 等 Pillow 支持的格式。XML 须符合语法要求，包含 `figure` 元素、图注文字及图像 `link` 元素。`href` 的末段须对应图片引用标识，如 `gr1`。请将示例文件名和目录名中的论文 ID 一并换成自己的 ID。[XML 示例](examples/paper_database/papers/A202000000001/elsevier_fulltext_assets/)

命令默认从 `paper_database/admitted_articles.csv` 中选取同时满足 `effective_content_source=XML` 和 `is_xml_only=true` 的记录。若要单独预览某篇已登记论文的本地 XML 图片，可使用以下命令跳过这两项筛选。将示例 ID 换成实际 ID，加上 `--execute` 即可写出图片。

```sh
python build/run.py xml-figures --database-root paper_database --paper-id A202000000001 --no-xml-only-from-catalog
```

### 准备本地分子参考文件

将下列文件放入 `$MAIZE_ROOT/inputs/molecular/sources/`，或通过 `MAIZE_RAW_DIR` 指定所在目录。同一数据库的文件应来自同一版本或快照。UTF-8 源文件应保留数据库原始表头和标识符。[分子参考文件占位目录](examples/inputs/molecular/sources/)

| 文件名 | 输入格式 |
| --- | --- |
| `ncbi_Zea_mays.gene_info.gz` | NCBI Gene 的 `gene_info` 制表符分隔文件，保留原始表头，包括 `GeneID` 和 `Symbol`。 |
| `maizegdb_Zm00001eb.1.fulldata.txt.gz` | MaizeGDB 完整数据表，按制表符分隔，保留原始列顺序，至少 14 个字段。 |
| `maizegdb_Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.genemodel_locus.txt.gz` | MaizeGDB 基因模型与基因座对应表，按制表符分隔，包含 `gene_name` 和 `locus_name`。 |
| `maizegdb_Zm-B73-REFERENCE-NAM.UniProt.proteins.tab.gz` | MaizeGDB 蛋白质映射表，按制表符分隔，包含 `#Entry` 和原始基因名称列。 |
| `ensembl_plants_zea_mays.gff3.gz` | 九列 GFF3。程序读取基因、mRNA 和转录本记录及其原始属性。 |
| `grassius_maize_v5_gene_list.csv` | GRASSIUS 玉米 v5 八列 CSV。保留原始表头和列顺序，包括 `gene ID`、`protein name` 和 `family`。 |
| `planttfdb_Zma_TF_list.txt.gz` | 制表符分隔的转录因子清单，包含 `TF_ID`、`Gene_ID` 和 `Family`。 |
| `uniprot_zea_mays_uniprotkb.tsv` | 未压缩的 UniProtKB TSV，保留原始表头，包括 `Entry`、`Protein names` 和 `Gene Names`。 |

`libraries` 阶段还会从同一目录读取以下 3 个文件。

| 文件名 | 输入格式 |
| --- | --- |
| `grassius_maize_v5_sequences.csv` | GRASSIUS CSV，包含 `transcript ID` 和 `sequence`。 |
| `grassius_maize_v5_sequences.fasta` | 纯文本 FASTA。每条记录以 `>` 标识行开头，后接序列。 |
| `planttfdb_Zma_pep.fas.gz` | gzip 压缩的肽序列 FASTA，使用 PlantTFDB 标识符。 |

### 识别并归并实体

`python build/run.py identity` 按下表顺序运行。更换语料库、模型或数据库版本时，请使用新的工作目录。使用相同输入继续构建时，可通过 `--start STAGE --through STAGE` 指定起止阶段。分类时，程序先把基因和蛋白质以外的实体提及聚成 16 个初始簇，再合并为 6 类。语料规模须足以形成这 16 个簇。

| 阶段 | 处理及输出 |
| --- | --- |
| `reference-identities` | 解析 NCBI Gene、MaizeGDB、Ensembl Plants、UniProt、GRASSIUS 和 PlantTFDB 的原始记录，生成基因和蛋白质实体、名称索引及基因与蛋白质的对应关系。 |
| `paper-inputs` 至 `embedding-index` | 在每篇论文内归集实体提及及其证据引用。经过审查、补齐遗漏及转换后，将段落中每次提及映射到相应的篇内实体。 |
| `embeddings` 至 `temporary-clusters` | 利用嵌入向量和语义类别合并名称及别名，构建跨论文的候选实体簇。 |
| `cluster-inputs` 至 `source-identities` | 模型审查候选簇。根据审查结果归并或分开成员，保留未聚类的单个实体，形成来源实体（RE），并记录每次提及的归属。 |
| `library-candidates` 至 `library-identities` | 分别审查精确匹配和推断得到的数据库候选项。精确对应同一文库实体的记录可合并为分子实体（ME）。 |
| `content-types` | 写出直接保留的实体、由混合类型拆分出的实体及分子映射，供最终入图使用。 |

若某个簇超过单次模型请求限制，可在分片日志中找到簇 ID。先运行 `refine-cluster prepare-round --cluster-id ID --round N`，使用 `review-shards --work-dir DIR --resume` 审查该轮分片，再运行 `refine-cluster apply-round --cluster-id ID --round N`。本轮目录为 `paper_database/entities/_work/ds_cluster_merge_large_iterative/ID/round_NN`。后续轮次可复用上一轮的 Q95 簇。如需进一步判定簇间连接，使用相同的簇 ID 和轮次运行 `review-bridges prepare`，审查生成的目录，再运行 `review-bridges apply`。最后通过 `identity --start source-identities --completed-round ID=round_NN` 或 `ID=bridge_round_NN` 选用已完成的结果，程序将读取工作目录中保存的模型判定。

### 生成并检索图谱

先按以下顺序解析论文间的引用关系，再写出论文及其他图谱记录。每一阶段读取上一阶段的输出。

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

`entities` 读取生成的 RE、ME 和实体拆分表。`libraries` 读取基因表、蛋白质表及其匹配依据。图谱记录写入 `$MAIZE_ROOT/KG`。要添加相似性邻域，依次运行 `similarity all`、`similarity-records` 和 `attach-similarity`。

### 可选的肽序列输入

以下路径均相对于 `$MAIZE_ROOT/KG/Library/Source/`。这些步骤用于给已有的分子文库补充序列。[文件名示例](examples/KG/Library/Source/)

| 阶段 | 目录 | 文件及格式 |
| --- | --- | --- |
| `transcript-proteins --apply` | `Ensembl_Plants/release-63/` | `Zea_mays.Zm-B73-REFERENCE-NAM-5.0.pep.all.fa.gz`，即 Ensembl Plants 第 63 版中该组装对应的肽序列 FASTA。程序用记录的校验和核对压缩文件。 |
| `protein-sequences --apply` | `UniProt/release-<release>/` | 提供带有 UniProt FASTA 标识行的 `Zea_mays_4577_uniprotkb_active.fasta.gz`，以及 `uniparc_mapping.json.gz` 或未压缩的 `uniparc_mapping.json`。JSON 对象须有 `results` 数组，每项包含 `from`（来源登录号）、`to.uniParcId` 和 `to.sequence.value`。 |
| `protein-sequences --apply` | `MaizeGDB/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1/` | 准备示例目录列出的全部 7 个文件，包括该版本的 README 和 MD5 清单。请保留原始压缩文件，以便按字节核对校验和。[MaizeGDB 示例目录](examples/KG/Library/Source/MaizeGDB/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1/) |

UniProt 示例使用默认版本标记 `2026_03`。若本地版本标记不同，请设置 `MAIZE_UNIPROT_RELEASE`。

可在 `$MAIZE_ROOT/search.sqlite` 中检索已编入索引的标签。

```sql
SELECT id, label FROM search WHERE search MATCH 'root' LIMIT 10;
```

## 自然语言问答

将 `MAIZE_ROOT` 设为数据工作目录。图谱的论文层准备好后，建立一次本地段落索引，后续提问可直接复用。该索引在数据工作目录内保存论文原文。论文有改动时，使用新的 `--index` 路径重建索引。如果已有包含完整 `sentences` 和 `sentence_fts` 表的图谱索引 `catalog.sqlite`，可通过 `--index` 直接指定。前文的 `search.sqlite` 用于检索图谱标签。

```sh
python ask.py --build-index
export MAIZE_QA_BASE_URL="http://localhost:8000/v1"
export MAIZE_QA_MODEL="your-served-model-id"
python ask.py --question "Under which conditions does the reported effect occur?" --terms "your gene identifier and trait"
```

将示例 URL 和模型 ID 换成实际运行的、兼容 OpenAI Chat Completions 接口的服务地址和模型标识。需要身份验证时设置 `MAIZE_QA_API_KEY`。问题、选中的原文段落和关联的 Point（研究要点）摘要会发送给该服务，请选用有权处理这些资料的服务端点。使用 `--question-file question.txt` 可从 UTF-8 文件读取问题。中文问题会由已配置的模型自动转成英文检索词，再检索本地英文文献。回答语言以原问题为准。返回 JSON 中的 `retrieval_terms` 列出实际检索词。如手动指定 `--terms`，程序直接使用指定词并跳过翻译。

检索到证据后，默认调用模型一次生成草稿。展示前先检查明显的方向颠倒，再单独调用模型，将每条陈述与它自己引用的段落逐条核对。拒绝时返回 `status="rejected"`、空陈述列表和退出码 2。审查服务不可用或结果格式错误时，程序报错，不输出草稿。程序按词项匹配程度和标识符变体检索原文，再回到本地图谱逐条核对命中段落。默认最多选取 8 条直接命中的段落和 4 条相邻段落。若本地 Point 记录引用了这些段落，还可提供最多 4 条 Point 摘要，说明相关关系及其方向。模型须引用论文原文。通过 `--limit N` 可将直接命中段落数设为 1 至 20。每条回答陈述均附原文引句和内容 ID，可在 `sources` 中查到论文元数据及段落哈希。检索无结果或没有可由证据支持的陈述时，返回 `insufficient_evidence`。来源 ID 无效或引文与原文不符时，程序会报错。

### 多跳图谱推理（可选）

首次使用时，从本地 KG 实体和关系目录建立路径索引。程序将实体名称、别名、关系方向及其原始记录位置写入 KG 目录旁的 `paths.sqlite`。更新 KG 后，使用新的 `--path-index` 路径重建。提问时仍需上文的段落索引。

```sh
python ask.py --build-path-index
python ask.py --question-file question.txt --multihop --max-hops 3
```

默认问答沿用段落检索。加上 `--multihop` 后，程序沿图谱关系的原始方向查找不重复经过同一实体的路径。默认两跳，`--max-hops` 可设为 2、3 或 4。程序从检索词中选取能唯一匹配实体名称、别名或 ID 的起点。也可用 `--from-entity ID` 指定起点，用 `--to-entity ID` 指定终点。遇到重名，请使用图谱中的实体 ID。

检索优先考虑较短路径，最多返回四条候选。每个节点考察的邻居数、展开的路径前缀数和候选数均有限，因此空结果仅表示本次检索未找到有证据的路径。每一跳保留关系方向、条件、Point ID 和论文原文。模型提出的推断须逐跳引用证据，再由单独一次模型审查核对每一跳的依据、实验条件能否衔接，以及结论是否保留必要限定。路径连通和边的正负标签本身不足以确立生物学效应。`path_search` 列出候选，获接受的陈述通过 `path_id` 指向所用路径。没有证据充分的路径时，返回空陈述列表。每条关系保留所有能回查到原文的关系条目和段落 ID，按 Point、论文和实验条件分组。重复出现的段落在 `path_sources` 中只存一次。生成回答和审查回答时，模型都能看到所考察路径的各组证据。路径排序考虑证据最少的那一跳有多少篇不同论文支持。`cited_groups` 列出实际引句所属的证据组；同一段原文可以属于多个组。

同时加上 `--multihop --lean` 时，程序会从本地 KG 重新读取回答所用路径的证据。Lean 检验各跳方向、中间实体是否衔接、是否有环、起点与指定终点、跳数、与原始证据组及段落哈希的一致性，以及每一跳是否都有引文。联合证书还检验回答绑定和路径审查的接受记录，其范围标记为 `reviewed_answer_and_directed_path_binding`。这些观测能否支持生物学机制仍取决于原文解释。仅加 `--multihop` 也会执行相同的证据分组和模型审查，默认关闭 Lean。

### 用 Lean 检验回答（可选）

首次使用时，按指定版本编译 Lean 模块。随后在同一提问命令后加上 `--lean` 即可。该模式使用与默认模式相同的证据和回答形式，复用语义审查对各项陈述、来源支持、问题覆盖和数字准确性的判断。这些判断由模型给出。程序会再次核对原文段落的哈希，随后编译回答绑定证书，由 Lean 内核检验证书。

```sh
python lean/build.py
python ask.py --question-file question.txt --lean --output answer.json
```

程序将 JSON 打印到标准输出。使用 `--output` 还可保存为新的本地文件。启用 Lean 后，`lean.status` 返回 `passed`、`failed` 或 `error`，并附上可用的审查记录和证书。通过表示展示的陈述、引用来源和已接受的审查决定符合绑定规则。对生物学含义和证据充分性的判断仍取决于审查。检查失败或检查器不可用时，程序保留回答并返回退出码 2。启用 `--lean` 时，空回答的检查状态为 `no_claims`。语义审查拒绝的草稿会跳过 Lean（`not_run`）。默认关闭 Lean。默认问答使用有限范围的段落检索。

## 根据知识图谱检验推导

安装项目指定的 Lean 版本，首次使用时编译模块。要从已有图谱记录生成输入包，请选用一个新的输出文件名。[Lean 版本](lean/lean-toolchain)

```sh
python lean/build.py
python lean/project.py --kg-root "$MAIZE_ROOT/KG" --limit 1 --output PACKAGE.json
```

投影命令会输出输入包按规范化编码计算的哈希摘要。包中的事实记录所选图谱记录的存在。要检验含有生物学解释的主张，包中须包含规则要求的类型化主张、证据和审查记录。支持的主张字段和规则模板见[输入包定义](lean/grounding/domain.py)。

| 输入 | 必需内容 |
| --- | --- |
| `PACKAGE.json` | 格式为 `maizelean.package.v1`，包括包 ID、说明、来源、原子命题、事实和规则。每个来源须有图谱内的原始相对路径、来源类型和 SHA-256 摘要。关系索引条目还须提供字节偏移量和长度。 |
| `REQUEST.json` | 格式为 `maizelean.request.v1`，包含最终的 `package_sha256`、`goal` 中的目标原子命题 ID，以及 `allowed_assumptions` 中允许使用的假设 ID 列表。 |
| 可选的推导轨迹 | 以 JSON 数组按应用顺序列出规则 ID。未提供轨迹时，检查器会在给定的有限理论中搜索推导。 |

每个输入 JSON 文件应按 `(json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")` 写出。规范化摘要是对 `json.dumps(package, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")` 计算的 SHA-256。

将 `PACKAGE_SHA256` 设为从可信记录中取得的最终包摘要。对请求中使用的每个假设，加上 `--allow-assumption ID`。要检验给定的推导轨迹，加上 `--trace TRACE.json`。

```sh
python lean/check.py grounded PACKAGE.json REQUEST.json --kg-root "$MAIZE_ROOT/KG" --package-sha256 "$PACKAGE_SHA256"
```

检查器读取被引用的图谱记录，核对来源字节、记录归属、引句和审查摘要。Lean 检验输入之间的绑定关系，以及在声明的规则和假设下能否推出目标。成功时返回目标、推导轨迹、依赖项和证明摘要。可加上 `--certificate PATH` 保存证明。输出可能包含所提供来源的原文引句。

### 其他验证接口

| 输入 | 接口 | 检验内容 |
| --- | --- | --- |
| 有限 Horn 理论和有序推导轨迹 | `python lean/check.py THEORY.json REQUEST.json` | 检验给定事实和规则能否推出结论。参见[理论格式](schemas/theory.schema.json)和[请求格式](schemas/request.schema.json)。 |
| 已整理的机制路径 | [BridgeClosure](lean/BridgeClosure.lean) 中的 `MaizeBridge.Judgment` | 根据声明的事实、身份假设、路径衔接、适用范围和来源审查，判定路径并给出等级。 |
| 已整理的回答陈述和审查决定 | [AnswerBinding](lean/AnswerBinding.lean) 中的 `MaizeAnswer.wholeAnswerOK` | 检验声明的陈述、引用来源、审查决定和最终展示的陈述能否相互对应。内容判断和数字审查标记取自提供的审查记录。 |

比较指标的路径应将每个经过审查的适用范围写成 `Metric.scope axis members`。请使用同一个比较维度和不重复的成员 ID，提供所主张的 `metricRelation` 和非空的 `metricEvidenceBinding`。Lean 比较完整的有限集合。范围相同或实际观测范围更窄时可通过检查。实际观测范围更宽或两者不相交时，路径会被阻止。范围部分重叠、声明不一致或输入不完整时，返回错误。路径不涉及指标比较时，保留相关字段的默认值。

要检查引用这些模块的可信 Lean 证书，请先编译模块，再从仓库根目录运行以下命令。

```sh
LEAN_PATH="$PWD/lean/.lake/build/lib/lean" lean CERTIFICATE.lean
```
