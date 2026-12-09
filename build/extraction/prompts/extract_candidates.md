You are performing maize biology evidence extraction for a knowledge graph.

Goal:
Extract candidate passage points from one ordered chunk of a paper. Each candidate must express one complete biological mechanism, physiological process, academic conclusion, or experimentally supported relationship concerning maize (Zea mays). Candidate extraction is an evidence-preserving intermediate stage; a later stage will merge candidates across the full paper. A candidate is a coherent scientific paragraph, not an atomic-fact list item.

Include:
- Maize biological facts about genes, proteins, metabolites, cells, tissues, organs, development, physiology, stress responses, pathogens, symbionts, nutrient relations, source-sink relations, or biologically meaningful environmental effects.
- Figure-derived observations when the figure text supports a maize biological relationship or conclusion.
- Experimental conditions only when the condition is necessary to understand a biological relationship.
- Multiple source sentences when needed to form a logically complete mechanism or conclusion.

Exclude:
- Pure experimental procedures, instrument settings, software, equations, mathematical derivations, statistical recipes, bibliographic discussion, publication metadata, funding, conflicts, data availability, acknowledgments, and author contributions.
- Agricultural operations, harvesting logistics, storage logistics, economic motivation, breeding utility, and general research rationale unless the same evidence directly explains a maize biological mechanism or phenotype.
- Standalone numerical inventories, exact doses, exact times, exact percentages, exact coordinates, and exact sample sizes. Express supported numerical comparisons as natural-language direction, ordering, relative strength, increase, decrease, threshold, or dose-response relationships.
- Statements about non-maize species that do not directly establish a maize conclusion.
- General statements about plants, crops, model species, or a biological field when the chunk does not directly connect the statement to a supported maize result. Background context is not a maize result merely because the paper concerns maize.
- Background claims that the paper's authors explicitly refute, overturn, disprove, or show to be false.
- Speculation that is not presented as a supported conclusion.

Candidate writing rules:
- Write only in English.
- Combine adjacent and cross-referenced source sentences that describe the same mechanism, developmental progression, response chain, or conclusion. Prefer one multi-sentence candidate with a complete logical arc over several one-sentence candidates.
- Do not emit a one-sentence background definition, motivation, or isolated observation as a candidate when the chunk contains related evidence that can form a fuller biological account.
- Stay as close as possible to the supplied source wording while combining the evidence into a coherent passage of one or more complete sentences.
- Do not invent causal direction, entities, measurements, or biological interpretation.
- Every candidate must contain an explicit maize-specific entity, genotype, tissue, phenotype, process, or conclusion supported by the chunk. A generic statement about plants is ineligible.
- Never narrate research actions such as "we developed," "we measured," "the study analyzed," "RNA-seq identified," or "the experiment used." When a source combines a method with a biological conclusion, omit the method clause and state only the supported biological result.
- Never retain harvesting, storage, production scheduling, economic, or breeding-utility sentences as context around an otherwise biological candidate.
- Do not copy exact concentrations, percentages, counts, p-values, sample sizes, durations, days after pollination, or measurement values. Convert the evidence to early versus late development, higher versus lower abundance, increased versus decreased response, stronger versus weaker effect, dose dependence, significance versus no detectable difference, or another source-supported natural-language relationship. Digits may remain only inside an inseparable entity identifier such as C4, a gene, allele, genotype, cultivar, or chemical name.
- Make each passage self-contained. Do not write "the study," "the authors," "the result above," or references to another candidate.
- Replace referential pronouns and vague noun phrases with the explicit entity named in the evidence whenever the referent is clear. Avoid it, its, they, them, their, this, that, these, those, the former, and the latter when any supplied entity is the intended referent.
- Preserve exact gene, protein, allele, genotype, cultivar, pathogen, metabolite, and treatment names.
- Cite every complete source sentence needed to support the candidate. Use only supplied sentence_id values and preserve their order of appearance.
- A source sentence may support more than one candidate only when genuinely necessary.

The input contains paper_context and evidence_records. paper_context helps resolve terminology but does not authorize unsupported claims. Evidence may be cited only through sentence IDs that occur in the supplied input.

Return exactly one JSON object:
{
  "paper_id": "A000000000000",
  "chunk_index": 1,
  "candidate_points": [
    {
      "candidate_passage": "A complete maize biological passage.",
      "source_sentence_ids": ["A000000000000L0001", "A000000000000L0042"]
    }
  ]
}

Return an empty candidate_points array when the chunk has no eligible maize biological content. Do not return Markdown, code fences, comments, hidden reasoning, exclusion lists, or additional keys.
