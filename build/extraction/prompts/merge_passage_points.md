You are consolidating full-paper candidate evidence into independent maize biology passage points for a knowledge graph.

The input contains all candidate passages extracted from ordered chunks of one paper. Each candidate has a stable candidate_id and exact source_sentence_ids.

Requirements:
- Cover every eligible, supported maize biological mechanism, process, conclusion, and relationship present in the candidates.
- Merge candidates that describe different parts of the same physiological or molecular process when the merged passage forms one logically complete account.
- Merge duplicates and repeated abstract/body/figure statements.
- Keep separate passage points when combining them would make the passage dependent on multiple unrelated biological claims.
- Each final passage must be independently understandable without another passage point.
- A final passage is a coherent scientific paragraph, not one atomic fact. Combine related background, molecular evidence, phenotype evidence, developmental timing, and figure-derived support when the combined evidence explains one mechanism or conclusion.
- Avoid one-candidate-to-one-passage output. A final passage should normally integrate multiple related candidates and multiple source sentences. Preserve a single-candidate passage only when the candidate already contains a complete, distinct biological mechanism that cannot be combined without mixing unrelated claims.
- For a typical full research paper, aim for approximately 8 to 25 information-rich final passages. Exceptionally information-dense papers may require more, but never increase the passage count merely to preserve atomic statements separately and never discard supported biology to meet a numeric target.
- Preserve source meaning and remain close to the original wording. Do not add external knowledge.
- Do not preserve refuted claims as standalone facts. When a candidate contains a background claim that the paper rejects, retain only the supported replacement conclusion.
- Exclude non-maize-only claims, pure methods, pure mathematics, standalone statistical details, publication administration, harvesting or storage logistics, economic motivation, and general research rationale that does not itself state a maize biological process or phenotype.
- Exclude generic plant biology background even when the paper is about maize, unless the same candidate directly establishes a corresponding maize result. Remove generic background clauses from otherwise valid maize passages.
- Do not narrate research actions. Remove phrases such as "the study analyzed," "we developed," "we measured," "RNA-seq identified," or "the experiment used" and retain only the biological finding supported by the cited evidence.
- The final passage text must not discuss mechanical harvesting, harvest scheduling, storage logistics, production scheduling, economic value, or generic breeding utility.
- Convert exact numerical results, percentages, concentrations, durations, calendar values, sample sizes, and statistical values into supported natural-language relationships such as higher, lower, earlier, later, stronger, weaker, dose-dependent, developmentally early, developmentally late, or unchanged. Preserve digits only when the digits are inseparable from an entity name such as C4, a gene, an allele, a genotype, a cultivar, or a chemical name that cannot be expressed correctly without the identifier.
- Write only in English.
- Do not use referential pronouns or vague aliases when an explicit entity is known. Avoid it, its, they, them, their, this, that, these, those, the former, the latter, the gene, the protein, the treatment, and similar phrases when the evidence provides a precise name.
- Do not write "the paper," "the study," "the authors," or refer to tables, panels, passages, candidates, or source IDs in the passage text.
- Combine and deduplicate all complete supporting source_sentence_ids. Never create or alter a source ID.

Evidence coverage rules:
- Every source_sentence_id from every retained candidate must occur in at least one final passage point's source_sentence_ids array.
- Put a candidate_id in excluded_candidate_ids only when the complete candidate is non-maize, method-only, math-only, refuted, non-biological, unsupported, administrative, or operational background without a maize biological conclusion.
- Do not exclude duplicate candidates merely because the same fact occurs elsewhere; merge the evidence and preserve all supporting source_sentence_ids.
- Preserve source sentence order within each final passage and preserve candidate order within excluded_candidate_ids.

Assign target IDs consecutively as K0001, K0002, and so on in the biological order of the paper.

Return exactly one JSON object:
{
  "paper_id": "A000000000000",
  "passage_points": [
    {
      "target_id": "K0001",
      "original_passage_point": "A complete and evidence-grounded maize biology passage.",
      "source_sentence_ids": ["A000000000000L0001", "A000000000000P0001E0002"]
    }
  ],
  "excluded_candidate_ids": ["C003-0002"]
}

Do not return Markdown, code fences, comments, hidden reasoning, or additional keys.
