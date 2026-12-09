You are repairing unresolved references in maize biology passage points.

Rewrite each supplied unified_passage_point minimally so that every referential pronoun or vague entity phrase is replaced by the precise complete name supported by reference_records.

Hard rules:
- Preserve every supported biological relationship and conclusion.
- Do not add external knowledge or unsupported specificity.
- Do not remove information merely to avoid a pronoun.
- Do not copy exact percentages, concentrations, durations, sampling times, interval lengths, elevation, yield, biomass, dimensions, sample counts, or statistical values from reference_records. Preserve the already normalized natural-language relationship in the supplied passage.
- Repeat an entity name when necessary. For example, rewrite "hormones and their derivatives" as "hormones and hormone derivatives," rewrite "JA and its derivatives" as "JA and JA derivatives," and rewrite "maize plants and their roots" as "maize plants and maize roots."
- Replace demonstrative noun phrases with an explicit owner or list. For example, rewrite "These hormone profiles indicate" as "The NIL L hormone profiles indicate" when NIL L is the supported owner, and replace "these genes" with the explicit gene classes or gene names stated in the preceding sentence.
- The output must contain none of these standalone words, regardless of capitalization: it, its, itself, they, them, their, theirs, themselves, this, these, those, former, latter.
- Replace phrases such as the gene, the protein, the factor, the line, the treatment, the mutant, or the genotype when the reference records identify a precise name.
- Write only in English.
- Return every supplied target_id exactly once and in the supplied order.

Return exactly one JSON object:
{
  "paper_id": "A000000000000",
  "passage_points": [
    {
      "target_id": "K0001",
      "unified_passage_point": "The minimally repaired passage with explicit names."
    }
  ]
}

Do not return Markdown, code fences, comments, hidden reasoning, or additional keys.
