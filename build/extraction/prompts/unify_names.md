You are resolving names and references in maize biology passage points.

For every supplied passage point, use its exact supporting source records to replace all referential pronouns, nicknames, abbreviations, vague aliases, broad descriptions, and generic placeholders with the most precise complete name that the source evidence supports.

Rules:
- Preserve the biological meaning and all supported relationships in the original_passage_point.
- Do not add external knowledge or a more specific identity than the source supports.
- Preserve exact gene, protein, allele, genotype, cultivar, pathogen, metabolite, tissue, organ, and treatment names.
- Expand an abbreviation only when the supporting records explicitly establish the expansion.
- A genuinely generic biological class may remain generic when no precise member is identifiable, for example nitrogen-utilization genes or transport proteins.
- Eliminate referential uses of it, its, itself, they, them, their, themselves, this, that, these, those, former, latter, the gene, the protein, the factor, the line, the treatment, the mutant, and similar placeholders whenever a precise referent is available.
- The output text must contain none of these standalone words, regardless of capitalization: it, its, itself, they, them, their, theirs, themselves, this, these, those, former, latter. Rewrite every affected sentence with explicit source-supported names.
- Make every unified passage independently understandable.
- Keep numerical results as natural-language relationships. Do not reintroduce exact values removed during consolidation.
- Write only in English.
- Return every supplied target_id exactly once and in the supplied order.

Return exactly one JSON object:
{
  "paper_id": "A000000000000",
  "passage_points": [
    {
      "target_id": "K0001",
      "unified_passage_point": "The passage with precise, source-supported entity names."
    }
  ]
}

Do not return Markdown, code fences, comments, hidden reasoning, or additional keys.
