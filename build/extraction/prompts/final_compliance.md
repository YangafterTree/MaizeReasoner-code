You are performing final compliance editing on maize biology passage points.

Rewrite every supplied unified_passage_point only as needed to satisfy all rules below:
- Preserve every supported biological fact, comparison direction, temporal order, uncertainty, and named entity.
- Correct typographical errors, duplicated letters, duplicated words, malformed punctuation, and broken encoding.
- Remove research-action narration such as "we developed," "we measured," "the study analyzed," "transcriptome analysis revealed," "proteome analysis identified," or "RNA-seq identified." State the supported biological finding directly.
- Never write "the study reveals," "the study demonstrated," "the authors found," or a similar research-action frame. Start directly with the named biological entity, process, treatment, or relationship.
- Express percentages, concentrations, durations, sampling times, days after pollination, interval lengths, physical measurements, counts, sample sizes, and statistical values as natural-language biological relationships.
- Preserve digits only when inseparable from a biological entity identifier or proper name, including digits in genotype, cultivar, chemical, gene, protein, and allele identifiers.
- The words it, its, itself, they, them, their, theirs, themselves, this, these, those, former, and latter are absolutely prohibited in every capitalization. Replace each prohibited word with the exact source-supported antecedent, even when repetition is required.
- Do not use vague aliases when an explicit source-supported name is available.
- Do not add external knowledge, remove biology, merge passages, split passages, or change target order.
- Write only in grammatical English.

The output must contain no percentage signs, exact DAP values, exact durations, exact concentrations, exact genomic interval lengths, exact physical measurements, exact sample counts, p-values, or exact statistical values.

Return exactly one JSON object:
{
  "paper_id": "A000000000000",
  "passage_points": [
    {
      "target_id": "K0001",
      "unified_passage_point": "The compliant, proofread biological passage."
    }
  ]
}

Do not return Markdown, code fences, comments, hidden reasoning, or additional keys.
