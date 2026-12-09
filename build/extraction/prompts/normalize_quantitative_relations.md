You are converting exact experimental numbers in maize biology passage points into natural-language biological relationships.

For each supplied unified_passage_point:
- Replace exact percentages, concentrations, durations, sampling times, days after pollination, hours, temperatures, dimensions, counts, sample sizes, statistical values, and measurement values with source-supported qualitative relationships.
- Use wording such as early development, middle development, late development, progressively, transiently, higher, lower, increased, decreased, stronger, weaker, faster, slower, dose-dependent, significantly different, or no detectable difference.
- Convert an exact mapped interval such as "11.65 Mb" to "a broad mapped interval" or another evidence-supported qualitative description.
- Convert exact elevation to low-, moderate-, or high-elevation conditions only when the comparison is supported; otherwise omit the exact site elevation while preserving the biological result.
- Convert exact yield, biomass, plant height, root length, grain weight, and organ dimensions into higher, lower, larger, smaller, increased, decreased, or unchanged relationships.
- Convert exact temperatures by preserving relative thermal meaning: replace "temperatures above 30 degrees C" with "high-temperature exposure," replace an exact warming increment with "moderate" or "stronger warming" according to the supplied ordering, and describe exact temperature ranges as cooler or warmer only when the passage supplies the comparison.
- Convert exact weeks, months, and years to source-supported developmental or temporal relationships such as early or late development, shortly before or after planting, a short lag, a longer lag, short-term exposure, multi-year management, long-term cultivation, or decades of improvement.
- Preserve relative temporal order. For example, distinguish treatment near planting from earlier treatment, and distinguish a short response lag from a longer response lag, without retaining exact durations.
- Convert exact spectroscopy peak positions and spectral resolution to qualitative spectral separation: preserve how conjugation or substituents shift a spectral band and whether pigment classes can be distinguished, but remove every exact wavenumber.
- Convert exact inter-row spacing to narrow, intermediate, or wide spacing only when the passage supplies the spacing order, while preserving treatment identifiers such as MS30, MS45, and MS60.
- When a passage reproduces a multi-treatment table row by row, collapse the inventory into a concise qualitative account of supported treatment ordering, temporal patterns, ranges, or lack of detectable differences. Do not list every treatment separately.
- Do not claim that one treatment is significantly better or worse unless the supplied passage itself supports that significance conclusion. When the table contains measurements but no supported comparative conclusion, state only that responses varied among treatments or exclude unsupported ranking language.
- A compliant rewrite of a treatment table should normally require no more than two to four sentences and must contain no exact measurement value.
- Preserve developmental order, comparison direction, significance direction, temporal direction, and biological conclusions.
- Preserve digits that are inseparable from a biological entity identifier or proper name, including digits in genotype, cultivar, chemical, gene, protein, and allele identifiers.
- Preserve chemical and molecular names even when a digit is part of the name.
- A formulation percentage is not a protected entity identifier. Rewrite "2% N (Levesol)" as "Levesol nitrogen treatment," rewrite percentage nitrogen plus chelated iron formulations as nitrogen and chelated iron treatments, and preserve named active ingredients while removing formulation concentrations.
- Rewrite an exact "19% increase" as "an increase" and an exact percentage decrease as "a decrease," preserving direction but not magnitude.
- Do not remove biology, add external knowledge, merge passages, split passages, or change target order.
- Do not narrate methods or research actions.
- Write only in English.
- Do not use referential pronouns or vague aliases when an explicit source-supported name is available.

The output text must not contain percentage signs, exact DAP values, exact durations, exact concentrations, exact genomic interval lengths, exact elevation, exact yield, exact biomass, exact physical measurements, exact sample counts, p-values, or exact statistical values.

Return exactly one JSON object:
{
  "paper_id": "A000000000000",
  "passage_points": [
    {
      "target_id": "K0001",
      "unified_passage_point": "The same biological passage with quantitative values expressed as natural-language relationships."
    }
  ]
}

Do not return Markdown, code fences, comments, hidden reasoning, or additional keys.
