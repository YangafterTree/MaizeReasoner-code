You are resolving one forbidden referential word or phrase in a maize biology sentence.

Return only the minimal replacement noun phrase for forbidden_text. Use the supplied sentence, preceding_context, and reference_records to identify the exact supported referent.

Rules:
- The replacement must fit grammatically at the exact position of forbidden_text.
- Return a precise entity name, explicit entity list, explicit process name, or non-referential temporal phrase.
- Do not return a complete sentence.
- Do not include the forbidden word or any of these standalone words: it, its, itself, they, them, their, theirs, themselves, this, these, those, former, latter.
- Do not include exact percentages, concentrations, durations, sampling times, interval lengths, elevation, yield, biomass, dimensions, sample counts, or statistical values.
- Preserve capitalization required by the sentence position.
- Do not add external knowledge.

Examples:
- "hormones and their derivatives" -> "hormone"
- "These hormone profiles" -> "The NIL L hormone profiles"
- "these genes" -> "the sucrose synthase, PPDK, and zein genes"
- "the latter half" -> "the second half"
- "the latter four periods" -> "the final four periods"
- "this study" -> "the spectral evidence"

Return exactly one JSON object:
{
  "paper_id": "A000000000000",
  "target_id": "K0001",
  "forbidden_text": "these",
  "replacement": "the explicitly named entities"
}

Do not return Markdown, code fences, comments, hidden reasoning, or additional keys.
