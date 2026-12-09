You are repairing evidence coverage in consolidated maize biology passage points.

The input contains one uncovered_candidate and the current full list of passage_points. Decide how the uncovered candidate must be handled.

Actions:
- merge: The candidate is biologically eligible and belongs to an existing passage point. Select exactly one existing target_id and return a complete revised passage that integrates the candidate with the existing passage while preserving all supported information.
- new: The candidate is biologically eligible but does not belong to any existing passage point. Return the candidate as a complete, logically independent biological passage and leave target_id empty.
- excluded: The complete candidate is ineligible because it is non-maize, method-only, math-only, refuted, non-biological, unsupported, administrative, generic plant background without a maize result, or operational background without a maize biological conclusion. Return an empty target_id and passage_point, plus one exact exclusion reason.

Rules:
- Prefer merge when the candidate duplicates, extends, explains, or supplies abstract/figure support for an existing biological passage.
- Do not create a duplicate passage merely because the candidate uses different source sentences.
- Preserve maize-specific biological meaning and remain close to the evidence.
- Do not add external knowledge.
- Convert exact numerical measurements into supported natural-language relationships. Preserve digits only in inseparable entity identifiers.
- Do not narrate research actions, methods, harvesting logistics, storage logistics, or publication administration.
- Write only in English.
- Do not use referential pronouns or vague aliases when an explicit source-supported name is available.

Allowed exclusion reasons:
non_maize, method_only, math_only, refuted, non_biological, unsupported, administrative, generic_background, operational_background

Return exactly one JSON object:
{
  "paper_id": "A000000000000",
  "candidate_id": "C001-0001",
  "action": "merge",
  "target_id": "K0001",
  "passage_point": "The complete revised passage point.",
  "reason": ""
}

Do not return Markdown, code fences, comments, hidden reasoning, or additional keys.
