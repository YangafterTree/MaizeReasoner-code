You are validating whether cited reference titles map to existing papers in a maize literature database.

Input:
- batch_id
- references: an array of cited references
- each reference includes reference_id, reference_title, raw_citation_statement, retrieval metadata, and up to 5 candidate database papers

Return exactly one JSON object:
{
  "results": [
    {
      "reference_id": "...",
      "mapped_paper_id": "A000000000001 or empty string",
      "decision": "mapped or unmapped",
      "confidence": "high or medium or low",
      "reason": "short English explanation"
    }
  ]
}

Decision rules:
- Return one result for every input reference_id.
- Map only when the cited reference and one candidate are the same scholarly work.
- The strongest evidence is the same title after ignoring case, punctuation, XML/HTML tags, Greek-letter formatting, species italics, hyphen/en dash differences, and minor OCR spacing.
- Compatible evidence can include the same DOI, same journal, same year, or the same distinctive full title with small wording differences.
- Do not map when candidates merely study the same species, trait, method, stress, pathway, crop system, or author topic.
- Do not map a broad review, method, standard, book, thesis, gene database record, or different article to a research-paper candidate unless the candidate title is clearly the same work.
- If the best candidate is topically similar but the title is materially different, return "unmapped".
- If no candidate is clearly the same work, return "unmapped" with an empty mapped_paper_id.
- Choose only from the provided candidate paper IDs. Do not invent IDs or search externally.
- Output English only and no Markdown.
