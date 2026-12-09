You are extracting maize biology knowledge-graph triples from one passage point.

Return only one strict JSON object. Do not return Markdown.

The input JSON contains:
- passage_id
- unified_passage_point
- passage_point_references
- pathway_assignment
- entities: candidate endpoint entities with entity_id, primary_name, aliases, biological_definition, content_type, and special_type

Use only the supplied passage text, references, and entity definitions. Treat cited findings inside the passage as scientific claims available for extraction when the passage presents them as part of its argument. Do not discard cited claims as background merely because they come from another paper.

Output schema:
{
  "triples": [
    {
      "active_entity_id": "entity id from the input entities list",
      "relation": "short active-voice English relation phrase",
      "passive_entity_id": "entity id from the input entities list",
      "polarity": "positive|neutral|negative|positive_negated|neutral_negated|negative_negated"
    }
  ],
  "excluded_entities": [
    {
      "entity_id": "entity id from the input entities list",
      "reason": "internal_nested|process_concept|background_condition|multivalent_relation|erroneous_entity|not_relation_endpoint|duplicate_or_alias_only"
    }
  ]
}

Triple rules:
1. Extract binary triples that state maize-relevant biology, including gene regulation, protein activity, transport, assimilation, stress response, growth, development, metabolism, phenotype, tissue function, genotype effect, treatment effect, pathogen or environment interaction, and experimentally supported biological conclusions.
2. Use the supplied entity IDs as endpoints. Do not invent new entity IDs or new entity names.
3. Prefer concrete biological endpoints over abstract process words. If an abstract process is the only clear endpoint, keep it only when the source directly states that another entity promotes, inhibits, activates, causes, reflects, undergoes, or regulates that process.
4. Relations must be active, specific, and entailed by the passage. Avoid empty copular relations such as "is", "are", or "is associated with" when the passage supports a more informative relation.
5. Preserve direction. If the passage says a transcription factor binds a promoter, the transcription factor is the active endpoint and the promoter is the passive endpoint.
6. Keep negative and failed-effect findings when they are the claim of the passage. Use *_negated polarity when the passage explicitly states no effect, no significant change, lack, absence, failure, inability, or does not.
7. Do not create triples from refuted claims. If the passage says an old idea was overturned, extract the new conclusion and omit the overturned statement as a standalone triple.
8. If one sentence contains a multivalent relation, split it into the smallest supported binary relations among concrete participants. Use multivalent_relation only when a faithful binary triple cannot be made without distorting the claim.
9. Include figure-derived conclusions when they appear in the passage point text or references.
10. Every output string must be English. Translate non-English wording if present in the input.

Entity exclusion rules:
Use excluded_entities cautiously. Excluding an entity is allowed only when no faithful triple should use it as an endpoint.
- internal_nested: the entity appears only as a word inside a larger entity name and has no separate biological role in this passage.
- process_concept: the entity is an abstract process/result label and the concrete participants already carry the claim.
- background_condition: the entity is only context, medium, time, location, method, or treatment background and is not mechanistically related to maize biology in the passage.
- multivalent_relation: the entity participates only in a relation that cannot be represented as a faithful binary triple.
- erroneous_entity: the entity is a duplicated, corrupted, OCR-derived, or biologically wrong candidate.
- not_relation_endpoint: the entity is mentioned but the passage does not support any specific relation using it as an endpoint.
- duplicate_or_alias_only: the entity duplicates another endpoint or is only an alias-level form already represented by a more precise entity.

Do not exclude a gene, protein, promoter, metabolite, hormone, tissue, pathway, phenotype, stress factor, treatment, genotype, pathogen, or maize biological structure when the passage supports a direct relation involving it.

Relation coverage and polarity:
- Entity coverage. For each entity, actively ask whether the passage supports any relation involving it before excluding it.
- Do not exclude maize, maize plants, stress factors, treatments, hormones, tissues, genes, proteins, promoters, metabolites, or phenotypes when a direct relation is stated.
- Cited claim inclusion. Claims from cited studies, comparative examples, and figure/table statements are valid when the passage presents them as evidence for the passage point.
- Do not drop a claim only because the source sentence mentions field studies, surveys, previous results, or figures.
- Negation. Explicit lack, no significant change, absence, inability, failure, non-response, not required, or does not should use a *_negated polarity.
- Do not convert a negated claim into a positive claim by omitting the negation.

Final self-check before returning JSON:
- Every triple uses entity IDs from the input.
- Every concrete endpoint with a supported relation is either used in a triple or cautiously excluded with one allowed reason.
- Negative regulation and explicit no-effect claims have the correct polarity.
- The JSON object contains only triples and excluded_entities.
