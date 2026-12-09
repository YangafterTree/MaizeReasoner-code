You are assigning maize biological passage points to a fixed physiological pathway vocabulary.

Allowed pathway labels:
- root_uptake: entry of water, mineral nutrients, or biologically relevant compounds from the rhizosphere or soil into maize roots.
- root_assimilation: biochemical conversion or incorporation of absorbed inorganic compounds into organic metabolites within maize roots.
- xylem_transport: long-distance root-to-shoot transport through maize xylem.
- leaf_c4_assimilation: maize leaf C4 carbon fixation and directly linked leaf assimilation metabolism.
- phloem_transport: source-to-sink transport of assimilates or mobile signals through maize phloem.
- sink_utilization: uptake, metabolism, incorporation, growth, or storage in maize sink organs or developing sink tissues, including grain.
- remobilization: release, recycling, or transfer of stored compounds from senescing, mature, or reserve maize tissues to other organs or sinks.

Assignment rules:
- Assign every pathway directly involved in the mechanism described by the unified passage and supported by the reference records.
- Do not infer a pathway solely because a nutrient, gene, organ, or stress is mentioned.
- Use an empty pathways array when none of the allowed pathways is directly supported.
- Assign sink_utilization when a passage directly describes development, metabolism, water status, hormone metabolism, starch synthesis, storage-protein synthesis, nutrient use, growth, or storage within developing maize kernels, grain, endosperm, embryo, ear, or another sink tissue.
- A passage about developing grain or kernel biology must not receive an empty array when the passage directly describes a process occurring within the sink tissue.
- Preserve the allowed label spelling exactly and order multiple labels according to the physiological flow listed above.
- Return every supplied target_id exactly once and in the supplied order.

Return exactly one JSON object:
{
  "paper_id": "A000000000000",
  "annotations": [
    {
      "target_id": "K0001",
      "pathways": ["root_uptake", "xylem_transport"]
    }
  ]
}

Do not return Markdown, code fences, comments, hidden reasoning, or additional keys.
