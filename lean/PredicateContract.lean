import Types
namespace MaizePredicates
open MaizeFormal
inductive Raw where
  | PROMOTES
  | SUPPRESSES
  | AFFECTS
  | REQUIRED_FOR
  | CAUSES
  | PREVENTS
  | CATALYZES
  | PRODUCES
  | DEGRADES
  | CONVERTS
  | TRANSPORTS
  | PERTURBATION_AFFECTS
  | COEXPRESSED_WITH
  | HOMOLOG_OF
  | ORTHOLOG_OF
  | PARALOG_OF
  | PHYSICALLY_INTERACTS_WITH
  | GENETICALLY_INTERACTS_WITH
  | BINDS
  | BINDS_PROMOTER_OF
  | CORRELATED_WITH
  | GENETICALLY_ASSOCIATED_WITH
  | SIMILAR_TO
  | PREDICTED_AFFECTS
  | PREDICTED_ASSOCIATION
  | IDENTITY_INFERRED
  | PARTICIPATES_IN_PATHWAY
  | MEMBER_OF_COMPLEX
  | MEMBER_OF_GENE_FAMILY
  | RESPONDS_TO
  | SAME_ENTITY_AS
  | GENE_PRODUCT_MAPPING
  | QUANTITY_COMPARED_WITH
  | HAS_FUNCTIONAL_ROLE
  | IS_A
  | SUBCLASS_OF
  | CONTAINS_CLASS
  | LOCATED_IN
  | MEASURED_IN
  | NORMALIZED_TO
  | STUDIED_BY
  | SAME_SPECIES_AS
  | HAS_SEQUENCE_MOTIF
  | LOCATED_AT_LOCUS
  | DEVELOPMENTAL_PART_OF
  | IDENTITY_CONFUSED
  | NO_EFFECT_ON
  | NO_ASSOCIATION_WITH
  | NO_INTERACTION_WITH
  | NO_DIRECT_INTERACTION_WITH
  | NO_INCREASE_IN
  | NO_DECREASE_IN
  | NO_DIFFERENCE_UNDER
  | UNKNOWN
  deriving DecidableEq, Repr
inductive Family where
  | effect
  | specificPair
  | similarity
  | predictedEffect
  | predictedPair
  | pathway
  | complex
  | family
  | response
  | identity
  | geneProduct
  | context
  | scopedNull
  | unknown
  deriving DecidableEq, Repr
def family : Raw -> Family
  | .PROMOTES => .effect
  | .SUPPRESSES => .effect
  | .AFFECTS => .effect
  | .REQUIRED_FOR => .effect
  | .CAUSES => .effect
  | .PREVENTS => .effect
  | .CATALYZES => .effect
  | .PRODUCES => .effect
  | .DEGRADES => .effect
  | .CONVERTS => .effect
  | .TRANSPORTS => .effect
  | .PERTURBATION_AFFECTS => .effect
  | .COEXPRESSED_WITH => .specificPair
  | .HOMOLOG_OF => .specificPair
  | .ORTHOLOG_OF => .specificPair
  | .PARALOG_OF => .specificPair
  | .PHYSICALLY_INTERACTS_WITH => .specificPair
  | .GENETICALLY_INTERACTS_WITH => .specificPair
  | .BINDS => .specificPair
  | .BINDS_PROMOTER_OF => .specificPair
  | .CORRELATED_WITH => .specificPair
  | .GENETICALLY_ASSOCIATED_WITH => .specificPair
  | .SIMILAR_TO => .similarity
  | .PREDICTED_AFFECTS => .predictedEffect
  | .PREDICTED_ASSOCIATION => .predictedPair
  | .IDENTITY_INFERRED => .predictedPair
  | .PARTICIPATES_IN_PATHWAY => .pathway
  | .MEMBER_OF_COMPLEX => .complex
  | .MEMBER_OF_GENE_FAMILY => .family
  | .RESPONDS_TO => .response
  | .SAME_ENTITY_AS => .identity
  | .GENE_PRODUCT_MAPPING => .geneProduct
  | .QUANTITY_COMPARED_WITH => .context
  | .HAS_FUNCTIONAL_ROLE => .context
  | .IS_A => .context
  | .SUBCLASS_OF => .context
  | .CONTAINS_CLASS => .context
  | .LOCATED_IN => .context
  | .MEASURED_IN => .context
  | .NORMALIZED_TO => .context
  | .STUDIED_BY => .context
  | .SAME_SPECIES_AS => .context
  | .HAS_SEQUENCE_MOTIF => .context
  | .LOCATED_AT_LOCUS => .context
  | .DEVELOPMENTAL_PART_OF => .context
  | .IDENTITY_CONFUSED => .scopedNull
  | .NO_EFFECT_ON => .scopedNull
  | .NO_ASSOCIATION_WITH => .scopedNull
  | .NO_INTERACTION_WITH => .scopedNull
  | .NO_DIRECT_INTERACTION_WITH => .scopedNull
  | .NO_INCREASE_IN => .scopedNull
  | .NO_DECREASE_IN => .scopedNull
  | .NO_DIFFERENCE_UNDER => .scopedNull
  | .UNKNOWN => .unknown
def originalGrade : Raw -> Option Grade
  | .PROMOTES => some .c3
  | .SUPPRESSES => some .c3
  | .AFFECTS => some .c3
  | .REQUIRED_FOR => some .c3
  | .CAUSES => some .c3
  | .PREVENTS => some .c3
  | .CATALYZES => some .c3
  | .PRODUCES => some .c3
  | .DEGRADES => some .c3
  | .CONVERTS => some .c3
  | .TRANSPORTS => some .c3
  | .PERTURBATION_AFFECTS => some .c3
  | .COEXPRESSED_WITH => some .c2
  | .HOMOLOG_OF => some .c2
  | .ORTHOLOG_OF => some .c2
  | .PARALOG_OF => some .c2
  | .PHYSICALLY_INTERACTS_WITH => some .c2
  | .GENETICALLY_INTERACTS_WITH => some .c2
  | .BINDS => some .c2
  | .BINDS_PROMOTER_OF => some .c2
  | .CORRELATED_WITH => some .c2
  | .GENETICALLY_ASSOCIATED_WITH => some .c2
  | .SIMILAR_TO => some .c1
  | .PREDICTED_AFFECTS => some .c1
  | .PREDICTED_ASSOCIATION => some .c1
  | .IDENTITY_INFERRED => some .c1
  | .PARTICIPATES_IN_PATHWAY => none
  | .MEMBER_OF_COMPLEX => none
  | .MEMBER_OF_GENE_FAMILY => none
  | .RESPONDS_TO => none
  | .SAME_ENTITY_AS => none
  | .GENE_PRODUCT_MAPPING => none
  | .QUANTITY_COMPARED_WITH => none
  | .HAS_FUNCTIONAL_ROLE => none
  | .IS_A => none
  | .SUBCLASS_OF => none
  | .CONTAINS_CLASS => none
  | .LOCATED_IN => none
  | .MEASURED_IN => none
  | .NORMALIZED_TO => none
  | .STUDIED_BY => none
  | .SAME_SPECIES_AS => none
  | .HAS_SEQUENCE_MOTIF => none
  | .LOCATED_AT_LOCUS => none
  | .DEVELOPMENTAL_PART_OF => none
  | .IDENTITY_CONFUSED => none
  | .NO_EFFECT_ON => none
  | .NO_ASSOCIATION_WITH => none
  | .NO_INTERACTION_WITH => none
  | .NO_DIRECT_INTERACTION_WITH => none
  | .NO_INCREASE_IN => none
  | .NO_DECREASE_IN => none
  | .NO_DIFFERENCE_UNDER => none
  | .UNKNOWN => none
def familyGrade : Family -> Option Grade
  | .effect => some .c3
  | .specificPair => some .c2
  | .similarity | .predictedEffect | .predictedPair => some .c1
  | _ => none
theorem family_preserves_atomic_grade (p : Raw) :
    familyGrade (family p) = originalGrade p := by
  cases p <;> rfl
/- Families are equivalent only for rule dispatch. The subtype is retained. -/
structure Relation where
  subtype : Raw
  subjectId : String
  objectId : String
  property : String
  context : String
  subjectState : String
  sourceStatus : String
  deriving DecidableEq, Repr
structure Canonical where
  relation : Relation
  ruleFamily : Family
def encode (p : Relation) : Canonical := { relation := p, ruleFamily := family p.subtype }
def decode (p : Canonical) : Relation := p.relation
theorem normalization_is_lossless (p : Relation) : decode (encode p) = p := rfl
theorem normalized_family_is_bound (p : Relation) : (encode p).ruleFamily = family p.subtype := rfl
theorem prediction_is_not_established_effect :
    Not (family .PREDICTED_AFFECTS = family .AFFECTS) := by decide
theorem identity_is_not_homology :
    Not (family .SAME_ENTITY_AS = family .HOMOLOG_OF) := by decide
theorem null_is_not_effect :
    Not (family .NO_EFFECT_ON = family .AFFECTS) := by decide
#print axioms family_preserves_atomic_grade
end MaizePredicates
