import Init

namespace MaizeLean

/-- Domain objects retain identity and taxon independently from their names. -/
inductive Kind where
  | gene | transcript | protein | allele | family | process | phenotype
  | pathway | complex | organism | treatment | unknown
  deriving DecidableEq, Repr

structure Entity where
  id : String
  kind : Kind
  taxon : Option String
  assembly : Option String := none
  deriving DecidableEq, Repr

/-- Missing context is not a universally quantified condition. -/
structure Context where
  taxon : Option String
  background : Option String := none
  tissue : Option String := none
  stage : Option String := none
  treatment : Option String := none
  dose : Option String := none
  duration : Option String := none
  control : Option String := none
  readout : Option String := none
  deriving DecidableEq, Repr

inductive Modality where
  | reported | tentative
  deriving DecidableEq, Repr

inductive Predicate where
  | expressionHigher | expressionLower | affects | promotes | suppresses
  | binds | physicallyInteracts | memberOf | ortholog | homolog
  | exactIdentity | geneProduct | scopedNoEffect | locatedIn | bindsPromoterOf | noSignificantDifference
  | readoutHigher | readoutLower | upstreamOf | expressedFrom
  | overexpressionOf | lossOfFunctionOf
  deriving DecidableEq, Repr

structure Claim where
  subject : Entity
  predicate : Predicate
  object : Entity
  context : Context
  modality : Modality
  deriving DecidableEq, Repr

/-- A source reference records provenance. Its presence does not prove a claim. -/
structure SourceRef where
  article : String
  point : String
  unitId : String
  artifactHash : String
  quote : String
  deriving DecidableEq, Repr

structure SourceReport where
  claim : Claim
  source : SourceRef
  interpretationVersion : String
  deriving DecidableEq, Repr

inductive JudgmentKind where
  | sourceReport | supportedObservation | candidateAssociation | modelConsequence
  deriving DecidableEq, Repr

def molecular : Kind → Bool
  | .gene | .protein => true
  | _ => false

/-- Transfer eligibility is a policy side condition, not proof of function. -/
def transferEligible (donor target : Entity) (assumption : String)
    (snapshotConflict : Bool) : Bool :=
  molecular donor.kind && molecular target.kind &&
  decide (donor.id ≠ target.id) && donor.taxon.isSome && target.taxon.isSome &&
  !assumption.isEmpty && !snapshotConflict

theorem transfer_requires_distinct_entities (d t : Entity) (a : String) (c : Bool)
    (h : transferEligible d t a c = true) : d.id ≠ t.id := by
  simp only [transferEligible, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.1.1.2

theorem conflict_blocks_transfer (d t : Entity) (a : String) :
    transferEligible d t a true = false := by
  simp [transferEligible]

theorem missing_assumption_blocks_transfer (d t : Entity) (c : Bool) :
    transferEligible d t "" c = false := by
  simp [transferEligible]

end MaizeLean
