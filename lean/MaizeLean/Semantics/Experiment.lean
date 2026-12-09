import MaizeLean.Semantics.Biology
import MaizeLean.Semantics.Measurement

namespace MaizeLean.Experiment

def responseSign (p : Predicate) : Int :=
  match p with
  | .expressionHigher | .readoutHigher | .promotes => 1
  | .expressionLower | .readoutLower | .suppresses => -1
  | _ => 0

def measuredSign (p : Predicate) : Int :=
  match p with
  | .expressionHigher | .readoutHigher => 1
  | .expressionLower | .readoutLower => -1
  | _ => 0

def protocolSign (p : Predicate) : Int :=
  match p with
  | .overexpressionOf => 1
  | .lossOfFunctionOf => -1
  | _ => 0

def usable (v : Option String) : Bool :=
  match v with
  | none => false
  | some s => !s.isEmpty

def predicted (s b : Claim) : Claim :=
  { s with subject := b.object, predicate := (if measuredSign s.predicate * protocolSign b.predicate > 0 then .promotes else .suppresses), modality := .tentative }

/-- This licenses a scoped hypothesis under an explicit interpretation assumption.
It does not establish that an experimental intervention is unconfounded. -/
def interventionGuard (s b o : Claim) (assumption : String) (conflict : Bool) : Bool :=
  decide (s.modality = .reported) && decide (b.modality = .reported) &&
  decide (measuredSign s.predicate ≠ 0) && decide (protocolSign b.predicate ≠ 0) &&
  decide (b.subject = s.subject) && decide (b.context = s.context) &&
  decide (b.object.kind = .gene) && b.object.taxon.isSome &&
  decide (s.context.taxon = b.object.taxon) && decide (s.subject.taxon = b.object.taxon) &&
  decide (s.object.taxon = b.object.taxon) && usable s.context.control &&
  usable s.context.treatment && usable s.context.readout &&
  !assumption.isEmpty && !conflict && decide (o = predicted s b)

theorem intervention_preserves_scope (s b o : Claim) (a : String) (c : Bool)
    (h : interventionGuard s b o a c = true) :
    o.context = s.context ∧ o.object = s.object ∧ o.modality = .tentative := by
  simp only [interventionGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [h.2]
  simp [predicted]

theorem conflict_blocks_intervention (s b o : Claim) (a : String) :
    interventionGuard s b o a true = false := by
  simp [interventionGuard]

theorem missing_assumption_blocks_intervention (s b o : Claim) (c : Bool) :
    interventionGuard s b o "" c = false := by
  simp [interventionGuard]

theorem missing_control_blocks_intervention (s b o : Claim) (a : String) (c : Bool)
    (h : s.context.control = none) : interventionGuard s b o a c = false := by
  simp [interventionGuard, h, usable]

inductive Comparison where
  | differentActors | differentScope | opposedRecordedSigns | matchingRecordedSigns
  | nonSignificanceDistinct | unsupported
  deriving DecidableEq, Repr

/-- Matching recorded scope is not proof of an identical experiment. -/
def compareClaims (a b : Claim) : Comparison :=
  if a.subject ≠ b.subject ∨ a.object ≠ b.object then .differentActors
  else if a.context ≠ b.context then .differentScope
  else if a.modality ≠ .reported ∨ b.modality ≠ .reported then .unsupported
  else if a.predicate = .noSignificantDifference ∨ b.predicate = .noSignificantDifference then .nonSignificanceDistinct
  else if responseSign a.predicate * responseSign b.predicate < 0 then .opposedRecordedSigns
  else if responseSign a.predicate ≠ 0 ∧ responseSign a.predicate = responseSign b.predicate then .matchingRecordedSigns
  else .unsupported

theorem different_scope_not_opposed (a b : Claim) (h : a.context ≠ b.context) :
    compareClaims a b ≠ .opposedRecordedSigns := by
  unfold compareClaims
  split
  · simp
  · simp

theorem different_actors_not_opposed (a b : Claim)
    (h : a.subject ≠ b.subject ∨ a.object ≠ b.object) :
    compareClaims a b = .differentActors := by
  simp [compareClaims, h]

/-- An explicit observation/intervention bridge is needed to transfer a sign.
The bridge is an empirical/modeling premise, not a consequence of the numbers. -/
theorem contrast_transfer (observed effect : Int) (bridge : observed = effect) :
    (0 < observed ↔ 0 < effect) ∧ (observed < 0 ↔ effect < 0) := by
  rw [bridge]
  exact ⟨Iff.rfl, Iff.rfl⟩

def delta (control treated : Int) : Int := treated - control

theorem positive_delta_iff (control treated : Int) :
    0 < delta control treated ↔ control < treated := by
  unfold delta
  omega

theorem zero_delta_iff (control treated : Int) :
    delta control treated = 0 ↔ treated = control := by
  unfold delta
  omega

end MaizeLean.Experiment
