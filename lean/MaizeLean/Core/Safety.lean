import MaizeLean.Core.Domain

namespace MaizeLean

def observationGuard (source output : Claim) : Bool :=
  decide (source = output) && decide (source.modality = .reported)

structure Transfer where
  observation : Claim
  homology : Claim
  candidate : Claim
  assumption : String
  conflictInSnapshot : Bool
  deriving DecidableEq, Repr

def transferGuard (t : Transfer) : Bool :=
  transferEligible t.observation.subject t.candidate.subject t.assumption t.conflictInSnapshot &&
  decide (t.homology.subject = t.observation.subject) &&
  decide (t.homology.object = t.candidate.subject) &&
  decide (t.homology.predicate = .ortholog ∨ t.homology.predicate = .homolog) &&
  decide (t.homology.modality = .reported) &&
  decide (t.observation.context.taxon = t.observation.subject.taxon) &&
  decide (t.candidate.object = t.observation.object) &&
  decide (t.candidate.predicate = t.observation.predicate) &&
  decide (t.candidate.context = { t.observation.context with taxon := t.candidate.subject.taxon }) &&
  decide (t.candidate.modality = .tentative)

theorem transfer_preserves_uncertainty (t : Transfer) (h : transferGuard t = true) :
    t.candidate.modality = .tentative := by
  simp only [transferGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.2

theorem transfer_preserves_property (t : Transfer) (h : transferGuard t = true) :
    t.candidate.object = t.observation.object ∧
    t.candidate.predicate = t.observation.predicate := by
  simp only [transferGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.2, h.1.1.2⟩

theorem transfer_preserves_context (t : Transfer) (h : transferGuard t = true) :
    t.candidate.context = { t.observation.context with taxon := t.candidate.subject.taxon } := by
  simp only [transferGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.2

end MaizeLean
