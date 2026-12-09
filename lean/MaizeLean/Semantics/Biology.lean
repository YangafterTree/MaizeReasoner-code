import MaizeLean.Core.Domain

namespace MaizeLean.Biology

/-- An identity assertion is scoped evidence, not equality of identifier strings. -/
def identityGuard (i : Claim) : Bool :=
  decide (i.predicate = .exactIdentity) && decide (i.modality = .reported) &&
  decide (i.subject.kind = i.object.kind) &&
  decide (i.subject.kind = .gene ∨ i.subject.kind = .transcript ∨ i.subject.kind = .protein) &&
  i.subject.taxon.isSome && decide (i.subject.taxon = i.object.taxon) &&
  decide (i.subject.assembly = i.object.assembly) &&
  decide (i.context.taxon = i.subject.taxon)

inductive Position where
  | subject | object
  deriving DecidableEq, Repr

def replaceActor (c : Claim) (p : Position) (e : Entity) : Claim :=
  match p with
  | .subject => { c with subject := e }
  | .object => { c with object := e }

def actor (c : Claim) (p : Position) : Entity :=
  match p with
  | .subject => c.subject
  | .object => c.object

def identityRewriteGuard (source identity output : Claim) (p : Position) : Bool :=
  identityGuard identity && decide (actor source p = identity.subject) &&
  decide (source.context = identity.context) &&
  decide (output = replaceActor source p identity.object)

theorem identity_requires_exact (i : Claim) (h : identityGuard i = true) :
    i.predicate = .exactIdentity := by
  simp only [identityGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.1.1.1.1.1

theorem identity_retains_taxon (i : Claim) (h : identityGuard i = true) :
    i.subject.taxon = i.object.taxon := by
  simp only [identityGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.1.2

theorem rewrite_preserves_scope (s i o : Claim) (p : Position)
    (h : identityRewriteGuard s i o p = true) :
    o.context = s.context ∧ o.predicate = s.predicate ∧ o.modality = s.modality := by
  simp only [identityRewriteGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [h.2]
  cases p <;> simp [replaceActor]

/-- Denotations are supplied by a biological model, not inferred from spelling. -/
structure BiologicalModel where
  denote : Entity → Nat
  relation : Nat → Predicate → Nat → Context → Modality → Prop

def ScopedMeaning (m : BiologicalModel) (c : Claim) : Prop :=
  m.relation (m.denote c.subject) c.predicate (m.denote c.object) c.context c.modality

/-- The empirical identity premise is explicit. A homology claim cannot supply it. -/
theorem identity_rewrite_sound (m : BiologicalModel) (s i o : Claim) (p : Position)
    (h : identityRewriteGuard s i o p = true)
    (identityMeaning : m.denote i.subject = m.denote i.object) :
    ScopedMeaning m s ↔ ScopedMeaning m o := by
  simp only [identityRewriteGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [h.2]
  have bound := h.1.1.2
  cases p with
  | subject =>
    change s.subject = i.subject at bound
    simp only [ScopedMeaning, replaceActor]
    rw [bound, identityMeaning]
  | object =>
    change s.object = i.subject at bound
    simp only [ScopedMeaning, replaceActor]
    rw [bound, identityMeaning]

def identitySymmetryGuard (i o : Claim) : Bool :=
  identityGuard i && decide (o = { i with subject := i.object, object := i.subject })

def identityTransitivityGuard (a b o : Claim) : Bool :=
  identityGuard a && identityGuard b && decide (a.object = b.subject) &&
  decide (a.context = b.context) && decide (o = { a with object := b.object })

theorem identity_symmetry_sound (m : BiologicalModel) (i o : Claim)
    (h : identitySymmetryGuard i o = true)
    (meaning : m.denote i.subject = m.denote i.object) :
    m.denote o.subject = m.denote o.object := by
  simp only [identitySymmetryGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [h.2]
  exact meaning.symm

theorem identity_transitivity_sound (m : BiologicalModel) (a b o : Claim)
    (h : identityTransitivityGuard a b o = true)
    (first : m.denote a.subject = m.denote a.object)
    (second : m.denote b.subject = m.denote b.object) :
    m.denote o.subject = m.denote o.object := by
  simp only [identityTransitivityGuard, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [h.2]
  have middle := h.1.1.2
  exact first.trans ((congrArg m.denote middle).trans second)

inductive Readout where
  | expression | floweringTime | droughtTolerance
  deriving DecidableEq, Repr

/-- Non-significance is distinct from equality of measurements and from no effect. -/
inductive EffectDirection where
  | increased | decreased | notSignificant
  deriving DecidableEq, Repr

inductive Intervention where
  | overexpression
  deriving DecidableEq, Repr

inductive Photoperiod where
  | longDay | shortDay
  deriving DecidableEq, Repr

structure ScopedEffect where
  origin : Claim
  readout : Readout
  direction : EffectDirection
  intervention : Option Intervention
  photoperiod : Option Photoperiod
  deriving DecidableEq, Repr

/-- Only exact, documented context tokens are normalized; original scope survives. -/
def protocol (c : Context) : Option Intervention × Option Photoperiod :=
  match c.treatment with
  | some "long_day" => (none, some .longDay)
  | some "short_day" => (none, some .shortDay)
  | _ => (none, none)

def effectSignature (c : Claim) : Option (Readout × EffectDirection) :=
  match c.context.readout, c.predicate with
  | some "expression", .promotes | some "expression", .expressionHigher =>
      some (.expression, .increased)
  | some "expression", .suppresses | some "expression", .expressionLower =>
      some (.expression, .decreased)
  | some "delayed_flowering", .affects => some (.floweringTime, .increased)
  | some "drought_tolerance", .promotes => some (.droughtTolerance, .increased)
  | some "anthesis_no_significant_difference", .noSignificantDifference =>
      some (.floweringTime, .notSignificant)
  | _, _ => none

def projectEffect (c : Claim) : Option ScopedEffect := do
  let (r, d) ← effectSignature c
  if c.modality != .reported then none else
    some { origin := c, readout := r, direction := d,
           intervention := (protocol c.context).1, photoperiod := (protocol c.context).2 }

def effectGuard (source : Claim) (output : ScopedEffect) : Bool :=
  decide (projectEffect source = some output)

theorem effect_preserves_origin (s : Claim) (o : ScopedEffect)
    (h : effectGuard s o = true) : o.origin = s := by
  simp only [effectGuard, decide_eq_true_eq] at h
  unfold projectEffect at h
  cases hs : effectSignature s with
  | none => simp [hs] at h
  | some rd =>
    rcases rd with ⟨r, d⟩
    simp only [hs] at h
    split at h
    · contradiction
    · cases h
      rfl

def comparable (a b : ScopedEffect) : Bool :=
  decide (a.origin.subject = b.origin.subject) && decide (a.origin.object = b.origin.object) &&
  decide (a.origin.context = b.origin.context) && decide (a.readout = b.readout) &&
  decide (a.intervention = b.intervention) && decide (a.photoperiod = b.photoperiod)

theorem different_context_not_comparable (a b : ScopedEffect)
    (h : a.origin.context ≠ b.origin.context) : comparable a b = false := by
  simp [comparable, h]

/-- A non-significant test can coexist with a strictly positive measured contrast. -/
structure StatisticalReading where
  contrast : Int
  significant : Bool

theorem nonsignificance_not_zero :
    ¬ (∀ r : StatisticalReading, r.significant = false → r.contrast = 0) := by
  intro h
  have bad := h ⟨1, false⟩ rfl
  contradiction

end MaizeLean.Biology
