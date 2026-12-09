import MaizeLean.Core.Domain

namespace MaizeLean.Measurement

/-- Integer readings normalized to a stated base unit; no floating-point rounding. -/
inductive Dimension where
  | mass | time | concentration | count
  deriving DecidableEq, Repr

inductive Unit : Dimension → Type where
  | nanogram : Unit .mass
  | microgram : Unit .mass
  | milligram : Unit .mass
  | gram : Unit .mass
  | millisecond : Unit .time
  | second : Unit .time
  | minute : Unit .time
  | nanomolar : Unit .concentration
  | micromolar : Unit .concentration
  | millimolar : Unit .concentration
  | count : Unit .count

def Unit.scale {d : Dimension} : Unit d → Int
  | .nanogram | .millisecond | .nanomolar | .count => 1
  | .microgram | .second | .micromolar => 1000
  | .milligram | .millimolar => 1000000
  | .gram => 1000000000
  | .minute => 60000

structure Quantity (d : Dimension) where
  base : Int
  deriving DecidableEq, Repr

def quantity {d : Dimension} (value : Int) (unit : Unit d) : Quantity d :=
  ⟨value * unit.scale⟩

inductive Change where
  | increased | unchanged | decreased
  deriving DecidableEq, Repr

def change {d : Dimension} (control treated : Quantity d) : Change :=
  if control.base < treated.base then .increased
  else if treated.base < control.base then .decreased else .unchanged

theorem increased_iff {d : Dimension} (c t : Quantity d) :
    change c t = .increased ↔ c.base < t.base := by
  simp only [change]
  split
  · simp_all
  · split <;> simp_all

theorem unchanged_iff {d : Dimension} (c t : Quantity d) :
    change c t = .unchanged ↔ c.base = t.base := by
  simp only [change]
  split
  · simp_all
    omega
  · split
    · simp_all
      omega
    · simp_all
      omega

/-- Each pair is (control, treated). Interpretation as potential outcomes is an
    explicit model assumption; observational readings do not supply it. -/
def pairedEffect {d : Dimension} : List (Quantity d × Quantity d) → Int
  | [] => 0
  | p :: rest => p.2.base - p.1.base + pairedEffect rest

theorem paired_effect_nonnegative {d : Dimension} (pairs : List (Quantity d × Quantity d))
    (h : ∀ p ∈ pairs, p.1.base ≤ p.2.base) : 0 ≤ pairedEffect pairs := by
  induction pairs with
  | nil => simp [pairedEffect]
  | cons p rest ih =>
    have hp := h p (by simp)
    have ht := ih (fun q hq => h q (by simp [hq]))
    simp only [pairedEffect]
    omega

def potentialEffect (model : Bool → Bool → Int) (background : Bool) : Int :=
  model background true - model background false

def observationalContrast (model : Bool → Bool → Int) : Int :=
  model true true - model false false

/-- A mathematical confounding countermodel, not a maize empirical assertion. -/
def confoundedModel (background _intervention : Bool) : Int :=
  if background then 1 else 0

theorem confounded_observation_positive : 0 < observationalContrast confoundedModel := by
  decide

theorem confounded_intervention_zero (background : Bool) :
    potentialEffect confoundedModel background = 0 := by
  simp [potentialEffect, confoundedModel]

theorem observation_not_sufficient_for_causality :
    ¬(∀ model : Bool → Bool → Int, 0 < observationalContrast model →
      ∀ background, 0 < potentialEffect model background) := by
  intro h
  have bad := h confoundedModel confounded_observation_positive true
  rw [confounded_intervention_zero] at bad
  omega

end MaizeLean.Measurement
