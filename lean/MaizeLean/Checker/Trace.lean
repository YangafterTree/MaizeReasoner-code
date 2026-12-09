import MaizeLean.Logic.Horn

namespace MaizeLean.Horn

def hasAll (known required : List Atom) : Bool :=
  required.all (fun a => decide (a ∈ known))

theorem has_all_sound (known required : List Atom) (h : hasAll known required = true) :
    ∀ a ∈ required, a ∈ known := by
  intro a ha
  exact of_decide_eq_true (List.all_eq_true.mp h a ha)

def canFire (t : Theory) (known : List Atom) (r : Rule) : Bool :=
  decide (r ∈ t.rules) && hasAll known r.premises

def validTrace (t : Theory) : List Atom → List Rule → Bool
  | _, [] => true
  | known, r :: rest => canFire t known r && validTrace t (r.conclusion :: known) rest

def frontier : List Atom → List Rule → List Atom
  | known, [] => known
  | known, r :: rest => frontier (r.conclusion :: known) rest

theorem firing_sound {t : Theory} {known : List Atom} {r : Rule}
    (hs : Supported t known) (h : canFire t known r = true) : Derives t r.conclusion := by
  simp only [canFire, Bool.and_eq_true, decide_eq_true_eq] at h
  exact Derives.applyRule h.1 (fun a ha => hs a (has_all_sound known r.premises h.2 a ha))

theorem trace_sound {t : Theory} (trace : List Rule) (known : List Atom)
    (hs : Supported t known) (hv : validTrace t known trace = true) :
    Supported t (frontier known trace) := by
  induction trace generalizing known with
  | nil => exact hs
  | cons r rest ih =>
    have h : canFire t known r = true ∧ validTrace t (r.conclusion :: known) rest = true :=
      by simpa only [validTrace, Bool.and_eq_true] using hv
    apply ih (r.conclusion :: known) ?_ h.2
    intro a ha
    rcases List.mem_cons.mp ha with he | hm
    · subst a
      exact firing_sound hs h.1
    · exact hs a hm

def checkProof (t : Theory) (trace : List Rule) (goal : Atom) : Bool :=
  validTrace t t.facts trace && decide (goal ∈ frontier t.facts trace)

theorem checked_proof_derives {t : Theory} {trace : List Rule} {goal : Atom}
    (h : checkProof t trace goal = true) : Derives t goal := by
  have parts := h
  simp only [checkProof, Bool.and_eq_true] at parts
  exact trace_sound trace t.facts (fun _ ha => Derives.premise ha) parts.1 goal
    (of_decide_eq_true parts.2)

theorem checked_proof_entails {t : Theory} {trace : List Rule} {goal : Atom}
    (h : checkProof t trace goal = true) : Entails t goal :=
  derivation_sound (checked_proof_derives h)

def checkClosed (t : Theory) (known : List Atom) : Bool :=
  hasAll known t.facts && t.rules.all (fun r =>
    if hasAll known r.premises then decide (r.conclusion ∈ known) else true)

theorem checked_closed_sound {t : Theory} {known : List Atom}
    (h : checkClosed t known = true) : Closed t known := by
  have parts := h
  simp only [checkClosed, Bool.and_eq_true] at parts
  constructor
  · exact has_all_sound known t.facts parts.1
  · intro r hr hp
    have hall : hasAll known r.premises = true := by
      apply List.all_eq_true.mpr
      intro a ha
      exact decide_eq_true (hp a ha)
    have hhead := List.all_eq_true.mp parts.2 r hr
    simpa [hall] using hhead

def checkNonDerivation (t : Theory) (trace : List Rule) (goal : Atom) : Bool :=
  validTrace t t.facts trace && checkClosed t (frontier t.facts trace) &&
  !(decide (goal ∈ frontier t.facts trace))

/-- Rejection is non-entailment in this frozen theory, not biological absence. -/
theorem checked_non_derivation {t : Theory} {trace : List Rule} {goal : Atom}
    (h : checkNonDerivation t trace goal = true) : ¬Entails t goal := by
  have parts := h
  simp only [checkNonDerivation, Bool.and_eq_true] at parts
  have hc := checked_closed_sound parts.1.2
  intro he
  have hm := closed_contains_derivation hc (semantic_complete he)
  have hb : decide (goal ∈ frontier t.facts trace) = true := decide_eq_true hm
  simp [hb] at parts

/-- Fuel makes automatic search total even for cyclic theories. -/
def search (t : Theory) : Nat → List Atom → List Rule
  | 0, _ => []
  | fuel + 1, known =>
    match t.rules.find? (fun r => hasAll known r.premises && !(decide (r.conclusion ∈ known))) with
    | none => []
    | some r => r :: search t fuel (r.conclusion :: known)

theorem search_length_bound (t : Theory) (fuel : Nat) (known : List Atom) :
    (search t fuel known).length ≤ fuel := by
  induction fuel generalizing known with
  | zero => simp [search]
  | succ fuel ih =>
    simp only [search]
    split
    · simp
    · simp only [List.length_cons]
      exact Nat.succ_le_succ (ih _)

end MaizeLean.Horn
