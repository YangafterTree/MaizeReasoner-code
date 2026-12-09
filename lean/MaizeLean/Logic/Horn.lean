import Init

namespace MaizeLean.Horn

abbrev Atom := Nat

structure Rule where
  premises : List Atom
  conclusion : Atom
  deriving DecidableEq, Repr

structure Theory where
  facts : List Atom
  rules : List Rule
  deriving DecidableEq, Repr

/-- Proof objects are defined independently of the executable checker. -/
inductive Derives (t : Theory) : Atom → Prop where
  | premise {a} : a ∈ t.facts → Derives t a
  | applyRule {r} : r ∈ t.rules →
      (∀ a ∈ r.premises, Derives t a) → Derives t r.conclusion

/-- A model can interpret atoms arbitrarily, but respects the explicit theory. -/
def Model (t : Theory) (v : Atom → Prop) : Prop :=
  (∀ a ∈ t.facts, v a) ∧
  (∀ r ∈ t.rules, (∀ a ∈ r.premises, v a) → v r.conclusion)

def Entails (t : Theory) (a : Atom) : Prop :=
  ∀ v, Model t v → v a

theorem derivation_sound {t : Theory} {a : Atom} (h : Derives t a) : Entails t a := by
  intro v hm
  induction h with
  | premise hp => exact hm.1 _ hp
  | applyRule hr _ ih => exact hm.2 _ hr ih

/-- The canonical model establishes completeness of this positive Horn logic. -/
theorem semantic_complete {t : Theory} {a : Atom} (h : Entails t a) : Derives t a := by
  apply h (Derives t)
  constructor
  · intro b hb
    exact Derives.premise hb
  · intro r hr hp
    exact Derives.applyRule hr hp

theorem derivable_iff_entails (t : Theory) (a : Atom) :
    Derives t a ↔ Entails t a := ⟨derivation_sound, semantic_complete⟩

/-- Reuse a proved lemma only after discharging all its original premises. -/
theorem derivation_transport {source target : Theory} {a : Atom}
    (rules : ∀ r ∈ source.rules, r ∈ target.rules)
    (premises : ∀ p ∈ source.facts, Derives target p)
    (proof : Derives source a) : Derives target a := by
  induction proof with
  | premise hp => exact premises _ hp
  | applyRule hr _ ih => exact Derives.applyRule (rules _ hr) ih

theorem entailment_transport {source target : Theory} {a : Atom}
    (rules : ∀ r ∈ source.rules, r ∈ target.rules)
    (premises : ∀ p ∈ source.facts, Derives target p)
    (proof : Entails source a) : Entails target a :=
  derivation_sound (derivation_transport rules premises (semantic_complete proof))

def Supported (t : Theory) (known : List Atom) : Prop :=
  ∀ a ∈ known, Derives t a

def Closed (t : Theory) (known : List Atom) : Prop :=
  (∀ a ∈ t.facts, a ∈ known) ∧
  (∀ r ∈ t.rules, (∀ a ∈ r.premises, a ∈ known) → r.conclusion ∈ known)

theorem closed_contains_derivation {t : Theory} {known : List Atom}
    (hc : Closed t known) {a : Atom} (h : Derives t a) : a ∈ known := by
  induction h with
  | premise hp => exact hc.1 _ hp
  | applyRule hr _ ih => exact hc.2 _ hr ih

theorem saturated_frontier_exact {t : Theory} {known : List Atom}
    (hs : Supported t known) (hc : Closed t known) (a : Atom) :
    a ∈ known ↔ Entails t a := by
  constructor
  · intro ha
    exact derivation_sound (hs a ha)
  · intro ha
    exact closed_contains_derivation hc (semantic_complete ha)

end MaizeLean.Horn
