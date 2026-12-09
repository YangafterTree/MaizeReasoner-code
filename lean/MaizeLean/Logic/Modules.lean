import MaizeLean.Logic.Horn

namespace MaizeLean.Horn

def renameRule (f : Atom → Atom) (r : Rule) : Rule :=
  ⟨r.premises.map f, f r.conclusion⟩

def renameTheory (f : Atom → Atom) (t : Theory) : Theory :=
  ⟨t.facts.map f, t.rules.map (renameRule f)⟩

theorem renamed_model_pullback (f : Atom → Atom) (t : Theory) (v : Atom → Prop)
    (h : Model (renameTheory f t) v) : Model t (fun a => v (f a)) := by
  constructor
  · intro a ha
    exact h.1 _ (List.mem_map.mpr ⟨a, ha, rfl⟩)
  · intro r hr hp
    apply h.2 (renameRule f r) (List.mem_map.mpr ⟨r, hr, rfl⟩)
    intro a ha
    rcases List.mem_map.mp ha with ⟨b, hb, rfl⟩
    exact hp b hb

/-- Namespace import preserves existing theorems, not unproved biological facts. -/
theorem renamed_entailment (f : Atom → Atom) (t : Theory) (a : Atom)
    (h : Entails t a) : Entails (renameTheory f t) (f a) := by
  intro v hv
  exact h (fun x => v (f x)) (renamed_model_pullback f t v hv)

theorem imported_entailment (f : Atom → Atom) (source target : Theory) (a : Atom)
    (rules : ∀ r ∈ (renameTheory f source).rules, r ∈ target.rules)
    (facts : ∀ p ∈ (renameTheory f source).facts, Derives target p)
    (proof : Entails source a) : Entails target (f a) :=
  entailment_transport rules facts (renamed_entailment f source a proof)

def withPremises (t : Theory) (extra : List Atom) : Theory :=
  ⟨t.facts ++ extra, t.rules⟩

/-- Additional hypotheses must hold before a conditional proof can be used. -/
theorem conditional_discharge (t : Theory) (extra : List Atom) (a : Atom)
    (h : Entails (withPremises t extra) a) :
    ∀ v, Model t v → (∀ p ∈ extra, v p) → v a := by
  intro v hv hp
  apply h v
  constructor
  · intro b hb
    simp only [withPremises, List.mem_append] at hb
    cases hb with
    | inl hbase => exact hv.1 b hbase
    | inr hextra => exact hp b hextra
  · exact hv.2

end MaizeLean.Horn
