import MaizeLean.Core.Safety
import MaizeLean.Semantics.Biology
import MaizeLean.Semantics.Experiment
import MaizeLean.Checker.Trace

namespace MaizeLean.Declaration

inductive AtomKind where
  | kg_record | report | observation | assumption | candidate | bundle | scoped_effect
  deriving DecidableEq, Repr

inductive Template where
  | report_observation | homology_transfer | conjunction | projection
  | report_hypothesis
  | identity_substitution | scoped_effect | identity_symmetry | identity_transitivity
  | intervention_inference
  deriving DecidableEq, Repr

/-- A typed declaration, before any integer numbering. Attestations are external. -/
structure Atom where
  id : String
  kind : AtomKind
  claim : Option Claim := none
  effect : Option Biology.ScopedEffect := none
  members : List String := []
  scope : List String := []
  description : String := ""
  reviewed : Bool := false
  deriving DecidableEq, Repr

structure Rule where
  id : String
  template : Template
  premises : List String
  conclusion : String
  conflicts : List String := []
  position : Option Biology.Position := none
  deriving DecidableEq, Repr

inductive Codec where
  | empty
  | leaf (value : Nat)
  | branch (offset pivot : Nat) (left right : Codec)
  deriving DecidableEq, Repr

def code (tree : Codec) (id : String) : Nat :=
  match tree with
  | .empty => 0
  | .leaf value => value
  | .branch offset pivot left right =>
      if ((id.toUTF8[offset]?).getD 0).toNat < pivot then code left id else code right id

def numbered (f : String → Nat) : Nat → List String → Bool
  | _, [] => true
  | n, a :: rest => (f a == n) && numbered f (n + 1) rest

theorem numbered_sound (f : String → Nat) (xs : List String) (n : Nat)
    (h : numbered f n xs = true) : ∀ i (hi : i < xs.length), f xs[i] = n + i := by
  induction xs generalizing n with
  | nil => simp at *
  | cons a rest ih =>
      simp only [numbered, Bool.and_eq_true, beq_iff_eq] at h
      intro i hi
      cases i with
      | zero => simpa using h.1
      | succ i =>
          have ht := ih (n + 1) h.2 i (by simpa using hi)
          simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using ht

theorem numbered_unique (f : String → Nat) (xs : List String)
    (h : numbered f 0 xs = true) : xs.Nodup := by
  apply List.pairwise_iff_getElem.mpr
  intro i j hi hj hij he
  have bad := congrArg f he
  have hf := numbered_sound f xs 0 h
  rw [hf i hi, hf j hj] at bad
  omega

structure Package where
  ids : List String
  codec : Codec
  ruleCodec : Codec
  atoms : List Atom
  facts : List String
  rules : List Rule
  deriving DecidableEq, Repr

def names (p : Package) := p.ids
def encode (p : Package) (id : String) := code p.codec id
def encodingGuard (p : Package) := numbered (encode p) 0 p.ids
def lookup (p : Package) (id : String) :=
  if p.ids[encode p id]? == some id then p.atoms[encode p id]? else none
def contains (p : Package) (id : String) := p.ids[encode p id]? == some id
def decode (p : Package) (n : Nat) := ((names p)[n]?).getD ""

/-- Boolean reflection avoids constructing quadratic negative equality proofs. -/
def distinct {A : Type} [BEq A] : List A → Bool
  | [] => true
  | a :: rest => !rest.contains a && distinct rest

theorem distinct_iff {A : Type} [BEq A] [LawfulBEq A] (xs : List A) : distinct xs = true ↔ xs.Nodup := by
  induction xs with
  | nil => simp [distinct]
  | cons a rest ih => simp [distinct, ih, List.nodup_cons]

def typed (a : Atom) (k : AtomKind) : Bool := decide (a.kind = k)
def claimPair (a b : Atom) (guard : Claim → Claim → Bool) : Bool :=
  match a.claim, b.claim with
  | some x, some y => guard x y
  | _, _ => false
def claimTriple (a b c : Atom) (guard : Claim → Claim → Claim → Bool) : Bool :=
  match a.claim, b.claim, c.claim with
  | some x, some y, some z => guard x y z
  | _, _, _ => false

def hypothesisGuard (source output : Claim) : Bool :=
  decide (source = output) && source.modality == .tentative

theorem hypothesis_retains_claim_and_uncertainty (source output : Claim)
    (h : hypothesisGuard source output = true) : output = source ∧ output.modality = .tentative := by
  simp only [hypothesisGuard, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact ⟨h.1.symm, h.1 ▸ h.2⟩

/-- Each guard reads the actual endpoints of this exact named rule. -/
def ruleGuard (p : Package) (r : Rule) : Bool := Id.run do
  let some out := lookup p r.conclusion | return false
  let args := r.premises.map (lookup p)
  if r.premises.isEmpty || !(distinct (r.premises.map (encode p))) then return false
  if r.position.isSome && r.template != .identity_substitution then return false
  match r.template, args with
  | .report_observation, [some a] =>
      return typed a .report && typed out .observation && a.reviewed &&
        claimPair a out observationGuard
  | .report_hypothesis, [some a] =>
      return typed a .report && typed out .candidate && a.reviewed && r.conflicts.isEmpty &&
        claimPair a out hypothesisGuard
  | .homology_transfer, [some a, some b, some c] =>
      return typed a .observation && typed b .report && typed c .assumption &&
        typed out .candidate && b.reviewed && c.scope.contains r.id &&
        r.conflicts.isEmpty && claimTriple a b out (fun x y z => transferGuard
          { observation := x, homology := y, candidate := z,
            assumption := c.description, conflictInSnapshot := !r.conflicts.isEmpty })
  | .intervention_inference, [some a, some b, some c] =>
      return typed a .observation && typed b .observation && typed c .assumption &&
        typed out .candidate && c.scope.contains r.id && r.conflicts.isEmpty &&
        claimTriple a b out (fun x y z => Experiment.interventionGuard x y z c.description false)
  | .identity_substitution, [some a, some b] =>
      let some pos := r.position | return false
      return typed a .observation && typed b .observation && typed out .observation &&
        r.conflicts.isEmpty && claimTriple a b out (fun x y z => Biology.identityRewriteGuard x y z pos)
  | .identity_symmetry, [some a] =>
      return typed a .observation && typed out .observation && r.conflicts.isEmpty &&
        claimPair a out Biology.identitySymmetryGuard
  | .identity_transitivity, [some a, some b] =>
      return typed a .observation && typed b .observation && typed out .observation &&
        r.conflicts.isEmpty && claimTriple a b out Biology.identityTransitivityGuard
  | .scoped_effect, [some a] =>
      match a.claim, out.claim, out.effect with
      | some x, some y, some e =>
          return typed a .observation && typed out .scoped_effect && decide (x = y) &&
            decide (e.origin = y) && Biology.effectGuard x e
      | _, _, _ => return false
  | .conjunction, _ =>
      return typed out .bundle && decide (out.members = r.premises) &&
        r.premises.all (contains p)
  | .projection, [some a] => return typed a .bundle && a.members.contains r.conclusion
  | _, _ => return false

def refs (p : Package) : Bool :=
  p.facts.all (contains p) && p.rules.all (fun r =>
    r.premises.all (contains p) && contains p r.conclusion)

def atomGuard (p : Package) (a : Atom) : Bool :=
  !a.id.isEmpty && (match a.kind with
  | .report | .observation | .candidate | .scoped_effect => a.claim.isSome
  | _ => true) &&
  (if a.kind == .candidate then a.claim.any (fun c => c.modality == .tentative) else true) &&
  (if a.kind == .scoped_effect then a.effect.isSome else a.effect.isNone) &&
  a.members.all (contains p) &&
  (if a.kind == .assumption then !a.description.isEmpty &&
    a.scope.all (fun id => (p.rules.map Rule.id).contains id) else true)

def requestGuard (p : Package) (allowed : List String) (goal : String) : Bool :=
  decide (p.ids = p.atoms.map Atom.id) && !(names p).isEmpty && encodingGuard p &&
  numbered (code p.ruleCodec) 0 (p.rules.map Rule.id) && refs p && p.atoms.all (atomGuard p) &&
  p.facts.all (fun id => (lookup p id).any (fun a => a.kind == .report || a.kind == .kg_record)) &&
  distinct (allowed.map (encode p)) && allowed.all (fun id => (lookup p id).any (fun a => a.kind == .assumption)) &&
  contains p goal && p.rules.all (ruleGuard p)

def compileRule (p : Package) (r : Rule) : Horn.Rule :=
  { premises := r.premises.map (encode p), conclusion := encode p r.conclusion }

def compile (p : Package) (allowed : List String) : Horn.Theory :=
  { facts := (p.facts ++ allowed).map (encode p), rules := p.rules.map (compileRule p) }

/-- Named declaration semantics is independent of the integer proof checker. -/
inductive Derives (p : Package) (allowed : List String) : String → Prop where
  | premise {id} : id ∈ p.facts ++ allowed → Derives p allowed id
  | applyRule {r} : r ∈ p.rules →
      (∀ id ∈ r.premises, Derives p allowed id) → Derives p allowed r.conclusion

def Model (p : Package) (allowed : List String) (v : String → Prop) : Prop :=
  (∀ id ∈ p.facts ++ allowed, v id) ∧
  (∀ r ∈ p.rules, (∀ id ∈ r.premises, v id) → v r.conclusion)

def Entails (p : Package) (allowed : List String) (id : String) : Prop :=
  ∀ v, Model p allowed v → v id

theorem named_sound {p : Package} {allowed : List String} {id : String}
    (h : Derives p allowed id) : Entails p allowed id := by
  intro v hm
  induction h with
  | premise hp => exact hm.1 _ hp
  | applyRule hr _ ih => exact hm.2 _ hr ih

theorem named_complete {p : Package} {allowed : List String} {id : String}
    (h : Entails p allowed id) : Derives p allowed id := by
  apply h (Derives p allowed)
  exact ⟨fun _ hp => .premise hp, fun _ hr hp => .applyRule hr hp⟩

theorem decode_encode {p : Package} {id : String} (he : encodingGuard p = true) (h : id ∈ names p) :
    decode p (encode p id) = id := by
  rcases List.mem_iff_getElem.mp h with ⟨i, hi, hget⟩
  have hii : i < p.ids.length := hi
  have hget' : p.ids[i] = id := hget
  have hf := numbered_sound (encode p) p.ids 0 he i hii
  simp only [Nat.zero_add] at hf
  rw [hget'] at hf
  change (p.ids[encode p id]?).getD "" = id
  rw [hf, List.getElem?_eq_getElem hii]
  exact hget'

theorem encoding_injective {p : Package} {a b : String}
    (hp : encodingGuard p = true) (ha : a ∈ names p) (hb : b ∈ names p) (h : encode p a = encode p b) : a = b := by
  have he := congrArg (decode p) h
  simpa [decode_encode hp ha, decode_encode hp hb] using he

theorem compile_forward {p : Package} {allowed : List String} {id : String}
    (h : Derives p allowed id) : Horn.Derives (compile p allowed) (encode p id) := by
  induction h with
  | premise hp => exact .premise (List.mem_map.mpr ⟨_, hp, rfl⟩)
  | @applyRule r hr _ ih =>
      apply Horn.Derives.applyRule (r := compileRule p r) (List.mem_map.mpr ⟨r, hr, rfl⟩)
      intro n hn
      rcases List.mem_map.mp hn with ⟨s, hs, he⟩
      rw [← he]
      exact ih s hs

theorem compile_backward {p : Package} {allowed : List String}
    (encoding : encodingGuard p = true)
    (hf : ∀ id ∈ p.facts ++ allowed, id ∈ names p)
    (hr : ∀ r ∈ p.rules, (∀ id ∈ r.premises, id ∈ names p) ∧ r.conclusion ∈ names p)
    {n : Nat} (h : Horn.Derives (compile p allowed) n) :
    Derives p allowed (decode p n) := by
  induction h with
  | premise hp =>
      rcases List.mem_map.mp hp with ⟨s, hs, he⟩
      rw [← he, decode_encode encoding (hf s hs)]
      exact .premise hs
  | @applyRule r hm _ ih =>
      rcases List.mem_map.mp hm with ⟨s, hs, he⟩
      subst r
      rw [show (compileRule p s).conclusion = encode p s.conclusion from rfl,
          decode_encode encoding (hr s hs).2]
      apply Derives.applyRule hs
      intro id hid
      have hi := ih (encode p id) (List.mem_map.mpr ⟨id, hid, rfl⟩)
      rw [decode_encode encoding ((hr s hs).1 id hid)] at hi
      exact hi

theorem compilation_correct {p : Package} {allowed : List String} {id : String}
    (he : encodingGuard p = true)
    (hf : ∀ s ∈ p.facts ++ allowed, s ∈ names p)
    (hr : ∀ r ∈ p.rules, (∀ s ∈ r.premises, s ∈ names p) ∧ r.conclusion ∈ names p)
    (hg : id ∈ names p) :
    Horn.Entails (compile p allowed) (encode p id) ↔ Entails p allowed id := by
  constructor
  · intro h
    have hn := compile_backward he hf hr (Horn.semantic_complete h)
    rw [decode_encode he hg] at hn
    exact named_sound hn
  · intro h
    exact Horn.derivation_sound (compile_forward (named_complete h))

theorem contains_sound {p : Package} {id : String} (h : contains p id = true) : id ∈ names p := by
  simp only [contains, beq_iff_eq] at h
  rcases List.getElem?_eq_some_iff.mp h with ⟨hi, he⟩
  exact List.mem_iff_getElem.mpr ⟨_, hi, he⟩

theorem checked_compilation_correct {p : Package} {allowed : List String} {id : String}
    (he : encodingGuard p = true)
    (hf : (p.facts ++ allowed).all (contains p) = true)
    (hr : refs p = true) (hg : contains p id = true) :
    Horn.Entails (compile p allowed) (encode p id) ↔ Entails p allowed id := by
  apply compilation_correct he
  · intro s hs
    exact contains_sound (List.all_eq_true.mp hf s hs)
  · intro r hs
    have hr' := hr
    simp only [refs, Bool.and_eq_true] at hr'
    have parts := List.all_eq_true.mp hr'.2 r hs
    simp only [Bool.and_eq_true] at parts
    constructor
    · intro s hsp
      exact contains_sound (List.all_eq_true.mp parts.1 s hsp)
    · exact contains_sound parts.2
  · exact contains_sound hg

theorem checked_rules_legal {p : Package} {allowed : List String} {goal : String}
    (h : requestGuard p allowed goal = true) :
    ∀ r ∈ p.rules, ruleGuard p r = true := by
  simp only [requestGuard, Bool.and_eq_true] at h
  exact List.all_eq_true.mp h.2

end MaizeLean.Declaration
