import PredicateContract
namespace MaizeBridge
open MaizePredicates

inductive Kind where
  | gene | protein | molecular | process | pathway | complex | family | context | unknown
  deriving DecidableEq, Repr, BEq
inductive Status where
  | established | hypothetical | unknown
  deriving DecidableEq, Repr, BEq
inductive Basis where
  | compatible | incompatible | unknown | qualified
  deriving DecidableEq, Repr, BEq
inductive Vote where
  | accept | reject | unused | unknown
  deriving DecidableEq, Repr, BEq
inductive Rule where
  | upstream | downstream | response | pathway | complex | family | none
  deriving DecidableEq, Repr, BEq
/-- Reviewed finite scopes share an axis and use stable member identifiers. -/
inductive Metric where
  | unknown
  | scope (axis : String) (members : List String)
  deriving DecidableEq, Repr, BEq
inductive ScopeRelation where
  | unknown | same | source_narrower | source_broader | disjoint
  deriving DecidableEq, Repr, BEq
inductive IdentityClass where
  | verified | inferred | confused | unknown
  deriving DecidableEq, Repr, BEq
structure Fact where
  id : String
  step : Nat
  subject : Nat
  object : Nat
  predicate : Raw
  status : Status
  native : Bool := false
  identityClass : IdentityClass := .verified
  identityBinding : String := ""
  familyTransfer : Bool := false
  typedTransport : Bool := false
  perturbationSpecified : Bool := false
  perturbationActor : Option Nat := none
  perturbationKind : String := "unknown"
  evidenceBinding : String
  deriving DecidableEq, Repr
structure Join where
  index : Nat
  continuity : Basis
  context : Basis
  vote : Vote
  rule : Rule
  leftFact : String
  rightFact : String
  evidenceBinding : String
  qualifiedCrossContext : Bool := false
  qualifiedBoundary : Bool := false
  contextConflict : Bool := false
  bridgeContext : Option Basis := none
  deriving DecidableEq, Repr
structure Input where
  inputBinding : String
  sourceValid : Bool
  kinds : List Kind
  facts : List Fact
  joins : List Join
  scope : Vote
  includedProperty : Bool
  allowProcessOuters : Bool := true
  observedMetric : Metric := .unknown
  requestedMetric : Metric := .unknown
  metricRelation : ScopeRelation := .unknown
  metricEvidenceBinding : String := ""
  deriving DecidableEq, Repr
structure Edge where
  start : Nat
  stop : Nat
  grade : Nat
  direction : Nat
  neutral : Bool
  premiseIds : List String := []
  factor : Option Nat := none
  rule : Rule := .none
  deriving DecidableEq, Repr

def kind (r : Input) (i : Nat) : Kind := r.kinds[i]?.getD .unknown
def carrier (k : Kind) : Bool :=
  match k with
  | .gene | .protein | .molecular | .process | .pathway | .complex => true
  | _ => false
def molecular (k : Kind) : Bool := k == .gene || k == .protein || k == .molecular
def outer (r : Input) (k : Kind) : Bool :=
  molecular k || (r.allowProcessOuters && carrier k)
def bound (f : Fact) : Bool := !f.id.isEmpty && !f.evidenceBinding.isEmpty
def endpoints (f : Fact) : Bool :=
  (f.subject == f.step && f.object == f.step + 1) ||
  (f.object == f.step && f.subject == f.step + 1)
def perturbationReady (f : Fact) : Bool :=
  f.perturbationSpecified && f.perturbationActor == some f.subject &&
    ["loss_of_function", "gain_of_function", "overexpression", "knockout", "knockdown",
     "inhibition", "mutation", "treatment", "ablation"].contains f.perturbationKind
def uncertain (r : Input) (f : Fact) : Bool :=
  f.identityClass == .unknown || f.predicate == .UNKNOWN || f.status == .unknown ||
  kind r f.subject == .unknown || kind r f.object == .unknown ||
  (f.predicate == .PERTURBATION_AFFECTS && !perturbationReady f)

def familyPair (r : Input) (possible : Bool) (f : Fact) : Bool :=
  let a := kind r f.subject
  let b := kind r f.object
  let member := fun k => molecular k || (possible && k == .unknown)
  (a == .family && member b) || (b == .family && member a)

def familyTransfer (r : Input) (possible : Bool) (f : Fact) : Bool :=
  bound f && endpoints f && f.identityClass != .confused && familyPair r possible f &&
    ((f.familyTransfer && f.identityClass == .inferred && !f.identityBinding.isEmpty) ||
      (possible && (f.predicate == .UNKNOWN ||
        (f.identityClass == .unknown && (f.native || f.predicate == .IDENTITY_INFERRED)))))

def familyCarrier (r : Input) (possible : Bool) (i : Nat) : Bool :=
  kind r i == .family && r.facts.any (fun f =>
    (f.subject == i || f.object == i) && familyTransfer r possible f)

def factCarrier (r : Input) (possible : Bool) (i : Nat) : Bool :=
  carrier (kind r i) || familyCarrier r possible i

def effectLike (f : Fact) : Bool :=
  [Family.effect, .predictedEffect].contains (MaizePredicates.family f.predicate)

def effectReady (f : Fact) : Bool :=
  ((MaizePredicates.family f.predicate == .effect && f.status == .established) ||
    (MaizePredicates.family f.predicate == .predictedEffect && f.status == .hypothetical)) &&
    (f.predicate != .PERTURBATION_AFFECTS || perturbationReady f)

def atomCore (r : Input) (possible : Bool) (f : Fact) : List Edge := Id.run do
  if !bound f || !endpoints f then return []
  let pair := [{ start := f.step, stop := f.step + 1, grade := 1, direction := 0, neutral := false : Edge }]
  if f.identityClass == .confused then return []
  if f.native then
    if f.identityClass == .unknown then return if possible then pair else []
    if f.identityBinding.isEmpty then return if possible then pair else []
    if f.identityClass == .inferred then return pair
    return [{ start := f.step, stop := f.step + 1, grade := 4, direction := 0, neutral := true }]
  let fam := MaizePredicates.family f.predicate
  if f.predicate == .IDENTITY_INFERRED && !(molecular (kind r f.subject) && molecular (kind r f.object)) &&
      !familyTransfer r possible f then return []
  if [Family.pathway, .complex, .family, .response, .scopedNull].contains fam then return []
  if fam == .context && !(f.predicate == .DEVELOPMENTAL_PART_OF && f.step + 2 == r.kinds.length) then return []
  if uncertain r f then return if possible then pair else []
  match MaizePredicates.family f.predicate with
  | .effect =>
    if f.status != .established ||
       (f.predicate == .PERTURBATION_AFFECTS && !perturbationReady f) then
      return if possible then pair else []
    if !(factCarrier r possible f.subject && factCarrier r possible f.object) then return []
    let grade := if kind r f.subject == .family || kind r f.object == .family then 1 else 3
    return [{ start := f.step, stop := f.step + 1, grade := grade, direction := if f.subject == f.step then 1 else 2, neutral := false }]
  | .specificPair | .similarity =>
    if f.status != .established then return if possible then pair else []
    return [{ start := f.step, stop := f.step + 1, grade := if MaizePredicates.family f.predicate == .specificPair then 2 else 1, direction := 0, neutral := false }]
  | .predictedEffect =>
    if !(factCarrier r possible f.subject && factCarrier r possible f.object) then return []
    if f.status == .hypothetical || possible then
      return [{ start := f.step, stop := f.step + 1, grade := 1, direction := if f.subject == f.step then 1 else 2, neutral := false }]
    return []
  | .predictedPair =>
    return if f.status == .hypothetical || possible then pair else []
  | .identity | .geneProduct =>
    let a := kind r f.subject
    let b := kind r f.object
    let typed := if f.predicate == .GENE_PRODUCT_MAPPING then a == .gene && b == .protein
                 else a == b && (a == .gene || a == .protein)
    if f.status == .established && f.typedTransport && typed then
      return [{ start := f.step, stop := f.step + 1, grade := 4, direction := 0, neutral := true }]
    return if possible then pair else []
  | _ =>
    if f.predicate == .DEVELOPMENTAL_PART_OF && f.step + 2 == r.kinds.length then
      if f.subject == f.step && f.object == f.step + 1 &&
          f.status == .established && r.scope == .accept then
        return [{ start := f.step, stop := f.step + 1, grade := 4, direction := 0, neutral := true }]
      return if possible then pair else []
    return []

def atom (r : Input) (possible : Bool) (f : Fact) : List Edge :=
  (atomCore r possible f).map (fun e => { e with start := f.step, stop := f.step + 1, premiseIds := [f.id], grade := (if f.identityClass == .inferred then min e.grade 1 else e.grade) })

theorem inferred_atom_is_capped (r : Input) (possible : Bool) (f : Fact)
    (h : f.identityClass = .inferred) (e : Edge) (he : e ∈ atom r possible f) :
    e.grade <= 1 := by
  obtain ⟨a, _, ha⟩ := List.mem_map.mp he
  rw [← ha]
  have hb : (IdentityClass.inferred == IdentityClass.inferred) = true := by decide
  simpa [h, hb] using Nat.min_le_right a.grade 1

theorem confused_atom_is_empty (r : Input) (possible : Bool) (f : Fact)
    (h : f.identityClass = .confused) : atom r possible f = [] := by
  have hb : (IdentityClass.confused == IdentityClass.confused) = true := by decide
  simp [atom, atomCore, h, hb]

def expected (l h : Fact) (up : Bool) : Bool :=
  let m := l.step + 1
  if up then l.subject == m && l.object == l.step &&
    h.subject == m && h.object == h.step + 1
  else l.subject == l.step && l.object == m &&
    h.subject == h.step + 1 && h.object == m

def sharedRule (r : Input) (l h : Fact) : Rule :=
  let factor := kind r (l.step + 1)
  if !(outer r (kind r l.step) && outer r (kind r (h.step + 1))) ||
      l.status == .unknown || h.status == .unknown then .none
  else if effectReady l && effectReady h && carrier factor then
    if expected l h true then .upstream
    else if expected l h false then .downstream else .none
  else if expected l h false && l.predicate == h.predicate then
    if l.predicate == .RESPONDS_TO && carrier factor then .response
    else if !(molecular (kind r l.step) && molecular (kind r (h.step + 1))) then .none
    else if l.predicate == .PARTICIPATES_IN_PATHWAY && factor == .pathway then .pathway
    else if l.predicate == .MEMBER_OF_COMPLEX && factor == .complex then .complex
    else if l.predicate == .MEMBER_OF_GENE_FAMILY && factor == .family then .family
    else .none
  else .none

def joinAt (r : Input) (i : Nat) : Option Join := r.joins.find? (fun j => j.index == i)
def biologicalWindow (r : Input) (i : Nat) : Bool :=
  r.facts.any (fun f => !f.native && f.step + 1 == i) &&
  r.facts.any (fun f => !f.native && f.step == i)
def pairJoin (r : Input) (l h : Fact) : Option Join :=
  r.joins.find? (fun j => j.index == l.step + 1 && j.leftFact == l.id && j.rightFact == h.id)

def pairBasis (j : Join) : Basis :=
  if j.contextConflict then .incompatible
  else if j.qualifiedCrossContext then .compatible
  else j.bridgeContext.getD j.context
def sharedShapePossible (r : Input) (l h : Fact) : Bool :=
  if l.predicate == .UNKNOWN || h.predicate == .UNKNOWN then true
  else
    let factor := kind r (l.step + 1)
    let outers := [kind r l.step, kind r (h.step + 1)]
    let outerPossible := outers.all (fun k => outer r k || k == .unknown)
    let factorPossible := carrier factor || factor == .unknown
    if effectLike l && effectLike h then
      (expected l h true || expected l h false) && factorPossible && outerPossible
    else if l.predicate != h.predicate || !expected l h false then false
    else if l.predicate == .RESPONDS_TO then factorPossible && outerPossible
    else
      let target : Option Kind :=
        if l.predicate == .PARTICIPATES_IN_PATHWAY then some .pathway
        else if l.predicate == .MEMBER_OF_COMPLEX then some .complex
        else if l.predicate == .MEMBER_OF_GENE_FAMILY then some .family else none
      target.any (fun k => (factor == k || factor == .unknown) &&
        outers.all (fun o => molecular o || o == .unknown))
def sharedCore (r : Input) (possible : Bool) (l h : Fact) : List Edge := Id.run do
  if !bound l || !bound h || !endpoints l || !endpoints h || h.step != l.step + 1 then return []
  if l.identityClass == .confused || h.identityClass == .confused then return []
  if (l.identityClass == .unknown || h.identityClass == .unknown) && !possible then return []
  let eligible := fun f : Fact => !f.native &&
    [Family.effect, .predictedEffect, .pathway, .complex, .family, .response, .unknown].contains (MaizePredicates.family f.predicate)
  if !(eligible l && eligible h) then return []
  if !sharedShapePossible r l h then return []
  let rule := sharedRule r l h
  let j := pairJoin r l h
  if j.any (fun frame => pairBasis frame == .incompatible) then return []
  if rule == .none then
    if possible && (uncertain r l || uncertain r h) then
      return [{ start := l.step, stop := h.step + 1, grade := 1, direction := 0, neutral := false }]
    return []

  let baseGrade := if rule == .pathway && l.status == .established && h.status == .established then 2 else 1
  let grade := if l.identityClass == .inferred || h.identityClass == .inferred || j.any (fun frame => frame.context == .qualified || frame.qualifiedCrossContext) then min 1 baseGrade else baseGrade
  let e := [{ start := l.step, stop := h.step + 1, grade := grade, direction := 0, neutral := false : Edge }]
  match j with
  | none => return if possible then e else []
  | some frame =>
    if frame.evidenceBinding.isEmpty then return if possible then e else []
    if pairBasis frame == .compatible || (possible && pairBasis frame == .unknown) then return e
    return []

def shared (r : Input) (possible : Bool) (l h : Fact) : List Edge :=
  if h.step != l.step + 1 then [] else
  (sharedCore r possible l h).map (fun e =>
    { e with start := l.step, stop := h.step + 1, premiseIds := [l.id, h.id], factor := some (l.step + 1), rule := sharedRule r l h })

def edges (r : Input) (possible : Bool) : List Edge :=
  r.facts.flatMap (atom r possible) ++
    r.facts.flatMap (fun l => r.facts.flatMap (shared r possible l))

structure State where
  index : Nat
  grade : Nat
  direction : Nat
  neutral : Bool
  deriving DecidableEq, Repr

def boundary (r : Input) (possible : Bool) (s : State) (e : Edge) : Bool :=
  if s.index == 0 then true
  else if s.neutral && e.neutral then true
  else
    let typed := carrier (kind r s.index) || familyCarrier r possible s.index || (possible && kind r s.index == .unknown)
    let compatible := match joinAt r s.index with
      | none => !biologicalWindow r s.index || possible
      | some j => if possible then j.context != .incompatible && j.continuity != .incompatible
                  else (j.context == .compatible || (j.context == .qualified && j.qualifiedBoundary)) && j.continuity == .compatible
    typed && compatible

def qualifiedAt (r : Input) (i : Nat) : Bool :=
  i > 0 && (joinAt r i).any (fun j => j.context == .qualified)
def contextGrade (r : Input) (s : State) (e : Edge) : Nat :=
  let grade := min s.grade e.grade
  if (s.index > 0 && kind r s.index == .family) || (qualifiedAt r s.index && grade < 4) then min 1 grade else grade
theorem qualified_context_grade_cap (r : Input) (s : State) (e : Edge)
    (h : qualifiedAt r s.index = true) (bio : min s.grade e.grade < 4) :
    contextGrade r s e <= 1 := by
  simpa [contextGrade, h, bio] using (Nat.min_le_left 1 (min s.grade e.grade))

def advance (r : Input) (possible : Bool) (s : State) (e : Edge) : List State :=
  if s.index ≥ r.kinds.length then []
  else if e.start != s.index || e.stop <= e.start || e.stop >= r.kinds.length ||
     !boundary r possible s e then []
  else if !e.neutral && e.direction != 0 && s.direction != 0 && e.direction != s.direction then []
  else [{ index := e.stop, grade := contextGrade r s e,
          direction := if e.neutral then s.direction else e.direction, neutral := e.neutral }]

def walk (r : Input) (possible : Bool) (es : List Edge) : Nat -> List State -> List State
  | 0, states => states
  | fuel + 1, states =>
    let next := states.flatMap (fun s => es.flatMap (advance r possible s))
    states ++ walk r possible es fuel next

def terminalStates (r : Input) (possible : Bool) : List State :=
  (walk r possible (edges r possible) r.kinds.length
    [{ index := 0, grade := 4, direction := 0, neutral := true }]).filter
      (fun s => s.index + 1 == r.kinds.length && s.grade <= 3 && s.grade > 0)

inductive Verdict where
  | accepted (grade : Nat) | rejected | error
  deriving DecidableEq, Repr

private def validId (s : String) : Bool :=
  match s.toList with
  | [] => false
  | first :: rest => !first.isWhitespace && !(rest.getLastD first).isWhitespace

private def validMembers (xs : List String) : Bool :=
  !xs.isEmpty && xs.all validId && decide xs.Nodup

/-- Compare finite scopes on the same axis. A partial overlap has no supported
    scope relation. The caller supplies the reviewed scope memberships. -/
def compareScopes (observed requested : Metric) : Option ScopeRelation :=
  match observed, requested with
  | .scope axis xs, .scope other ys =>
    if !validId axis || axis != other || !validMembers xs || !validMembers ys then none
    else if xs.all ys.contains then
      some (if ys.all xs.contains then .same else .source_narrower)
    else if ys.all xs.contains then some .source_broader
    else if xs.any ys.contains then none
    else some .disjoint
  | _, _ => none

/-- An omitted comparison and an incomplete explicit comparison are distinct. -/
def metricContractValid (r : Input) : Bool :=
  match r.observedMetric, r.requestedMetric with
  | .unknown, .unknown => r.metricRelation == .unknown && r.metricEvidenceBinding.isEmpty
  | observed, requested =>
    validId r.metricEvidenceBinding && compareScopes observed requested == some r.metricRelation

def scopeBlocked (r : Input) : Bool :=
  r.metricRelation == .source_broader || r.metricRelation == .disjoint

def normalize (r : Input) : Verdict :=
  if !r.sourceValid || r.inputBinding.isEmpty || r.kinds.length < 2 || !metricContractValid r then .error
  else if r.scope == .reject || scopeBlocked r then .rejected
  else
    let admitted := terminalStates r false
    if r.scope == .accept && !admitted.isEmpty then
      .accepted (admitted.foldl (fun g s => max g s.grade) 0)
    else if (terminalStates r true).isEmpty then .rejected
    else .error

def Judgment (r : Input) (v : Verdict) : Prop := normalize r = v
instance (r : Input) (v : Verdict) : Decidable (Judgment r v) :=
  inferInstanceAs (Decidable (normalize r = v))

theorem no_possible_derivation_rejects (r : Input)
    (h : r.sourceValid = true) (hb : r.inputBinding.isEmpty = false)
    (hn : Not (r.kinds.length < 2)) (hm : metricContractValid r = true) (hs : r.scope = .accept)
    (ha : (terminalStates r false).isEmpty = true)
    (hp : (terminalStates r true).isEmpty = true) : Judgment r .rejected := by
  simp [Judgment, normalize, h, hb, hn, hm, hs, ha, hp]

theorem unique_result (r : Input) (a b : Verdict)
    (ha : Judgment r a) (hb : Judgment r b) : a = b := ha.symm.trans hb

/- Local closure is a finite rule-obligation contract, independent of the final
   reachability result. It requires no unclassified local possibility and no
   undecided boundary. It does not assume acceptance, rejection, or source truth. -/
structure LocallyClosed (r : Input) : Prop where
  source : r.sourceValid = true
  binding : r.inputBinding.isEmpty = false
  length : Not (r.kinds.length < 2)
  metric : metricContractValid r = true
  scope : r.scope = .accept ∨ r.scope = .reject
  localRules : edges r true = edges r false
  boundaries : ∀ s e, s.index < r.kinds.length → boundary r true s e = boundary r false s e

def boundaryClosed (r : Input) : Bool :=
  (List.range r.kinds.length).all (fun i => [false, true].all (fun sn =>
    [false, true].all (fun en =>
      let s : State := { index := i, grade := 4, direction := 0, neutral := sn }
      let e : Edge := { start := i, stop := i + 1, grade := 1, direction := 0, neutral := en }
      decide (boundary r true s e = boundary r false s e))))

theorem boundary_closed_sound (r : Input) (h : boundaryClosed r = true)
    (s : State) (e : Edge) (hi : s.index < r.kinds.length) :
    boundary r true s e = boundary r false s e := by
  have hindex := List.all_eq_true.mp h s.index (List.mem_range.mpr hi)
  have hsn : s.neutral ∈ [false, true] := by cases s.neutral <;> simp
  have hen : e.neutral ∈ [false, true] := by cases e.neutral <;> simp
  have hstate := List.all_eq_true.mp hindex s.neutral hsn
  have hedge := List.all_eq_true.mp hstate e.neutral hen
  simpa [boundary] using (of_decide_eq_true hedge)

def checkClosed (r : Input) : Bool :=
  r.sourceValid && !r.inputBinding.isEmpty && decide (2 ≤ r.kinds.length) && metricContractValid r &&
  decide (r.scope = .accept ∨ r.scope = .reject) &&
  decide (edges r true = edges r false) && boundaryClosed r

theorem check_closed_sound (r : Input) (h : checkClosed r = true) : LocallyClosed r := by
  have parts := h
  simp only [checkClosed, Bool.and_eq_true, decide_eq_true_eq] at parts
  rcases parts with ⟨⟨⟨⟨⟨⟨hs, hb⟩, hn⟩, hm⟩, hscope⟩, he⟩, hboundary⟩
  have binding : r.inputBinding.isEmpty = false := by
    cases empty : r.inputBinding.isEmpty <;> simp_all
  exact ⟨hs, binding, Nat.not_lt.mpr hn, hm, hscope, he, boundary_closed_sound r hboundary⟩

theorem advance_mode_irrelevant (r : Input)
    (h : ∀ s e, s.index < r.kinds.length → boundary r true s e = boundary r false s e) (s : State) (e : Edge) :
    advance r true s e = advance r false s e := by
  by_cases hi : s.index < r.kinds.length
  · simp only [advance, h s e hi]
  · simp [advance, Nat.le_of_not_gt hi]

theorem walk_mode_irrelevant (r : Input) (es : List Edge)
    (h : ∀ s e, s.index < r.kinds.length → boundary r true s e = boundary r false s e) (fuel : Nat) (states : List State) :
    walk r true es fuel states = walk r false es fuel states := by
  induction fuel generalizing states with
  | zero => rfl
  | succ fuel ih =>
    simp only [walk]
    have next : states.flatMap (fun s => es.flatMap (advance r true s)) =
        states.flatMap (fun s => es.flatMap (advance r false s)) := by
      have same : advance r true = advance r false :=
        funext (fun s => funext (fun e => advance_mode_irrelevant r h s e))
      rw [same]
    rw [next, ih]

theorem closed_terminal_modes_equal (r : Input) (h : LocallyClosed r) :
    terminalStates r true = terminalStates r false := by
  simp only [terminalStates, h.localRules, walk_mode_irrelevant r _ h.boundaries]

theorem closed_input_never_errors (r : Input) (h : LocallyClosed r) :
    normalize r ≠ .error := by
  have modes := closed_terminal_modes_equal r h
  have aa : (Vote.accept == Vote.accept) = true := rfl
  have ar : (Vote.accept == Vote.reject) = false := rfl
  have rr : (Vote.reject == Vote.reject) = true := rfl
  rcases h.scope with hs | hs
  · cases he : (terminalStates r false).isEmpty <;>
      cases block : scopeBlocked r <;>
      simp [normalize, h.source, h.binding, h.length, h.metric, hs, aa, ar, modes, he, block]
  · simp [normalize, h.source, h.binding, h.length, h.metric, hs, rr]

theorem checked_input_never_errors (r : Input) (h : checkClosed r = true) :
    normalize r ≠ .error := closed_input_never_errors r (check_closed_sound r h)

#print axioms unique_result
#print axioms closed_input_never_errors
end MaizeBridge

namespace MaizeBridge

theorem atom_span (r : Input) (p : Bool) (f : Fact) (e : Edge)
    (he : e ∈ atom r p f) : e.start = f.step ∧ e.stop = f.step + 1 := by
  obtain ⟨a, _, h⟩ := List.mem_map.mp he
  subst e
  exact ⟨rfl, rfl⟩

theorem shared_span (r : Input) (p : Bool) (l h : Fact) (e : Edge)
    (he : e ∈ shared r p l h) :
    e.start = l.step ∧ e.stop = h.step + 1 ∧ h.step = l.step + 1 := by
  unfold shared at he
  split at he
  · simp_all
  · obtain ⟨a, _, hm⟩ := List.mem_map.mp he
    subst e
    simp_all

theorem cut_edges (r : Input) (p : Bool) (c : Nat)
    (ha : ∀ f ∈ r.facts, f.step = c → atom r p f = [])
    (hs : ∀ l ∈ r.facts, ∀ h ∈ r.facts,
      l.step = c ∨ h.step = c → shared r p l h = []) :
    ∀ e ∈ edges r p, e.start ≤ c → e.stop ≤ c := by
  intro e he hc
  rcases List.mem_append.mp he with he | he
  · obtain ⟨f, hf, he⟩ := List.mem_flatMap.mp he
    obtain ⟨hstart, hstop⟩ := atom_span r p f e he
    by_cases hfc : f.step = c
    · simp [ha f hf hfc] at he
    · omega
  · obtain ⟨l, hl, hmem⟩ := List.mem_flatMap.mp he
    obtain ⟨h, hh, he⟩ := List.mem_flatMap.mp hmem
    obtain ⟨hstart, hstop, hstep⟩ := shared_span r p l h e he
    by_cases hcut : l.step = c ∨ h.step = c
    · simp [hs l hl h hh hcut] at he
    · omega

theorem cut_walk (r : Input) (p : Bool) (es : List Edge) (c fuel : Nat)
    (he : ∀ e ∈ es, e.start ≤ c → e.stop ≤ c)
    (states : List State) (hst : ∀ s ∈ states, s.index ≤ c) :
    ∀ t ∈ walk r p es fuel states, t.index ≤ c := by
  induction fuel generalizing states with
  | zero => exact hst
  | succ fuel ih =>
    intro t ht
    rcases List.mem_append.mp ht with ht | ht
    · exact hst t ht
    · apply ih _ ?_ t ht
      intro s hnext
      obtain ⟨q, hq, hs⟩ := List.mem_flatMap.mp hnext
      obtain ⟨e, hem, hse⟩ := List.mem_flatMap.mp hs
      unfold advance at hse
      split at hse
      · simp_all
      · split at hse
        · simp_all
        · split at hse
          · simp_all
          · simp only [List.mem_singleton] at hse
            subst s
            have hi := hst q hq
            have hc : e.start = q.index := by
              by_cases h : e.start = q.index
              · exact h
              · simp [h] at *
            exact he e hem (by omega)

theorem cut_terminal_empty (r : Input) (p : Bool) (c : Nat)
    (hc : c + 1 < r.kinds.length)
    (he : ∀ e ∈ edges r p, e.start ≤ c → e.stop ≤ c) :
    terminalStates r p = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro s hs
  obtain ⟨hm, ht⟩ := List.mem_filter.mp hs
  have bound := cut_walk r p (edges r p) c r.kinds.length he
    [{ index := 0, grade := 4, direction := 0, neutral := true }]
    (by intro q hq; simp only [List.mem_singleton] at hq; subst q; exact Nat.zero_le c) s hm
  simp only [Bool.and_eq_true, beq_iff_eq] at ht
  omega

theorem cut_rejects (r : Input) (c : Nat)
    (hv : r.sourceValid = true) (hb : r.inputBinding.isEmpty = false)
    (hn : 2 ≤ r.kinds.length) (hc : c + 1 < r.kinds.length)
    (hm : metricContractValid r = true)
    (he : ∀ p e, e ∈ edges r p → e.start ≤ c → e.stop ≤ c) :
    Judgment r .rejected := by
  have ht := cut_terminal_empty r true c hc (he true)
  have hf := cut_terminal_empty r false c hc (he false)
  simp [Judgment, normalize, hv, hb, Nat.not_lt.mpr hn, hm, ht, hf]

theorem reviewed_scope_rejects (r : Input)
    (hv : r.sourceValid = true) (hb : r.inputBinding.isEmpty = false)
    (hn : Not (r.kinds.length < 2)) (hm : metricContractValid r = true)
    (hs : (r.scope == .reject || scopeBlocked r) = true) :
    Judgment r .rejected := by
  simp [Judgment, normalize, hv, hb, hn, hm, hs]

def DeadFact (f : Fact) : Prop :=
  f.identityClass = .confused ∨ (f.native = false ∧ (f.predicate = .LOCATED_AT_LOCUS ∨
    f.predicate = .NORMALIZED_TO ∨
    f.predicate = .NO_DIFFERENCE_UNDER ∨
    f.predicate = .QUANTITY_COMPARED_WITH ∨
    f.predicate = .HAS_FUNCTIONAL_ROLE ∨
    f.predicate = .IS_A ∨
    f.predicate = .SUBCLASS_OF ∨
    f.predicate = .CONTAINS_CLASS ∨
    f.predicate = .LOCATED_IN ∨
    f.predicate = .MEASURED_IN ∨
    f.predicate = .STUDIED_BY ∨
    f.predicate = .SAME_SPECIES_AS))

instance (f : Fact) : Decidable (DeadFact f) := inferInstanceAs
  (Decidable (f.identityClass = .confused ∨ (f.native = false ∧ (f.predicate = .LOCATED_AT_LOCUS ∨
    f.predicate = .NORMALIZED_TO ∨
    f.predicate = .NO_DIFFERENCE_UNDER ∨
    f.predicate = .QUANTITY_COMPARED_WITH ∨
    f.predicate = .HAS_FUNCTIONAL_ROLE ∨
    f.predicate = .IS_A ∨
    f.predicate = .SUBCLASS_OF ∨
    f.predicate = .CONTAINS_CLASS ∨
    f.predicate = .LOCATED_IN ∨
    f.predicate = .MEASURED_IN ∨
    f.predicate = .STUDIED_BY ∨
    f.predicate = .SAME_SPECIES_AS))))

theorem dead_atom (r : Input) (p : Bool) (f : Fact) (hd : DeadFact f) :
    atom r p f = [] := by
  rcases hd with hc | ⟨hn, hp⟩
  · have he : (IdentityClass.confused == IdentityClass.confused) = true := by decide
    simp [atom, atomCore, hc, he]
  · rcases hp with hp | hp | hp | hp | hp | hp | hp | hp | hp | hp | hp | hp <;>
      simp [atom, atomCore, hn, hp, MaizePredicates.family]

theorem dead_shared (r : Input) (p : Bool) (f g : Fact) (hd : DeadFact f) :
    shared r p f g = [] ∧ shared r p g f = [] := by
  rcases hd with hc | ⟨hn, hp⟩
  · have he : (IdentityClass.confused == IdentityClass.confused) = true := by decide
    simp [shared, sharedCore, hc, he]
  · rcases hp with hp | hp | hp | hp | hp | hp | hp | hp | hp | hp | hp | hp <;>
      simp [shared, sharedCore, hn, hp, MaizePredicates.family]

theorem dead_cut_rejects (r : Input) (c : Nat)
    (hv : r.sourceValid = true) (hb : r.inputBinding.isEmpty = false)
    (hn : 2 ≤ r.kinds.length) (hc : c + 1 < r.kinds.length)
    (hm : metricContractValid r = true)
    (hd : ∀ f ∈ r.facts, f.step = c → DeadFact f) :
    Judgment r .rejected := by
  apply cut_rejects r c hv hb hn hc hm
  intro p
  apply cut_edges r p c
  · intro f hf hstep
    exact dead_atom r p f (hd f hf hstep)
  · intro l hl h hh hstep
    rcases hstep with hstep | hstep
    · exact (dead_shared r p l h (hd l hl hstep)).1
    · exact (dead_shared r p h l (hd h hh hstep)).2

#print axioms dead_cut_rejects

def cutVariant (r : Input) (c : Nat) (other : List Fact)
    (joins : List Join) (scope : Vote) : Input :=
  { r with facts := r.facts.filter (fun f => f.step == c) ++
      other.filter (fun f => f.step != c), joins := joins, scope := scope }

theorem cut_variant_rejects (r : Input) (c : Nat)
    (hv : r.sourceValid = true) (hb : r.inputBinding.isEmpty = false)
    (hn : 2 ≤ r.kinds.length) (hc : c + 1 < r.kinds.length)
    (hm : metricContractValid r = true)
    (hd : ∀ f ∈ r.facts, f.step = c → DeadFact f)
    (other : List Fact) (joins : List Join) (scope : Vote) :
    Judgment (cutVariant r c other joins scope) .rejected := by
  apply dead_cut_rejects (cutVariant r c other joins scope) c hv hb hn hc hm
  intro f hf hstep
  rcases List.mem_append.mp hf with hf | hf
  · exact hd f (List.mem_filter.mp hf).1 hstep
  · have hp := (List.mem_filter.mp hf).2
    simp [hstep] at hp

#print axioms cut_variant_rejects

theorem checked_cut_variant_rejects (r : Input) (c : Nat)
    (hv : r.sourceValid = true) (hb : r.inputBinding.isEmpty = false)
    (hn : 2 ≤ r.kinds.length) (hc : c + 1 < r.kinds.length)
    (hm : metricContractValid r = true)
    (hd : (r.facts.filter (fun f => f.step == c)).all (fun f => decide (DeadFact f)) = true)
    (other : List Fact) (joins : List Join) (scope : Vote) :
    Judgment (cutVariant r c other joins scope) .rejected := by
  apply cut_variant_rejects r c hv hb hn hc hm ?_ other joins scope
  intro f hf hs
  exact of_decide_eq_true (List.all_eq_true.mp hd f
    (List.mem_filter.mpr ⟨hf, by simp [hs]⟩))

end MaizeBridge
