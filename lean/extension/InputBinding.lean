import extension.Open

namespace MaizeLean.Input

/-- An untrusted frontend may propose a JSON tree; exact rendering is checked. -/
inductive Json where
  | nil | bool (value : Bool) | number (spelling : String) | string (value : String)
  | array (items : List Json) | object (fields : List (String × Json))
  deriving Repr

def equalFuel : Nat → Json → Json → Bool
  | 0, _, _ => false
  | _+1, .nil, .nil => true
  | _+1, .bool a, .bool b => a == b
  | _+1, .number a, .number b => a == b
  | _+1, .string a, .string b => a == b
  | n+1, .array a, .array b => a.length == b.length && (a.zip b).all (fun p => equalFuel n p.1 p.2)
  | n+1, .object a, .object b => a.length == b.length && (a.zip b).all (fun p => p.1.1 == p.2.1 && equalFuel n p.1.2 p.2.2)
  | _+1, _, _ => false

instance : BEq Json where beq := equalFuel 64

def indent (depth : Nat) : String := String.ofList (List.replicate (2 * depth) ' ')

def prettyFuel : Nat → Nat → Json → String
  | 0, _, _ => "INVALID_DEPTH"
  | _+1, _, .nil => "null"
  | _+1, _, .bool v => if v then "true" else "false"
  | _+1, _, .number v => v
  | _+1, _, .string v => Open.quote v
  | _+1, _, .array [] => "[]"
  | n+1, depth, .array values => "[\n" ++ String.intercalate ",\n" (values.map (fun v => indent (depth+1) ++ prettyFuel n (depth+1) v)) ++ "\n" ++ indent depth ++ "]"
  | _+1, _, .object [] => "{}"
  | n+1, depth, .object values => "{\n" ++ String.intercalate ",\n" (values.map (fun p => indent (depth+1) ++ Open.quote p.1 ++ ": " ++ prettyFuel n (depth+1) p.2)) ++ "\n" ++ indent depth ++ "}"

def pretty (depth : Nat) (value : Json) : String := prettyFuel 64 depth value

def prettyBytesFuel : Nat → Nat → Json → List Nat
  | 0, _, _ => []
  | _+1, _, .nil => [110,117,108,108]
  | _+1, _, .bool b => if b then [116,114,117,101] else [102,97,108,115,101]
  | _+1, _, .number n => Open.stringBytes n
  | _+1, _, .string s => Open.quoteBytes s
  | _+1, _, .array [] => [91,93]
  | n+1, depth, .array values => [91,10] ++ Open.joinBytes [44,10]
      (values.map (fun v => List.replicate (2*(depth+1)) 32 ++ prettyBytesFuel n (depth+1) v)) ++ [10] ++ List.replicate (2*depth) 32 ++ [93]
  | _+1, _, .object [] => [123,125]
  | n+1, depth, .object values => [123,10] ++ Open.joinBytes [44,10]
      (values.map (fun p => List.replicate (2*(depth+1)) 32 ++ Open.quoteBytes p.1 ++ [58,32] ++ prettyBytesFuel n (depth+1) p.2)) ++ [10] ++ List.replicate (2*depth) 32 ++ [125]

def prettyBytes (value : Json) : List Nat := prettyBytesFuel 64 0 value ++ [10]

def get (name : String) : Json → Json
  | .object values => ((values.find? (fun p => p.1 == name)).map Prod.snd).getD .nil
  | _ => .nil

def items : Json → List Json | .array xs => xs | _ => []
def str : Json → Option String | .string s => some s | _ => none
def strings (xs : List String) : Json := .array (xs.map .string)
def optionalString : Option String → Json | none => .nil | some s => .string s

def digits : List Char → List Char
  | c :: rest => if c.isDigit then digits rest else c :: rest
  | [] => []

def numberGuard (spelling : String) : Bool := Id.run do
  let mut chars := spelling.toList
  if chars.head? == some '-' then chars := chars.drop 1
  match chars with
  | '0' :: rest => chars := rest
  | c :: rest =>
      if !c.isDigit || c == '0' then return false
      chars := digits rest
  | [] => return false
  if chars.head? == some '.' then
    chars := chars.drop 1
    if !(chars.head?.any Char.isDigit) then return false
    chars := digits chars
  if chars.head? == some 'e' || chars.head? == some 'E' then
    chars := chars.drop 1
    if chars.head? == some '+' || chars.head? == some '-' then chars := chars.drop 1
    if !(chars.head?.any Char.isDigit) then return false
    chars := digits chars
  return chars.isEmpty

def jsonGuardFuel : Nat → Json → Bool
  | 0, _ => false
  | _+1, .nil | _+1, .bool _ | _+1, .string _ => true
  | _+1, .number spelling => numberGuard spelling
  | n+1, .array values => values.all (jsonGuardFuel n)
  | n+1, .object fields => Declaration.distinct (fields.map Prod.fst) && fields.all (fun p => jsonGuardFuel n p.2)

def jsonGuard (value : Json) := jsonGuardFuel 64 value

def entityBinding (j : Json) (e : Entity) : Bool :=
  get "id" j == .string e.id && get "kind" j == .string (Open.kindName e.kind) &&
  get "taxon" j == optionalString e.taxon && get "assembly" j == optionalString e.assembly

def contextBinding (j : Json) (c : Context) : Bool :=
  [("taxon",c.taxon),("background",c.background),("tissue",c.tissue),("stage",c.stage),
   ("treatment",c.treatment),("dose",c.dose),("duration",c.duration),("control",c.control),("readout",c.readout)].all
    (fun p => get p.1 j == optionalString p.2)

def predicateName : Predicate → String
  | .expressionHigher => "expressionHigher" | .expressionLower => "expressionLower" | .affects => "affects"
  | .promotes => "promotes" | .suppresses => "suppresses" | .binds => "binds" | .physicallyInteracts => "physicallyInteracts"
  | .memberOf => "memberOf" | .ortholog => "ortholog" | .homolog => "homolog" | .exactIdentity => "exactIdentity"
  | .geneProduct => "geneProduct" | .scopedNoEffect => "scopedNoEffect" | .locatedIn => "locatedIn"
  | .bindsPromoterOf => "bindsPromoterOf" | .noSignificantDifference => "noSignificantDifference"
  | .readoutHigher => "readoutHigher" | .readoutLower => "readoutLower" | .upstreamOf => "upstreamOf"
  | .expressedFrom => "expressedFrom" | .overexpressionOf => "overexpressionOf" | .lossOfFunctionOf => "lossOfFunctionOf"

def claimBinding (j : Json) (c : Claim) : Bool :=
  entityBinding (get "subject" j) c.subject && entityBinding (get "object" j) c.object &&
  get "predicate" j == .string (predicateName c.predicate) && contextBinding (get "context" j) c.context &&
  get "modality" j == .string (if c.modality = .reported then "reported" else "tentative")

def readoutName : Biology.Readout → String
  | .expression => "expression" | .floweringTime => "floweringTime" | .droughtTolerance => "droughtTolerance"
def directionName : Biology.EffectDirection → String
  | .increased => "increased" | .decreased => "decreased" | .notSignificant => "notSignificant"
def effectBinding (j : Json) (effect : Biology.ScopedEffect) : Bool :=
  get "readout" j == .string (readoutName effect.readout) &&
  get "direction" j == .string (directionName effect.direction) &&
  get "intervention" j == effect.intervention.elim .nil (fun _ => .string "overexpression") &&
  get "photoperiod" j == effect.photoperiod.elim .nil (fun v => .string (if v = .longDay then "longDay" else "shortDay"))

def atomKindName : Declaration.AtomKind → String
  | .kg_record => "kg_record" | .report => "report" | .observation => "observation" | .assumption => "assumption"
  | .candidate => "candidate" | .bundle => "bundle" | .scoped_effect => "scoped_effect"
def templateName : Declaration.Template → String
  | .report_observation => "report_observation" | .homology_transfer => "homology_transfer"
  | .report_hypothesis => "report_hypothesis"
  | .conjunction => "conjunction" | .projection => "projection" | .identity_substitution => "identity_substitution"
  | .scoped_effect => "scoped_effect" | .identity_symmetry => "identity_symmetry" | .identity_transitivity => "identity_transitivity"
  | .intervention_inference => "intervention_inference"

def listBinding (j : Json) (xs : List String) : Bool :=
  match j with | .nil => xs.isEmpty | _ => j == strings xs

/-- Review receipts remain external attestations; the source metadata is retained. -/
def atomBinding (j : Json) (atom : Declaration.Atom) : Bool :=
  get "id" j == .string atom.id && get "kind" j == .string (atomKindName atom.kind) &&
  (match atom.claim with | none => get "claim" j == .nil | some c => claimBinding (get "claim" j) c) &&
  (match atom.effect with | none => get "effect" j == .nil | some e => effectBinding (get "effect" j) e && claimBinding (get "claim" j) e.origin) &&
  listBinding (get "members" j) atom.members && listBinding (get "scope" j) atom.scope &&
  (atom.kind != .assumption || get "description" j == .string atom.description) &&
  (!atom.reviewed || (get "status" (get "review" j) == .string "accepted" && (str (get "reviewer" (get "review" j))).any (fun s => !s.isEmpty)))

def ruleBinding (j : Json) (rule : Declaration.Rule) : Bool :=
  get "id" j == .string rule.id && get "template" j == .string (templateName rule.template) &&
  get "premises" j == strings rule.premises && get "conclusion" j == .string rule.conclusion &&
  listBinding (get "conflicts" j) rule.conflicts &&
  get "position" j == rule.position.elim .nil (fun p => .string (if p = .subject then "subject" else "object"))

def packageBinding (j : Json) (package : Declaration.Package) : Bool :=
  jsonGuard j && get "format" j == .string "maizelean.package.v1" &&
  (items (get "atoms" j)).length == package.atoms.length &&
  ((items (get "atoms" j)).zip package.atoms).all (fun p => atomBinding p.1 p.2) &&
  get "facts" j == strings package.facts &&
  (items (get "rules" j)).length == package.rules.length &&
  ((items (get "rules" j)).zip package.rules).all (fun p => ruleBinding p.1 p.2)

def requestBinding (j : Json) (permitted : List String) (requested : String) : Bool :=
  jsonGuard j && get "format" j == .string "maizelean.request.v1" &&
  get "goal" j == .string requested && get "allowed_assumptions" j == strings permitted

def Represents (j : Json) (bytes : Array Nat) : Prop :=
  prettyBytes j = bytes.toList

theorem checked_input (j : Json) (bytes : Array Nat)
    (encoding : prettyBytes j = bytes.toList) : Represents j bytes := encoding

theorem checked_package_atoms (j : Json) (package : Declaration.Package)
    (h : packageBinding j package = true) :
    ((items (get "atoms" j)).zip package.atoms).all (fun p => atomBinding p.1 p.2) = true := by
  simp only [packageBinding, Bool.and_eq_true] at h
  exact h.1.1.1.2

end MaizeLean.Input
