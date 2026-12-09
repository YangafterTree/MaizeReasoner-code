import MaizeLean

namespace MaizeLean.Open

/-- An open vocabulary has explicit argument roles; names imply no equivalences. -/
structure Symbol where
  id : String
  argumentKinds : List (Option Kind)
  deriving DecidableEq, Repr

inductive Term where
  | value (entity : Entity)
  | bound (index : Nat)
  deriving DecidableEq, Repr

inductive Formula where
  | atom (predicate : String) (arguments : List Term) (context : Context) (modality : Modality)
  | truth | falsity
  | conjunction (left right : Formula)
  | disjunction (left right : Formula)
  | implication (left right : Formula)
  | negation (body : Formula)
  | universal (kind : Kind) (body : Formula)
  | existential (kind : Kind) (body : Formula)
  deriving DecidableEq, Repr

abbrev Environment := Nat → Entity

def push (entity : Entity) (env : Environment) : Environment
  | 0 => entity
  | n+1 => env n

def termValue (env : Environment) : Term → Entity
  | .value e => e
  | .bound n => env n

/-- Experimental scope and reported/tentative modality are semantic arguments. -/
structure Model where
  meaning : String → List Entity → Context → Modality → Prop

def Holds (model : Model) (env : Environment) : Formula → Prop
  | .atom p args c mode => model.meaning p (args.map (termValue env)) c mode
  | .truth => True
  | .falsity => False
  | .conjunction a b => Holds model env a ∧ Holds model env b
  | .disjunction a b => Holds model env a ∨ Holds model env b
  | .implication a b => Holds model env a → Holds model env b
  | .negation a => ¬ Holds model env a
  | .universal k body => ∀ entity, entity.kind = k → Holds model (push entity env) body
  | .existential k body => ∃ entity, entity.kind = k ∧ Holds model (push entity env) body

/-- General logical validity, not a claim that experimental premises are true. -/
def Valid (formula : Formula) : Prop := ∀ model env, Holds model env formula

def termKind (bound : List Kind) : Term → Option Kind
  | .value e => some e.kind
  | .bound n => bound[n]?

def argumentGuard (bound : List Kind) (term : Term) (required : Option Kind) : Bool :=
  match termKind bound term with
  | none => false
  | some actual => required.all (fun expected => actual == expected)

def formulaGuard (symbols : List Symbol) (bound : List Kind) : Formula → Bool
  | .atom p args _ _ => (symbols.find? (fun s => s.id == p)).any (fun spec =>
      args.length == spec.argumentKinds.length &&
      (args.zip spec.argumentKinds).all (fun pair => argumentGuard bound pair.1 pair.2))
  | .truth | .falsity => true
  | .conjunction a b | .disjunction a b | .implication a b => formulaGuard symbols bound a && formulaGuard symbols bound b
  | .negation a => formulaGuard symbols bound a
  | .universal k body | .existential k body => k != .unknown && formulaGuard symbols (k :: bound) body

structure Request where
  symbols : List Symbol
  goal : Formula
  deriving DecidableEq, Repr

def requestGuard (request : Request) : Bool :=
  !(request.symbols.isEmpty) &&
  Declaration.distinct (request.symbols.map Symbol.id) &&
  request.symbols.all (fun s => !s.id.isEmpty && s.argumentKinds.length ≤ 8) &&
  formulaGuard request.symbols [] request.goal

def kindName : Kind → String
  | .gene => "gene" | .transcript => "transcript" | .protein => "protein"
  | .allele => "allele" | .family => "family" | .process => "process"
  | .phenotype => "phenotype" | .pathway => "pathway" | .complex => "complex"
  | .organism => "organism" | .treatment => "treatment" | .unknown => "unknown"

def hexDigit (n : Nat) : Char := "0123456789abcdef".toList[n % 16]!
def hex4 (n : Nat) : String := String.ofList [hexDigit (n / 4096),hexDigit (n / 256),hexDigit (n / 16),hexDigit n]

def escapeChar (c : Char) : String :=
  if c == '"' then "\\\"" else if c == '\\' then "\\\\"
  else if c == '\n' then "\\n" else if c == '\r' then "\\r" else if c == '\t' then "\\t"
  else if c.toNat == 8 then "\\b" else if c.toNat == 12 then "\\f"
  else if c.toNat < 32 || c.toNat > 126 then
    if c.toNat ≤ 65535 then "\\u" ++ hex4 c.toNat
    else "\\u" ++ hex4 (55296 + (c.toNat - 65536) / 1024) ++ "\\u" ++ hex4 (56320 + (c.toNat - 65536) % 1024)
  else String.singleton c

def quote (s : String) : String := "\"" ++ String.join (s.toList.map escapeChar) ++ "\""
def array (items : List String) : String := "[" ++ String.intercalate "," items ++ "]"
def object (fields : List (String × String)) : String :=
  "{" ++ String.intercalate "," (fields.map (fun pair => quote pair.1 ++ ":" ++ pair.2)) ++ "}"
def optionalString : Option String → String | none => "null" | some s => quote s

def encodeEntity (e : Entity) : String := object [
  ("assembly",optionalString e.assembly),("id",quote e.id),("kind",quote (kindName e.kind)),("taxon",optionalString e.taxon)]

def encodeContext (c : Context) : String := object [
  ("background",optionalString c.background),("control",optionalString c.control),("dose",optionalString c.dose),
  ("duration",optionalString c.duration),("readout",optionalString c.readout),("stage",optionalString c.stage),
  ("taxon",optionalString c.taxon),("tissue",optionalString c.tissue),("treatment",optionalString c.treatment)]

def encodeTerm : Term → String
  | .value e => object [("value",encodeEntity e)]
  | .bound n => object [("bound",toString n)]

def encodeFormula : Formula → String
  | .atom p args c mode => object [("atom",object [
      ("arguments",array (args.map encodeTerm)),("context",encodeContext c),
      ("modality",quote (if mode = .reported then "reported" else "tentative")),("predicate",quote p)])]
  | .truth => object [("true","true")]
  | .falsity => object [("false","true")]
  | .conjunction a b => object [("and",array [encodeFormula a,encodeFormula b])]
  | .disjunction a b => object [("or",array [encodeFormula a,encodeFormula b])]
  | .implication a b => object [("implies",array [encodeFormula a,encodeFormula b])]
  | .negation a => object [("not",encodeFormula a)]
  | .universal k b => object [("forall",object [("body",encodeFormula b),("kind",quote (kindName k))])]
  | .existential k b => object [("exists",object [("body",encodeFormula b),("kind",quote (kindName k))])]

def encodeSymbol (s : Symbol) : String := object [
  ("argument_kinds",array (s.argumentKinds.map (fun k => k.elim "null" (fun v => quote (kindName v))))),("id",quote s.id)]

/-- Normative, ASCII canonical JSON for the open formal-input interface. -/
def encodeRequest (r : Request) : String := object [
  ("format",quote "maizelean.open-request.v1"),("goal",encodeFormula r.goal),("symbols",array (r.symbols.map encodeSymbol))]

def stringBytes (s : String) : List Nat := s.toUTF8.data.toList.map UInt8.toNat

def utf8Scalars : Nat → List Nat → List Nat
  | 0, _ => []
  | _+1, [] => []
  | fuel+1, x :: rest =>
      if x < 128 then x :: utf8Scalars fuel rest else
      match rest with
      | y :: tail =>
          if x < 224 then ((x-192)*64+(y-128)) :: utf8Scalars fuel tail else
          match tail with
          | z :: tail =>
              if x < 240 then ((x-224)*4096+(y-128)*64+(z-128)) :: utf8Scalars fuel tail else
              match tail with
              | w :: tail => ((x-240)*262144+(y-128)*4096+(z-128)*64+(w-128)) :: utf8Scalars fuel tail
              | [] => []
          | [] => []
      | [] => []

def hexByte (n : Nat) : Nat := if n % 16 < 10 then 48 + n % 16 else 87 + n % 16
def hex4Bytes (n : Nat) : List Nat := [hexByte (n/4096),hexByte (n/256),hexByte (n/16),hexByte n]
def escapeScalar (n : Nat) : List Nat :=
  if n == 34 then [92,34] else if n == 92 then [92,92]
  else if n == 10 then [92,110] else if n == 13 then [92,114] else if n == 9 then [92,116]
  else if n == 8 then [92,98] else if n == 12 then [92,102]
  else if n < 32 || n > 126 then
    if n ≤ 65535 then [92,117] ++ hex4Bytes n
    else [92,117] ++ hex4Bytes (55296+(n-65536)/1024) ++ [92,117] ++ hex4Bytes (56320+(n-65536)%1024)
  else [n]

/-- Byte-oriented JSON avoids repeatedly decoding and rebuilding Lean strings. -/
def quoteBytes (s : String) : List Nat :=
  let bytes := stringBytes s
  [34] ++ (utf8Scalars bytes.length bytes).flatMap escapeScalar ++ [34]

def joinBytes (separator : List Nat) : List (List Nat) → List Nat
  | [] => []
  | [item] => item
  | item :: rest => item ++ separator ++ joinBytes separator rest
def arrayBytes (items : List (List Nat)) : List Nat := [91] ++ joinBytes [44] items ++ [93]
def objectBytes (fields : List (String × List Nat)) : List Nat :=
  [123] ++ joinBytes [44] (fields.map (fun p => quoteBytes p.1 ++ [58] ++ p.2)) ++ [125]
def optionalBytes : Option String → List Nat | none => [110,117,108,108] | some s => quoteBytes s
def entityBytes (e : Entity) : List Nat := objectBytes [
  ("assembly",optionalBytes e.assembly),("id",quoteBytes e.id),("kind",quoteBytes (kindName e.kind)),("taxon",optionalBytes e.taxon)]
def contextBytes (c : Context) : List Nat := objectBytes [
  ("background",optionalBytes c.background),("control",optionalBytes c.control),("dose",optionalBytes c.dose),
  ("duration",optionalBytes c.duration),("readout",optionalBytes c.readout),("stage",optionalBytes c.stage),
  ("taxon",optionalBytes c.taxon),("tissue",optionalBytes c.tissue),("treatment",optionalBytes c.treatment)]
def termBytes : Term → List Nat
  | .value e => objectBytes [("value",entityBytes e)]
  | .bound n => objectBytes [("bound",stringBytes (toString n))]
def formulaBytes : Formula → List Nat
  | .atom p args c mode => objectBytes [("atom",objectBytes [
      ("arguments",arrayBytes (args.map termBytes)),("context",contextBytes c),
      ("modality",quoteBytes (if mode = .reported then "reported" else "tentative")),("predicate",quoteBytes p)])]
  | .truth => objectBytes [("true",[116,114,117,101])]
  | .falsity => objectBytes [("false",[116,114,117,101])]
  | .conjunction a b => objectBytes [("and",arrayBytes [formulaBytes a,formulaBytes b])]
  | .disjunction a b => objectBytes [("or",arrayBytes [formulaBytes a,formulaBytes b])]
  | .implication a b => objectBytes [("implies",arrayBytes [formulaBytes a,formulaBytes b])]
  | .negation a => objectBytes [("not",formulaBytes a)]
  | .universal k f => objectBytes [("forall",objectBytes [("body",formulaBytes f),("kind",quoteBytes (kindName k))])]
  | .existential k f => objectBytes [("exists",objectBytes [("body",formulaBytes f),("kind",quoteBytes (kindName k))])]
def symbolBytes (s : Symbol) : List Nat := objectBytes [
  ("argument_kinds",arrayBytes (s.argumentKinds.map (fun k => k.elim [110,117,108,108] (fun v => quoteBytes (kindName v))))),("id",quoteBytes s.id)]
def encodeRequestBytes (r : Request) : List Nat := objectBytes [
  ("format",quoteBytes "maizelean.open-request.v1"),("goal",formulaBytes r.goal),("symbols",arrayBytes (r.symbols.map symbolBytes))]

def asciiGuard (bytes : Array Nat) : Bool := bytes.all (fun byte => byte < 128)
def decodeASCII (bytes : Array Nat) : String := String.ofList (bytes.toList.map Char.ofNat)

def Represents (bytes : Array Nat) (r : Request) : Prop :=
  encodeRequestBytes r = bytes.toList

theorem checked_wire_represents (r : Request) (bytes : Array Nat)
    (wire : encodeRequestBytes r = bytes.toList) : Represents bytes r := wire

theorem conjunction_projection (a b : Formula) : Valid (.implication (.conjunction a b) a) := by
  intro model env h
  exact h.1

theorem implication_composition (a b c : Formula) :
    Valid (.implication (.conjunction (.implication a b) (.implication b c)) (.implication a c)) := by
  intro model env h ha
  exact h.2 (h.1 ha)

theorem universal_specialization (k : Kind) (f : Formula) (m : Model) (env : Environment)
    (h : Holds m env (.universal k f)) (e : Entity) (kind : e.kind = k) : Holds m (push e env) f := h e kind

end MaizeLean.Open
