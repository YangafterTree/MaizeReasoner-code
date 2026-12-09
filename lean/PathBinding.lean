import AnswerBinding

namespace MaizePath

structure EvidenceGroup where
  item : String
  point : String
  article : String
  evidence : List (String × String)
  deriving BEq, DecidableEq

structure Leg where
  linkage : String
  src : String
  dst : String
  recordDigest : String
  groups : List EvidenceGroup
  deriving BEq, DecidableEq

/-- Follow native arrows in order. A repeated entity or a broken join blocks the walk. -/
def follow (node : String) (seen : List String) : List Leg → Option String
  | [] => some node
  | e :: rest =>
    if e.src == node && !e.dst.isEmpty && !seen.contains e.dst then
      follow e.dst (e.dst :: seen) rest
    else none

structure RouteUse where
  clauseId : String
  clauseBinding : String
  legs : List Leg
  support : Bool
  compatible : Bool
  qualified : Bool

def routeOK (native : List Leg) (starts : List String) (goal : Option String)
    (maxHops : Nat) (c : MaizeAnswer.Clause) (r : RouteUse) : Bool :=
  match r.legs with
  | [] => false
  | first :: _ =>
    c.id == r.clauseId && c.binding == r.clauseBinding &&
    2 <= r.legs.length && r.legs.length <= maxHops && maxHops <= 4 &&
    starts.contains first.src && r.support && r.compatible && r.qualified &&
    r.legs.all (fun e => native.contains e && !e.linkage.isEmpty &&
      !e.recordDigest.isEmpty &&
      e.groups.all (fun g => !g.item.isEmpty && !g.point.isEmpty && !g.article.isEmpty && !g.evidence.isEmpty) &&
      e.groups.any (fun g => g.evidence.any (fun ref => c.sources.contains ref))) &&
    (match follow first.src [first.src] r.legs with
     | none => false
     | some last => goal.isNone || goal == some last)

def pathsOK (native : List Leg) (starts : List String) (goal : Option String)
    (maxHops : Nat) (cs : List MaizeAnswer.Clause) (uses : List RouteUse) : Bool :=
  !cs.isEmpty && cs.length == uses.length &&
  cs.all (fun c => (uses.filter (fun r => routeOK native starts goal maxHops c r)).length == 1)

end MaizePath

