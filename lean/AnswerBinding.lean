import Std
set_option maxRecDepth 100000
set_option maxHeartbeats 8000000
namespace MaizeAnswer

structure Clause where
  id : String
  text : String
  kind : Nat
  scope : List (Option String)
  sources : List (String × String)
  binding : String
  deriving BEq, DecidableEq
structure Decision where
  id : String
  binding : String
  accepted : Bool
  sourceLevel : Nat
  checks : List Bool
  deriving BEq, DecidableEq
def clauseOK (c : Clause) (ds : List Decision) (sources : List (String × String)) : Bool :=
  !c.text.isEmpty && c.scope.length == 8 &&
  (if c.kind > 0 then !c.sources.isEmpty else true) &&
  c.sources.all (fun s => sources.contains s) &&
  (ds.filter (fun d => d.id == c.id)).length == 1 &&
  ds.any (fun d => d.id == c.id && d.binding == c.binding && d.accepted &&
    d.sourceLevel >= c.kind && d.checks.length == 6 && d.checks.all id)
def wholeAnswerOK (cs : List Clause) (ds : List Decision) (sources : List (String × String))
    (display : List String) (coverage : List (String × List String))
    (reviewCoverage : List (String × Bool)) (complete noAdditions numeric : Bool) : Bool :=
  !cs.isEmpty && cs.all (fun c => clauseOK c ds sources) &&
  ds.length == cs.length &&
  display.length == cs.length && display.all (fun cid => (cs.filter (fun c => c.id == cid)).length == 1) &&
  cs.all (fun c => (display.filter (fun cid => cid == c.id)).length == 1) &&
  !coverage.isEmpty && coverage.all (fun (rid, refs) => !refs.isEmpty && refs.all (fun cid => cs.any (fun c => c.id == cid)) &&
    (reviewCoverage.filter (fun (key, _) => key == rid)).length == 1 && reviewCoverage.contains (rid, true)) &&
  reviewCoverage.length == coverage.length &&
  cs.all (fun c => coverage.any (fun (_, refs) => refs.contains c.id)) && complete && noAdditions && numeric

end MaizeAnswer
