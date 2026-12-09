import json
from .domain import fail, search, validate_package

def lean_string(s):
    # JSON control escapes are not all accepted as Lean literal escapes. Use
    # a typed character construction for such strings; do not alter their value.
    if any(ord(c)<32 and c not in '\n\r\t' for c in s):
        return '(String.ofList ['+','.join('(Char.ofNat '+str(ord(c))+')' for c in s)+'])'
    return json.dumps(s,ensure_ascii=False)

def option(value):
    return 'none' if value is None else '(some '+lean_string(value)+')'

def lean_entity(v):
    return '{ id := '+lean_string(v['id'])+', kind := .'+v['kind']+', taxon := '+option(v['taxon'])+', assembly := '+option(v.get('assembly'))+' }'

def lean_claim(v):
    context = ', '.join(k+' := '+option(v['context'].get(k)) for k in ['taxon','background','tissue','stage','treatment','dose','duration','control','readout'])
    return '{ subject := '+lean_entity(v['subject'])+', predicate := .'+v['predicate']+', object := '+lean_entity(v['object'])+', context := { '+context+' }, modality := .'+v['modality']+' }'

def lean_effect(c, e):
    def enum_option(v):
        return 'none' if v is None else '(some .'+v+')'
    return '{ origin := '+lean_claim(c)+', readout := .'+e['readout']+', direction := .'+e['direction']+', intervention := '+enum_option(e['intervention'])+', photoperiod := '+enum_option(e['photoperiod'])+' : Biology.ScopedEffect }'

def lean_source(pkg, request, trace, outcome):
    info = validate_package(pkg)
    search(pkg, request['allowed_assumptions'], budget=0)
    if outcome not in ['proved','not_derivable_in_verified_fragment']:
        fail('E_STATUS','/status','Unsupported certificate outcome')
    if request['goal'] not in info['atoms']:
        fail('E_GOAL','/goal','Frozen goal not in the package')
    numbers = {a['id']:i for i,a in enumerate(pkg['atoms'])}
    def rule(r):
        return '{ premises := ['+','.join(str(numbers[a]) for a in r['premises'])+'], conclusion := '+str(numbers[r['conclusion']])+' }'
    facts = pkg['facts']+request['allowed_assumptions']
    header = ['import MaizeLean', 'set_option maxRecDepth 32768', 'set_option maxHeartbeats 8000000',
              'open MaizeLean MaizeLean.Horn', '/- Frozen request '+request['request_id']+'. Source semantics remain explicit premises. -/']
    from .declarations import render
    header.extend(render(pkg, request))
    header.append('def trace : List Rule := ['+','.join(rule(info['rules'][r]) for r in trace)+']')
    goal = str(numbers[request['goal']])
    if outcome == 'proved':
        statement = 'Entails theory '+goal
        proof = 'checked_proof_entails (by decide +kernel : checkProof theory trace '+goal+' = true)'
    else:
        statement = 'Not (Entails theory '+goal+')'
        proof = 'checked_non_derivation (by decide +kernel : checkNonDerivation theory trace '+goal+' = true)'
    header += ['theorem certificate : '+statement+' := '+proof, '#print axioms certificate']
    named = 'Declaration.Entails declarations permitted requested'
    named_proof = 'compilation_equivalence.mp certificate' if outcome == 'proved' else 'fun h => certificate (compilation_equivalence.mpr h)'
    header += ['theorem named_certificate : '+(named if outcome == 'proved' else 'Not ('+named+')')+' := '+named_proof, '#print axioms named_certificate']
    return '\n'.join(header)+'\n'
