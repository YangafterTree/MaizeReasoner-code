"""Literal typed IR emission. Lean owns guards, lookup and Horn compilation.

JSON parsing, source attestations and this literal serializer remain external
trust boundaries. Python proposes an evaluated Horn value for efficient checking;
Lean checks exact equality with its own compiler before using that value.
"""
from .domain import accepted


def render(pkg, request):
    from .emission import lean_string, lean_claim, lean_effect
    def strings(xs):return '['+','.join(lean_string(s) for s in xs)+']'
    lines=[]
    for i,a in enumerate(pkg['atoms']):
        fields=['id := '+lean_string(a['id']),'kind := .'+a['kind']]
        if a['kind']=='assumption':fields.append('description := '+lean_string(a['description']))
        if 'claim' in a:fields.append('claim := some ('+lean_claim(a['claim'])+')')
        if 'effect' in a:fields.append('effect := some ('+lean_effect(a['claim'],a['effect'])+')')
        if 'members' in a:fields.append('members := '+strings(a['members']))
        if 'scope' in a:fields.append('scope := '+strings(a['scope']))
        if a['kind']=='report':fields.append('reviewed := '+str(accepted(a,pkg['sources'])).lower())
        lines.append('def declared_atom_'+str(i)+' : Declaration.Atom := { '+', '.join(fields)+' }')
    for i,r in enumerate(pkg['rules']):
        fields=['id := '+lean_string(r['id']),'template := .'+r['template'],
                'premises := '+strings(r['premises']),'conclusion := '+lean_string(r['conclusion']),
                'conflicts := '+strings(r.get('conflicts',[]))]
        if 'position' in r:fields.append('position := some .'+r['position'])
        lines.append('def declared_rule_'+str(i)+' : Declaration.Rule := { '+', '.join(fields)+' }')
    numbers={a['id']:i for i,a in enumerate(pkg['atoms'])}
    def lowered(r):return '{ premises := ['+','.join(str(numbers[x]) for x in r['premises'])+'], conclusion := '+str(numbers[r['conclusion']])+' }'
    def tree(items):
        if not items:return '.empty'
        if len(items)==1:return '(.leaf '+str(items[0][1])+')'
        data=[(key.encode('ascii'),value) for key,value in items]
        best=None
        for offset in range(max(len(k) for k,v in data)):
            values=sorted({k[offset] if offset<len(k) else 0 for k,v in data})
            for pivot in values[1:]:
                left=[items[i] for i,(k,v) in enumerate(data) if (k[offset] if offset<len(k) else 0)<pivot]
                right=[items[i] for i,(k,v) in enumerate(data) if (k[offset] if offset<len(k) else 0)>=pivot]
                score=abs(len(left)-len(right))
                candidate=(score,offset,pivot,left,right)
                if best is None or candidate[:3]<best[:3]:best=candidate
        if best is None:raise ValueError('Duplicate formal identifier; no injective dispatch exists')
        _,offset,pivot,left,right=best
        return '(.branch '+str(offset)+' '+str(pivot)+' '+tree(left)+' '+tree(right)+')'
    lines.extend([
        'set_option linter.unusedSimpArgs false',
        'def atom_codec : Declaration.Codec := '+tree(sorted(numbers.items())),
        'def rule_codec : Declaration.Codec := '+tree(sorted((r['id'],i) for i,r in enumerate(pkg['rules']))),
        'def declarations : Declaration.Package := { ids := '+strings([a['id'] for a in pkg['atoms']])+', codec := atom_codec, ruleCodec := rule_codec, atoms := ['+','.join('declared_atom_'+str(i) for i in range(len(pkg['atoms'])))+'], facts := '+strings(pkg['facts'])+', rules := ['+','.join('declared_rule_'+str(i) for i in range(len(pkg['rules'])))+'] }',
        'def permitted : List String := '+strings(request['allowed_assumptions']),
        'def requested : String := '+lean_string(request['goal']),
        'theorem checked_and {a b : Bool} (ha : a = true) (hb : b = true) : (a && b) = true := by rw [ha, hb]; rfl',
        'theorem checked_all_cons {A : Type} {f : A → Bool} {a : A} {xs : List A} (ha : f a = true) (ht : xs.all f = true) : (a :: xs).all f = true := by simp only [List.all_cons, ha, ht]; rfl',
        'theorem checked_numbered_cons {f : String → Nat} {n : Nat} {a : String} {xs : List String} (ha : f a = n) (ht : Declaration.numbered f (n+1) xs = true) : Declaration.numbered f n (a :: xs) = true := by simp only [Declaration.numbered, ha, ht, beq_self_eq_true]; rfl'])
    codes=[];lookups=[];contains=[]
    for i,a in enumerate(pkg['atoms']):
        key=lean_string(a['id']);e='encoded_'+str(i);c='contained_'+str(i);l='looked_up_'+str(i)
        lines.append('theorem '+e+' : Declaration.encode declarations '+key+' = '+str(i)+' := by decide +kernel')
        lines.append('theorem '+c+' : Declaration.contains declarations '+key+' = true := by unfold Declaration.contains; rw ['+e+']; rfl')
        lines.append('theorem '+l+' : Declaration.lookup declarations '+key+' = some declared_atom_'+str(i)+' := by\n  change (if Declaration.contains declarations '+key+' then declarations.atoms[Declaration.encode declarations '+key+']? else none) = some declared_atom_'+str(i)+'\n  rw ['+c+', '+e+']; rfl')
        codes.append(e);lookups.append(l);contains.append(c)
    rule_codes=[]
    for i,r in enumerate(pkg['rules']):
        name='rule_encoded_'+str(i);rule_codes.append(name)
        lines.append('theorem '+name+' : Declaration.code declarations.ruleCodec '+lean_string(r['id'])+' = '+str(i)+' := by decide +kernel')
    def numbered(name,expr,proofs):
        term='(by rfl)'
        for proof in reversed(proofs):term='(checked_numbered_cons '+proof+' '+term+')'
        lines.append('theorem '+name+' : '+expr+' = true := '+term)
    numbered('encoding_policy','Declaration.encodingGuard declarations',codes)
    numbered('rule_encoding_policy','Declaration.numbered (Declaration.code declarations.ruleCodec) 0 (declarations.rules.map Declaration.Rule.id)',rule_codes)
    base_rewrites=['List.map_cons','List.map_nil','List.all_cons','List.all_nil','List.cons_append','List.nil_append']
    def proof(name,expr,extra=None,references=None):
        selected=[]
        for ref in dict.fromkeys(references or []):
            i=numbers[ref];selected.extend([codes[i],lookups[i],contains[i]])
        lines.append('theorem '+name+' : '+expr+' = true := by\n  try simp only ['+', '.join((extra or [])+base_rewrites+selected)+']\n  all_goals decide +kernel')
        return name
    def all_proof(name,expr,items):
        term='(by rfl)'
        for item in reversed(items):term='(checked_all_cons '+item+' '+term+')'
        lines.append('theorem '+name+' : '+expr+' = true := '+term)
        return name
    atom_checks=[proof('atom_policy_'+str(i),'Declaration.atomGuard declarations declared_atom_'+str(i),['Declaration.atomGuard','declared_atom_'+str(i)],pkg['atoms'][i].get('members',[])) for i in range(len(pkg['atoms']))]
    rule_checks=[proof('rule_policy_'+str(i),'Declaration.ruleGuard declarations declared_rule_'+str(i),['Declaration.ruleGuard','declared_rule_'+str(i)],pkg['rules'][i]['premises']+[pkg['rules'][i]['conclusion']]) for i in range(len(pkg['rules']))]
    atom_all=all_proof('all_atoms_policy','declarations.atoms.all (Declaration.atomGuard declarations)',atom_checks)
    rule_all=all_proof('all_rules_policy','declarations.rules.all (Declaration.ruleGuard declarations)',rule_checks)
    frefs=[contains[numbers[x]] for x in pkg['facts']]
    all_proof('facts_references','declarations.facts.all (Declaration.contains declarations)',frefs)
    rrefs=[proof('rule_ref_'+str(i),'((declared_rule_'+str(i)+').premises.all (Declaration.contains declarations) && Declaration.contains declarations (declared_rule_'+str(i)+').conclusion)',['declared_rule_'+str(i)],pkg['rules'][i]['premises']+[pkg['rules'][i]['conclusion']]) for i in range(len(pkg['rules']))]
    all_proof('rules_references','declarations.rules.all (fun r => r.premises.all (Declaration.contains declarations) && Declaration.contains declarations r.conclusion)',rrefs)
    lines.append('theorem refs_bound : Declaration.refs declarations = true := checked_and facts_references rules_references')
    exprs=[
        'decide (declarations.ids = declarations.atoms.map Declaration.Atom.id)',
        '(!(Declaration.names declarations).isEmpty)',None,None,None,None,
        'declarations.facts.all (fun id => (Declaration.lookup declarations id).any (fun a => a.kind == .report || a.kind == .kg_record))',
        'Declaration.distinct (permitted.map (Declaration.encode declarations))',
        'permitted.all (fun id => (Declaration.lookup declarations id).any (fun a => a.kind == .assumption))',
        'Declaration.contains declarations requested',None]
    parts=[]
    for i,expr in enumerate(exprs):
        if expr is None:parts.append({2:'encoding_policy',3:'rule_encoding_policy',4:'refs_bound',5:atom_all,10:rule_all}[i]);continue
        if i==0:
            lines.append('theorem request_part_0 : '+expr+' = true := decide_eq_true (by rfl)');parts.append('request_part_0')
        else:parts.append(proof('request_part_'+str(i),expr,['permitted','requested','Declaration.names'],pkg['facts'] if i==6 else request['allowed_assumptions'] if i in [7,8] else [request['goal']] if i==9 else []))
    term=parts[0]
    for part in parts[1:]:term='(checked_and '+term+' '+part+')'
    lines.append('theorem declaration_policy : Declaration.requestGuard declarations permitted requested = true := '+term)
    lines.append('theorem declared_rules_legal : ∀ r ∈ declarations.rules, Declaration.ruleGuard declarations r = true := Declaration.checked_rules_legal declaration_policy')
    proof('authorized_references','(declarations.facts ++ permitted).all (Declaration.contains declarations)',['permitted'],pkg['facts']+request['allowed_assumptions'])
    lines.extend([
        'def theory : Theory := { facts := ['+','.join(str(numbers[x]) for x in pkg['facts']+request['allowed_assumptions'])+'], rules := ['+','.join(lowered(r) for r in pkg['rules'])+'] }',
        'theorem package_facts : declarations.facts = '+strings(pkg['facts'])+' := rfl',
        'theorem package_rules : declarations.rules = ['+','.join('declared_rule_'+str(i) for i in range(len(pkg['rules'])))+'] := rfl'])
    rewrites=['Declaration.compile','Declaration.compileRule','package_facts','package_rules','permitted','List.map_append','List.map_cons','List.map_nil','List.cons_append','List.nil_append','theory']
    rewrites+=['declared_rule_'+str(i) for i in range(len(pkg['rules']))]+codes
    lines.extend([
        'theorem compilation_binding : theory = Declaration.compile declarations permitted := by simp only ['+', '.join(rewrites)+']',
        'theorem requested_binding : Declaration.encode declarations requested = '+str(numbers[request['goal']])+' := encoded_'+str(numbers[request['goal']]),
        'theorem compilation_equivalence : Entails theory '+str(numbers[request['goal']])+' ↔ Declaration.Entails declarations permitted requested := by\n  rw [compilation_binding, ← requested_binding]\n  exact Declaration.checked_compilation_correct encoding_policy authorized_references refs_bound request_part_9',
        '#print axioms compilation_binding', '#print axioms requested_binding',
        '#print axioms declaration_policy', '#print axioms declared_rules_legal', '#print axioms compilation_equivalence'])
    return lines
