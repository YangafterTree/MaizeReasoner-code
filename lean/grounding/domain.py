"""Typed evidence policies. These do not assert empirical biological truth."""
import copy
import hashlib
import json
import re

class Fault(Exception):
    def __init__(self, code, pointer, message):
        super().__init__(message)
        self.code, self.pointer, self.message = code, pointer, message
    def as_dict(self):
        return dict(code=self.code, pointer=self.pointer, message=self.message)

def fail(code, pointer, message):
    raise Fault(code, pointer, message)

def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def parse_json(text):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                fail('E_DUPLICATE_KEY', '/', 'Duplicate JSON key: '+k)
            out[k] = v
        return out
    return json.loads(text, object_pairs_hook=pairs,
                      parse_constant=lambda s: fail('E_NUMBER', '/', 'Non-finite number: '+s))

def shape(value, required, optional, pointer):
    if not isinstance(value, dict):
        fail('E_TYPE', pointer, 'Expected an object')
    missing = set(required)-set(value)
    extra = set(value)-set(required)-set(optional)
    if missing:
        fail('E_REQUIRED', pointer+'/'+sorted(missing)[0], 'Required field is missing')
    if extra:
        fail('E_UNKNOWN_FIELD', pointer+'/'+sorted(extra)[0], 'Unknown field')

def ident(value, pointer):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_.:-]{0,159}', value):
        fail('E_ID', pointer, 'Expected an ASCII identifier')
    return value

def strings(value, pointer):
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        fail('E_TYPE', pointer, 'Expected an array of strings')
    if len(value) != len(set(value)):
        fail('E_DUPLICATE', pointer, 'Duplicate entries')

KINDS = {'gene','transcript','protein','allele','family','process','phenotype','pathway','complex','organism','treatment','unknown'}
PREDICATES = {'expressionHigher','expressionLower','affects','promotes','suppresses','binds',
              'physicallyInteracts','memberOf','ortholog','homolog','exactIdentity','geneProduct','scopedNoEffect','locatedIn','bindsPromoterOf','noSignificantDifference',
              'readoutHigher','readoutLower','upstreamOf','expressedFrom','overexpressionOf','lossOfFunctionOf'}
CONTEXT = {'taxon','background','tissue','stage','treatment','dose','duration','control','readout'}

def entity(value, pointer):
    shape(value, ['id','kind','taxon'], ['assembly'], pointer)
    ident(value['id'], pointer+'/id')
    if not isinstance(value['kind'], str) or value['kind'] not in KINDS:
        fail('E_ENTITY_KIND', pointer+'/kind', 'Unknown entity kind')
    for k in ['taxon','assembly']:
        if value.get(k) is not None and (not isinstance(value[k], str) or not value[k]):
            fail('E_TYPE', pointer+'/'+k, 'Expected a nonempty string or null')

def claim(value, pointer):
    shape(value, ['subject','predicate','object','context','modality'], [], pointer)
    entity(value['subject'], pointer+'/subject')
    entity(value['object'], pointer+'/object')
    shape(value['context'], ['taxon'], CONTEXT-{'taxon'}, pointer+'/context')
    for k, v in value['context'].items():
        if v is not None and (not isinstance(v, str) or not v):
            fail('E_TYPE', pointer+'/context/'+k, 'Expected a nonempty string or null')
    if not isinstance(value['predicate'], str) or value['predicate'] not in PREDICATES:
        fail('E_PREDICATE', pointer+'/predicate', 'Unsupported predicate')
    if value['modality'] not in ['reported','tentative']:
        fail('E_MODALITY', pointer+'/modality', 'Expected reported or tentative')

def review_binding(atom, sources):
    refs={s['id']:s for s in sources}
    used={p['source_id']:refs.get(p['source_id']) for p in atom.get('provenance',[]) if p['source_id']!='synthetic'}
    return digest({'claim':atom.get('claim'),'provenance':atom.get('provenance',[]),'source_bindings':used})

def semantic_entity(value):
    return {k:value.get(k) for k in ['id','kind','taxon','assembly']}

def semantic_claim(value):
    return dict(value,subject=semantic_entity(value['subject']),object=semantic_entity(value['object']),
                context={k:value['context'].get(k) for k in sorted(CONTEXT)})

def accepted(atom, sources):
    review = atom.get('review', {})
    return review.get('status') == 'accepted' and bool(review.get('reviewer')) and review.get('claim_sha256') == digest(atom.get('claim')) and review.get('evidence_sha256') == review_binding(atom,sources)

def validate_package(pkg):
    shape(pkg, ['format','id','description','atoms','facts','rules','sources'], ['example','import_scope'], '')
    if pkg['format'] != 'maizelean.package.v1':
        fail('E_FORMAT', '/format', 'Unsupported package format')
    if isinstance(pkg.get('import_scope'),dict) and pkg['import_scope'].get('module_format')=='maizelean.module.v1':
        from .modules import validate_imports
        validate_imports(pkg)
    ident(pkg['id'], '/id')
    if not isinstance(pkg['description'], str):
        fail('E_TYPE','/description','Expected a description string')
    if not isinstance(pkg['atoms'], list) or not 1 <= len(pkg['atoms']) <= 5000:
        fail('E_SIZE', '/atoms', 'Expected 1 to 5000 atoms per package')
    if not isinstance(pkg['rules'], list) or len(pkg['rules']) > 10000:
        fail('E_SIZE', '/rules', 'Expected at most 10000 rules')
    if not isinstance(pkg['sources'], list):
        fail('E_TYPE', '/sources', 'Expected source records')
    for i,source in enumerate(pkg['sources']):
        shape(source,['id','path','sha256','kind'],['offset','length'],'/sources/'+str(i))
        ident(source['id'],'/sources/'+str(i)+'/id')
    atoms = {}
    for i, atom in enumerate(pkg['atoms']):
        p = '/atoms/'+str(i)
        shape(atom, ['id','kind','description'], ['claim','review','provenance','members','scope','record','interpretation','effect'], p)
        key = ident(atom['id'], p+'/id')
        if not isinstance(atom['description'], str):
            fail('E_TYPE',p+'/description','Expected a description string')
        if key in atoms:
            fail('E_DUPLICATE_ID', p+'/id', key)
        if atom['kind'] not in ['kg_record','report','observation','assumption','candidate','bundle','scoped_effect']:
            fail('E_ATOM_KIND', p+'/kind', 'Unsupported atom kind')
        if atom['kind'] in ['report','observation','candidate','scoped_effect']:
            if 'claim' not in atom:
                fail('E_REQUIRED', p+'/claim', 'Typed claim required')
            claim(atom['claim'], p+'/claim')
        if atom['kind'] == 'scoped_effect':
            from .biology import validate_effect
            validate_effect(atom.get('effect'), p+'/effect')
        elif 'effect' in atom:
            fail('E_EFFECT_TYPE', p+'/effect', 'Only a scoped-effect atom may contain effect fields')
        if atom['kind'] == 'report':
            if not atom.get('provenance'):
                fail('E_SOURCE', p+'/provenance', 'A source report needs provenance')
            if 'review' in atom:
                shape(atom['review'], ['status','reviewer','claim_sha256','evidence_sha256'], [], p+'/review')
                if atom['review']['status'] not in ['unreviewed','accepted','disputed']:
                    fail('E_REVIEW', p+'/review/status', 'Invalid review state')
        if 'provenance' in atom:
            if not isinstance(atom['provenance'], list):
                fail('E_TYPE',p+'/provenance','Expected provenance records')
            for j, source in enumerate(atom['provenance']):
                shape(source,['source_id'],['unit_id','quote'],p+'/provenance/'+str(j))
                if any(not isinstance(v,str) for v in source.values()):
                    fail('E_TYPE',p+'/provenance/'+str(j),'Expected string provenance fields')
        if atom['kind'] == 'candidate' and atom['claim']['modality'] != 'tentative':
            fail('E_MODALITY_UPGRADE', p+'/claim/modality', 'A candidate must remain tentative')
        if atom['kind'] == 'bundle':
            strings(atom.get('members'), p+'/members')
        if atom['kind'] == 'assumption':
            strings(atom.get('scope'), p+'/scope')
            if not atom['description'].strip():
                fail('E_ASSUMPTION', p+'/description', 'An assumption must be explicit')
        if atom['kind'] == 'kg_record' and (not atom.get('provenance') or not atom.get('record')):
            fail('E_SOURCE', p, 'KG record needs original record and provenance')
        atoms[key] = atom
    strings(pkg['facts'], '/facts')
    for i, key in enumerate(pkg['facts']):
        if key not in atoms:
            fail('E_ATOM_REF', '/facts/'+str(i), key)
        if atoms[key]['kind'] not in ['kg_record','report']:
            fail('E_FACT_PROMOTION', '/facts/'+str(i), 'Only source records or reports may be base facts')
    for key, atom in atoms.items():
        for member in atom.get('members', []):
            if member not in atoms:
                fail('E_ATOM_REF', '/atoms/'+key+'/members', member)
    rules = {}
    guards = []
    for i, rule in enumerate(pkg['rules']):
        p = '/rules/'+str(i)
        shape(rule, ['id','template','premises','conclusion'], ['conflicts','position'], p)
        if 'position' in rule and rule['template'] != 'identity_substitution':
            fail('E_IDENTITY_POSITION', p+'/position', 'Position belongs only to identity substitution')
        key = ident(rule['id'], p+'/id')
        if key in rules:
            fail('E_DUPLICATE_ID', p+'/id', key)
        strings(rule['premises'], p+'/premises')
        ident(rule['conclusion'],p+'/conclusion')
        if not rule['premises']:
            fail('E_EMPTY_PREMISES', p+'/premises', 'No unreviewed zero-premise rules')
        for ref in rule['premises']+[rule['conclusion']]:
            if ref not in atoms:
                fail('E_ATOM_REF', p, str(ref))
        src = [atoms[x] for x in rule['premises']]
        out = atoms[rule['conclusion']]
        template = rule['template']
        if template == 'report_observation':
            if len(src) != 1 or src[0]['kind'] != 'report' or out['kind'] != 'observation':
                fail('E_RULE_TYPES', p, 'Expected report to observation')
            if not accepted(src[0],pkg['sources']):
                fail('E_REVIEW_REQUIRED', p, 'A current hash-bound source interpretation must be accepted')
            if semantic_claim(src[0]['claim']) != semantic_claim(out['claim']) or src[0]['claim']['modality'] != 'reported':
                fail('E_REPORT_CHANGED', p, 'Observation must retain the exact reported claim and modality')
            guards.append({'template': template, 'source': src[0]['claim'], 'output': out['claim']})
        elif template == 'report_hypothesis':
            if rule.get('conflicts',[]):fail('E_CONFLICT',p+'/conflicts','Unresolved counter-evidence blocks publishing this candidate')
            if len(src)!=1 or src[0]['kind']!='report' or out['kind']!='candidate':
                fail('E_RULE_TYPES',p,'Expected a reviewed tentative report to a tentative candidate')
            if not accepted(src[0],pkg['sources']):fail('E_REVIEW_REQUIRED',p,'The exact source interpretation requires accepted review')
            if semantic_claim(src[0]['claim'])!=semantic_claim(out['claim']) or src[0]['claim']['modality']!='tentative':
                fail('E_REPORT_CHANGED',p,'A source hypothesis retains its exact tentative claim, actors and scope')
            guards.append(dict(template=template,source=src[0]['claim'],output=out['claim']))
        elif template == 'homology_transfer':
            if len(src) != 3 or [a['kind'] for a in src] != ['observation','report','assumption'] or out['kind'] != 'candidate':
                fail('E_RULE_TYPES', p, 'Expected observation, homology report and explicit assumption to candidate')
            obs, hom, assumption = src[0]['claim'], src[1]['claim'], src[2]
            target = out['claim']
            if not accepted(src[1],pkg['sources']):
                fail('E_REVIEW_REQUIRED', p, 'Homology interpretation needs accepted review')
            if key not in assumption['scope']:
                fail('E_ASSUMPTION_SCOPE', p, 'Assumption does not authorize this rule')
            if rule.get('conflicts', []):
                fail('E_CONFLICT', p+'/conflicts', 'Explicit snapshot conflicts block this transfer')
            donor, recipient = obs['subject'], target['subject']
            if donor['kind'] not in ['gene','protein'] or recipient['kind'] not in ['gene','protein'] or donor['id'] == recipient['id'] or donor['taxon'] is None or recipient['taxon'] is None:
                fail('E_TRANSFER_IDENTITY', p, 'Distinct typed molecular entities and known taxa required')
            expected_context = dict(obs['context'], taxon=recipient['taxon'])
            if semantic_entity(hom['subject']) != semantic_entity(donor) or semantic_entity(hom['object']) != semantic_entity(recipient) or hom['predicate'] not in ['homolog','ortholog'] or hom['modality'] != 'reported':
                fail('E_HOMOLOGY_BINDING', p, 'Wrong homology actors, predicate or modality')
            if obs['context']['taxon'] != donor['taxon'] or {k:target['context'].get(k) for k in CONTEXT}!={k:expected_context.get(k) for k in CONTEXT}:
                fail('E_CONTEXT_TRANSFER', p, 'Transfer must preserve every non-taxon context field')
            if semantic_entity(target['object']) != semantic_entity(obs['object']) or target['predicate'] != obs['predicate']:
                fail('E_PROPERTY_TRANSFER', p, 'Transfer must preserve the actual property and predicate')
            guards.append({'template': template, 'observation': obs, 'homology': hom, 'candidate': target,
                           'assumption': assumption['description'], 'conflict': False})
        elif template == 'intervention_inference':
            from .science import intervention
            if len(src)!=3 or [a['kind'] for a in src]!=['observation','observation','assumption'] or out['kind']!='candidate':
                fail('E_RULE_TYPES',p,'Expected measured observation, source-bound intervention observation and scoped assumption')
            if key not in src[2]['scope']:fail('E_ASSUMPTION_SCOPE',p,'The interpretation assumption must explicitly authorize this rule')
            intervention(src[0]['claim'],src[1]['claim'],out['claim'],src[2]['description'],rule.get('conflicts',[]),p)
            guards.append(dict(template=template,source=src[0]['claim'],binding=src[1]['claim'],output=out['claim'],assumption=src[2]['description']))
        elif template in ['identity_symmetry','identity_transitivity']:
            from .biology import identity_composition
            if rule.get('conflicts',[]):fail('E_CONFLICT',p+'/conflicts','Disputed identities cannot be composed')
            if any(a['kind']!='observation' for a in src) or out['kind']!='observation':
                fail('E_RULE_TYPES',p,'Identity rules require supported observations')
            identity_composition([a['claim'] for a in src],out['claim'],template,p)
            guards.append({'template':template,'inputs':[a['claim'] for a in src],'output':out['claim']})
        elif template == 'identity_substitution':
            from .biology import identity_rewrite
            if rule.get('conflicts', []):
                fail('E_CONFLICT', p+'/conflicts', 'Explicit identity conflicts block substitution')
            if len(src) != 2 or [a['kind'] for a in src] != ['observation','observation'] or out['kind'] != 'observation':
                fail('E_RULE_TYPES', p, 'Expected a source observation and an identity observation to an observation')
            identity_rewrite(src[0]['claim'], src[1]['claim'], out['claim'], rule.get('position'), p)
            guards.append({'template':template, 'source':src[0]['claim'], 'identity':src[1]['claim'],
                           'output':out['claim'], 'position':rule['position']})
        elif template == 'scoped_effect':
            from .biology import project_effect
            if len(src) != 1 or src[0]['kind'] != 'observation' or out['kind'] != 'scoped_effect':
                fail('E_RULE_TYPES', p, 'Expected an observation to a scoped effect')
            expected = project_effect(src[0]['claim'])
            if expected is None:
                fail('E_EFFECT_UNSUPPORTED', p, 'No approved projection for this predicate, readout and modality')
            if semantic_claim(out['claim']) != semantic_claim(src[0]['claim']) or out['effect'] != expected:
                fail('E_EFFECT_CHANGED', p, 'Retain the complete origin claim and exact typed projection; no causal promotion')
            guards.append({'template':template, 'source':src[0]['claim'], 'effect':out['effect']})
        elif template == 'conjunction':
            if out['kind'] != 'bundle' or out.get('members') != rule['premises']:
                fail('E_BUNDLE', p, 'A conjunction preserves its exact ordered members')
        elif template == 'projection':
            if len(src) != 1 or src[0]['kind'] != 'bundle' or rule['conclusion'] not in src[0]['members']:
                fail('E_PROJECTION', p, 'Projection must select an actual bundle member')
        else:
            fail('E_RULE_TEMPLATE', p+'/template', 'Unsupported rule; add semantics and proofs before enabling it')
        rules[key] = rule
    for key, atom in atoms.items():
        if atom['kind'] == 'assumption' and not set(atom['scope']) <= set(rules):
            fail('E_ASSUMPTION_SCOPE', '/atoms/'+key+'/scope', 'Unknown rule in assumption scope')
    return {'atoms': atoms, 'rules': rules, 'guards': guards, 'package_sha256': digest(pkg)}

def search(pkg, allowed_assumptions, budget=None):
    info = validate_package(pkg)
    strings(allowed_assumptions, '/allowed_assumptions')
    for key in allowed_assumptions:
        if key not in info['atoms'] or info['atoms'][key]['kind'] != 'assumption':
            fail('E_ASSUMPTION', '/allowed_assumptions', 'Unknown assumption: '+key)
    known = set(pkg['facts']) | set(allowed_assumptions)
    trace = []
    limit = len(pkg['rules']) if budget is None else budget
    if type(limit) is not int or not 0 <= limit <= 10000:
        fail('E_BUDGET', '/budget', 'Expected a bounded nonnegative integer')
    while len(trace) < limit:
        found = next((r for r in pkg['rules'] if r['conclusion'] not in known and set(r['premises']) <= known), None)
        if found is None:
            break
        trace.append(found['id'])
        known.add(found['conclusion'])
    closed = all(not set(r['premises']) <= known or r['conclusion'] in known for r in pkg['rules'])
    return {'trace': trace, 'known': sorted(known), 'closed': closed}

def validate_trace(pkg, assumptions, trace):
    info = validate_package(pkg)
    if not isinstance(trace, list) or len(trace) > 10000:
        fail('E_TRACE', '/trace', 'Expected at most 10000 rule identifiers')
    for i, item in enumerate(trace):
        if not isinstance(item,str):
            fail('E_TRACE','/trace/'+str(i),'Expected a rule identifier string')
    known = set(pkg['facts']) | set(assumptions)
    for i, rid in enumerate(trace):
        if rid not in info['rules']:
            fail('E_RULE_REF', '/trace/'+str(i), 'Rule not in the frozen theory: '+str(rid))
        rule = info['rules'][rid]
        missing = set(rule['premises'])-known
        if missing:
            fail('E_PREMISE', '/trace/'+str(i), 'Missing premises: '+', '.join(sorted(missing)))
        known.add(rule['conclusion'])
    closed = all(not set(r['premises']) <= known or r['conclusion'] in known for r in pkg['rules'])
    return known, closed

def dependencies(pkg, assumptions, trace, goal):
    atoms = {a['id']:a for a in pkg['atoms']}
    rules = {r['id']:r for r in pkg['rules']}
    paths = {a: {'facts': {a}, 'rules': set()} for a in pkg['facts']+assumptions}
    for rid in trace:
        r = rules[rid]
        if r['conclusion'] not in paths:
            paths[r['conclusion']] = {'facts': set().union(*(paths[a]['facts'] for a in r['premises'])),
                                     'rules': {rid} | set().union(*(paths[a]['rules'] for a in r['premises']))}
    if goal not in paths:
        return {'target_proven': False, 'frontier': sorted(paths), 'goal': goal,
                'missing_rules': [{'rule':r['id'], 'missing':sorted(set(r['premises'])-set(paths))}
                                  for r in pkg['rules'] if r['conclusion'] == goal]}
    used = paths[goal]
    grouped = {}
    for key in sorted(used['facts']):
        for provenance in atoms[key].get('provenance', []):
            item=grouped.setdefault(canonical(provenance),dict(provenance=copy.deepcopy(provenance),used_by_atoms=[]))
            item['used_by_atoms'].append(key)
    return {'target_proven': True, 'goal': goal, 'rules': sorted(used['rules']),
            'assumptions': sorted(used['facts'] & set(assumptions)),
            'source_atoms': sorted(used['facts']-set(assumptions)),
            'provenance': list(grouped.values()),
            'independent_experiment_count': None,
            'judgment_kind': atoms[goal]['kind'], 'empirical_truth_certified': False}
