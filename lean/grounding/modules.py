import copy
from .domain import digest, fail, shape, validate_package, review_binding, accepted

FORMAT='maizelean.module.v1'

def imported_body(imports):
    if not isinstance(imports,list) or not 1<=len(imports)<=16:
        fail('E_MODULE_IMPORTS','/import_scope/imports','Import 1 to 16 primitive packages')
    body=dict(atoms=[],facts=[],rules=[],sources=[]);maps=[];seen=set();entities={}
    for entry in imports:
        shape(entry,['package_sha256','package'],[],'/import_scope/imports')
        original=entry['package'];sha=entry['package_sha256']
        if not isinstance(original,dict):fail('E_TYPE','/import_scope/imports/package','Expected an original package object')
        if sha!=digest(original) or sha in seen:fail('E_MODULE_IMPORT_HASH','/import_scope/imports','Changed or duplicate input package')
        if isinstance(original.get('import_scope'),dict) and original['import_scope'].get('module_format')==FORMAT:
            fail('E_MODULE_NESTING','/import_scope/imports','Import original primitive packages, not an already expanded module')
        if original.get('example'):
            fail('E_SYNTHETIC_SOURCE','/import_scope/imports','Expected an original production package')
        validate_package(original);seen.add(sha)
        def renamed(prefix,key):return prefix+'_'+sha[:16]+'_'+digest(key)[:20]
        am={a['id']:renamed('A',a['id']) for a in original['atoms']}
        rm={r['id']:renamed('R',r['id']) for r in original['rules']}
        sm={s['id']:renamed('S',s['id']) for s in original['sources']}
        sources=[dict(copy.deepcopy(s),id=sm[s['id']]) for s in original['sources']]
        for atom in original['atoms']:
            new=copy.deepcopy(atom);new['id']=am[atom['id']]
            if 'members' in new:new['members']=[am[k] for k in new['members']]
            if 'scope' in new:new['scope']=[rm[k] for k in new['scope']]
            for p in new.get('provenance',[]):p['source_id']=sm.get(p['source_id'],p['source_id'])
            if 'review' in new:
                if new['review']['status'] == 'accepted' and not accepted(atom, original['sources']):
                    fail('E_REVIEW_REQUIRED','/import_scope/imports','Imported review no longer binds its original evidence')
                new['review']['evidence_sha256']=review_binding(new,sources)
            if 'claim' in new:
                for actor in [new['claim']['subject'],new['claim']['object']]:
                    identity=dict(actor,assembly=actor.get('assembly'))
                    old=entities.setdefault(actor['id'],identity)
                    if old!=identity:fail('E_MODULE_ENTITY_CONFLICT','/imports/'+sha,'Same entity ID has conflicting kind, taxon or assembly; resolve identity explicitly')
            body['atoms'].append(new)
        body['facts'].extend(am[k] for k in original['facts'])
        for r in original['rules']:
            new=copy.deepcopy(r);new.update(id=rm[r['id']],premises=[am[k] for k in r['premises']],conclusion=am[r['conclusion']])
            body['rules'].append(new)
        body['sources'].extend(sources)
        maps.append(dict(package_sha256=sha,package_id=original['id'],atoms=am,rules=rm,sources=sm))
    if len(body['atoms'])>4500 or len(body['rules'])>9000:
        fail('E_MODULE_SIZE','/imports','Imports leave insufficient room for bounded derived statements')
    return body,maps

def validate_imports(pkg):
    scope=pkg['import_scope'];shape(scope,['module_format','imports'],['namespace_maps','generated','closure_status'],'/import_scope')
    expected,maps=imported_body(scope['imports'])
    if scope.get('namespace_maps')!=maps:fail('E_MODULE_NAMESPACE','/import_scope/namespace_maps','Import names or original ownership changed')
    for key in ['atoms','rules','sources']:
        incoming=pkg.get(key)
        if not isinstance(incoming,list):fail('E_MODULE_IMPORT_BODY','/'+key,'Missing imported body')
        for n,record in enumerate(incoming):
            if not isinstance(record,dict) or not isinstance(record.get('id'),str):
                fail('E_MODULE_IMPORT_BODY','/'+key+'/'+str(n),'Expected a record with an identifier')
        actual={x.get('id'):x for x in incoming if isinstance(x,dict)}
        for record in expected[key]:
            if actual.get(record['id'])!=record:fail('E_MODULE_IMPORT_BODY','/'+key+'/'+record['id'],'An imported value, source, review or rule changed')
    if pkg.get('facts')!=expected['facts'] or pkg.get('sources')!=expected['sources']:
        fail('E_MODULE_FACTS','/facts','Module facts and sources must be exactly the original imported premises')
    original_ids={a['id'] for a in expected['atoms']}
    for a in pkg['atoms']:
        if a['id'] not in original_ids and a.get('kind') not in ['observation','candidate','bundle','scoped_effect']:
            fail('E_MODULE_NEW_PREMISE','/atoms/'+a['id'],'Derived modules cannot inject new reports or assumptions')
    return maps
