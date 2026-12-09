"""Read-only, scoped KG projection. No biological interpretation is invented."""
from pathlib import Path
import hashlib
import json
import re
from .domain import digest, fail, parse_json, shape, validate_package

def safe_source(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str) or '\\' in relative or relative.startswith('/') or ':' in relative:
        fail('E_SOURCE_PATH', '/sources', 'Expected a relative POSIX source path')
    path = (root/relative).resolve()
    if root not in path.parents:
        fail('E_SOURCE_PATH', '/sources', 'Source escapes the read-only KG root')
    return path

def read_source(root, ref):
    shape(ref, ['id','path','sha256','kind'], ['offset','length'], '/sources')
    layouts = {'article_content': r'Article/A[0-9]+/content\.json',
               'point': r'Point/P[0-9]+/point\.json',
               'figure': r'Article/(A[0-9]+)/figure/\1F[0-9]+\.[A-Za-z0-9]+',
               'linkage_line': r'Linkage/linkage_index\.jsonl',
               'entity': r'Entity/E[0-9]+/entity\.json'}
    if not re.fullmatch(layouts.get(ref['kind'], r'(?!)'), ref['path']):
        fail('E_SOURCE_PATH', '/sources', 'Expected the native KG path for this source kind')
    if (ref['kind'] == 'linkage_line') != ('offset' in ref):
        fail('E_SOURCE_RANGE', '/sources', 'Only a linkage line uses a byte range')
    path = safe_source(root, ref['path'])
    if ('offset' in ref) != ('length' in ref):
        fail('E_SOURCE_RANGE', '/sources', 'Both offset and length required')
    if 'offset' in ref:
        if type(ref['offset']) is not int or type(ref['length']) is not int or ref['offset'] < 0 or not 0 < ref['length'] <= 20000000:
            fail('E_SOURCE_RANGE', '/sources', 'Invalid source range')
        with path.open('rb') as f:
            if ref['offset']:
                f.seek(ref['offset'] - 1)
                if f.read(1) != b'\n':
                    fail('E_SOURCE_RANGE', '/sources', 'Offset must begin at a linkage line boundary')
            f.seek(ref['offset'])
            data = f.read(ref['length'])
            if b'\n' in data.rstrip(b'\r\n') or (not data.endswith(b'\n') and f.read(1)) or data.count(b'\n') > 1:
                fail('E_SOURCE_RANGE', '/sources', 'Expected exactly one original linkage line')
        if len(data) != ref['length']:
            fail('E_SOURCE_RANGE', '/sources', 'Truncated source range')
    else:
        if path.stat().st_size > 20000000:
            fail('E_SOURCE_SIZE', '/sources', 'Source exceeds the per-artifact limit')
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ref['sha256']:
        fail('E_SOURCE_CHANGED', '/sources/'+ref['id'], 'Source bytes changed')
    return data

def verify_sources(pkg, root):
    validate_package(pkg)
    records = {}
    refs = {}
    for ref in pkg['sources']:
        if ref['id'] in refs:
            fail('E_SOURCE_ID', '/sources', 'Duplicate source ID')
        refs[ref['id']] = ref
        data = read_source(root, ref)
        if ref['kind'] in ['linkage_line','point','article_content','entity']:
            record = parse_json(data)
            owner_key = {'point': 'point_id', 'article_content': 'article_id', 'entity': 'entity_id'}.get(ref['kind'])
            if owner_key and record.get(owner_key) != ref['path'].split('/')[1]:
                fail('E_SOURCE_OWNER', '/sources/'+ref['id'], 'Native record ID differs from its directory')
            records[ref['id']] = record
        elif ref['kind'] == 'figure':
            records[ref['id']] = None
        else:
            fail('E_SOURCE_KIND', '/sources/'+ref['id'], 'Unsupported source kind')
    for i, atom in enumerate(pkg['atoms']):
        has_literal=False
        for j, p in enumerate(atom.get('provenance', [])):
            slot = '/atoms/'+str(i)+'/provenance/'+str(j)
            if p.get('source_id') == 'synthetic':
                fail('E_SYNTHETIC_SOURCE', slot, 'An original KG source is required')
            if p.get('source_id') not in refs:
                fail('E_SOURCE_REF', slot, 'Unknown source ID')
            ref, record = refs[p['source_id']], records[p['source_id']]
            if ref['kind'] == 'article_content':
                owner = ref['path'].split('/')[1]
                if not re.fullmatch(re.escape(owner) + r'C[0-9]+', p.get('unit_id', '')):
                    fail('E_UNIT_OWNER', slot, 'Source unit belongs to another article')
                units = [u for u in record.get('content', []) if u['content_id'] == p.get('unit_id')]
                if len(units) != 1 or not isinstance(p.get('quote'), str) or p['quote'] != units[0].get('text'):
                    fail('E_QUOTE', slot, 'Source unit must match its exact original text')
                has_literal=True
            if ref['kind'] == 'figure' and Path(ref['path']).stem != p.get('unit_id'):
                fail('E_FIGURE', slot, 'Figure identity must match its exact source file')
            if ref['kind']=='figure':has_literal=True
            if atom['kind'] == 'kg_record' and ref['kind'] == 'linkage_line':
                if atom['record'].get('linkage') != record or atom['record'].get('item') not in record.get('relation_items', []):
                    fail('E_RECORD_CHANGED', slot, 'Imported record differs from the original linkage item')
        if atom['kind']=='report' and not has_literal:
            fail('E_SOURCE_CONTENT','/atoms/'+str(i)+'/provenance','A typed report requires original sentence or figure binding')
        if atom['kind'] == 'kg_record':
            original = atom['record']
            item = original['item']
            ps = atom['provenance']
            linkage_refs = [p for p in ps if refs.get(p.get('source_id'), {}).get('kind') == 'linkage_line']
            points = [records[p['source_id']] for p in ps if refs.get(p.get('source_id'), {}).get('kind') == 'point']
            if len(linkage_refs) != 1 or len(points) != 1 or points[0].get('point_id') != item.get('point_id'):
                fail('E_POINT_BINDING', '/atoms/'+str(i), 'An imported record requires its exact Point and linkage owner')
            point = points[0]
            if not any(x.get('linkage_id') == original['linkage']['relation_id'] for x in point.get('linkages', [])):
                fail('E_LINKAGE_OWNER', '/atoms/'+str(i), 'Point does not own the linkage')
            bound = set(point.get('evidence_content_ids', [])) | set(point.get('evidence_figure_ids', []))
            cited = set(item.get('reference_content_ids', []))
            if not cited <= bound:
                fail('E_UNIT_OWNER', '/atoms/'+str(i), 'Relation source unit is not owned by its Point')
            actual_units = {p.get('unit_id') for p in ps if refs.get(p.get('source_id'), {}).get('kind') in ['article_content','figure']}
            if not cited <= actual_units:
                fail('E_UNIT_MISSING', '/atoms/'+str(i), 'A bound source sentence is missing')
    return {'sources_checked': len(refs), 'atoms_checked': len(pkg['atoms']),
            'semantic_interpretation_certified': False, 'scope': 'Exact selected bytes, ownership and literal bindings'}

def import_kg(root, limit=100):
    if type(limit) is not int or not 1 <= limit <= 1000:
        fail('E_LIMIT', '/limit', 'Import 1 to 1000 records per package')
    root = Path(root).resolve()
    sources, atoms = {}, []
    article_cache = {}
    def add(relative, kind, data=None, offset=None):
        path = safe_source(root, relative)
        raw = path.read_bytes() if data is None else data
        ref = dict(path=relative, sha256=hashlib.sha256(raw).hexdigest(), kind=kind)
        if offset is not None:
            ref.update(offset=offset, length=len(raw))
        key = 'src_'+digest(ref)[:32]
        sources[key] = dict(id=key, **ref)
        return key
    index = safe_source(root, 'Linkage/linkage_index.jsonl')
    warnings = []
    scanned = 0
    with index.open('rb') as f:
        while len(atoms) < limit:
            offset = f.tell()
            raw = f.readline()
            if not raw:
                break
            linkage = json.loads(raw)
            scanned += 1
            line_ref = add('Linkage/linkage_index.jsonl', 'linkage_line', raw, offset)
            for item in linkage.get('relation_items', []):
                if len(atoms) >= limit:
                    break
                point_id = item.get('point_id', '')
                if not re.fullmatch(r'P[0-9]+', point_id):
                    fail('E_POINT_ID', '/import', point_id)
                point_path = 'Point/'+point_id+'/point.json'
                point_ref = add(point_path, 'point')
                provenance = [dict(source_id=line_ref), dict(source_id=point_ref)]
                for unit in item.get('reference_content_ids', []):
                    match = re.fullmatch(r'(A[0-9]+)C[0-9]+', unit)
                    if not match:
                        figure = re.fullmatch(r'(A[0-9]+)F[0-9]+', unit)
                        if not figure:
                            fail('E_UNIT_ID','/import/'+unit,'Unsupported original unit ID')
                        candidates = [p for p in (root/'Article'/figure[1]/'figure').glob(unit+'.*') if p.is_file()]
                        if len(candidates) != 1:
                            fail('E_FIGURE','/import/'+unit,'A unique original figure file is required')
                        relative = candidates[0].relative_to(root).as_posix()
                        ref = add(relative,'figure')
                        provenance.append(dict(source_id=ref,unit_id=unit))
                        warnings.append({'unit':unit,'status':'figure_bytes_bound_without_visual_interpretation'})
                        continue
                    article_id = match[1]
                    if article_id not in article_cache:
                        relative = 'Article/'+article_id+'/content.json'
                        ref = add(relative, 'article_content')
                        record = json.loads(safe_source(root, relative).read_bytes())
                        article_cache[article_id] = (ref, {u['content_id']:u['text'] for u in record['content']})
                    ref, units = article_cache[article_id]
                    if unit not in units:
                        fail('E_UNIT_MISSING', '/import/'+unit, 'Bound source sentence missing')
                    provenance.append(dict(source_id=ref, unit_id=unit, quote=units[unit]))
                atoms.append(dict(id='kg_'+item['relation_item_id'], kind='kg_record',
                                  description=item.get('relation_description', ''),
                                  interpretation='raw_record_only_unreviewed',
                                  record={'linkage': linkage, 'item':item}, provenance=provenance))
    # Include only source ranges actually referenced by selected atoms.
    used = {p['source_id'] for a in atoms for p in a['provenance']}
    pkg = dict(format='maizelean.package.v1', id='kg_projection_'+str(limit),
               description='Read-only actual KG projection; existence and provenance only, no biological promotion.',
               atoms=atoms, facts=[a['id'] for a in atoms], rules=[],
               sources=[sources[k] for k in sorted(used)],
               import_scope={'requested':limit, 'imported':len(atoms), 'linkage_lines_scanned':scanned,
                             'warnings':warnings, 'semantically_reviewed_claims':0})
    verify_sources(pkg, root)
    return pkg
