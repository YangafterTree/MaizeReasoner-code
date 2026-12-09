"""Explicit identity substitution and lossless scoped-effect normalization.

These rules consume reviewed source claims. They neither select aliases from
spelling nor supply experimental conditions missing from the source claim.
"""
import copy
from .domain import fail, shape, semantic_entity, semantic_claim

EFFECT_READOUTS = {'expression', 'floweringTime', 'droughtTolerance'}
EFFECT_DIRECTIONS = {'increased', 'decreased', 'notSignificant'}
PROTOCOLS = {
    'long_day': (None, 'longDay'),
    'short_day': (None, 'shortDay'),
}
SIGNATURES = {
    ('expression', 'promotes'): ('expression', 'increased'),
    ('expression', 'expressionHigher'): ('expression', 'increased'),
    ('expression', 'suppresses'): ('expression', 'decreased'),
    ('expression', 'expressionLower'): ('expression', 'decreased'),
    ('delayed_flowering', 'affects'): ('floweringTime', 'increased'),
    ('drought_tolerance', 'promotes'): ('droughtTolerance', 'increased'),
    ('anthesis_no_significant_difference', 'noSignificantDifference'): ('floweringTime', 'notSignificant'),
}


def full_context(c):
    from .domain import CONTEXT
    return {k: c.get(k) for k in CONTEXT}


def identity_rewrite(source, identity, output, position, pointer):
    if position not in ['subject', 'object']:
        fail('E_IDENTITY_POSITION', pointer+'/position', 'Select subject or object explicitly')
    a, b = identity['subject'], identity['object']
    if identity['predicate'] != 'exactIdentity' or identity['modality'] != 'reported':
        fail('E_IDENTITY_RELATION', pointer, 'A reported exact identity is required; family, product and homology are distinct')
    if (a['kind'] not in ['gene', 'transcript', 'protein'] or a['kind'] != b['kind']
            or a['taxon'] is None or a['taxon'] != b['taxon']
            or a.get('assembly') != b.get('assembly') or identity['context']['taxon'] != a['taxon']):
        fail('E_IDENTITY_BINDING', pointer, 'Identity must retain known taxon, entity kind and assembly scope')
    if semantic_entity(source[position]) != semantic_entity(a):
        fail('E_IDENTITY_ACTOR', pointer, 'Identity subject must bind the selected source argument exactly')
    if full_context(source['context']) != full_context(identity['context']):
        fail('E_IDENTITY_SCOPE', pointer, 'Identity evidence must have the same explicit experimental scope')
    expected = copy.deepcopy(source)
    expected[position] = copy.deepcopy(b)
    if semantic_claim(output) != semantic_claim(expected):
        fail('E_IDENTITY_REWRITE', pointer, 'Only the bound argument may change; retain predicate, other argument, modality and all context')


def identity_composition(inputs,output,template,pointer):
    required=1 if template=='identity_symmetry' else 2
    if len(inputs)!=required:fail('E_RULE_TYPES',pointer,'Wrong number of identity premises')
    for c in inputs:
        # Reusing the exact rewrite eligibility policy avoids divergent identity criteria.
        identity_rewrite(c,c,dict(c,subject=c['object']),'subject',pointer)
    if template=='identity_symmetry':
        expected=copy.deepcopy(inputs[0]);expected['subject'],expected['object']=copy.deepcopy(inputs[0]['object']),copy.deepcopy(inputs[0]['subject'])
    else:
        a,b=inputs
        if semantic_entity(a['object'])!=semantic_entity(b['subject']) or full_context(a['context'])!=full_context(b['context']):
            fail('E_IDENTITY_JOIN',pointer,'Identity transitivity requires the same typed middle actor and complete scope')
        expected=copy.deepcopy(a);expected['object']=copy.deepcopy(b['object'])
    if semantic_claim(output)!=semantic_claim(expected):fail('E_IDENTITY_COMPOSITION',pointer,'Composed identity must retain the exact actors, modality and scope')


def project_effect(claim):
    signature = SIGNATURES.get((claim['context'].get('readout'), claim['predicate']))
    if signature is None or claim['modality'] != 'reported':
        return None
    intervention, photoperiod = PROTOCOLS.get(claim['context'].get('treatment'), (None, None))
    return dict(readout=signature[0], direction=signature[1], intervention=intervention, photoperiod=photoperiod)


def validate_effect(effect, pointer):
    shape(effect, ['readout', 'direction', 'intervention', 'photoperiod'], [], pointer)
    for key, allowed in [('readout', EFFECT_READOUTS), ('direction', EFFECT_DIRECTIONS),
                         ('intervention', {None, 'overexpression'}), ('photoperiod', {None, 'longDay', 'shortDay'})]:
        if not isinstance(effect[key], (str, type(None))) or effect[key] not in allowed:
            fail('E_EFFECT_VALUE', pointer+'/'+key, 'Unsupported scoped-effect value')
