import copy
from .domain import fail, semantic_entity, semantic_claim
from .biology import full_context

SIGNS={'expressionHigher':1,'readoutHigher':1,'promotes':1,'expressionLower':-1,'readoutLower':-1,'suppresses':-1}

MEASURED={k:v for k,v in SIGNS.items() if k not in ['promotes','suppresses']}

PROTOCOLS={'overexpressionOf':1,'lossOfFunctionOf':-1}

def intervention(source,binding,output,assumption,conflicts,pointer):
    if conflicts:fail('E_CONFLICT',pointer+'/conflicts','Unresolved counter-evidence blocks this hypothesis')
    if source['modality']!='reported' or binding['modality']!='reported':fail('E_INTERVENTION_MODALITY',pointer,'Both source readings must be reported')
    if source['predicate'] not in MEASURED or binding['predicate'] not in PROTOCOLS:
        fail('E_INTERVENTION_TYPE',pointer,'Use a measured signed contrast and an explicit intervention binding')
    if (semantic_entity(binding['subject'])!=semantic_entity(source['subject']) or full_context(binding['context'])!=full_context(source['context'])
        or binding['object']['kind']!='gene' or not binding['object']['taxon']
        or any(x!=binding['object']['taxon'] for x in [source['context']['taxon'],source['subject']['taxon'],source['object']['taxon']])):
        fail('E_INTERVENTION_BINDING',pointer,'Retain exact intervention actor, gene, taxon and complete experimental scope')
    if not all(source['context'].get(k) for k in ['control','treatment','readout']):
        fail('E_INTERVENTION_CONTEXT',pointer,'A known control, treatment and readout are required')
    if not isinstance(assumption,str) or not assumption.strip():fail('E_INTERVENTION_ASSUMPTION',pointer,'Interpretation requires an explicit assumption')
    expected=copy.deepcopy(source);expected.update(subject=copy.deepcopy(binding['object']),
        predicate='promotes' if MEASURED[source['predicate']]*PROTOCOLS[binding['predicate']]>0 else 'suppresses',modality='tentative')
    if semantic_claim(output)!=semantic_claim(expected):fail('E_INTERVENTION_OUTPUT',pointer,'Only a tentative, scoped functional hypothesis with the checked sign is licensed')
