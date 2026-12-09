import json
from .domain import fail
from .emission import lean_string

def render_json(value):
    if value is None:return '.nil'
    if type(value) is bool:return '(.bool '+str(value).lower()+')'
    if type(value) in [int,float]:return '(.number '+lean_string(json.dumps(value,allow_nan=False))+')'
    if isinstance(value,str):return '(.string '+lean_string(value)+')'
    if isinstance(value,list):return '(.array ['+','.join(render_json(v) for v in value)+'])'
    if isinstance(value,dict):return '(.object ['+','.join('('+lean_string(k)+','+render_json(v)+')' for k,v in value.items())+'])'
    fail('E_INPUT_JSON','/binding','Unsupported JSON value')

def witness(prefix,value,raw):
    proof='by rfl' if json.dumps(value,ensure_ascii=False).isascii() else 'by\n  exact beq_iff_eq.mp (by decide +kernel : ((Input.prettyBytes '+prefix+'_json) == '+prefix+'_bytes.toList) = true)'
    return [
      'def '+prefix+'_json : Input.Json := '+render_json(value),
      'def '+prefix+'_bytes : Array Nat := #['+','.join(str(b) for b in raw.encode('ascii'))+']',
      'theorem '+prefix+'_rendered : Input.prettyBytes '+prefix+'_json = '+prefix+'_bytes.toList := '+proof,
      'theorem '+prefix+'_actual_input : Input.Represents '+prefix+'_json '+prefix+'_bytes := Input.checked_input '+prefix+'_json '+prefix+'_bytes '+prefix+'_rendered',
      '#print axioms '+prefix+'_actual_input']

def binding_source(source,values,texts):
    lines=['import extension.InputBinding',source,'open MaizeLean MaizeLean.Input',
      'set_option maxRecDepth 262144','set_option maxHeartbeats 32000000']
    lines+=witness('package_input',values[0],texts[0])+witness('request_input',values[1],texts[1])
    lines += [
      'theorem input_package_semantics : Input.packageBinding package_input_json declarations = true := by decide +kernel',
      'theorem input_request_semantics : Input.requestBinding request_input_json permitted requested = true := by decide +kernel',
      '#print axioms input_package_semantics','#print axioms input_request_semantics']
    return '\n'.join(lines)+'\n'
