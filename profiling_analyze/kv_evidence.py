"""Observed KV consumer tensors under a reviewed source and operator schema."""
import json
from pathlib import Path
from .supplementary import file_info, _parts, _shape

CONTRACT = Path(__file__).resolve().parents[1] / 'configs/kv-input-reviewed.json'


def collect(model, kernels):
    contract = json.loads(CONTRACT.read_text(encoding='utf-8'))
    result = dict(status='unavailable', sources=[file_info(CONTRACT)], rows=[], issues=[],
                  policy=contract['scope'], reason='reviewed_kv_sources_required')
    runtime = model.get('runtime_evidence', {})
    if runtime.get('model_fields', {}).get('model_type') != contract['model_type']:
        return result
    root = Path(runtime.get('runtime_root', ''))
    for expected in contract['sources']:
        path = root / expected['path']
        if not path.is_file():
            return result
        actual = file_info(path)
        if actual['sha256'] != expected['sha256']:
            return result
        result['sources'].append(actual)
    forwards = {f['device_forward_id']: f for f in model['forwards']}
    for k in kernels:
        if k['raw'].get('Name') != contract['kernel']:
            continue
        ids = k.get('device_forward_ids', [])
        f = forwards.get(ids[0], {}) if len(ids) == 1 else {}
        if (k['status'] != 'matched' or not k.get('owner') or not f.get('role_verified')
                or f.get('cpu_step_ids') != [k['owner']] or f.get('step_association_confidence') == 'conflict'):
            result['issues'].append(dict(csv_line=k.get('csv_line'), reason='kv_membership_unverified'))
            continue
        shapes, dtypes, formats = [_parts(k['raw'].get(key)) for key in ('Input Shapes','Input Data Types','Input Formats')]
        if not len(shapes) == len(dtypes) == len(formats) == contract['input_count']:
            result['issues'].append(dict(csv_line=k['csv_line'], reason='kv_signature_schema_mismatch'))
            continue
        for position, name in contract['parameters'].items():
            i = int(position)
            if dtypes[i] in ('', 'DT_UNDEFINED') and not shapes[i].strip():
                continue
            try:
                shape = _shape(shapes[i])
                if len(shape) != 4 or dtypes[i] not in ('DT_FLOAT8_E4M3FN', 'DT_HIFLOAT8') or formats[i] != 'ND':
                    raise ValueError('unsupported KV storage layout')
            except ValueError as exc:
                result['issues'].append(dict(csv_line=k['csv_line'], parameter=name, reason=str(exc)))
                continue
            result['rows'].append(dict(step_id=k['owner'], forward_id=ids[0],
                role='main' if f['role']=='main_candidate' else 'draft', parameter=name,
                shape=shape, dtype=dtypes[i], format=formats[i], input_index=i,
                kernel=contract['kernel'], source_event_id=k['source_event_id'], csv_line=k['csv_line'],
                status='observed_consumer_storage_tensor',
                limitation='存储张量的 Shape/Dtype；不表示有效上下文长度或全部 KV 组件精度'))
    result['status'] = 'partial' if result['rows'] else 'unavailable'
    result['reason'] = 'observed_attention_kv_subset' if result['rows'] else 'no_supported_kv_consumer'
    return result
