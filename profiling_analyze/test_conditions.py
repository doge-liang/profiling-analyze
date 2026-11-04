"""User-declared benchmark context, independent of runtime attribution evidence."""
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path


GROUPS = ('case', 'models', 'deployment', 'hardware', 'software', 'workload',
          'speculation', 'execution', 'capture')


def _read(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate configuration key: ' + key)
            result[key] = value
        return result
    data = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=pairs)
    def check(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('Configuration numbers must be finite')
        if isinstance(value, dict):
            for item in value.values(): check(item)
        if isinstance(value, list):
            for item in value: check(item)
    check(data)
    if not isinstance(data, dict):
        raise ValueError('Configuration must be a JSON object: ' + str(path))
    return data, dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                      source_type='user_configuration', measured=False)


def load_test_conditions(path=None, model_config=None):
    result = dict(schema_version=1, sources={}, status='not_provided')
    if path:
        data, source = _read(path)
        if type(data.get('schema_version')) is not int or data['schema_version'] != 1:
            raise ValueError('Test conditions require schema_version=1')
        unknown = set(data) - set(GROUPS) - {'schema_version'}
        if unknown:
            raise ValueError('Unknown test condition groups: ' + ', '.join(sorted(unknown)))
        for key in GROUPS:
            if key in data and not isinstance(data[key], dict):
                raise ValueError('Test condition group must be an object: ' + key)
        result.update(data)
        result['sources']['test_conditions'] = source
        result['status'] = 'configured'
    models = result.setdefault('models', {})
    if set(models) - {'target', 'draft'}:
        raise ValueError('models supports target and draft')
    for role, config in models.items():
        if not isinstance(config, dict):
            raise ValueError('Model configuration must be an object: ' + role)
    if model_config:
        config, source = _read(model_config)
        if models.get('target') and models['target'] != config:
            raise ValueError('Conflicting target model configurations; provide one authoritative configuration')
        models['target'] = config
        result['sources']['model_config'] = source
        result['status'] = 'configured'
    for role, config in models.items():
        for key in ('num_hidden_layers', 'hidden_size', 'num_attention_heads', 'num_key_value_heads'):
            value = config.get(key)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(role + '.' + key + ' must be a positive integer')
    mode = result.get('case', {}).get('load_mode')
    if mode is not None and mode not in ('dummy', 'weights', 'unknown'):
        raise ValueError('case.load_mode must be dummy, weights or unknown')
    enabled = result.get('speculation', {}).get('enabled')
    if enabled is not None and type(enabled) is not bool:
        raise ValueError('speculation.enabled must be a boolean or null')
    acceptance = result.get('speculation', {}).get('acceptance_rate_assumption')
    if acceptance is not None and (type(acceptance) not in (int, float) or not 0 <= acceptance <= 1):
        raise ValueError('speculation.acceptance_rate_assumption must be in [0, 1] or null')
    for key, value in result.get('deployment', {}).items():
        if key in ('dp', 'ep', 'tp', 'pp') and value is not None and (type(value) is not int or value <= 0):
            raise ValueError('deployment.' + key + ' must be a positive integer or null')
    return result


def attach_test_conditions(data, conditions=None):
    context = deepcopy(conditions or load_test_conditions())
    # Display both values on disagreement; never change canonical roles/layer counts.
    observed_config = data.get('model_config', {})
    target = context.get('models', {}).get('target', {})
    context['conflicts'] = [dict(field=key, supplied=value, runtime=observed_config[key])
                            for key, value in target.items()
                            if key in observed_config and value != observed_config[key]]
    context['runtime_model_config'] = deepcopy(observed_config)
    context['runtime_derived_config'] = deepcopy(data.get('runtime_derived_config', {}))
    data['test_conditions'] = context
    return data
