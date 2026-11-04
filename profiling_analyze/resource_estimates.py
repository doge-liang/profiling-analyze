"""Bounded logical workload estimates; never label them measured MFU/HBM usage."""
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs'
DEFAULT_HARDWARE = CONFIG_DIR / 'hardware-dv200-1.8g.json'
SOURCE_CONTRACT = CONFIG_DIR / 'resource-source-contract.json'
QUANT = 'aclnnQuantMatmulV5_QuantBatchMatmulV3_QuantBatchMatmulV3'
BATCH = 'aclnnTransposeQuantBatchMatMul_TransposeQuantBatchMatMul_TransposeQuantBatchMatMul'
DENSE = 'aclnnMatmul_MatMulV3Common_MatMulV3'
GROUPED = 'aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul'
DTYPES = {'DT_FLOAT8_E4M3FN': ('fp8', 1), 'DT_FLOAT8_E5M2': ('fp8', 1),
          'DT_FLOAT8_E8M0': ('scale8', 1), 'DT_BF16': ('bf16', 2), 'BFLOAT16': ('bf16', 2),
          'DT_FLOAT16': ('fp16', 2), 'FLOAT16': ('fp16', 2), 'FLOAT': ('fp32', 4),
          'DT_FLOAT': ('fp32', 4), 'FLOAT32': ('fp32', 4), 'INT64': ('int64', 8),
          'INT32': ('int32', 4), 'UINT64': ('uint64', 8), 'BOOL': ('bool', 1),
          'INT8': ('int8', 1), 'UINT8': ('uint8', 1)}


def _unique_pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError('Duplicate hardware key: ' + key)
        out[key] = value
    return out


def load_hardware(path=None):
    """Explicit positive specifications; no precision aliases or efficiency defaults."""
    selected = Path(path) if path else DEFAULT_HARDWARE
    with selected.open(encoding='utf-8-sig') as f:
        config = json.load(f, object_pairs_hook=_unique_pairs)
    required = {'schema_version','name','peak_tflops','hbm_bandwidth_bytes_s','hbm_capacity_bytes','io_bandwidth_bytes_s'}
    allowed = required | {'counter_time_semantics','counter_time_semantics_evidence','notes'}
    if not isinstance(config, dict) or not required <= config.keys() or set(config)-allowed:
        raise ValueError('Invalid hardware fields')
    if type(config['schema_version']) is not int or config['schema_version'] != 1:
        raise ValueError('Unsupported hardware schema')
    if not isinstance(config['name'], str) or not config['name'].strip():
        raise ValueError('Hardware name must be nonempty')
    peaks = config['peak_tflops']
    if not isinstance(peaks, dict) or not peaks or set(peaks)-{'fp16','bf16','fp8','fp4','fp32','fp8_x_fp4'}:
        raise ValueError('Peak precisions must be explicit supported keys')
    for value in [*peaks.values(), *(config[k] for k in required if k.endswith(('_bytes_s','_bytes')))]:
        if type(value) not in (int,float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Hardware specifications must be finite positive numbers')
    semantics = config.get('counter_time_semantics', 'unverified')
    if semantics not in ('unverified','per_kernel_time'):
        raise ValueError('Unsupported counter time semantics')
    if semantics == 'per_kernel_time' and not config.get('counter_time_semantics_evidence'):
        raise ValueError('Counter aggregation needs a specification/evidence reference')
    config['counter_time_semantics'] = semantics
    config['source'] = 'user_supplied_specification' if path else 'default_assumption_not_measured_hardware'
    config['source_path'] = str(selected.resolve())
    config['sha256'] = hashlib.sha256(selected.read_bytes()).hexdigest()
    return config


def _parts(value):
    return str(value or '').strip().strip('"').split(';')


def _shapes(value):
    result = []
    for part in _parts(value):
        if not part.strip():
            result.append(None)
            continue
        dims = tuple(int(x.strip()) for x in part.split(','))
        if not dims or any(x <= 0 for x in dims):
            raise ValueError('unresolved_dynamic_or_zero_shape')
        result.append(dims)
    return result


def _logical_bytes(shapes, dtypes, formats):
    if len(shapes) != len(dtypes) or len(shapes) != len(formats):
        raise ValueError('tensor_signature_lengths_mismatch')
    total = 0
    for shape, dtype, layout in zip(shapes, dtypes, formats):
        if shape is None:
            if dtype not in ('','DT_UNDEFINED'):
                raise ValueError('optional_tensor_shape_missing')
            continue
        if layout not in ('ND','NCHW','NCL'):
            raise ValueError('packed_or_unknown_layout_not_supported')
        if dtype not in DTYPES:
            raise ValueError('dtype_byte_width_unconfirmed')
        total += math.prod(shape) * DTYPES[dtype][1]
    return total


class ResourceEstimator:
    def __init__(self, model, hardware):
        self.hardware = hardware
        contract = json.loads(SOURCE_CONTRACT.read_text(encoding='utf-8'))
        runtime = model.get('runtime_evidence', {})
        root = Path(runtime['runtime_root']) if runtime.get('runtime_root') else None
        self.source_evidence = {}
        for key, item in contract['files'].items():
            p = root / item['path'] if root else None
            digest = hashlib.sha256(p.read_bytes()).hexdigest() if p and p.is_file() else None
            self.source_evidence[key] = dict(path=str(p) if p else None,
                sha256=digest, reviewed_sha256=item['sha256'],
                confirmed=bool(runtime.get('source_authority') == 'user_confirmed_runtime_tree' and digest == item['sha256']))

    def __call__(self, row):
        name = row.get('Name', '')
        result = dict(flops=None, compute_dtype=None, peak_tflops=None, normalized_compute_ns=None,
                      logical_read_bytes=None, logical_write_bytes=None, formula_id=None,
                      status='unavailable', reasons=[], evidence=[],
                      source_type='estimated', scope='matrix_body_and_logical_external_tensor_io_only',
                      excludes='quantization_activation_cache_reuse_network_and_actual_HBM_traffic')
        if name == GROUPED:
            result['reasons'] = ['actual_group_lengths_not_recorded','mixed_precision_peak_and_packed_layout_unconfirmed']
            return result
        if name not in (QUANT, BATCH, DENSE):
            result['reasons'] = ['operator_formula_not_supported']
            return result
        source_key = 'fp8_transpose_batch' if name == BATCH else 'dense_linear' if name == DENSE else 'fp8_linear'
        source = self.source_evidence[source_key]
        result['evidence'].append(deepcopy(source))
        if not source['confirmed']:
            result['reasons'] = ['runtime_source_contract_not_confirmed']
            return result
        try:
            inputs = _shapes(row.get('Input Shapes'))
            outputs = _shapes(row.get('Output Shapes'))
            types = _parts(row.get('Input Data Types'))
            formats = _parts(row.get('Input Formats'))
            if len(inputs) < 2 or len(types) < 2 or len(formats) < 2 or not inputs[0] or not inputs[1] or not outputs[0]:
                raise ValueError('matrix_operands_or_output_missing')
            if formats[:2] != ['ND','ND']:
                raise ValueError('matrix_storage_layout_unconfirmed')
            left, right, output = inputs[0], inputs[1], outputs[0]
            if name == BATCH:
                # Reviewed call: perm_x1=(1,0,2), perm_x2=(0,1,2), perm_y=(1,0,2).
                if len(left) != 3 or len(right) != 3 or len(output) != 3:
                    raise ValueError('batch_rank_mismatch')
                m, batch, k = left
                if right[:2] != (batch,k) or output != (m,batch,right[2]):
                    raise ValueError('batch_permutation_or_shape_mismatch')
                n = right[2]
                result['flops'] = batch*2*m*n*k
                result['formula_id'] = 'transpose_batch_permuted_2BMNK_v1'
            else:
                if len(left) != 2 or len(right) != 2 or len(output) != 2:
                    raise ValueError('dense_rank_mismatch')
                m,k = left; n = output[1]
                if output[0] != m or right not in ((n,k),(k,n)):
                    raise ValueError('matrix_dimension_or_transpose_mismatch')
                result['flops'] = 2*m*n*k
                result['formula_id'] = 'dense_matrix_2MNK_v1'
            precision = [DTYPES.get(t, (None,None))[0] for t in types[:2]]
            if not precision[0] or precision[0] != precision[1] or precision[0] not in ('fp8','fp16','bf16','fp32'):
                result['flops'] = None
                raise ValueError('compute_precision_unconfirmed')
            if name in (QUANT,BATCH) and precision != ['fp8','fp8']:
                result['flops'] = None
                raise ValueError('reviewed_fp8_rule_dtype_mismatch')
            if name == DENSE and precision[0] == 'fp32' and row.get('HF32 Eligible') != 'NO':
                result['flops'] = None
                raise ValueError('hf32_compute_mode_unconfirmed')
            result['compute_dtype'] = precision[0]
            peak = self.hardware['peak_tflops'].get(precision[0])
            if peak:
                result['peak_tflops'] = peak
                result['normalized_compute_ns'] = result['flops'] / (peak*1000)
            else:
                result['reasons'].append('precision_peak_not_supplied:'+precision[0])
            result['evidence'].append('CSV shapes and output dimensions; effective API tensor execution size, not request token count')
            try:
                result['logical_read_bytes'] = _logical_bytes(inputs, types, formats)
                result['logical_write_bytes'] = _logical_bytes(outputs, _parts(row.get('Output Data Types')), _parts(row.get('Output Formats')))
            except ValueError as exc:
                result['logical_read_bytes'] = result['logical_write_bytes'] = None
                result['reasons'].append(str(exc))
            result['status'] = 'estimated_supported_subset'
        except (ValueError,TypeError,IndexError,OverflowError) as exc:
            result['reasons'].append(str(exc))
        return result
