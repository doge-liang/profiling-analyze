"""Offline Chinese workload report; rendering does not infer missing measurements.

``render_report(data, path)`` consumes workload schema 1 and returns the HTML
path. ``path`` may name the HTML file or its destination directory. Required
``steps`` and ``views`` arrays are validated; optional null fields remain unknown.
The report embeds view aggregates, not the raw ``kernels`` audit. Absolute ns
are strings, with browser subtraction performed in integer arithmetic. Large
raw-evidence lists are bounded and linked to the caller's CSV/JSON companions.
Large payloads use a deduplicated object pool and local gzip decoding (modern
Edge/Chrome/Firefox); no CDN, request, or external JavaScript is required.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import math
from collections.abc import Mapping
from pathlib import Path


_TOP_LEVEL = (
    "test_conditions", "model_config", "capture", "drilldown", "supplementary", "supplementary_reports",
    "schema_version", "metadata", "hardware", "steps", "views", "audit",
    "policies", "assets", "parameters", "sources", "validation", "rank_overview", "rank_timing_reports", "rank_resources", "rank_operators",
)
_STRUCTURAL_LISTS = {"steps", "views", "operators", "hotspots", "signatures", "auxiliary", "step_ids", "overview_step_ids", "aligned_steps", "samples", "rank_ids", "groups", "members", "rows", "rank_timing_reports", "trend", "definitions", "calls", "lanes", "intervals"}
_VIEW_FIELDS = frozenset(("selection", "scope", "step_ids", "status", "denominator_ns",
                          "metrics", "operators", "hotspots", "hotspot_grouping", "auxiliary", "resources", "communication",
                          "coverage", "conclusions"))
_OPERATOR_FIELDS = frozenset(("name", "count", "duration_ns", "kernel_share_pct",
                              "span_ratio_pct", "cumulative_share_pct", "source_event_ids",
                              "signatures", "estimates", "counters", "resource_ratios", "total_ns", "mean_ns",
                              "max_ns", "min_ns", "rank_values", "rank_count", "share_pct",
                              "variant_id", "input_shapes", "input_dtypes", "input_formats",
                              "output_shapes", "output_dtypes", "output_formats", "missing_signature_fields"))
_SIGNATURE_FIELDS = _OPERATOR_FIELDS | frozenset((
    "signature_id", "stream_id", "input_shapes", "input_dtypes", "input_formats",
    "output_shapes", "output_dtypes", "output_formats",
))
_COMPRESS_ABOVE_BYTES = 2_000_000
_POOL_CHUNK_OBJECTS = 20_000
_STRUCTURAL_LISTS.update(('supplementary_reports', 'entry_inputs', 'entry_issues', 'dispatch_reconciliation'))


def _overview_run_parameters(data):
    """Keep actual per-rank batch evidence separate from scheduling limits."""
    parameters = data.get("parameters", {})
    if isinstance(parameters, list):
        parameters = {row.get("name"): row.get("value") for row in parameters
                      if isinstance(row, Mapping)}
    if not isinstance(parameters, Mapping):
        parameters = {}
    metadata = data.get("metadata", {})
    batch = metadata.get("batch_size", {}) if isinstance(metadata, Mapping) else {}
    if not isinstance(batch, Mapping):
        batch = {}
    spec = parameters.get("--speculative-config", {})
    if not isinstance(spec, Mapping):
        spec = {}

    def count(value, minimum=1):
        if isinstance(value, str) and value.isascii() and value.isdecimal():
            value = int(value)
        return value if type(value) is int and value >= minimum else None

    batch_value = count(batch.get("value")) if batch.get("source") else None
    draft_candidates = count(spec.get("num_speculative_tokens"), minimum=0)
    return {
        "batch_size": batch_value,
        "batch_source": batch.get("source") if batch_value is not None else None,
        "batch_assumed": batch.get("status") == "assumed",
        "batch_limit": count(parameters.get("--max-num-seqs")),
        "draft_candidates": draft_candidates,
        "draft_steps": draft_candidates + 1 if draft_candidates is not None else None,
        "draft_method": spec.get("method"),
    }


def _prepare(data):
    if not isinstance(data, Mapping):
        raise ValueError("workload schema: data must be an object")
    if data.get("schema_version") != 1:
        raise ValueError("workload schema: schema_version must be 1")
    for key in ("steps", "views"):
        if not isinstance(data.get(key), list):
            raise ValueError(f"workload schema: {key} must be an array")
    step_ids = set()
    for step in data["steps"]:
        if not isinstance(step, Mapping) or not isinstance(step.get("step_id"), str) or not step["step_id"]:
            raise ValueError("workload schema: each step requires a canonical string step_id")
        if step["step_id"] in step_ids or step["step_id"] == "overview":
            raise ValueError("workload schema: duplicate or reserved step_id")
        step_ids.add(step["step_id"])
    view_ids = set()
    for view in data["views"]:
        if not isinstance(view, Mapping):
            raise ValueError("workload schema: each view must be an object")
        key = (view.get("selection"), view.get("scope"))
        if key[0] not in step_ids | {"overview"} or key[1] not in ("model", "main", "draft"):
            raise ValueError("workload schema: view selection/scope is not canonical")
        if key in view_ids:
            raise ValueError("workload schema: duplicate selection/scope view")
        view_ids.add(key)
        for field in ("operators", "step_ids"):
            if field in view and view[field] is not None and not isinstance(view[field], list):
                raise ValueError(f"workload schema: view {field} must be an array or null")
    truncations = []
    invalid_numbers = []
    evidence_catalog = {}
    compacted_paths = 0
    counter_samples_omitted = 0
    omitted_fields = 0
    prepared_objects = {}

    def bounded_notice(location, total, embedded):
        nonlocal compacted_paths
        compacted_paths += 1
        if len(truncations) < 300:
            truncations.append({"path": location, "total": total, "embedded": embedded})

    def evidence_preview(value, depth=0):
        if depth > 3:
            return {"preview_omitted": True, "kind": type(value).__name__}
        if isinstance(value, Mapping):
            keys = list(value)[:12]
            return {str(k): evidence_preview(value[k], depth + 1) for k in keys}
        if isinstance(value, (list, tuple)):
            return {"total": len(value), "preview": [evidence_preview(v, depth + 1) for v in value[:4]]}
        if isinstance(value, str) and len(value) > 800:
            return value[:800] + " … [完整证据见随附文件]"
        if isinstance(value, int) and abs(value) > 2**53 - 1:
            return str(value)
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)

    def evidence_reference(value):
        preview = evidence_preview(value)
        encoded = json.dumps(preview, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        ident = "preview:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]
        evidence_catalog.setdefault(ident, {"preview_only": True, "sample": preview})
        return {"evidence_preview_ref": ident, "full_evidence": "companion CSV / evidence_json / data_json"}

    def compact(value, key="", location="", depth=0):
        nonlocal counter_samples_omitted, omitted_fields
        if key == 'capture_sources' and isinstance(value, Mapping):
            from .capture_sources import compact as compact_capture
            value = compact_capture(value)
        if key == "values" and isinstance(value, (list, tuple)):
            counter_samples_omitted += len(value)
            return {"omitted_sample_count": len(value), "source": "companion CSV"}
        if key in ("evidence", "role_evidence", "resource_rule_evidence") and value:
            if isinstance(value, str) and value.startswith(("evidence:", "estimator-source:")):
                return value
            if (isinstance(value, (list, tuple)) and len(value) <= 12
                    and all(isinstance(v, str) and v.startswith(("evidence:", "estimator-source:")) for v in value)):
                return list(value)
            return evidence_reference(value)
        if key == "estimator_sources" and isinstance(value, Mapping):
            return {str(k): evidence_preview(v) for k, v in value.items()}
        if key == "evidence_sets" and isinstance(value, Mapping):
            return {"set_count": len(value), "full_evidence": "companion evidence_json / data_json",
                    "preview": {str(k): evidence_preview(v) for k, v in list(value.items())[:12]}}
        if key in ("denominator", "coverage") and isinstance(value, Mapping):
            summary = {str(k): compact(v, str(k), f"{location}.{k}", depth + 1)
                       for k, v in value.items() if not isinstance(v, (Mapping, list, tuple))}
            nested = {k: v for k, v in value.items() if isinstance(v, (Mapping, list, tuple))}
            if nested:
                summary["detail_preview"] = evidence_reference(nested)
            return summary
        if isinstance(value, Mapping):
            cache_key = (id(value), key)
            if cache_key in prepared_objects:
                return prepared_objects[cache_key]
            allowed = (_VIEW_FIELDS if key == "views_item" else _OPERATOR_FIELDS
                       if key == "operators_item" else _SIGNATURE_FIELDS if key == "signatures_item" else None)
            result = {}
            for k, v in value.items():
                if allowed is not None and k not in allowed:
                    omitted_fields += 1
                    continue
                if k in ("raw_events", "raw_kernels", "per_kernel", "kernel_records"):
                    omitted_fields += 1
                    continue
                result[str(k)] = compact(v, str(k), f"{location}.{k}", depth + 1)
            prepared_objects[cache_key] = result
            return result
        if isinstance(value, (list, tuple)):
            limit = None if key in _STRUCTURAL_LISTS or location.startswith(('test_conditions', 'model_config')) else 8 if key == "source_event_ids" else 80
            if limit is not None and len(value) > limit:
                bounded_notice(location, len(value), limit)
                value = value[:limit]
            item_key = key + "_item" if key in ("views", "operators", "signatures") else ""
            return [compact(v, item_key, f"{location}[{i}]", depth + 1) for i, v in enumerate(value)]
        if isinstance(value, int) and not isinstance(value, bool):
            absolute = key.endswith(("start_ns", "end_ns", "timestamp_ns", "origin_ns"))
            return str(value) if absolute or abs(value) > 2**53 - 1 else value
        if isinstance(value, float) and not math.isfinite(value):
            invalid_numbers.append(location)
            return None
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(value)

    result = {key: compact(data[key], key, key) for key in _TOP_LEVEL if key in data}
    result["overview_run_parameters"] = _overview_run_parameters(data)
    fallback_payloads = []  # Keep identity-cached inputs alive through preparation.
    if not result.get('drilldown'):
        from .report_structure import fallback_drilldown
        fallback_payloads.append(fallback_drilldown(data))
        result['drilldown'] = compact(fallback_payloads[-1], 'drilldown', 'drilldown')
    for index, report in enumerate(result.get('rank_timing_reports', [])):
        if not report.get('drilldown'):
            from .report_structure import fallback_drilldown
            fallback_payloads.append(fallback_drilldown(data['rank_timing_reports'][index]))
            report['drilldown'] = compact(fallback_payloads[-1], 'drilldown', 'rank_drilldown')
    from .rank_resources import resource_definitions
    result['resource_definitions'] = resource_definitions()
    result["evidence_catalog"] = evidence_catalog
    result["embedded_evidence"] = {
        "raw_kernels_embedded": False,
        "raw_kernel_count": len(data["kernels"]) if isinstance(data.get("kernels"), list) else None,
        "truncations": truncations,
        "truncated_path_count": compacted_paths,
        "truncation_log_limit": 300,
        "counter_samples_omitted": counter_samples_omitted,
        "unused_fields_omitted": omitted_fields,
        "source_event_id_preview_limit": 8,
        "evidence_catalog_semantics": "Deduplicated bounded previews, not complete evidence identities; full raw evidence is in companion files.",
        "nonfinite_values_replaced_with_null": invalid_numbers,
    }
    return result


def _pack_objects(value):
    """Intern repeated structures before compression and browser JSON parsing."""
    objects = []
    fingerprints = {}
    identities = {}

    def encode(item):
        if not isinstance(item, (dict, list)):
            return item
        identity = id(item)
        if identity in identities:
            return {"r": identities[identity]}
        kind = "dict" if isinstance(item, dict) else "list"
        body = ({k: encode(v) for k, v in item.items()} if kind == "dict"
                else [encode(v) for v in item])
        signature = hashlib.sha256(json.dumps([kind, body], ensure_ascii=False,
                                   separators=(",", ":"), sort_keys=True).encode('utf-8')).digest()
        index = fingerprints.get(signature)
        if index is None:
            index = len(objects)
            fingerprints[signature] = index
            objects.append([kind, body])
        identities[identity] = index
        return {"r": index}

    root = encode(value)
    return {"encoding": "object-pool-v1", "root": root, "objects": objects}


def _gzip_payload(value):
    encoded_bytes = 0
    buffer = io.BytesIO()
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    with gzip.GzipFile(fileobj=buffer, mode='wb', compresslevel=6, mtime=0) as compressed:
        pieces, size = [], 0
        for piece in encoder.iterencode(value):
            pieces.append(piece)
            size += len(piece)
            if size >= 65536:
                raw = ''.join(pieces).encode('utf-8')
                compressed.write(raw)
                encoded_bytes += len(raw)
                pieces, size = [], 0
        if pieces:
            raw = ''.join(pieces).encode('utf-8')
            compressed.write(raw)
            encoded_bytes += len(raw)
    return dict(encoding='gzip-base64', decoded_bytes=encoded_bytes,
                data=base64.b64encode(buffer.getvalue()).decode('ascii'))


def render_report(data, path):
    """Write one self-contained HTML, leaving companion evidence files untouched."""
    prepared = _prepare(data)
    pieces, encoded_bytes = [], 0
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    for piece in encoder.iterencode(prepared):
        pieces.append(piece)
        encoded_bytes += len(piece.encode('utf-8'))
        if encoded_bytes > _COMPRESS_ABOVE_BYTES:
            break
    if encoded_bytes > _COMPRESS_ABOVE_BYTES:
        del pieces
        packed = _pack_objects(prepared)
        del prepared
        if len(packed['objects']) > _POOL_CHUNK_OBJECTS:
            chunks = [_gzip_payload(packed['objects'][i:i + _POOL_CHUNK_OBJECTS])
                      for i in range(0, len(packed['objects']), _POOL_CHUNK_OBJECTS)]
            envelope = dict(encoding='object-pool-chunks-v1', root=packed['root'], chunks=chunks)
        else:
            envelope = _gzip_payload(packed)
        del packed
        payload = json.dumps(envelope, separators=(',', ':'))
    else:
        payload = ''.join(pieces)
    for literal, escaped in (("&", "\\u0026"), ("<", "\\u003c"), (">", "\\u003e"),
                             ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        payload = payload.replace(literal, escaped)
    target = Path(path)
    if target.suffix.lower() not in (".html", ".htm"):
        target = target / "workload_report.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    document = _HTML.replace("__WORKLOAD_JS__", _JS).replace("__WORKLOAD_PAYLOAD__", payload)
    target.write_text(document, encoding="utf-8")
    return target


_HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>推理负载分析</title>
<style>
[hidden]{display:none!important}:root{--ink:#192c45;--muted:#60728a;--paper:#f3f6fb;--line:#dbe4ef;--blue:#2366c8;--teal:#008978;--amber:#9c660b;--purple:#7755bd}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px/1.65 system-ui,"Microsoft YaHei",sans-serif}a{color:var(--blue)}button,select{font:inherit}button{cursor:pointer}button:focus-visible,select:focus-visible,a:focus-visible,[tabindex]:focus-visible{outline:3px solid #dca832;outline-offset:3px}header{background:linear-gradient(120deg,#12233c,#234e75);color:white;padding:35px max(24px,calc((100vw - 1440px)/2)) 30px}header h1{font-size:30px;letter-spacing:1px;margin:0}.toolbar{position:sticky;top:0;z-index:3;background:#ffffffed;backdrop-filter:blur(10px);border-bottom:1px solid var(--line);padding:14px 24px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}.toolbar label{font-weight:650}.toolbar select{max-width:440px;padding:7px 10px;border:1px solid #bccbdd;border-radius:7px;background:white}.button,.tabs button{border:1px solid #c6d3e3;background:white;color:var(--ink);padding:7px 12px;border-radius:7px;text-decoration:none}.button:hover,.tabs button:hover{background:#eef5ff}.tabs{display:flex;gap:7px;flex-wrap:wrap}.tabs button[aria-pressed=true]{background:var(--blue);color:white;border-color:var(--blue)}.layout{max-width:1488px;margin:24px auto;display:grid;grid-template-columns:190px minmax(0,1fr);gap:22px;padding:0 24px}nav{align-self:start;position:sticky;top:100px;font-size:13px}nav a{display:block;color:var(--muted);padding:6px 10px;text-decoration:none;border-left:2px solid var(--line)}nav a:hover{color:var(--blue);border-color:var(--blue)}main{min-width:0}section{background:white;border:1px solid var(--line);border-radius:12px;padding:24px;margin:0 0 22px;scroll-margin-top:125px;box-shadow:0 3px 12px #1c365506}h2{font-size:21px;margin:0 0 14px}h3{font-size:16px;margin:17px 0 9px}.section-number{font-size:12px;letter-spacing:1px;color:var(--blue);margin-right:9px}.muted,.note{color:var(--muted)}.note{font-size:12px}.notice{border-left:3px solid #91afd2;background:#f4f8fe;padding:10px 14px;margin:12px 0}.warning{border-color:#cfa446;background:#fff9ed}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.card{border:1px solid var(--line);border-radius:9px;padding:16px;min-width:0}.card .value{font-size:25px;font-weight:730;color:var(--blue);line-height:1.3;margin:8px 0}.card.primary{background:#edf5ff;border-color:#adc8eb}.card h3{margin:0 0 8px;font-size:14px}.tag{font-size:11px;border:1px solid var(--line);border-radius:4px;padding:2px 5px;display:inline-block;margin:0 5px 5px 0;color:var(--muted)}.tag.estimate{color:var(--amber);background:#fff8e8}.tag.measured{color:var(--teal);background:#edf9f5}.table-wrap{overflow:auto;margin:12px 0}table{border-collapse:collapse;width:100%;font-size:12px}th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:9px 10px}th{background:#f2f6fb;color:#475f7e;white-space:nowrap}td{overflow-wrap:anywhere}tbody tr:hover{background:#f9fbff}code,pre{font-family:ui-monospace,Consolas,monospace;font-size:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fb;padding:12px;border-radius:7px;max-height:440px;overflow:auto}details{margin:9px 0}summary{cursor:pointer;color:#355c88}.chart{overflow:auto}.chart svg{display:block;width:100%;min-width:700px;height:auto}.chart text{font:12px system-ui,"Microsoft YaHei",sans-serif;fill:var(--ink)}.chart [data-op],.chart [data-step]{cursor:pointer}.chart [data-op]:hover rect,.chart [data-step]:hover rect{opacity:.8}.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:12px;margin:10px 0}.swatch{width:12px;height:12px;border-radius:3px;display:inline-block;margin-right:5px}.links{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}.operator-button{border:0;padding:0;color:var(--blue);text-align:left;background:transparent;font:inherit;cursor:pointer}.operator-button[aria-pressed=true]{font-weight:750;text-decoration:underline}.heat-cell{min-width:105px}.empty{color:var(--muted);background:#f5f7fa;padding:14px;border-radius:7px}.observations li{padding:5px 0}.formula{font-family:ui-monospace,Consolas,monospace;font-size:12px}.statusline{margin:0 0 14px;color:var(--muted);font-size:12px}.trace-summary{display:flex;gap:12px;flex-wrap:wrap}.trace-summary span{border-bottom:2px solid var(--line)}footer{color:var(--muted);font-size:12px;text-align:center;padding:12px 24px 35px}.sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)}@media(max-width:1100px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.layout{grid-template-columns:1fr}nav{display:none}}@media(max-width:650px){header h1{font-size:23px}.grid{grid-template-columns:1fr}.layout{padding:0 10px}section{padding:17px}.toolbar{position:static;padding:12px}.toolbar select{max-width:95vw}.card .value{font-size:23px}}@media print{.toolbar,nav,.button{display:none}.layout{display:block;padding:0}section{break-inside:avoid;box-shadow:none}header{background:white;color:var(--ink)}header p{color:var(--muted)}}
#overview-statistics tr[data-selected="true"],#resource-measured tr[data-selected="true"],#resource-estimated tr[data-selected="true"]{background:#edf5ff}#resource-measured th:nth-child(n+4),#resource-measured td:nth-child(n+4),#resource-estimated th:nth-child(n+4),#resource-estimated td:nth-child(n+4){text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}#overview-statistics th:nth-child(n+2),#overview-statistics td:nth-child(n+2){text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}.overview-trend-controls{display:flex;gap:16px;flex-wrap:wrap;align-items:center}.overview-trend-controls label{display:flex;gap:7px;align-items:center;font-size:13px}.overview-trend-controls select,.overview-trend-controls input{font:inherit;padding:7px 9px;border:1px solid #bccbdd;border-radius:6px;background:white}.overview-trend-controls input{width:76px}.overview-trend-controls input:disabled{background:#f2f6fb;color:#60728a}.alignment-lane-layout{display:grid;grid-template-columns:90px minmax(0,1fr);border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:14px 0}.alignment-lane-scroll{overflow-x:auto;min-width:0;background:white}.alignment-lane-scroll svg{display:block}.alignment-lane-scroll svg text{font:11px system-ui,"Microsoft YaHei",sans-serif;fill:var(--ink)}.alignment-lane-scroll [data-lane-step]{cursor:pointer}.alignment-lane-scroll [data-lane-step]:focus-visible{outline:2px solid #12233c}.alignment-rank-label{display:flex;flex-direction:column;justify-content:center;padding:0 10px;border-bottom:1px solid var(--line);background:#f4f7fb;font-size:13px}.alignment-rank-label small{font-size:10px;color:var(--muted)}#alignment-step-colors{display:flex;gap:6px;flex-wrap:wrap;padding:12px 0}.alignment-color-key{border:1px solid #b3c0d1;border-radius:5px;color:#172d47;padding:5px 9px;font-size:12px}.alignment-color-key[aria-pressed=true]{outline:2px solid #172d47}.alignment-step-chips{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0 14px}.alignment-step-chips span{padding:4px 8px;background:white;border:1px solid var(--line);border-radius:5px;font-size:12px}.metric-summary h4{font-size:14px;margin:20px 0 6px;color:var(--ink)}.metric-summary table{table-layout:fixed;min-width:780px}.metric-summary th:nth-child(1){width:20%}.metric-summary th:nth-child(2){width:15%}.metric-summary th:nth-child(3){width:47%}.metric-summary th:nth-child(4){width:18%}.metric-summary td:nth-child(2),.metric-summary th:nth-child(2){text-align:right}.metric-value{font-weight:650;font-variant-numeric:tabular-nums;white-space:nowrap}.metric-basis{margin-bottom:4px}.metric-summary .note{margin:5px 0}.metric-summary td details{margin:0}.metric-summary pre{font-size:11px;max-height:320px}.metric-summary .tag{white-space:normal}.section-filter{flex-wrap:wrap;margin:0 0 14px;padding:10px 12px;background:#f5f8fc;border-radius:7px}.section-filter select{max-width:300px}</style></head><body>
<header><h1 id="report-title">推理负载分析</h1></header>
<div id="chapter-toolbar" class="toolbar" aria-label="报告章节导航"></div>
<div class="layout"><nav aria-label="报告章节"><a href="#test-conditions">01 部署与测试条件</a><a href="#overview">02 整体耗时总览</a><a href="#rank-analysis">03 Rank / Step 分析</a><a href="#layer-analysis">04 模型层与算子分析</a></nav><main>
<noscript><p class="notice warning">请启用 JavaScript 查看离线报告。原始记录见随附 CSV / JSON。</p></noscript>
<div id="schema-notices"></div>
<section id="methods"><h2><span class="section-number">01</span>分析范围与采集信息</h2><div id="context"></div><p id="analysis-range">统计范围为已关联设备事件。执行路径依据见采集信息，请求阶段需运行记录确认。概览排除首轮；选择首轮可查看其明细。</p><p>MODEL 包含 Target 与 Draft 的已关联设备事件。设备侧执行耗时 = 最晚结束 − 最早开始，包含事件间隙；两者重叠时按整体边界计时。统计覆盖已关联事件。计算 Host 与 NPU 的等待时间需校准两侧时钟。</p><div id="scope-method" class="notice"></div></section>
<section id="overview"><h2><span class="section-number">02</span>总览</h2><p id="overview-context" class="notice"></p><div id="overview-statistics"></div><details><summary>查看指标定义与计算方式</summary><div id="overview-metric-definitions"></div></details><h3>各 rank 时序对比</h3><div class="overview-trend-controls"><label>指标 <select id="overview-trend-metric"></select></label></div><p id="overview-trend-note" class="note"></p><div id="overview-trend-legend" class="legend"></div><div id="overview-trend-chart" class="chart"></div><details id="raw-step-latencies" open><summary>所选范围的 Step 时延曲线</summary><p id="step-latency-note" class="note"></p><div id="step-latency-chart" class="chart"></div></details>
</section>
<section id="resources"><h2><span class="section-number">03</span>资源实测与估算</h2><p id="resource-context" class="notice"></p><h3>实测 · 原生计数器与带宽</h3><div id="resource-measured"></div><h3>估算 · 逻辑工作量与规格占比</h3><div id="resource-estimated"></div><p class="note">先按卡累计所选 Step，再统计各 Rank 的平均、最大和最小值。比例和速率按累计分子、分母重算，不求合计。计数器累计有效记录；整卡利用率需核验采样和累加方式。逻辑工作量覆盖已支持算子。</p><details><summary>查看指标定义与计算覆盖</summary><div id="resource-definitions"></div></details><h3>各 rank 时序对比</h3><div class="overview-trend-controls"><label>指标 <select id="resource-trend-metric"></select></label></div><p id="resource-trend-note" class="note"></p><div id="resource-trend-legend" class="legend"></div><div id="resource-trend-chart" class="chart"></div><details><summary>通信覆盖与原始计算记录</summary><p id="resource-detail-scope" class="note"></p><div id="counter-summary"></div><div id="communication"></div><div id="resource-evidence"></div></details></section>
<section id="specifications"><h2><span class="section-number">04</span>硬件规格与计算公式</h2><div id="hardware-warning" class="notice warning"></div><div id="hardware-table"></div><div id="formulas"></div></section>
<section id="tracing"><h2><span class="section-number">05</span>逐轮设备时间线</h2><p class="muted">每行以该 Step 的设备执行起点为原点，显示 Target 与 Draft 的相对位置。原始时间戳见表格，单位为 ns。</p><div id="trace-legend" class="legend"></div><div id="trace-preview" class="chart"></div><div id="trace-table"></div><details id="trace-column-details"><summary>列定义与统计方式</summary><p class="note">每行对应一个 Step。起止时间使用原始 ns；耗时和间隔使用 ms（ns ÷ 1,000,000）。此表逐 Step 列值。</p><div id="trace-column-definitions"></div></details><div id="trace-links" class="links"></div><details><summary>当前轮次观测</summary><ul id="observations" class="observations"></ul></details><div id="first-summary" class="notice"></div><p class="note">打开完整离线时间线可查看事件、Host 泳道及关联链。Host 耗时见总览和明细表。</p></section>
<section id="pareto"><h2><span class="section-number">06</span>算子耗时排名（Pareto）</h2><p id="pareto-context" class="notice"></p><div class="overview-trend-controls"><label>层范围 <select id="pareto-layer"><option value="all">总体</option></select></label><label>统计方式 <select id="pareto-mode"><option value="total">累计 · 各卡合计</option><option value="mean">平均 · 每卡平均</option></select></label></div><p id="pareto-definition" class="note"></p><div id="pareto-chart" class="chart"></div><div id="pareto-summary" class="note"></div><div id="pareto-rank-detail"></div><details><summary>全部算子统计与 CSV</summary><div id="pareto-table"></div></details></section>
<section id="heatmap"><h2><span class="section-number">07</span>算子资源热力图</h2><p class="muted">Cube、Vector、HBM 使用 CSV ratio，按有效 kernel 耗时加权。HBM 每次调用取四个 MTE ratio 有效值的最大值。通信占比以当前范围已匹配算子的累计耗时为分母，融合通信计入整个 kernel；链路利用率需实测流量。色阶为 0～100%，缺失或不适用项显示「-」。悬停查看字段、公式和覆盖率。</p><div id="heatmap-table"></div></section>
<section id="contributions"><h2><span class="section-number">08</span>算子资源贡献</h2><div id="metric-tabs" class="tabs" aria-label="资源贡献指标"></div><div id="contribution-chart" class="chart"></div><div id="contribution-note" class="notice"></div><details><summary>辅助类别（MODEL kernel 分母之外）</summary><div id="auxiliary-table"></div></details></section>
<section id="signatures"><h2><span class="section-number">09</span>算子签名与输入输出</h2><div id="operator-heading"></div><div id="signature-table"></div><div id="raw-evidence"></div><div id="evidence-links" class="links"></div></section>
<section id="validation"><h2><span class="section-number">10</span>数据核验与缺失项</h2><div id="coverage"></div><div id="unavailable-sections"></div><details><summary>输入审计、校验与数据截取说明</summary><div id="audit"></div></details></section>
<section id="configurations"><h2><span class="section-number">11</span>运行参数与输入来源</h2><p class="note">运行配置包括并发上限、候选 token 数和图捕获尺寸。实际 Batch、接受 token 数及 Decode 次数需运行记录。</p><div id="parameters"></div><details><summary>输入来源与统计策略</summary><div id="sources"></div></details></section>
</main></div>
<script id="workload-data" type="application/json">__WORKLOAD_PAYLOAD__</script>
<script>__WORKLOAD_JS__</script></body></html>'''


_JS = r'''(async () => {
'use strict';
let D=JSON.parse(document.getElementById('workload-data').textContent);
document.getElementById('workload-data').textContent='';
async function decodeGzip(part){
 if(typeof DecompressionStream!=='function')throw new Error('浏览器不支持本地 gzip 解压，请使用新版浏览器。');
 const bytes=Uint8Array.from(atob(part.data),c=>c.charCodeAt(0));part.data=null;
 return JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text());
}
if(D.encoding==='object-pool-chunks-v1'){
 const objects=[];for(const part of D.chunks){const rows=await decodeGzip(part);for(const row of rows)objects.push(row);}
 D={encoding:'object-pool-v1',root:D.root,objects};
}
if(D.encoding==='gzip-base64'){
 if(typeof DecompressionStream!=='function')throw new Error('浏览器不支持本地 gzip 解压，请使用新版 Edge / Chrome / Firefox；原始证据仍可从随附 CSV / JSON 查看。');
 const bytes=Uint8Array.from(atob(D.data),c=>c.charCodeAt(0));
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
 D=JSON.parse(await new Response(stream).text());
 document.getElementById('workload-data').textContent='';
}
if(D.encoding==='object-pool-v1'){
 const pool=D.objects,cache=[];
 const restore=x=>{if(x===null||typeof x!=='object')return x;const index=x.r;if(cache[index]!==undefined)return cache[index];const [kind,body]=pool[index],result=kind==='dict'?Object.create(null):[];cache[index]=result;if(kind==='dict'){for(const [k,v]of Object.entries(body))result[k]=restore(v);}else for(const v of body)result.push(restore(v));pool[index]=null;return result;};
 D=restore(D.root);
}
const $=id=>document.getElementById(id), array=x=>Array.isArray(x)?x:[], obj=x=>x&&typeof x==='object'&&!Array.isArray(x)?x:{}, text=x=>x==null?'未提供':typeof x==='object'?JSON.stringify(x):typeof x==='number'&&Number.isFinite(x)&&!Number.isInteger(x)?fmt(x):String(x);
const numeric=x=>x!==null&&x!==undefined&&x!==''&&typeof x!=='boolean'&&Number.isFinite(Number(x))?Number(x):null;
const value=x=>numeric(obj(x).value===undefined?x:obj(x).value);
const fmt=(x,d=2)=>numeric(x)===null?'未测量':Number(x).toLocaleString('zh-CN',{maximumFractionDigits:Math.min(d,2)});
const ms=x=>numeric(x)===null?'未测量':fmt(Number(x)/1e6,2)+' ms';
const status=x=>({available:'可用',partial:'部分观测',unavailable:'未提供',missing:'缺失',estimated:'估算',estimated_supported_subset:'已支持算子估算',measured:'实测',not_applicable:'不适用',unknown:'未知'})[x]||text(x);
const scopeLabel=x=>({model:'MODEL',main:'main',draft:'draft / DSpark'})[x]||x;
const create=(tag,content,cls)=>{const e=document.createElement(tag);if(content!==undefined)e.textContent=text(content);if(cls)e.className=cls;return e;};
function reset(id){const e=$(id);e.replaceChildren();return e;}
function note(parent,content,cls='note'){parent.append(create('p',content,cls));}
function pre(parent,data){parent.append(create('pre',JSON.stringify(data??null,null,2)));}
function table(parent,headers,rows){const wrap=create('div',undefined,'table-wrap'),t=create('table'),head=create('thead'),hr=create('tr');for(const h of headers)hr.append(create('th',h));head.append(hr);t.append(head);const body=create('tbody');for(const row of rows){const tr=create('tr');for(const cell of row){const td=create('td');if(cell&&typeof cell==='object'&&cell.nodeType)td.append(cell);else td.textContent=text(cell);tr.append(td);}body.append(tr);}t.append(body);wrap.append(t);parent.append(wrap);return t;}
function empty(parent,why='当前选择缺少可用数据。'){parent.append(create('p',why,'empty'));}
function details(parent,label,data){const d=create('details');d.append(create('summary',label));let shown=false;d.addEventListener('toggle',()=>{if(d.open&&!shown){pre(d,data);shown=true;}});parent.append(d);}
function metricLabel(metric){const m=obj(metric);return [status(m.status),m.source_type||'来源未提供'].join(' · ');}
function metricText(metric,unit){const v=value(metric),u=unit||obj(metric).unit||'';if(v===null)return '未测量';if(u==='ns')return ms(v);if(u==='%'||u==='pct')return fmt(v)+'%';if(u==='bytes'||u==='B')return fmt(v/1e9,4)+' GB';if(u==='bytes/s'||u==='bytes_s'||u==='B/s')return fmt(v/1e12,4)+' TB/s';return fmt(v,4)+(u?' '+u:'');}
function localPath(path){if(typeof path!=='string')return null;path=path.trim();if(!path||/^[\\/]|^[a-z][a-z\d+.-]*:|[\u0000-\u001f]/i.test(path))return null;return path.replace(/\\/g,'/');}
function assetValue(asset){return typeof asset==='string'?asset:obj(asset).path||obj(asset).href;}
function link(parent,label,path,step){const safe=localPath(assetValue(path));if(!safe)return false;let href=safe;if(step){const split=href.split('#');href=split[0]+(split[0].includes('?')?'&':'?')+'step='+encodeURIComponent(step)+'&scope='+encodeURIComponent(state.scope)+(split.length>1?'#'+split.slice(1).join('#'):'');}const a=create('a',label,'button');a.setAttribute('href',href);if(/\.(json|csv)(?:[?#]|$)/i.test(safe))a.setAttribute('download','');parent.append(a);return true;}
function download(parent,label,data,name){const b=create('button',label,'button');b.type='button';b.addEventListener('click',()=>{const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),a=create('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});parent.append(b);}
const meta=obj(D.metadata),steps=array(D.steps),views=array(D.views),assets=obj(D.assets);
function chronology(s){for(const key of ['execute_start_ns','host_start_ns','model_start_ns','model_forward_start_ns','start_ns']){if(s[key]!=null){try{return BigInt(s[key]);}catch(_){}}}return null;}
const chronological=steps.slice().sort((a,b)=>{const x=chronology(a),y=chronology(b);return x===null||y===null?0:x<y?-1:x>y?1:0;});
const firstId=meta.first_step_id??(chronological.find(s=>s.is_first)||chronological[0]||{}).step_id;
const first=steps.find(s=>s.step_id===firstId);
const params=new URLSearchParams(window.location.search||'');
const state={sectionSteps:{},scope:'model',metric:['duration','cube','vector','hbm','communication'].includes(params.get('metric'))?params.get('metric'):'cube',operator:null,trendMetric:params.get('trend')||'npu_target_ns'};
const metricOptions=[['cube','Cube'],['vector','Vector'],['hbm','HBM'],['communication','通信（耗时占比）'],['duration','累计 kernel_time']];
const resourceDefs=[{id:'cube',label:'Cube / 计算',keys:['compute_estimate_pct','cube_estimate_pct','compute_utilization_pct'],counter:/cube|aic|flops/i},{id:'hbm',label:'HBM / 访存',keys:['logical_bandwidth_pct','hbm_estimate_pct'],counter:/hbm|dram|memory.*bandwidth/i},{id:'vector',label:'Vector / 向量',keys:['vector_estimate_pct','vector_utilization_pct'],counter:/vector|aiv/i},{id:'io',label:'互联 / 通信',keys:['io_bandwidth_pct','communication_bandwidth_pct'],counter:/hccs|pcie|rdma|network|interconnect/i}];
const sectionIds=['overview','resources','specifications','tracing','pareto','heatmap','contributions','signatures','validation'];
function currentView(section){
 const selection=section==='tracing'?(state.traceSelection||'overview'):section==='specifications'||!section?'overview':(state.sectionSteps.overview||'overview'),scope=section==='tracing'?(state.traceScope||'model'):'model';
 return views.find(v=>v.selection===selection&&v.scope===scope)||{selection,scope,status:'unavailable',metrics:{},operators:[],step_ids:section==='tracing'&&Array.isArray(state.traceStepIds)?state.traceStepIds:selection==='overview'?array(meta.overview_step_ids):[selection]};
}
function sectionStepLabel(id){
 const step=String(id).split(':').pop();
 return 'step '+step;
}
function initializeSectionFilters(){
 const requested=params.get('overviewStep');state.sectionSteps.overview=steps.some(s=>s.step_id===requested)?requested:'overview';
 const controls=create('div',undefined,'overview-trend-controls section-filter chapter-controls'),label=create('label','Step \u8303\u56f4 '),selector=create('select');
 selector.id='overview-step-select';selector.setAttribute('aria-label','\u603b\u89c8 Step \u8303\u56f4');label.append(selector);
 const overview=create('option','\u6982\u89c8\uff08\u6392\u9664\u9996\u8f6e\uff09');overview.value='overview';selector.append(overview);
 for(const step of chronological){const option=create('option',sectionStepLabel(step.step_id));option.value=step.step_id;option.title=step.step_id;selector.append(option);}
 selector.addEventListener('change',()=>chooseStep(selector.value,'overview'));
 controls.append(label);const status=create('p',undefined,'chapter-range-status');status.id='overview-filter-status';status.setAttribute('role','status');$('overview').querySelector('h2').after(controls);controls.after(status);
}
function updateSectionFilters(){ $('overview-step-select').value=state.sectionSteps.overview||'overview';chapterRangeStatus(); }
function persistSectionFilters(){
 const query=new URLSearchParams(window.location.search||'');query.delete('step');query.delete('scope');query.delete('overviewRank');
 for(const section of sectionIds)if(section!=='overview')query.delete(section+'Step');
 const selection=state.sectionSteps.overview;if(selection&&selection!=='overview')query.set('overviewStep',selection);else query.delete('overviewStep');
 for(const [id,key]of [['phase-trace-start','phaseStart'],['phase-trace-end','phaseEnd'],['detail-rank','detailRank'],['detail-step','detailStep'],['rank-detail-step','detailSelectedStep'],['detail-scope','detailScope'],['layer-rank','layerRank'],['layer-step','layerStep'],['layer-role','layerRole'],['layer-id','layerId'],['layer-resource','layerMetric'],['layer-resource-view','layerResourceView'],['operator-step','operatorStep'],['operator-scope','operatorScope']]){const e=$(id);if(e?.value)query.set(key,e.value);else query.delete(key);}
 query.set('metric',state.metric);query.set('trend',state.trendMetric);if(state.paretoMode)query.set('operatorMode',state.paretoMode);if(state.paretoLayer)query.set('operatorLayer',state.paretoLayer);query.delete('trendMode');query.delete('window');
 try{window.history.replaceState(null,'','?'+query.toString()+window.location.hash);}catch(_){}
}
function selectedSteps(v){const ids=new Set(array(v.step_ids));return steps.filter(s=>ids.has(s.step_id)&&(v.selection!=='overview'||s.step_id!==firstId));}
function operators(v){return array(v.operators).filter(x=>x&&typeof x==='object').slice().sort((a,b)=>(numeric(b.duration_ns)??-1)-(numeric(a.duration_ns)??-1)||String(a.name).localeCompare(String(b.name)));}
function pickMetric(v,keys){for(const key of keys){for(const source of [obj(v.metrics),obj(obj(v.resources).estimates)]){if(source[key]!==undefined&&source[key]!==null)return source[key];}}return null;}
function contextParameterRows(){const p=obj(D.overview_run_parameters);const batch=numeric(p.batch_size)!==null?fmt(p.batch_size,0)+(p.batch_assumed?'（分析假设）':''):numeric(p.batch_limit)!==null?fmt(p.batch_limit,0)+'（--max-num-seqs）':'未测量';return [['batch_size',batch],['draft 投机步数（含 bonus token）',fmt(p.draft_steps,0)]];}
function operatorButton(name,selection){const b=create('button',name,'operator-button');b.type='button';b.setAttribute('aria-pressed',String(state.operator===name));b.addEventListener('click',()=>selectOperator(name,selection));return b;}
function selectOperator(name,selection){if(selection)state.sectionSteps.overview=selection;state.operator=name;render();revealReportTarget('signatures');$('signatures').scrollIntoView({behavior:'smooth',block:'start'});}
function svg(parent,w,h,label){const s=document.createElementNS('http://www.w3.org/2000/svg','svg');s.setAttribute('viewBox',`0 0 ${w} ${h}`);s.setAttribute('role','img');s.setAttribute('aria-label',label);parent.append(s);return s;}
function shape(parent,tag,attrs,content){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))e.setAttribute(k,String(v));if(content!==undefined)e.textContent=text(content);parent.append(e);return e;}
function selectable(e,kind,id,callback){e.setAttribute('tabindex','0');e.setAttribute('role','button');e.setAttribute('data-'+kind,id);e.addEventListener('click',callback);e.addEventListener('keydown',ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();callback();}});}
function boundary(s,role,which){const aliases={model:['model','model_forward'],main:['main'],draft:['draft','dspark']};for(const prefix of aliases[role]){const v=s[prefix+'_'+which+'_ns'];if(v!=null){try{return BigInt(v);}catch(_){return null;}}}const nested=obj(s[role]);if(nested[which+'_ns']!=null){try{return BigInt(nested[which+'_ns']);}catch(_){}}return null;}
function duration(s,role){for(const key of [role+'_span_ns',role+'_duration_ns',role==='model'?'model_forward_duration_ns':role==='draft'?'dspark_duration_ns':'main_duration_ns'])if(numeric(s[key])!==null)return numeric(s[key]);const a=boundary(s,role,'start'),b=boundary(s,role,'end');return a!==null&&b!==null&&b>=a?Number(b-a):null;}
function gap(s){for(const key of ['main_to_draft_gap_ns','main_to_dspark_gap_ns','main_draft_gap_ns'])if(numeric(s[key])!==null)return numeric(s[key]);if(s.clock_status!=='single_device_clock'||s.clock_id==null)return null;const end=boundary(s,'main','end'),start=boundary(s,'draft','start');return start!==null&&end!==null?Math.max(0,Number(start-end)):null;}
function priorGap(s){if(state.scope==='model')for(const key of ['gap_since_previous_ns','previous_step_gap_ns','inter_step_gap_ns','gap_from_previous_ns'])if(numeric(s[key])!==null)return numeric(s[key]);const index=chronological.findIndex(x=>x.step_id===s.step_id),previous=chronological[index-1];if(!previous||s.clock_id==null||previous.clock_id!==s.clock_id||/unknown|unverified|mixed|conflict/i.test(String(s.clock_status||'unknown'))||/unknown|unverified|mixed|conflict/i.test(String(previous.clock_status||'unknown')))return null;const start=boundary(s,state.scope,'start'),end=boundary(previous,state.scope,'end');return start!==null&&end!==null?Math.max(0,Number(start-end)):null;}
function technicalOverviewDefinitions(){return [
 ['duration_ns',scopeLabel(state.scope)+' 设备侧执行耗时','已关联设备事件的最晚结束减最早开始。'],
 ['busy_ns','设备活动时间','设备事件区间并集的总时长。'],
 ['communication_union_ns','设备通信时间','每 step 内通信事件重叠部分只计一次。'],
 ['host_duration_ns','Host侧耗时','同一 Host 进程内，关联 output 的结束时间减 execute 的开始时间。'],
 ['main_to_draft_gap_ns','main→draft 阶段间隙','draft 开始减 main 结束，负值按 0 计。'],
 ['main_internal_gap_ns','main 内部间隙','main 设备侧执行耗时减设备活动时间。'],
 ['draft_internal_gap_ns','draft 内部间隙','draft 设备侧执行耗时减设备活动时间。'],
];}
function summarizeRankValues(samples){
 const valid=samples.map(s=>numeric(s.ns)).filter(n=>n!==null);
 if(!valid.length)return {count:0,total:null,mean:null,max:null,min:null};
 const total=valid.reduce((sum,n)=>sum+n,0);
 return {count:valid.length,total,mean:total/valid.length,max:valid.reduce((a,b)=>Math.max(a,b)),min:valid.reduce((a,b)=>Math.min(a,b))};
}
function rankOverviewData(){
 if(D.rank_overview)return D.rank_overview;
 const rank=String(meta.rank_id??'local');
 return {status:'single_rank',rank_ids:[rank],aligned_steps:chronological.map(s=>({step_id:s.step_id,rank_steps:{[rank]:s.step_id},excluded_from_overview:s.step_id===firstId})),samples:views.filter(v=>v.selection!=='overview').map(v=>({rank_id:rank,step_id:v.selection,scope:v.scope,metrics:Object.fromEntries(Object.entries(obj(v.metrics)).map(([k,m])=>[k,value(m)]))}))};
}
function rankStepSamples(v,key){
 const data=rankOverviewData(),ids=new Set(array(v.step_ids)),groups=new Map(array(data.aligned_steps).map(g=>[g.step_id,g]));
 const index=new Map(array(data.samples).filter(s=>s.scope===state.scope).map(s=>[JSON.stringify([s.rank_id,s.step_id]),s]));
 return chronological.filter(s=>ids.has(s.step_id)).filter(s=>!data.selection||groups.get(s.step_id)?.eligible===true).filter(s=>!(v.selection==='overview'&&groups.get(s.step_id)?.excluded_from_overview)).map(step=>{
  const group=groups.get(step.step_id);
  const samples=array(data.rank_ids).map(rank=>({rank_id:rank,ns:numeric(obj(index.get(JSON.stringify([rank,obj(group?.rank_steps)[rank]]))?.metrics)[key])}));
  return {step,samples,...summarizeRankValues(samples)};
 });
}
function rankTableStatistics(points){
 const ranks=array(rankOverviewData().rank_ids);
 const totals=ranks.map(rank=>{const values=points.map(p=>p.samples.find(s=>s.rank_id===rank)?.ns??null);return {rank_id:rank,ns:values.length&&values.every(n=>n!==null)?values.reduce((a,b)=>a+b,0):null};});
 const stats=summarizeRankValues(totals);
 return {...stats,stepMean:stats.mean!==null&&points.length?stats.mean/points.length:null,totals};
}
function overviewDefinitions(){return stageOverviewDefinitions();}
function overviewMetricTable(v){stageOverviewMetricTable(v);}
function trendAxis(minimum,maximum){
 const span=maximum-minimum,padding=span>0?span*.08:(Math.abs(maximum)*.01||1);
 const lower=minimum>=0?Math.max(0,minimum-padding):minimum-padding,upper=maximum+padding;
 const tick=(upper-lower)/5,digits=Math.min(12,Math.max(0,Math.ceil(-Math.log10(tick))+1));
 return {lower,upper,ticks:Array.from({length:6},(_,i)=>lower+i*tick),label:n=>tick<1e-10?n.toExponential(2):fmt(n,digits)};
}
function overviewStatisticTrend(v){
 const definitions=overviewDefinitions(),selector=reset('overview-trend-metric');
 if(!definitions.some(d=>d[0]===state.trendMetric))state.trendMetric='npu_target_ns';
 for(const [key,label]of definitions){const option=create('option',label);option.value=key;selector.append(option);}
 selector.value=state.trendMetric;
 const windows=stageOverviewSamples(v,state.trendMetric),data=rankOverviewData();
 const label=definitions.find(d=>d[0]===state.trendMetric)[1],parent=reset('overview-trend-chart');
 $('overview-trend-note').textContent=label+'：横轴为 step；每个点分别计算该 step 在各 rank 上的平均、最大、最小。有效 rank 数见悬浮提示；缺失值不补零。'+(data.status==='single_rank'?'当前仅有一个 rank，三条线重合。':data.status==='pending'?'等待跨 rank step 对齐信息。':'');
 const series=[['mean','平均值','#2366c8',''],['max','最大值','#9c660b','7 4'],['min','最小值','#60728a','2 4']];
 const legend=reset('overview-trend-legend');
 for(const [,name,color,dash]of series){const item=create('span'),sample=document.createElementNS('http://www.w3.org/2000/svg','svg');sample.setAttribute('width',32);sample.setAttribute('height',12);sample.setAttribute('aria-hidden','true');shape(sample,'line',{x1:1,y1:6,x2:30,y2:6,stroke:color,'stroke-width':2.5,'stroke-dasharray':dash});item.append(sample,document.createTextNode(' '+name));legend.append(item);}
 const valid=windows.filter(p=>p.count);if(!valid.length){empty(parent,data.status==='pending'?'跨 Rank 对齐待确认。':'当前范围缺少该阶段的耗时记录。');return;}
 const w=1060,h=330,left=78,right=1030,top=35,bottom=268;
 const axis=trendAxis(valid.reduce((m,p)=>Math.min(m,p.min/1e6),Infinity),valid.reduce((m,p)=>Math.max(m,p.max/1e6),-Infinity));
 const x=i=>windows.length===1?(left+right)/2:left+i*(right-left)/(windows.length-1),y=n=>bottom-(n/1e6-axis.lower)/(axis.upper-axis.lower)*(bottom-top);
 const chart=svg(parent,w,h,label+'平均值、最大值、最小值趋势图');
 shape(chart,'text',{x:left,y:18},'时长（ms） · 纵轴随数据范围缩放');
 axis.ticks.forEach((value,i)=>{const py=y(value*1e6);shape(chart,'line',{x1:left,y1:py,x2:right,y2:py,stroke:i?'#e4ebf3':'#9bacc0'});shape(chart,'text',{x:left-12,y:py+4,'text-anchor':'end'},axis.label(value));});
 const stride=Math.max(1,Math.ceil(windows.length/10));
 windows.forEach((p,i)=>{if(i%stride===0||i===windows.length-1)shape(chart,'text',{x:x(i),y:bottom+24,'text-anchor':'middle'},String(p.step.step_id).split(':').pop());});
 shape(chart,'text',{x:(left+right)/2,y:h-12,'text-anchor':'middle'},'step');
 for(const [key,name,color,dash]of series){
  let segment=[];const flush=()=>{if(segment.length>1)shape(chart,'polyline',{'data-series':key,points:segment.join(' '),fill:'none',stroke:color,'stroke-width':key==='mean'?2.5:1.8,'stroke-dasharray':dash});segment=[];};
  windows.forEach((p,i)=>{if(p[key]===null){flush();return;}segment.push(x(i)+','+y(p[key]));});flush();
  windows.forEach((p,i)=>{if(p[key]===null)return;const extrema=key==='mean'?'':'; rank '+p.samples.filter(s=>s.ns===p[key]).map(s=>s.rank_id).join(', ');
   const title=p.step.step_id+'；'+name+' '+ms(p[key])+'；有效 rank '+p.count+' / '+array(data.rank_ids).length+extrema;
   const point=shape(chart,'g',{'data-statistic':key,'data-step-id':p.step.step_id,'data-value-ns':p[key],tabindex:0,'aria-label':title});shape(point,'title',{},title);
   selectable(point,'step',p.step.step_id,()=>chooseStep(p.step.step_id,'overview'));
   if(key==='max')shape(point,'rect',{x:x(i)-3,y:y(p[key])-3,width:6,height:6,fill:color});
   else if(key==='min')shape(point,'path',{d:'M '+x(i)+' '+(y(p[key])-4)+' l 4 7 h -8 Z',fill:color});
   else shape(point,'circle',{cx:x(i),cy:y(p[key]),r:3.5,fill:color,stroke:'white','stroke-width':1});
  });
 }
}
function alignmentTable(){
 const data=rankOverviewData(),alignment=obj(data.alignment),selection=obj(data.selection),section=$('rank-alignment');
 section.hidden=!Array.isArray(alignment.groups);if(section.hidden)return;
 const labels={confirmed:'已确认',inferred:'推定',ambiguous:'匹配歧义',conflict:'映射冲突',unmatched:'未匹配'};
 const reasons={alignment_inferred:'映射为推定',alignment_ambiguous:'匹配歧义',alignment_conflict:'映射冲突',alignment_unmatched:'未匹配',missing_rank:'缺少 rank',first_step:'首轮',missing_model_members:'缺少模型成员',missing_output_boundary:'缺少输出边界',collection_teardown:'与采集收尾区间重叠',duplicate_rank_membership:'同一 rank 重复映射',nonmonotonic_mapping:'执行顺序冲突'};
 const explain=reason=>{const [key,...tail]=String(reason).split(':');return (reasons[key]||key)+(tail.length?'（rank '+tail.join(':')+'）':'');};
 const chosen=new Map(array(selection.rows).map(r=>[r.aligned_step_id,r]));
 $('alignment-summary').textContent='参与 rank：'+array(data.rank_ids).join('、')+'；纳入 '+(selection.selected_step_count??0)+' 个共同 step，排除 '+(selection.excluded_step_count??0)+' 个映射组。原始事件和各 rank 的 step ID 保留。按时间匹配的候选需经复核确认，再筛选共同有效 step。'+(alignment.mapping_confirmation?' 复核说明：'+alignment.mapping_confirmation.description:'');
 alignmentSwimlanes();
 table(reset('alignment-table'),['映射 ID','映射状态','对齐方式',...array(data.rank_ids).map(r=>'rank '+r),'是否纳入','排除原因'],array(alignment.groups).map(g=>{
  const row=chosen.get(g.aligned_step_id)||{};
  const key=create('code',g.aligned_step_id.replace('aligned:',''));key.title=g.aligned_step_id;
  const cells=array(data.rank_ids).map(r=>{const id=obj(g.rank_steps)[r];if(!id)return '缺失';const code=create('code',/:execute:\d+$/.test(id)?'step '+id.split(':').at(-1):id);code.title=id;return code;});
  const method={reviewed_mapping:'已复核显式映射',explicit_fields:'共同标识',sync_all_reduce_intervals:'DP 双阶段 AllReduce 区间',none:'无匹配'}[g.match_method]||g.match_method;
  return [key,labels[g.status]||g.status,method,...cells,row.included?'是':'否',array(row.exclusion_reasons).map(explain).join('；')||'—'];
 }));
 note($('alignment-table'),'表中 step 编号属于对应 rank；悬浮查看完整局部 ID。映射 ID 是本次分析生成的主键。');
 const links=reset('alignment-links');for(const [key,label]of [['alignment_json','step 映射 JSON'],['selection_csv','有效区间筛选 CSV'],['statistics_csv','跨 rank 统计 CSV'],['trends_csv','逐 step 趋势 CSV']])link(links,label,assets[key]);
}
function stepLaneColor(index){return 'hsl('+((index*137.508)%360).toFixed(3)+' 62% 73%)';}
function alignmentLaneData(data,rankReports,scope){
 const alignment=obj(data.alignment),chosen=new Map(array(obj(data.selection).rows).map(r=>[r.aligned_step_id,r]));
 const mapped=new Map(),groups=array(alignment.groups);
 groups.forEach((group,index)=>{
  const members=Array.isArray(group.members)?group.members:Object.entries(obj(group.rank_steps)).map(([rank_id,step_id])=>({rank_id,step_id}));
  members.forEach(m=>mapped.set(JSON.stringify([m.rank_id,m.step_id]),{group,index,included:chosen.get(group.aligned_step_id)?.included===true,reasons:array(chosen.get(group.aligned_step_id)?.exclusion_reasons)}));
 });
 let origin=null,end=null,extraIndex=groups.length;
 const lanes=array(data.rank_ids).map(rank=>{
  const report=rankReports.find(r=>r.rank_id===rank),bars=[];let missing=0;
  for(const step of array(report?.steps)){
   const start=boundary(step,scope,'start'),finish=boundary(step,scope,'end');
   if(start===null||finish===null||finish<start){missing++;continue;}
   if(origin===null||start<origin)origin=start;if(end===null||finish>end)end=finish;
   const match=mapped.get(JSON.stringify([rank,step.step_id])),colorIndex=match?.index??extraIndex++;
   bars.push({rank,step,start,end:finish,group:match?.group,index:colorIndex,included:match?.included??false,reasons:match?.reasons??['alignment_unmatched'],color:stepLaneColor(colorIndex)});
  }
  return {rank,bars,missing};
 });
 return {origin,end,lanes,groups};
}
function alignmentSwimlanes(){
 const data=rankOverviewData(),model=alignmentLaneData(data,array(D.rank_timing_reports),state.scope);
 const parent=$('alignment-lanes'),scrollLeft=parent.scrollLeft;reset('alignment-lanes');const labels=reset('alignment-lane-labels'),legend=reset('alignment-step-colors');
 const detail=reset('alignment-step-detail');
 const zoom=Number($('alignment-zoom').value)||1;
 const rowHeight=58,top=44,h=top+model.lanes.length*rowHeight+40;
 const w=Math.max(700,Math.round((parent.clientWidth||1000)*zoom)),left=18,right=w-18;
 labels.style.paddingTop=top+'px';
 model.lanes.forEach(lane=>{const label=create('div',undefined,'alignment-rank-label');label.style.height=rowHeight+'px';label.append(create('strong','rank '+lane.rank),create('small',lane.bars.length+' 个 step'+(lane.missing?' · '+lane.missing+' 个缺边界':'')));labels.append(label);});
 if(model.origin===null){empty(parent,'当前模型范围没有可绘制的设备执行区间。');$('alignment-lane-note').textContent='绘制执行区间需要设备开始和结束时间。';return;}
 const totalNs=model.end-model.origin,span=Number(totalNs)||1;
 const x=t=>left+Number(t-model.origin)/span*(right-left);
 const chart=svg(parent,w,h,'多 rank '+scopeLabel(state.scope)+' step 泳道图');chart.style.width=w+'px';chart.style.height=h+'px';
 const defs=shape(chart,'defs',{}),pattern=shape(defs,'pattern',{id:'rank-lane-excluded',width:7,height:7,patternUnits:'userSpaceOnUse',patternTransform:'rotate(35)'});
 shape(pattern,'line',{x1:0,y1:0,x2:0,y2:7,stroke:'#23364b','stroke-opacity':.24,'stroke-width':2});
 const ticks=Math.max(4,Math.round(w/130));
 for(let i=0;i<=ticks;i++){
  const px=left+i*(right-left)/ticks;
  shape(chart,'line',{x1:px,x2:px,y1:top-9,y2:h-35,stroke:'#dfe7f0','stroke-dasharray':'3 4'});
  shape(chart,'text',{x:px,y:22,'text-anchor':i===0?'start':i===ticks?'end':'middle',fill:'#60728a'},fmt(span*i/ticks/1e6,1)+' ms');
 }
 let focused=[];
 const statusNames={confirmed:'已确认',inferred:'推定',ambiguous:'匹配歧义',conflict:'映射冲突',unmatched:'未匹配'};
 const reasonNames={first_step:'首轮',collection_teardown:'采集收尾',missing_rank:'缺少 rank',alignment_inferred:'映射待确认',alignment_unmatched:'未匹配',alignment_conflict:'映射冲突',alignment_ambiguous:'匹配歧义',missing_output_boundary:'缺少输出边界',missing_model_members:'缺少模型成员'};
 const reasonText=reason=>{const [key,...rank]=String(reason).split(':');return (reasonNames[key]||key)+(rank.length?'（rank '+rank.join(':')+'）':'');};
 model.lanes.forEach((lane,row)=>{
  const y=top+row*rowHeight;
  shape(chart,'rect',{x:0,y,width:w,height:rowHeight,fill:row%2?'#f2f6fa':'#fbfcfe','fill-opacity':.65});
  // Draw row grid behind intervals, preserving gaps between observed steps.
  shape(chart,'line',{x1:0,x2:w,y1:y+rowHeight,y2:y+rowHeight,stroke:'#dfe7f0'});
  for(const bar of lane.bars){
   const key=bar.group?.aligned_step_id||bar.step.step_id,active=state.alignmentFocus===key;
   const px=x(bar.start),width=Math.max(.8,x(bar.end)-px),statusName=statusNames[bar.group?.status]||'未匹配';
   const label='rank '+lane.rank+' · '+bar.step.step_id+' · '+scopeLabel(state.scope)+' · '+ms(Number(bar.end-bar.start))+' · '+statusName+' · '+(bar.included?'纳入统计':'未纳入：'+bar.reasons.map(reasonText).join('；'));
   const group=shape(chart,'g',{'aria-label':label,'aria-pressed':String(active),'data-rank':lane.rank,'data-local-step':bar.step.step_id,'data-map':key,'data-included':String(bar.included),'data-status':bar.group?.status||'unmatched'});
   selectable(group,'lane-step',key,()=>{state.alignmentFocus=key;alignmentSwimlanes();});
   shape(group,'title',{},label+'\nstart '+bar.start.toString()+' ns\nend '+bar.end.toString()+' ns');
   shape(group,'rect',{x:px,y:y+10,width,height:36,rx:3,fill:bar.color,stroke:active?'#162e4b':bar.group?.status==='conflict'?'#b32121':'#62758a','stroke-width':active?2.5:.65,'stroke-dasharray':bar.group?.status==='confirmed'?'none':'4 3','data-step-color':bar.color});
   if(!bar.included)shape(group,'rect',{x:px,y:y+10,width,height:36,rx:3,fill:'url(#rank-lane-excluded)','pointer-events':'none'});
   if(width>=29)shape(group,'text',{x:px+width/2,y:y+33,'text-anchor':'middle','font-size':11,'pointer-events':'none'},bar.step.step_id.split(':').pop());
   if(active)focused.push(bar);
  }
 });
 $('alignment-lane-note').textContent=scopeLabel(state.scope)+' 设备执行区间；横轴为原始设备时间减共同绘图原点 '+model.origin.toString()+' ns。使用 trace 原始时间戳，尚未校准跨 rank 时钟。同色表示同一映射组，条宽表示观测耗时；斜纹表示未纳入，虚线外框表示映射未确认。可放大、横向滚动，点击色块查看对应关系。';
 model.groups.forEach((group,index)=>{
  const button=create('button','映射 '+String(index).padStart(3,'0'),'alignment-color-key');button.type='button';button.style.backgroundColor=stepLaneColor(index);button.title=group.aligned_step_id;button.setAttribute('aria-pressed',String(state.alignmentFocus===group.aligned_step_id));
  button.addEventListener('click',()=>{state.alignmentFocus=group.aligned_step_id;alignmentSwimlanes();const mark=[...parent.querySelectorAll('[data-map]')].find(e=>e.getAttribute('data-map')===group.aligned_step_id);if(mark)mark.scrollIntoView({block:'nearest',inline:'center'});});legend.append(button);
 });
 parent.scrollLeft=scrollLeft;
 if(focused.length){
  const group=focused[0].group;detail.append(create('strong',(group?.aligned_step_id||focused[0].step.step_id)+' · '+(statusNames[group?.status]||'未匹配')));
  note(detail,focused[0].included?'纳入共同 step 统计':'未纳入：'+focused[0].reasons.map(reasonText).join('；'));
  const chips=create('div',undefined,'alignment-step-chips');for(const bar of focused)chips.append(create('span','rank '+bar.rank+' · '+bar.step.step_id.split(':').pop()+' · '+ms(Number(bar.end-bar.start))));detail.append(chips);
  if(group?.reference_step_id){const button=create('button','查看本轮总览','button');button.type='button';button.addEventListener('click',()=>{chooseStep(group.reference_step_id,'overview');$('overview-statistics').scrollIntoView({behavior:'smooth',block:'start'});});detail.append(button);}
 }else note(detail,'点击任意色块，同时高亮各 rank 中与它对应的 step，并查看纳入状态与耗时。');
}
function context(){
 const data=rankOverviewData(),ranks=array(data.rank_ids),v=currentView(),count=rankStepSamples(v,'duration_ns').length;
 const alignedCount=numeric(data.alignment?.status_counts?.confirmed)??(Array.isArray(data.aligned_steps)?data.aligned_steps.filter(g=>!g.alignment_status||g.alignment_status==='confirmed').length:null);
 table(reset('context'),['项目','采集信息'],[['统计 rank',ranks.join('、')],['跨 rank step 对齐',data.status==='single_rank'?'不适用':alignedCount===null?'未提供':String(alignedCount)],['概览有效 step 数',count],['阶段',meta.phase],...contextParameterRows(),['设备范围',scopeLabel(state.scope)]]);
 $('scope-method').textContent='各小节独立选择范围，同节图表共用本节筛选。总览按共同 Step 汇总各 Rank；Rank / Step 与模型层分析分别选择 Rank、Step 和模型。比例按累计分子、分母计算。';
 const notices=reset('schema-notices');
 if(!steps.length||!views.length)note(notices,'缺少 step 或视图数据，无法展示分析结果。','notice warning');
 if(array(v.step_ids).includes(firstId))note(notices,'概览数据包含首轮，与统计规则不符。请修正数据后重新生成报告。','notice warning');
 if(meta.report_kind==='multi_rank_timing')note(notices,'当前报告包含'+(array(D.rank_resources?.available_rank_ids).length?'时延与资源':'时延')+'统计；未提供逐算子签名和设备时间线明细。','notice');
}
function observations(v,ops){const o=reset('observations');for(const conclusion of array(v.conclusions)){const li=create('li',typeof conclusion==='string'?conclusion:conclusion.text);if(obj(conclusion).evidence)note(li,'证据：'+text(conclusion.evidence));o.append(li);}if(!o.children.length){o.append(create('li','当前选择包含 '+array(v.step_ids).length+' 轮、'+ops.length+' 个算子名称；视图状态：'+status(v.status)+'。'));const total=ops.reduce((n,x)=>n+(numeric(x.duration_ns)??0),0);if(total>0&&ops.length)o.append(create('li','累计 kernel 耗时最长的算子为 '+text(ops[0].name)+'，占已纳入 kernel_time 的 '+fmt(100*Number(ops[0].duration_ns)/total)+'%。关键路径与优化收益需结合事件依赖和时间线分析。'));}reset('first-summary').hidden=true;}
function resources(v){resourceTables(v);resourceTrend(v);if(meta.report_kind==='multi_rank_timing')return;const comm=reset('communication'),com=obj(v.communication);comm.append(create('h3','通信时间覆盖'));const rows=[];for(const key of ['model','device']){const block=obj(com[key]),m=obj(block.metrics);rows.push([key==='model'?'当前 '+scopeLabel(state.scope)+' 范围':'全部关联设备范围',metricText(m.communication_union_ns??(key==='model'?obj(v.metrics).communication_union_ns:null),'ns'),metricText(m.communication_overlap_ns??(key==='model'?obj(v.metrics).communication_overlap_ns:null),'ns'),metricText(m.communication_pct??(key==='model'?obj(v.metrics).communication_pct:null),'%'),ms(block.denominator_ns),status(block.status)]);}table(comm,['归属范围','通信区间并集','计算与通信重叠','通信时间覆盖','各自分母设备侧执行耗时','状态'],rows);note(comm,'Host 通信（如 Gloo）单列。设备通信覆盖率 = 通信区间并集时长 ÷ 设备侧执行耗时。互联带宽利用率需传输字节数；优化收益需结合通信与计算的依赖关系评估。');details(comm,'主机通信原始汇总',com.host??null);const evidence=reset('resource-evidence');pre(evidence,obj(v.resources));}
function specifications(v){const h=obj(D.hardware),p=obj(h.peak_tflops);$('hardware-warning').textContent='硬件规格：'+text(h.name)+'；来源：'+text(h.source)+'。DV200 1.8G 默认规格用于估算；实际硬件型号以采集记录为准。算力峰值须与工作量精度匹配。';table(reset('hardware-table'),['规格项','输入值','单位 / 限定'],[['名称',h.name,'硬件身份需独立证据'],['来源',h.source,'假设 / 实际采集请以来源为准'],...Object.entries(p).map(([k,x])=>['峰值 '+k,x,'TFLOP/s；不可跨精度套用']),['HBM 理论带宽',numeric(h.hbm_bandwidth_bytes_s)===null?'未提供':fmt(h.hbm_bandwidth_bytes_s/1e12),'TB/s'],['HBM 容量',numeric(h.hbm_capacity_bytes)===null?'未提供':fmt(h.hbm_capacity_bytes/1e9),'GB'],['互联理论带宽',numeric(h.io_bandwidth_bytes_s)===null?'未提供':fmt(h.io_bandwidth_bytes_s/1e12),'TB/s']]);const f=reset('formulas');table(f,['指标','定义 / 分母'],[['kernel_time 份额','名称累计 kernel duration / 全部已纳入 kernel duration × 100%'],['duration / span（辅助）','累计 kernel duration / 各轮当前范围设备侧执行耗时之和 × 100%；并发可使其超过 100%'],['设备侧执行耗时与设备活动时间','设备侧执行耗时 = 已关联设备事件的最晚结束 − 最早开始，包含事件间隙；设备活动时间 = 这些事件区间并集的总时长。关联不完整时仅覆盖已关联事件'],['逻辑带宽估算','可估算的逻辑读写字节 / 当前范围设备侧执行耗时；实际 HBM 流量需通过计数器测量'],['计算估算','匹配精度的 FLOPs /（相同精度峰值 FLOP/s × 当前范围设备侧执行耗时）；未覆盖工作量不补零'],['通信覆盖','归属设备通信区间并集 / 同一设备范围设备侧执行耗时；与计算重叠单列']]);metricSummary(f,v);}
function traceColumnDefinitions(){return [
 ['step（点击选择）','当前行的执行轮次。','沿用关联记录中的 step ID。','点击可查看该轮明细；概览排除首轮，首轮可单独选择。'],
 [scopeLabel(state.scope)+' start ns','当前模型范围的设备执行起点。','取该 step、该范围内已关联设备事件的最早开始时间。','随模型范围切换；缺少设备事件或无法确认同一设备时钟时显示“未提供”。'],
 [scopeLabel(state.scope)+' end ns','当前模型范围的设备执行终点。','取该 step、该范围内已关联设备事件的最晚结束时间。','保留原始设备时间戳；跨 Host 与设备比较时间需先校准时钟。'],
 ['当前范围设备侧执行耗时','所选 MODEL、main 或 draft 范围的执行跨度。','当前范围 end − start。MODEL 覆盖 main 与 draft 的已关联设备事件。','包含事件间隙；main 与 draft 可能重叠，MODEL 耗时按整体起止时间计算。关联不完整时仅覆盖已关联事件。'],
 ['main 设备侧执行耗时','该轮 main 阶段的执行跨度。','main 最晚结束时间 − main 最早开始时间。','汇总同一 step 中全部 main forward 成员的边界；切换模型范围仍显示 main 值。'],
 ['draft 设备侧执行耗时','该轮 draft 阶段的执行跨度。','draft 最晚结束时间 − draft 最早开始时间。','汇总同一 step 中全部 draft forward 成员的边界；切换模型范围仍显示 draft 值。'],
 ['main→draft 间隔','main 整体结束到 draft 整体开始的正向间隔。','max(0, draft.start − main.end)。','两阶段须有设备成员且使用同一设备时钟。重叠或逆序时为 0；多次 forward 按阶段整体边界计算。'],
 ['本轮开始-前一轮结束','相邻轮次在当前模型范围内的正向间隔。','max(0, 本轮当前范围 start − 前一轮同范围 end)。','前一轮按完整执行顺序确定，可能是概览排除的首轮。首轮、边界缺失或无法确认同一设备时钟时显示“未测量”。'],
 ['Host侧耗时','Host 从开始执行该轮到关联 output 返回的经过时间。','同一 Host 进程内，output 结束时间 − execute 开始时间。','需确认 output 关联及同一 Host 时钟。统计整轮，切换模型范围时保持不变；与设备执行可能重叠，二者不可相加。'],
];}
function tracing(v){const selected=selectedSteps(v),parent=reset('trace-preview'),legend=reset('trace-legend');for(const [label,color]of [['main','#2366c8'],['draft / DSpark','#008978'],['MODEL 外框','#acbbce'],['范围间隔（非额外算子）','#a5afbf']]){const e=create('span'),sw=create('span',undefined,'swatch');sw.style.background=color;e.append(sw,document.createTextNode(label));legend.append(e);}const w=1020,left=260,right=775,rowH=58,s=svg(parent,w,Math.max(100,selected.length*rowH+44),'逐轮设备 main / draft 相对流水图');shape(s,'text',{x:805,y:18},'设备侧执行耗时');const rows=[];selected.forEach((step,i)=>{const y=35+i*rowH;let a=boundary(step,state.scope,'start'),b=boundary(step,state.scope,'end');if(a===null||b===null||b<a){a=null;b=null;}const g=shape(s,'g',{});selectable(g,'step',step.step_id,()=>chooseStep(step.step_id,'tracing'));shape(g,'text',{x:6,y:y+17},String(step.step_id).slice(0,35));shape(g,'title',{},step.step_id);if(a!==null&&b!==null){const span=Number(b-a),scale=(right-left)/Math.max(1,span);shape(g,'rect',{x:left,y,width:right-left,height:28,rx:5,fill:'#f0f4f9',stroke:'#acbbce'});for(const role of state.scope==='model'?['main','draft']:[state.scope]){const ra=boundary(step,role,'start'),rb=boundary(step,role,'end');if(ra===null||rb===null||rb<ra)continue;const x=left+Number(ra-a)*scale,width=Math.max(1,Number(rb-ra)*scale),bar=shape(g,'rect',{x,y:y+(role==='draft'?14:2),width,height:12,rx:3,fill:role==='draft'?'#008978':'#2366c8'});shape(bar,'title',{},role+' '+ra+' → '+rb+' ns；'+ms(Number(rb-ra)));}const me=boundary(step,'main','end'),ds=boundary(step,'draft','start');if(state.scope==='model'&&me!==null&&ds!==null&&ds>me&&me>=a&&ds<=b){shape(g,'line',{x1:left+Number(me-a)*scale,x2:left+Number(ds-a)*scale,y1:y+13,y2:y+13,stroke:'#8593a7','stroke-dasharray':'4 3'});shape(g,'text',{x:left+Number(me-a)*scale,y:y+44},'间隔 '+ms(Number(ds-me)));}shape(g,'text',{x:805,y:y+17},ms(span));}else shape(g,'text',{x:left,y:y+18},'缺少设备起止时间，无法绘制设备时间线');shape(g,'text',{x:6,y:y+34},'本轮开始-前一轮结束 '+ms(priorGap(step)));rows.push([operatorStep(step.step_id),boundary(step,state.scope,'start')?.toString()??'未提供',boundary(step,state.scope,'end')?.toString()??'未提供',ms(duration(step,state.scope)),ms(duration(step,'main')),ms(duration(step,'draft')),ms(gap(step)),ms(priorGap(step)),ms(step.host_duration_ns)]);});if(!selected.length)empty(parent,'当前选择没有可显示的逐轮设备边界。');const definitions=traceColumnDefinitions();table(reset('trace-table'),definitions.map(row=>row[0]),rows);table(reset('trace-column-definitions'),['列名','含义','统计方式','适用条件与说明'],definitions);const links=reset('trace-links'),exact=v.selection==='overview'?null:v.selection;link(links,'打开完整离线时间线',assets.timeline_html,exact);link(links,'下载 Trace Event JSON',assets.trace_json||assets.timeline_trace_json);link(links,'逐阶段 CSV',assets.timeline_stages_csv);link(links,'逐轮 CSV',assets.timeline_summary_csv);download(links,'下载当前紧凑视图 JSON',{schema_version:1,metadata:meta,selection:v.selection,scope:state.scope,view:v,steps:selected},'workload_view.json');}
function operatorStep(id){const b=create('button',sectionStepLabel(id),'operator-button');b.title=id;b.addEventListener('click',()=>chooseStep(id,'tracing'));return b;}


function opMetric(op,kind){
 if(kind==='duration'){const n=numeric(op.duration_ns);return n===null?null:{v:n,unit:'ns',source:'累计 kernel 耗时',formula:'当前轮次及模型范围内该算子的累计 kernel 耗时'};}
 const m=obj(obj(op.resource_ratios)[kind]),n=numeric(m.value);
 if(n===null||n<0||n>100)return null;
 return {v:n,unit:'%',source:kind==='communication'?'通信算子耗时占比':'CSV ratio 耗时加权',formula:m.formula,coverage:m.coverage};
}
function resourceHeatmap(v,ops){
 const parent=reset('heatmap-table');if(!ops.length){empty(parent);return;}
 const kinds=['cube','vector','hbm','communication'];
 const rows=ops.map(o=>[operatorButton(o.name,v.selection),...kinds.map(k=>{
  const m=obj(obj(o.resource_ratios)[k]),n=numeric(m.value),cell=create('div',undefined,'heat-cell');
  if(n!==null&&n>=0&&n<=100){cell.textContent=fmt(n)+'%';cell.style.backgroundColor='rgba(35,102,200,'+(0.06+n/100*0.42)+')';cell.style.padding='6px';}
  else cell.textContent='-';
  const c=obj(m.coverage);cell.title=[array(m.fields).join(', '),m.formula,'有效记录 '+text(c.covered_count)+' / '+text(c.total_count),'耗时覆盖率 '+(numeric(c.kernel_duration_coverage_pct)===null?'未提供':fmt(c.kernel_duration_coverage_pct)+'%')].filter(Boolean).join('\n');
  return cell;
 })]);table(parent,['名称（点击查看明细）','Cube','Vector','HBM','通信（耗时占比）'],rows);
}
function contributions(v,ops){
 const tabs=reset('metric-tabs');for(const [id,label]of metricOptions){const b=create('button',label);b.type='button';b.setAttribute('data-metric',id);b.setAttribute('aria-pressed',String(state.metric===id));b.addEventListener('click',()=>{state.metric=id;render();});tabs.append(b);}
 const parent=reset('contribution-chart'),allRows=ops.map(op=>({op,m:opMetric(op,state.metric)})).sort((a,b)=>(b.m?.v??-1)-(a.m?.v??-1)),known=allRows.filter(x=>x.m!==null),rows=allRows.filter(x=>x.m?.v!==0),hiddenZeroCount=allRows.length-rows.length,isRatio=state.metric!=='duration';
 const maximum=isRatio?100:Math.max(0,...known.map(x=>x.m.v)),total=known.reduce((s,x)=>s+x.m.v,0);
 if(!rows.length)empty(parent,hiddenZeroCount?'当前指标值均为 0，已隐藏。':'当前范围没有算子数据。');
 else{const s=svg(parent,1060,rows.length*34+32,'当前指标的算子资源贡献');rows.forEach(({op,m},i)=>{
  const y=12+i*34,g=shape(s,'g',{});selectable(g,'op',String(op.name),()=>selectOperator(op.name,v.selection));
  shape(g,'text',{x:6,y:y+18},String(op.name).slice(0,34));
  if(m)shape(g,'rect',{x:285,y,width:maximum>0?m.v/maximum*555:0,height:23,rx:3,fill:state.operator===op.name?'#1557b5':'#609aad'});
  shape(g,'text',{x:855,y:y+17},m?metricText({value:m.v,unit:m.unit}):'-');
  const coverage=obj(m?.coverage),covered=numeric(coverage.kernel_duration_coverage_pct);
  shape(g,'title',{},text(op.name)+'；'+(m?metricText({value:m.v,unit:m.unit})+'；'+m.source+'；'+text(m.formula)+(covered===null?'':'；耗时覆盖率 '+fmt(covered)+'%'):'-；不适用或无法计算'));
 });}
 const prefix='当前 '+scopeLabel(state.scope)+' / '+v.selection+'；指标：'+metricOptions.find(x=>x[0]===state.metric)[1]+'。'+known.length+'/'+ops.length+' 个算子名称有数据，显示 '+rows.length+' 个，已隐藏 '+hiddenZeroCount+' 个零值。';
 let summary='';
 if(state.metric==='communication')summary=(known.length?'通信算子耗时占比合计 '+fmt(total)+'%。':'通信算子耗时占比合计 -。')+'分母为本节所选范围全部已匹配算子累计 kernel 耗时；融合通信计入整个 kernel 耗时，不表示通信链路利用率。';
 else if(isRatio)summary=(known.length?'最高为 '+text(known[0].op.name)+'（'+fmt(known[0].m.v)+'%）。':'当前范围无法计算该 ratio。')+'各算子 ratio 按有效记录的 kernel 耗时加权，色阶和条形尺度均为 0～100%，不对各算子 ratio 求和或再次归一化。'+(state.metric==='hbm'?'HBM 每次调用取四个 MTE ratio 中有效值的最大值。':'');
 else summary=(known.length?'算子累计 kernel 耗时合计 '+ms(total)+'。':'算子累计 kernel 耗时合计 -。')+'该值累加并发 kernel 耗时；设备侧和端到端耗时按各自起止边界计算。';
 $('contribution-note').textContent=prefix+summary+'不适用或无法计算的值显示「-」。';
 table(reset('auxiliary-table'),['名称','类别','次数','累计耗时（独立口径）'],array(v.auxiliary).map(x=>[x.name,x.category,x.count,ms(x.duration_ns)]));
}
function signatures(v,ops){const heading=reset('operator-heading'),t=reset('signature-table'),raw=reset('raw-evidence'),op=ops.find(o=>o.name===state.operator);if(!op){empty(heading,'当前范围没有算子明细。');}else{heading.append(create('h3',op.name));note(heading,'调用 '+text(op.count)+' 次 · kernel_time '+ms(op.duration_ns)+' · kernel 份额 '+(numeric(op.kernel_share_pct)===null?'未提供':fmt(op.kernel_share_pct)+'%')+' · duration/span '+(numeric(op.span_ratio_pct)===null?'未提供':fmt(op.span_ratio_pct)+'%')+'（可超过 100%）');const sigs=array(op.signatures);if(!sigs.length)empty(t,'未提供该算子的签名，无法展示输入输出 shape。');else table(t,['签名 ID / 流','输入 shape / dtype / format','输出 shape / dtype / format','次数','累计 kernel_time','kernel 份额','duration/span','源事件证据'],sigs.map(sig=>{const input=create('div'),output=create('div'),ids=create('div');for(const [label,key]of [['shape','input_shapes'],['dtype','input_dtypes'],['format','input_formats']])note(input,label+'：'+text(sig[key]));for(const [label,key]of [['shape','output_shapes'],['dtype','output_dtypes'],['format','output_formats']])note(output,label+'：'+text(sig[key]));note(ids,array(sig.source_event_ids).join('\n')||'未提供');details(ids,'资源估算 / 原生计数器',{estimates:sig.estimates??null,counters:sig.counters??null});return [text(sig.signature_id)+' / stream '+text(sig.stream_id),input,output,sig.count,ms(sig.duration_ns),numeric(sig.kernel_share_pct)===null?'未提供':fmt(sig.kernel_share_pct)+'%',numeric(sig.span_ratio_pct)===null?'未提供':fmt(sig.span_ratio_pct)+'%',ids];}));details(raw,'所选算子的聚合数据（节选，完整事件见 CSV）',op);}const links=reset('evidence-links');let count=0;for(const [key,path]of Object.entries(assets)){if(/csv|kernel|signature|evidence|audit/i.test(key)&&!/^timeline_/.test(key)&&link(links,key,path))count++;}if(!count)note(links,'未提供算子或签名 CSV 链接，完整原始事件需查阅输入文件。');}
function validation(v){const coverage=reset('coverage');table(coverage,['核验项','本选择'],[['所选轮次',v.selection],['范围',state.scope],['纳入的 step ID',array(v.step_ids)],['trace digest',meta.trace_digest],['视图状态',status(v.status)],['设备侧执行耗时分母 ns',v.denominator_ns??obj(obj(v.metrics).duration_ns).value]]);details(coverage,'当前范围覆盖、未知归属与质量',v.coverage??null);const missing=reset('unavailable-sections');for(const [title,reason]of [['MFU 加权分解 / 瀑布图','缺少完整算子工作量、匹配精度和计数器覆盖数据。'],['三芯片同 batch 对比','缺少三种芯片在相同 Batch 和运行条件下的测量数据。'],['固定开销模型','缺少逐项开销测量或已核验的固定开销参数。'],['Token 吞吐 / TPOT / MTP 接受率','缺少请求 token 数、接受数及对应的端到端采样窗口。']]){const box=create('div',undefined,'notice');box.append(create('strong',title+' · 数据缺失'));note(box,reason);missing.append(box);}const audit=reset('audit');pre(audit,{audit:D.audit??null,validation:D.validation??null,embedded_evidence:D.embedded_evidence});details(audit,'去重证据索引（节选，完整记录见随附文件）',D.evidence_catalog??{});}
function configurations(){const p=reset('parameters'),parameters=D.parameters;if(Array.isArray(parameters)){table(p,['参数','配置值','分析含义 / 来源'],parameters.map(x=>typeof x==='object'&&x!==null?[x.name??x.parameter??x.key,x.value??x.configured_value,[x.meaning??x.description,x.source??x.path,x.line].filter(z=>z!=null).map(text).join(' · ')]:[x,'未提供','未提供']));}else if(parameters&&typeof parameters==='object'){table(p,['参数','配置 / 证据'],Object.entries(parameters));}else empty(p,'未提供本次运行参数。');link(p,'运行参数档案',assets.run_parameters||assets.run_parameters_md||assets.parameters);pre(reset('sources'),{sources:D.sources??null,policies:D.policies??null});}
function counterSummary(v){const parent=reset('counter-summary'),counters=obj(obj(v.resources).counters);parent.append(create('h3','原生计数器 · 原值与有效计数'));if(!Object.keys(counters).length){empty(parent,'当前范围未提供原生计数器记录。');return;}table(parent,['原始字段','字段合计（不改单位）','有效数 / 缺失数','输入指标值','时间语义 / 限制'],Object.entries(counters).map(([key,x])=>{const c=obj(x);return [key,c.sum??'未提供',text(c.valid_count)+' / '+text(c.missing_count),metricText(c.metric),'counter_time_semantics: '+text(c.counter_time_semantics??obj(v.resources).counter_time_semantics??'unverified')+'；采样方式、累加方式与单位含义待确认，暂不换算为 time/span 利用率'];}));}
function chooseStep(id,section){if(!sectionIds.includes(section))return;if(section==='tracing'){chooseRankStep(id);return;}if(!(id==='overview'||steps.some(s=>s.step_id===id)))return;state.sectionSteps.overview=id;if(section==='signatures')state.operator=null;render();}
// Trend contract: all chronological steps, selected device scope, milliseconds.
// First step stays visible; missing values break the line; aggregates are unchanged.
function stepLatency(){
 const rawReport=structureReport($('detail-rank').value),chartSteps=structureSteps(rawReport,$('detail-step').value),scope=$('detail-scope').value;
 const parent=reset('step-latency-chart'),points=chartSteps.map((step,index)=>{
  const ns=duration(step,scope);
  return {step,index,ns:ns!==null&&ns>=0?ns:null};
 });
 const valid=points.filter(p=>p.ns!==null),missing=points.length-valid.length;
 $('step-latency-note').textContent='Rank '+rawReport.rank_id+' · '+scopeLabel(scope)+' · 所选范围 '+points.length+' 个 Step。缺失值处断开折线。点击数据点查看本节 Step 明细。';
 if(!valid.length){empty(parent,'当前模型范围没有可用的逐 step 设备侧执行耗时。');return;}
 const w=1060,h=330,left=78,right=1030,top=35,bottom=268;
 const maximum=valid.reduce((m,p)=>Math.max(m,p.ns/1e6),0),target=(maximum||1)/4;
 const power=10**Math.floor(Math.log10(target)),tick=[1,2,5,10].find(x=>x*power>=target)*power;
 const ceiling=Math.ceil((maximum||1)/tick)*tick;
 const x=i=>points.length===1?(left+right)/2:left+i*(right-left)/(points.length-1);
 const y=ms=>bottom-ms/ceiling*(bottom-top);
 const chart=svg(parent,w,h,scopeLabel(scope)+' 逐 step 设备侧执行耗时折线图');
 shape(chart,'text',{x:left,y:18},'设备侧执行耗时（ms）');
 for(let i=0;i<=Math.round(ceiling/tick);i++){
  const value=i*tick,py=y(value);
  shape(chart,'line',{x1:left,y1:py,x2:right,y2:py,stroke:i?'#e4ebf3':'#9bacc0'});
  shape(chart,'text',{x:left-12,y:py+4,'text-anchor':'end'},fmt(value,4));
 }
 const stride=Math.max(1,Math.ceil(points.length/12));
 points.forEach(p=>{
  if(p.index%stride===0||p.index===points.length-1){
   shape(chart,'line',{x1:x(p.index),y1:bottom,x2:x(p.index),y2:bottom+5,stroke:'#9bacc0'});
   const label=shape(chart,'text',{x:x(p.index),y:bottom+24,'text-anchor':'middle'},String(p.step.step_id).split(':').pop());
   shape(label,'title',{},p.step.step_id);
  }
 });
 shape(chart,'text',{x:(left+right)/2,y:h-12,'text-anchor':'middle'},'step（按执行顺序）');
 let segment=[];
 function flush(){if(segment.length>1)shape(chart,'polyline',{points:segment.join(' '),fill:'none',stroke:'#2366c8','stroke-width':2,'stroke-linejoin':'round'});segment=[];}
 for(const p of points){if(p.ns===null){flush();continue;}segment.push(x(p.index)+','+y(p.ns/1e6));}flush();
 for(const p of points){
  if(p.ns===null){const mark=shape(chart,'text',{x:x(p.index),y:bottom+12,'text-anchor':'middle',fill:'#60728a'},'×');shape(mark,'title',{},p.step.step_id+'：未测量');continue;}
  const px=x(p.index),py=y(p.ns/1e6),selected=p.step.step_id===structureState.step;
  const label=p.step.step_id+' · '+scopeLabel(scope)+' · '+ms(p.ns);
  const g=shape(chart,'g',{'role':'button','aria-label':label,'aria-pressed':String(selected)});
  selectable(g,'step',p.step.step_id,()=>{structureState.step=p.step.step_id;structureRank();});
  shape(g,'title',{},label);
  if(selected)shape(g,'circle',{cx:px,cy:py,r:9,fill:'none',stroke:'#2366c8','stroke-width':1.5});
  shape(g,'circle',{cx:px,cy:py,r:4.5,fill:'#2366c8',stroke:'white','stroke-width':1.5});
 }
}
function render(){
 state.scope='model';context();updateSectionFilters();
 const overviewView=currentView('overview');overviewMetricTable(overviewView);overviewStatisticTrend(overviewView);structurePipeline();
 const timingOnly=meta.report_kind==='multi_rank_timing';
 if(!timingOnly||array(D.rank_resources?.available_rank_ids).length)resources(currentView('resources'));
 if(!timingOnly||array(D.rank_operators?.available_rank_ids).length)renderCrossOperators();
 if(!timingOnly){
  counterSummary(currentView('resources'));$('resource-detail-scope').textContent='数据范围：'+text(meta.rank_id)+'；轮次随本节筛选。';
  specifications(currentView('specifications'));
  validation(currentView('validation'));
 }
 configurations();structureRank();structureLayer();persistSectionFilters();
}

$('pareto-layer').addEventListener('change',()=>{state.paretoLayer=$('pareto-layer').value;renderCrossOperators();});
$('pareto-mode').addEventListener('change',()=>{state.paretoMode=$('pareto-mode').value;renderCrossOperators();});
$('resource-trend-metric').addEventListener('change',()=>{state.resourceMetric=$('resource-trend-metric').value;resources(currentView('resources'));});
$('overview-trend-metric').addEventListener('change',()=>{state.trendMetric=$('overview-trend-metric').value;render();});
if(array(rankOverviewData().rank_ids).length>1&&meta.report_kind!=='multi_rank_timing'){
 $('analysis-range').textContent='总览、资源和算子排名使用已确认映射中的共同有效 step。你可以按章节选择轮次；各 rank 原始曲线保留全部已识别 step。';
}
if(meta.report_kind==='multi_rank_timing'){
 note($('schema-notices'),'当前为仅时延报告，完整算子明细未提供。');
 
 $('analysis-range').textContent='各 rank 独立识别 step，再建立跨 rank 映射，筛选共同有效 step 后统计。首轮、缺失边界、映射冲突与采集收尾单独记录；原始事件保留。相近时间只能生成推定映射。';
 for(const id of ['resources','specifications','tracing','pareto','heatmap','contributions','signatures','validation']){
  if(id==='resources'&&array(D.rank_resources?.available_rank_ids).length)continue;
  if(id==='pareto'&&array(D.rank_operators?.available_rank_ids).length)continue;
  $(id).hidden=true;document.querySelectorAll('a[href="#'+id+'"]').forEach(a=>a.hidden=true);
 }
}
initializeSectionFilters();render();
})().catch(error=>{const node=document.getElementById('schema-notices');const message=document.createElement('p');message.className='notice warning';message.textContent='报告加载失败：'+String(error.message||error);node.replaceChildren(message);});'''


from .resource_html import RESOURCE_JS
_JS = _JS.replace("function resources(v){", RESOURCE_JS + "\nfunction resources(v){", 1)

from .operator_html import OPERATOR_JS
_JS = _JS.replace("function resourceData(){", OPERATOR_JS + "\nfunction resourceData(){", 1)

from .metric_html import METRIC_JS
_JS = _JS.replace("function specifications(v){", METRIC_JS + "\nfunction specifications(v){", 1)

from .structure_html import STRUCTURE_CSS, CONDITIONS_HTML, PIPELINE_HTML, DRILLDOWN_HTML, STRUCTURE_JS
from .sync_html import SYNC_JS
from .stage_overview_html import STAGE_OVERVIEW_JS
from .chapter_filters import CHAPTER_FILTER_JS
from .supplementary_html import SUPPLEMENTARY_HTML, SUPPLEMENTARY_JS
from .sticky_controls import STICKY_CSS, STICKY_JS
STRUCTURE_JS = STICKY_JS + '\n' + STAGE_OVERVIEW_JS + '\n' + SYNC_JS + '\n' + CHAPTER_FILTER_JS + '\n' + SUPPLEMENTARY_JS + '\n' + STRUCTURE_JS
_STRUCTURAL_LISTS.add('phase_samples')
_STRUCTURAL_LISTS.update(('anchors', 'step_pairs', 'parent_functions', 'parent_chain', 'unowned_calls'))
_HTML = _HTML.replace('</style>', STRUCTURE_CSS + STICKY_CSS + '</style>', 1)
_HTML = _HTML.replace('<section id="methods">', CONDITIONS_HTML + '<section id="methods">', 1)
PIPELINE_HTML += SUPPLEMENTARY_HTML
_HTML = _HTML.replace('<p id="overview-context"', PIPELINE_HTML + '<p id="overview-context"', 1)
_HTML = _HTML.replace('<section id="resources">', DRILLDOWN_HTML + '<section id="resources">', 1)
_HTML = _HTML.replace('<h3>各 rank 时序对比</h3>', '<div id="stage-overview-trend"><h3>各 Rank 阶段耗时趋势</h3>', 1)
_HTML = _HTML.replace('<div id="overview-trend-chart" class="chart"></div>', '<div id="overview-trend-chart" class="chart"></div></div>', 1)
_JS = _JS.replace('function render(){', STRUCTURE_JS + '\nfunction render(){', 1)
_JS = _JS.replace("initializeSectionFilters();render();", "initializeStructure();initializeSectionFilters();initializeStickyControls();render();", 1)


def report_styles():
    """Canonical report theme shared by CPU and device-cycle renderers."""
    return _HTML.split('<style>', 1)[1].split('</style>', 1)[0]
