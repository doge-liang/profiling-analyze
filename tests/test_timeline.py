import copy
import csv
import json
import re
import shutil
import subprocess
import unittest
from decimal import Decimal
from pathlib import Path

from profiling_analyze.attribution import build_associations
from profiling_analyze.timeline import ARTIFACTS, analyze
from tests.support import scratch_directory


def host(name, start, duration, ident=None, parent=None, pid=1, tid=2):
    args = {}
    if ident is not None:
        args['Python id'] = ident
    if parent is not None:
        args['Python parent id'] = parent
    return dict(ph='X', name=name, pid=pid, tid=tid, ts=start, dur=duration, args=args)


def device(name, start, duration, stream=5, pid=9):
    return dict(ph='X', name=name, pid=pid, tid=stream, ts=start, dur=duration,
                args={'Physic Stream Id': stream, 'Task Type': 'AI_CORE'})


def fixture():
    es = [host('model_runner_v1.py(1): execute_model', 0, 10, 1),
          host('model_runner_v1.py(2): _prepare_inputs', 1, 2, 2, 1),
          host('model_runner_v1.py(3): sample_tokens', 11, 9, 3),
          host('gpu_model_runner.py(4): compute_logits', 12, 2, 4, 3),
          host('gpu_model_runner.py(5): get_output', 35, 5, 5, pid=1, tid=7),
          device('main-kernel-a', 8, 5), device('main-kernel-b', 16, 3, stream=6),
          device('draft-kernel', 25, 5), device('aux', 20, 1), device('unassigned', 45, 1)]
    sid = 'rank0:execute:000'
    ids = lambda i: 'rank0:event:' + str(i)
    step = dict(cpu_step_id=sid, source_index=0, source_event_id=ids(0), pid=1, tid=2,
                sample_event_id=ids(2), sample_association='source_state_machine_inferred',
                output_event_id=ids(4), output_association='event_object_epoch_plus_runner_state_inferred',
                execute_start_ns=0, execute_end_ns=10000, execute_duration_ns=10000,
                phase='unknown', completeness='partial_observation', association_confidence='inferred')
    rows = []
    for i in range(5, 10):
        e = es[i]
        fid = 'rank0:forward:' + ('000' if i in (5, 6) else '001' if i == 7 else '002')
        rows.append(dict(source_index=i, event_id=ids(i), name=e['name'], pid=e['pid'], stream=e['tid'],
                         start_ns=e['ts']*1000, end_ns=(e['ts']+e['dur'])*1000,
                         cpu_step_ids=[sid] if i < 9 else [], device_forward_ids=[fid] if i < 9 else [],
                         association_confidence='inferred' if i < 9 else 'unknown'))
    fs = []
    for number, role, members in ((0, 'main_candidate', [5, 6]), (1, 'draft_mtp_candidate', [7]), (2, 'graph_unknown', [8])):
        fs.append(dict(device_forward_id=f'rank0:forward:{number:03d}', role=role, role_verified=False,
                       phase='unknown', member_indices=members, member_event_ids=[ids(i) for i in members],
                       cpu_step_ids=[sid], association_confidence='graph_sequence_inferred',
                       step_association_confidence='inferred', evidence='synthetic_validated_membership'))
    m = dict(schema_version=1, rank_id='rank0', steps=[step], events=rows, forwards=fs, issues=[],
             flow_links=[], association_chains=[dict(chain_id='rank0:chain:0', kind='execute_sample_state',
             source_indices=[0, 2, 0], source_event_ids=[ids(0), ids(2), ids(0)], cpu_step_ids=[sid],
             quality='inferred', reason='single_runner_state')], missing_evidence=[], metadata={})
    return es, m


def csv_rows(root, name):
    with (root / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_payload(root):
    text = (root / 'timeline.html').read_text(encoding='utf-8')
    return json.loads(re.search(r'<script id="timeline-data" type="application/json">(.*?)</script>', text, re.S)[1])


class TimelineTests(unittest.TestCase):
    def test_trace_json_parsed_text_is_ascii_for_mindstudio_details(self):
        es, model = fixture()
        name = '设备算子 · 校验 → 输出 🚀'
        es[5]['name'] = name
        model['events'][0]['name'] = name
        with scratch_directory() as directory:
            root = Path(directory)
            analyze(es, model, root)
            raw = (root / 'timeline_trace.json').read_bytes()
            self.assertTrue(raw.isascii())
            self.assertFalse(raw.startswith(b'\xef\xbb\xbf'))
            expected = json.loads(raw.decode('ascii'))
            for encoding in ('utf-8', 'gbk', 'cp1252'):
                self.assertEqual(json.loads(raw.decode(encoding)), expected)

            def check_text(value):
                if isinstance(value, str):
                    self.assertTrue(value.isascii(), repr(value))
                elif isinstance(value, dict):
                    for k, v in value.items():
                        check_text(k)
                        check_text(v)
                elif isinstance(value, list):
                    for v in value:
                        check_text(v)
            check_text(expected)
            event = next(e for e in expected['traceEvents']
                         if e.get('args', {}).get('source_event_id') == 'rank0:event:5' and e['ph'] == 'X')
            self.assertEqual(event['name'], name.encode('ascii', errors='backslashreplace').decode('ascii'))
            self.assertEqual(event['dur'], 5)
            self.assertEqual(event['args']['original_start_ns'], '8000')
            self.assertIn('not calibrated', event['args']['cross_clock_warning'])
            # The viewer JSON response must survive a UTF-8-to-local-codepage mistake.
            inner = json.dumps(event['args'], ensure_ascii=False)
            response = json.dumps({'body': {'data': {'args': inner, 'title': event['name']}}}, ensure_ascii=False)
            decoded = response.encode('utf-8').decode('gbk')
            self.assertEqual(json.loads(json.loads(decoded)['body']['data']['args']), event['args'])
            self.assertTrue(any('Device summary' in e.get('args', {}).get('name', '')
                                for e in expected['traceEvents'] if e.get('ph') == 'M'))
            payload = read_payload(root)
            self.assertTrue(any(r['name'] == name for r in payload['records']))
            self.assertIn('统一 Step 时间线', (root / 'timeline.html').read_text(encoding='utf-8'))

    def test_measured_spans_union_gaps_async_no_model_aux(self):
        es, model = fixture()
        before = copy.deepcopy(model)
        with scratch_directory() as directory:
            root = Path(directory)
            meta = analyze(es, model, root)
            self.assertEqual(model, before)
            self.assertTrue(all((root / name).exists() for name in ARTIFACTS))
            rows = csv_rows(root, 'timeline_summary.csv')
            row = rows[0]
            self.assertEqual(row['phase'], 'unknown')
            self.assertEqual(row['execute_busy_union_ns'], '10000')
            self.assertEqual(row['prepare_inputs_busy_union_ns'], '2000')
            self.assertEqual(row['sample_busy_union_ns'], '9000')
            self.assertEqual(row['output_busy_union_ns'], '5000')
            self.assertEqual(row['main_duration_ns'], '11000')
            self.assertEqual(row['main_busy_union_ns'], '8000')
            self.assertEqual(row['main_uncovered_ns'], '3000')
            self.assertEqual(row['dspark_duration_ns'], '5000')
            self.assertEqual(row['model_forward_start_ns'], '8000')
            self.assertEqual(row['model_forward_end_ns'], '30000')
            self.assertEqual(row['model_forward_duration_ns'], '22000')
            self.assertEqual(row['model_forward_busy_union_ns'], '13000')
            self.assertEqual(row['all_associated_device_busy_union_ns'], '14000')
            self.assertEqual(row['execute_to_device_end_ns'], '')
            self.assertEqual(meta['included_device_event_count'], 5)
            spans = {r['stage_id']: r for r in csv_rows(root, 'timeline_stages.csv')}
            self.assertIn('非 main/MTP', spans['rank0:forward:002']['name'])
            gaps = csv_rows(root, 'timeline_gaps.csv')
            self.assertTrue(any(g['stage_id'] == 'rank0:forward:000' and g['duration_ns'] == '3000' for g in gaps))
            trace = json.loads((root/'timeline_trace.json').read_text(encoding='utf-8'))
            kernel = next(e for e in trace['traceEvents'] if e.get('name') == 'draft-kernel')
            self.assertEqual(kernel['ts'], 25)
            self.assertEqual(kernel['dur'], 5)

    def test_only_evidenced_host_phases_and_missing_are_explicit(self):
        es, model = fixture()
        es += [host('sampler.py(3): forward', 13, 1, pid=42, tid=2),
               host('model_runner_v1.py(4): _prepare_inputs', 1, 1, pid=1, tid=99),
               host('model_runner_v1.py(5): _build_attn_metadata', 3, 2),
               host('model_runner_v1.py(6): _async_copy', 15, 1, 6, 3)]
        with scratch_directory() as directory:
            root = Path(directory)
            analyze(es, model, root)
            stages = csv_rows(root, 'timeline_stages.csv')
            wrong_thread = [s for s in stages if s['tid'] == '99'][0]
            self.assertEqual(wrong_thread['cpu_step_ids'], '[]')
            attention = next(s for s in stages if s['stage'] == 'attention_metadata')
            self.assertEqual(attention['evidence'], 'validated_same_phase_thread_containment')
            row = csv_rows(root, 'timeline_summary.csv')[0]
            missing = json.loads(row['missing_stages'])
            self.assertIn('sampler', missing)
            self.assertNotIn('async_copy', missing)
            self.assertNotIn('attention_metadata', missing)
            self.assertEqual(row['sampler_busy_union_ns'], '')
            self.assertFalse(any(s['stage'] in ('Tokenizer', 'Scheduler', 'Decode') for s in stages))

    def test_repeated_python_ids_never_select_last_or_cross_pid(self):
        es, model = fixture()
        es += [host('unrelated.py(1): duplicate', 0, 10, 1),
               host('model_runner_v1.py(9): _prepare_inputs', 2, 1, 91, 1),
               host('model_runner_v1.py(9): _prepare_inputs', 2, 1, 91, 1, pid=44)]
        with scratch_directory() as directory:
            root = Path(directory)
            meta = analyze(es, model, root)
            rows = csv_rows(root, 'timeline_stages.csv')
            child = next(r for r in rows if r['stage_id'] == 'rank0:event:11')
            self.assertEqual(child['cpu_step_ids'], '[]')
            self.assertEqual(child['evidence'], 'reused_python_parent_identity')
            self.assertEqual(meta['counters']['duplicate_python_identity_scopes'], 1)
            self.assertEqual(next(r for r in rows if r['stage_id'] == 'rank0:event:12')['cpu_step_ids'], '[]')

    def test_conflict_shared_membership_excluded_but_visible(self):
        es, model = fixture()
        extra = copy.deepcopy(model['forwards'][0])
        extra['device_forward_id'] = 'rank0:forward:shared'
        extra['member_indices'] = [5]
        extra['member_event_ids'] = ['rank0:event:5']
        model['forwards'].append(extra)
        with scratch_directory() as directory:
            root = Path(directory)
            meta = analyze(es, model, root)
            row = csv_rows(root, 'timeline_summary.csv')[0]
            self.assertEqual(row['all_associated_device_busy_union_ns'], '9000')
            self.assertEqual(meta['included_device_event_count'], 5)
            data = read_payload(root)
            record = next(r for r in data['records'] if r['id'] == 'rank0:event:5')
            self.assertFalse(record['included'])
            self.assertTrue(any('excluded_from_step_aggregates' in r['reason'] for r in csv_rows(root, 'timeline_diagnostics.csv')))

    def test_filter_canonical_ids_retains_unassigned_and_validates_before_write(self):
        es, model = fixture()
        es.append(host('model_runner_v1.py(1): execute_model', 60, 10, pid=3, tid=2))
        second = copy.deepcopy(model['steps'][0])
        second.update(cpu_step_id='rank0:execute:001', source_event_id='rank0:event:10', source_index=10,
                      sample_event_id=None, output_event_id=None, execute_start_ns=60000, execute_end_ns=70000, pid=3)
        model['steps'].append(second)
        with scratch_directory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'unknown canonical'):
                analyze(es, model, root/'should-not-exist', step_ids=['0'])
            self.assertFalse((root/'should-not-exist').exists())
            meta = analyze(es, model, root, step_ids=['rank0:execute:001'])
            self.assertEqual(meta['selected_step_ids'], ['rank0:execute:001'])
            self.assertEqual(meta['included_device_event_count'], 1)
            data = read_payload(root)
            self.assertTrue(any(r['id'] == 'rank0:event:9' for r in data['records']))
            self.assertFalse(any(r['id'] == 'rank0:event:0' for r in data['records']))
            self.assertEqual(len(csv_rows(root, 'timeline_summary.csv')), 1)

    def test_nanosecond_rebasing_and_safe_html(self):
        origin = Decimal('1789006539787942.971')
        unsafe = 'model_runner_v1.py(1): execute_model'
        es = [host(unsafe, origin, Decimal('.007')), device('</script><script>alert(1)</script>', origin+Decimal('.009'), Decimal('.003'))]
        es[0]['args']['secret'] = 'DO_NOT_COPY_RAW_ARGS'
        model = build_associations(es, 'rank</script>')
        with scratch_directory() as directory:
            root = Path(directory)
            analyze(es, model, root)
            trace = json.loads((root/'timeline_trace.json').read_text(encoding='utf-8'))
            xs = [e for e in trace['traceEvents'] if e['ph'] == 'X']
            kernel = next(e for e in xs if e['name'].startswith('</script>'))
            self.assertEqual(kernel['ts'], .009)
            self.assertEqual(kernel['dur'], .003)
            self.assertEqual(kernel['args']['original_start_ns'], '1789006539787942980')
            self.assertIsInstance(kernel['args']['origin_ns'], str)
            text = (root/'timeline.html').read_text(encoding='utf-8')
            self.assertNotIn('</script><script>alert(1)', text)
            self.assertNotIn('DO_NOT_COPY_RAW_ARGS', text)
            self.assertIn('\\u003c/script\\u003e', text)
            self.assertIn('rank&lt;/script&gt;', text)
            payload = read_payload(root)
            self.assertIsInstance(payload['metadata']['origin_ns'], str)
            event = next(r for r in payload['records'] if r['name'].startswith('</script>'))
            self.assertEqual(event['original_start_ns'], '1789006539787942980')
            self.assertEqual(event['start'], .009)

    def test_empty_partial_cpu_only_and_zero_real_duration(self):
        with scratch_directory() as directory:
            root = Path(directory)
            empty = build_associations([], 'empty')
            meta = analyze([], empty, root/'empty')
            self.assertEqual(meta['included_source_event_count'], 0)
            self.assertEqual(read_payload(root/'empty')['records'], [])
            es = [host('model_runner_v1.py(1): execute_model', 0, 0)]
            model = build_associations(es)
            analyze(es, model, root/'cpu')
            row = csv_rows(root/'cpu', 'timeline_summary.csv')[0]
            self.assertEqual(row['execute_busy_union_ns'], '0')
            self.assertEqual(row['model_forward_duration_ns'], '')
            self.assertIn('main_forward', json.loads(row['missing_stages']))
            self.assertEqual(len(read_payload(root/'cpu')['records']), 1)

    def test_pid_metadata_and_evidence_arrows_not_stage_proximity(self):
        es, model = fixture()
        es += [dict(ph='M', name='process_name', pid=1, args={'name': 'Worker Rank 0'}),
               dict(ph='M', name='thread_name', pid=1, tid=2, args={'name': 'busy-loop'}),
               dict(ph='M', name='process_name', pid=9, args={'name': 'Ascend NPU'})]
        with scratch_directory() as directory:
            root = Path(directory)
            analyze(es, model, root)
            payload = read_payload(root)
            self.assertTrue(any('busy-loop' in lane['name'] for lane in payload['lanes']))
            self.assertTrue(any('Worker Rank 0' in lane['name'] for lane in payload['lanes']))
            arrows = payload['relations']
            self.assertTrue(any(r['kind'] == 'execute_sample_state' and r['inferred'] for r in arrows))
            self.assertFalse(any(r['source'] == 'rank0:event:6' and r['target'] == 'rank0:event:7' for r in arrows))
            trace = json.loads((root/'timeline_trace.json').read_text(encoding='utf-8'))
            flows = [e for e in trace['traceEvents'] if e['ph'] in ('s', 'f')]
            self.assertTrue(flows)
            for flow in flows:
                self.assertEqual(flow['args']['clock_comparability'], 'unverified')
                self.assertIn('association_confidence', flow['args'])
            host_event = next(e for e in trace['traceEvents'] if e.get('name') == es[0]['name'])
            self.assertEqual(host_event['args']['source_process_name'], 'Worker Rank 0')
            self.assertEqual(host_event['args']['source_tid'], 2)

    def test_multiple_device_pids_are_never_unioned_on_one_clock(self):
        es, model = fixture()
        es[6]['pid'] = 91
        model['events'][1]['pid'] = 91
        with scratch_directory() as directory:
            root = Path(directory)
            analyze(es, model, root)
            row = csv_rows(root, 'timeline_summary.csv')[0]
            self.assertEqual(row['all_associated_device_duration_ns'], '')
            self.assertEqual(row['all_associated_device_busy_union_ns'], '')
            self.assertEqual(row['main_to_dspark_gap_ns'], '')
            self.assertEqual(json.loads(row['device_pid_scopes']), [9, 91])
            stages = csv_rows(root, 'timeline_stages.csv')
            scoped = [r for r in stages if r['stage_id'].startswith('rank0:forward:000:pid:')]
            self.assertEqual({r['pid'] for r in scoped}, {'9', '91'})
            self.assertEqual({r['duration_ns'] for r in scoped}, {'5000', '3000'})

    def test_async_copy_requires_canonical_constructor_and_exact_thread(self):
        es, model = fixture()
        es += [host('gpu_model_runner.py(8): __init__', 15, 4, 10, 3),
               host('<built-in method copy_ of Tensor object at 0x1>', 16, 1),
               host('<built-in method copy_ of Tensor object at 0x2>', 16, 1, tid=88),
               host('<built-in method record of Event object at 0x3>', 18, 1, 13, 10),
               host('<built-in method synchronize of Event object at 0x3>', 36, 1, 14, 5, tid=7)]
        model['association_chains'].append(dict(chain_id='rank0:chain:copy', kind='output_event_object',
            source_indices=[2, 10, 13, 14, 4], source_event_ids=['rank0:event:'+str(i) for i in [2, 10, 13, 14, 4]],
            cpu_step_ids=['rank0:execute:000'], quality='inferred', reason='canonical_Event_epoch'))
        with scratch_directory() as directory:
            root = Path(directory)
            analyze(es, model, root)
            row = csv_rows(root, 'timeline_summary.csv')[0]
            self.assertEqual(row['async_copy_busy_union_ns'], '1000')
            self.assertEqual(row['async_output_construct_busy_union_ns'], '4000')
            records = read_payload(root)['records']
            self.assertTrue(any(r['id'] == 'rank0:event:11' for r in records))
            self.assertFalse(any(r['id'] == 'rank0:event:12' for r in records))

    def test_absolute_summary_ns_are_strings_in_html(self):
        es, model = fixture()
        offset_us = Decimal('1789006539787942.971')
        offset_ns = int(offset_us*1000)
        for event in es:
            event['ts'] = offset_us+event['ts']
        for row in model['events']:
            row['start_ns'] += offset_ns
            row['end_ns'] += offset_ns
        with scratch_directory() as directory:
            root = Path(directory)
            analyze(es, model, root)
            row = read_payload(root)['steps'][0]
            self.assertEqual(row['main_start_ns'], str(offset_ns+8000))
            self.assertEqual(row['model_forward_end_ns'], str(offset_ns+30000))

    def test_optional_stages_absent_are_explicit_not_zero_placeholders(self):
        es, model = fixture()
        with scratch_directory() as directory:
            root = Path(directory)
            meta = analyze(es, model, root)
            row = csv_rows(root, 'timeline_summary.csv')[0]
            optional = json.loads(row['optional_stage_visibility'])
            for key in ('tokenizer', 'scheduler', 'detokenizer'):
                self.assertEqual(optional[key]['status'], 'not_observed_or_out_of_association_scope')
                self.assertIn('未采集到或不在关联范围，非0', optional[key]['message'])
                self.assertIsNone(optional[key]['measured_busy_union_ns'])
                self.assertEqual(row[key+'_busy_union_ns'], '')
                self.assertEqual(meta['optional_stage_visibility'][key]['observed_in_trace_count'], 0)
            self.assertFalse(any(r['stage'] in optional for r in csv_rows(root, 'timeline_stages.csv')))
            self.assertEqual(row['host_execute_to_output_ns'], '40000')
            self.assertIn('same_host_pid', row['host_execute_to_output_status'])

    def test_optional_known_host_calls_require_evidence_not_proximity(self):
        es, model = fixture()
        es += [host('tokenization_utils.py(1): encode', 2, 1, 10, 1),
               host('scheduler.py(2): schedule', 3, 1, 11, 1),
               host('detokenizer.py(3): update', 36, 1, 12, 5, tid=7),
               host('tokenization_utils.py(4): encode', 2, 1, pid=87),
               host('unknown.py(5): encode', 4, 1, 13, 1)]
        with scratch_directory() as directory:
            root = Path(directory)
            meta = analyze(es, model, root)
            row = csv_rows(root, 'timeline_summary.csv')[0]
            optional = json.loads(row['optional_stage_visibility'])
            for key in ('tokenizer', 'scheduler', 'detokenizer'):
                self.assertEqual(optional[key]['status'], 'observed_associated')
                self.assertEqual(row[key+'_busy_union_ns'], '1000')
            self.assertEqual(meta['optional_stage_visibility']['tokenizer']['observed_in_trace_count'], 2)
            self.assertEqual(meta['optional_stage_visibility']['tokenizer']['associated_event_count'], 1)
            records = read_payload(root)['records']
            self.assertFalse(next(r for r in records if r['id'] == 'rank0:event:13')['included'])
            self.assertFalse(any(r['id'] == 'rank0:event:14' for r in records))

    def test_host_execute_output_missing_cross_pid_or_unknown_stays_blank(self):
        for case in ('missing', 'cross_pid', 'unknown', 'reversed'):
            with self.subTest(case=case), scratch_directory() as directory:
                es, model = fixture()
                if case == 'missing':
                    model['steps'][0]['output_event_id'] = None
                elif case == 'cross_pid':
                    es[4]['pid'] = 99
                elif case == 'unknown':
                    model['steps'][0]['output_association'] = 'unknown'
                else:
                    es[4]['ts'] = -20
                analyze(es, model, directory)
                row = csv_rows(Path(directory), 'timeline_summary.csv')[0]
                self.assertEqual(row['host_execute_to_output_ns'], '')

    @unittest.skipUnless(shutil.which('node'), 'Node required for standalone browser-script smoke')
    def test_browser_selection_ignores_distant_unknown_and_supports_deep_links(self):
        es, model = fixture()
        es += [device('far unknown', 3300, 2)]
        with scratch_directory() as directory:
            root = Path(directory)
            analyze(es, model, root)
            text = (root/'timeline.html').read_text(encoding='utf-8')
            payload = read_payload(root)
            unknown_lane = next(r['lane'] for r in payload['records'] if r['id'] == 'rank0:event:10')
            payload['relations'].append(dict(id='unrelated', kind='explicit_device_flow', source_lane=unknown_lane,
                                            target_lane=unknown_lane, start=30, end=3300, steps=[], inferred=False))
            script = text.rsplit('<script>', 1)[1].split('</script>', 1)[0]
            bootstrap = '''
const noop=()=>{},mockCtx=new Proxy({}, {get:(t,k)=>t[k]||noop,set:(t,k,v)=>(t[k]=v,true)});
const nodes=new Map();function element(id){if(!nodes.has(id))nodes.set(id,{value:id==='step'?'all':'',checked:true,textContent:'',style:{},clientWidth:1400,clientHeight:800,scrollLeft:0,scrollTop:0,children:[],append(v){this.children.push(v)},addEventListener:noop,getContext:()=>mockCtx,getBoundingClientRect:()=>({left:0,top:0})});return nodes.get(id);}
globalThis.document={getElementById:element,createElement:()=>({})};globalThis.window={devicePixelRatio:1,innerWidth:1400,innerHeight:1000,addEventListener:noop,location:{search:'?step=rank0%3Aexecute%3A000',hash:''}};globalThis.requestAnimationFrame=f=>f();
'''
            checks = '''
const assert=require('node:assert/strict');
assert.equal($('step').value,'rank0:execute:000');assert(timeEnd-timeStart<50);assert(timeEnd>=40);assert(timeStart<=0);
assert(!shown.some(r=>r.name==='far unknown'));assert(!shownArrows.some(r=>r.id==='unrelated'));
assert.equal(groups[0].lane.domain,'device_summary');assert.equal(groups[0].lane.kind,'main_candidate');
assert($('stageCards').children.length>=12);assert($('stepInfo').textContent.includes('Tokenizer'));assert($('stepInfo').textContent.includes('非0'));
const selectedSpan=timeEnd-timeStart;$('step').value='all';$('step').onchange();assert(timeEnd-timeStart>selectedSpan*50);assert(shown.some(r=>r.name==='far unknown'));
window.location.hash='#rank0%3Aexecute%3A000';selectFromUrl();update();assert(timeEnd-timeStart<50);
window.location.hash='#step=rank0%3Aexecute%3A000';selectFromUrl();assert.equal($('step').value,'rank0:execute:000');
const unknown=JSON.parse(JSON.stringify(D.records.find(r=>r.id==='rank0:event:10')));unknown.id='near-unknown';unknown.start=20;unknown.end=21;D.records.push(unknown);update();assert(shown.some(r=>r.id==='near-unknown'));assert.equal(timeEnd-timeStart,selectedSpan);
$('zoomIn').onclick();assert.equal(zoom,2);console.log('browser selector/viewport/deep-link regression passed');
'''
            result = subprocess.run(['node', '-'], input=bootstrap+"element('timeline-data').textContent="+json.dumps(json.dumps(payload))+";\n"+script+checks,
                                    capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_reused_flow_ids_not_reinvented(self):
        es = [host('model_runner_v1.py(1): execute_model', 0, 10), device('one', 3, 2), device('two', 5, 2)]
        for start, end in ((1, 3), (2, 5)):
            es += [dict(ph='s', cat='async_npu', name='torch_to_npu', pid=1, tid=2, ts=start, id=1),
                   dict(ph='f', cat='async_npu', name='torch_to_npu', pid=9, tid=5, ts=end, id=1)]
        model = build_associations(es)
        self.assertFalse(model['flow_links'])
        with scratch_directory() as directory:
            analyze(es, model, directory)
            self.assertEqual(read_payload(Path(directory))['relations'], [])


if __name__ == '__main__':
    unittest.main()
