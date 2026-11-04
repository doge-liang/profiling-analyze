import base64
import copy
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from unittest.mock import patch

from profiling_analyze.workload_html import render_report
from tests.support import scratch_directory


ORIGIN = 1_780_000_000_000_000_001
HOSTILE = '</script><img src=x onerror="window.injected=true"> & 算子\u2028__WORKLOAD_JS__'
FIRST = 'rank0:execute:000'
SECOND = 'rank0:execute:001'


def metric(value, unit='ns', source='trace', **extra):
    return dict(value=value, unit=unit, source_type=source,
                status='available' if value is not None else 'unavailable',
                formula='来源可核验', denominator='当前范围', **extra)


def fixture():
    steps = []
    for index, ident in enumerate((FIRST, SECOND)):
        start = ORIGIN + index * 3_000_000
        steps.append(dict(step_id=ident, is_first=index == 0,
                          phase='decode_path', host_duration_ns=800_000,
                          model_span_ns=2_000_000, main_span_ns=900_000,
                          draft_span_ns=600_000, model_start_ns=start,
                          model_end_ns=start + 2_000_000,
                          main_start_ns=start, main_end_ns=start + 900_000,
                          draft_start_ns=start + 1_400_000,
                          draft_end_ns=start + 2_000_000,
                          main_to_draft_gap_ns=500_000,
                          clock_id='device0', clock_status='single_device_clock'))
    views = []
    for selection in ('overview', FIRST, SECOND):
        for scope in ('model', 'main', 'draft'):
            base = (1_000_000 if selection == FIRST else 2_000_000)
            base += {'model': 0, 'main': 100_000, 'draft': 200_000}[scope]
            name = HOSTILE if selection == 'overview' and scope == 'model' else f'{selection}/{scope}/MatMul'
            operators = []
            for i, op_name in enumerate((name, f'{selection}/{scope}/Add')):
                signature = dict(signature_id=f'{selection}/{scope}/signature-{i}',
                                 input_shapes=[[2, 16]], input_dtypes=['float16'], input_formats=['ND'],
                                 output_shapes=[[2, 8]], output_dtypes=['float16'], output_formats=['ND'],
                                 stream_id=i, count=2, duration_ns=base * (2 - i),
                                 kernel_share_pct=(2 - i) / 3 * 100,
                                 span_ratio_pct=(2 - i) * 100,
                                 source_event_ids=[f'{selection}/{scope}/event-{i}'],
                                 estimates=dict(flops=metric(512 * (2 - i), 'FLOP', 'estimated'),
                                                logical_read_bytes=metric(1024, 'bytes', 'estimated'),
                                                logical_write_bytes=metric(256, 'bytes', 'estimated')),
                                 counters={})
                operators.append(dict(name=op_name, count=2, duration_ns=signature['duration_ns'],
                                      kernel_share_pct=signature['kernel_share_pct'],
                                      span_ratio_pct=signature['span_ratio_pct'], signatures=[signature],
                                      resource_ratios={'cube': metric(25 * (2 - i), '%', 'csv_ratio'),
                                                       'vector': metric(0, '%', 'csv_ratio'),
                                                       'hbm': metric(60, '%', 'csv_mte_ratio_max'),
                                                       'communication': metric(10 if i == 0 else None, '%', 'kernel_duration_share')}))
            views.append(dict(selection=selection, scope=scope,
                              step_ids=[SECOND] if selection == 'overview' else [selection],
                              status='partial', denominator_ns=base,
                              metrics=dict(duration_ns=metric(base), busy_ns=metric(base // 2),
                                           host_duration_ns=metric(800_000),
                                           communication_union_ns=metric(None),
                                           communication_overlap_ns=metric(None),
                                           communication_pct=metric(None, '%'),
                                           compute_estimate_pct=metric(12.5, '%', 'estimated'),
                                           logical_bandwidth_pct=metric(None, '%')),
                              resources=dict(counters={}, estimates={}), operators=operators,
                              conclusions=[dict(text=f'{selection}/{scope}/事实', evidence='event-id')],
                              coverage=dict(label=f'{selection}/{scope}/coverage'), auxiliary=[],
                              communication={}))
    return dict(schema_version=1,
                metadata=dict(rank_id='rank0', trace_digest='sha256:fixture',
                              phase='decode_path', first_step_id=FIRST, overview_step_ids=[SECOND]),
                hardware=dict(name='DV200 1.8G', source='default_assumption_not_measured_hardware',
                              peak_tflops={'fp16': 1770, 'fp8': 3540, 'fp4': 14160},
                              hbm_bandwidth_bytes_s=18.8e12, hbm_capacity_bytes=282e9,
                              io_bandwidth_bytes_s=1344e9),
                steps=steps, views=views, kernels=[{'raw': 'RAW_TRACE_DO_NOT_EMBED'}],
                audit={}, parameters=[dict(name='parallel_size', value=1, source='config')],
                assets=dict(timeline_html='timeline/timeline.html', trace_json='timeline/timeline_trace.json',
                            kernels_csv='workload_kernels.csv', signatures_csv='workload_signatures.csv'),
                sources={'configuration': 'fixture'}, policies={'single_rank': True})


def payload(html):
    match = re.search(r'<script id="workload-data" type="application/json">(.*?)</script>', html, re.S)
    result = json.loads(match[1])
    if result.get('encoding') == 'gzip-base64':
        result = json.loads(gzip.decompress(base64.b64decode(result['data'])))
    if result.get('encoding') == 'object-pool-chunks-v1':
        result = dict(encoding='object-pool-v1', root=result['root'], objects=[
            row for chunk in result['chunks']
            for row in json.loads(gzip.decompress(base64.b64decode(chunk['data'])))])
    if result.get('encoding') == 'object-pool-v1':
        pool, cache = result['objects'], {}

        def restore(value):
            if not isinstance(value, dict):
                return value
            index = value['r']
            if index not in cache:
                kind, body = pool[index]
                cache[index] = ({k: restore(v) for k, v in body.items()} if kind == 'dict'
                                else [restore(v) for v in body])
            return cache[index]
        result = restore(result['root'])
    return result


def browser_executable():
    candidates = [os.environ.get('WORKLOAD_TEST_BROWSER'),
                  r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
                  r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
                  r'C:\Program Files\Google\Chrome\Application\chrome.exe',
                  shutil.which('chromium'), shutil.which('google-chrome')]
    return next((p for p in candidates if p and Path(p).is_file()), None)


class WorkloadHtmlTests(unittest.TestCase):
    def test_chunked_payload_roundtrip_preserves_all_report_values(self):
        data = fixture()
        with scratch_directory() as directory:
            root = Path(directory)
            plain = render_report(data, root / 'plain.html').read_text(encoding='utf-8')
            with patch('profiling_analyze.workload_html._COMPRESS_ABOVE_BYTES', 1), patch('profiling_analyze.workload_html._POOL_CHUNK_OBJECTS', 2):
                chunked = render_report(data, root / 'chunked.html').read_text(encoding='utf-8')
            self.assertIn('object-pool-chunks-v1', chunked)
            self.assertEqual(payload(chunked), payload(plain))

    def test_overview_batch_evidence_is_separate_from_configuration(self):
        data = fixture()
        data['parameters'] = {'--max-num-seqs': '4', '--speculative-config': {
            'method': 'dspark', 'num_speculative_tokens': 7}}
        with scratch_directory() as directory:
            def rendered_parameters():
                return payload(render_report(data, directory).read_text(encoding='utf-8'))['overview_run_parameters']

            result = rendered_parameters()
            self.assertIsNone(result['batch_size'])
            self.assertEqual(result['batch_limit'], 4)
            self.assertEqual(result['draft_candidates'], 7)
            self.assertEqual(result['draft_steps'], 8)
            data['metadata']['batch_size'] = {'value': 2, 'source': 'request log: fixed batch per rank'}
            self.assertEqual(rendered_parameters()['batch_size'], 2)
            data['metadata']['batch_size'] = {'value': 4, 'source': 'user confirmation', 'status': 'assumed'}
            self.assertEqual(rendered_parameters()['batch_size'], 4)
            self.assertTrue(rendered_parameters()['batch_assumed'])
            del data['metadata']['batch_size']['source']
            self.assertIsNone(rendered_parameters()['batch_size'])
            data['parameters']['--speculative-config']['num_speculative_tokens'] = 0
            self.assertEqual(rendered_parameters()['draft_steps'], 1)
            data['parameters'] = {}
            result = rendered_parameters()
            self.assertIsNone(result['batch_limit'])
            self.assertIsNone(result['draft_steps'])

    def test_render_safe_compact_offline_and_immutable(self):
        data = fixture()
        data['views'][0]['operators'][0]['resource_ratios'] = {
            'cube': metric(25, '%', 'csv_ratio'), 'vector': metric(0, '%', 'csv_ratio'),
            'hbm': metric(60, '%', 'csv_mte_ratio_max'), 'communication': metric(None, '%')}
        original = copy.deepcopy(data)
        with scratch_directory() as directory:
            path = render_report(data, directory)
            self.assertEqual(path.name, 'workload_report.html')
            html = path.read_text(encoding='utf-8')
            embedded = payload(html)
            self.assertEqual(data, original)
            self.assertEqual(embedded['views'][0]['operators'][0]['name'], HOSTILE)
            self.assertEqual(embedded['views'][0]['operators'][0]['resource_ratios'],
                             data['views'][0]['operators'][0]['resource_ratios'])
            self.assertNotIn(HOSTILE, html)
            self.assertNotIn('RAW_TRACE_DO_NOT_EMBED', html)
            self.assertEqual(embedded['steps'][0]['model_start_ns'], str(ORIGIN))
            self.assertEqual(embedded['embedded_evidence']['raw_kernel_count'], 1)
            self.assertNotIn('innerHTML', html)
            self.assertNotRegex(html, r'<(?:script|link)\b[^>]*(?:src|href)=')
            self.assertNotIn('fetch(', html)
            self.assertEqual(html.count('</script>'), 2)
            self.assertIn('duration / span', html)
            self.assertEqual(embedded['hardware'], data['hardware'])
            self.assertNotIn(embedded['metadata']['first_step_id'],
                             embedded['metadata']['overview_step_ids'])
            # The client setting is displayed without labelling captured steps as warmup.
            self.assertNotIn('warmup', html.lower().replace('client_warmup_requests', ''))
            self.assertNotIn('slowstep', html.lower())
            chapters = ['methods', 'overview', 'resources', 'specifications', 'tracing', 'pareto',
                        'heatmap', 'contributions', 'signatures', 'validation', 'configurations']
            positions = [html.index(f'<section id="{chapter}">') for chapter in chapters]
            self.assertEqual(positions, sorted(positions))

    def test_required_arrays_and_canonical_keys_fail_explicitly(self):
        for patch, message in [({'steps': None}, 'steps'), ({'views': {}}, 'views'),
                               ({'schema_version': 3}, 'schema_version'),
                               ({'steps': [{'step_id': 10}]}, 'canonical')]:
            data = fixture()
            data.update(patch)
            with self.subTest(patch=patch), scratch_directory() as directory:
                with self.assertRaisesRegex(ValueError, message):
                    render_report(data, directory)
        data = fixture()
        data['views'][0]['selection'] = 'guessed-first'
        with scratch_directory() as directory, self.assertRaisesRegex(ValueError, 'canonical'):
            render_report(data, directory)
        data = fixture()
        data['views'].append(copy.deepcopy(data['views'][0]))
        with scratch_directory() as directory, self.assertRaisesRegex(ValueError, 'duplicate'):
            render_report(data, directory)

    def test_missing_null_nonfinite_and_empty_arrays_are_not_zero(self):
        data = dict(schema_version=1, metadata=None, hardware=None, steps=[], views=[],
                    audit={'unknown': None, 'invalid': float('nan')}, parameters=None)
        with scratch_directory() as directory:
            path = render_report(data, Path(directory) / 'nested' / 'custom.html')
            result = payload(path.read_text(encoding='utf-8'))
            self.assertIsNone(result['audit']['unknown'])
            self.assertIsNone(result['audit']['invalid'])
            self.assertEqual(result['embedded_evidence']['nonfinite_values_replaced_with_null'],
                             ['audit.invalid'])
            self.assertEqual(path.name, 'custom.html')

    def test_evidence_bounds_are_documented_not_silent(self):
        data = fixture()
        ids = [f'rank0:event:{i}' for i in range(900)]
        data['views'][0]['operators'][0]['signatures'][0]['source_event_ids'] = ids
        data['metadata']['overview_step_ids'] = [f'rank0:execute:{i}' for i in range(300)]
        with scratch_directory() as directory:
            result = payload(render_report(data, directory).read_text(encoding='utf-8'))
            signature = result['views'][0]['operators'][0]['signatures'][0]
            self.assertEqual(len(signature['source_event_ids']), 8)
            truncation = result['embedded_evidence']['truncations'][0]
            self.assertEqual((truncation['total'], truncation['embedded']), (900, 8))
            self.assertEqual(len(result['metadata']['overview_step_ids']), 300)

    def test_interned_evidence_references_stay_references(self):
        data = fixture()
        reference = 'evidence:1234'
        data['views'][0]['metrics']['duration_ns']['evidence'] = [reference]
        data['audit']['evidence_sets'] = {'1234': [f'event:{i}' for i in range(10000)]}
        data['audit']['estimator_sources'] = {'formula-v1': {'source': 'config', 'sha256': 'abc'}}
        with scratch_directory() as directory:
            result = payload(render_report(data, directory).read_text(encoding='utf-8'))
            self.assertEqual(result['views'][0]['metrics']['duration_ns']['evidence'], [reference])
            self.assertEqual(result['audit']['evidence_sets']['set_count'], 1)
            self.assertEqual(len(result['audit']['evidence_sets']['preview']['1234']['preview']), 4)
            self.assertEqual(result['audit']['estimator_sources']['formula-v1']['sha256'], 'abc')
            self.assertNotIn('event:9999', json.dumps(result))

    def test_large_repeated_evidence_stays_small_and_preserves_every_signature(self):
        data = fixture()
        raw_evidence = ['event:' + str(i) + ':' + 'x' * 100 for i in range(1200)]
        signatures = []
        for index in range(140):
            sig = copy.deepcopy(data['views'][0]['operators'][0]['signatures'][0])
            sig['signature_id'] = f'signature:{index}'
            sig['source_event_ids'] = raw_evidence
            sig['unused_raw_payload'] = 'NOT_FOR_RENDERER' * 3000
            sig['estimates']['flops']['evidence'] = raw_evidence
            sig['counters'] = {'aic_mac_time(us)': {'values': [1.25] * 2000, 'sum': 2500,
                               'valid_count': 2000, 'missing_count': 0,
                               'metric': metric(2500, 'native', 'measured', evidence=raw_evidence)}}
            signatures.append(sig)
        data['views'][0]['operators'][0]['signatures'] = signatures
        with scratch_directory() as directory, patch('profiling_analyze.workload_html._COMPRESS_ABOVE_BYTES', 1):
            target = render_report(data, directory)
            result = payload(target.read_text(encoding='utf-8'))
            packed = result['views'][0]['operators'][0]['signatures']
            self.assertEqual(len(packed), 140)
            self.assertEqual(packed[-1]['signature_id'], 'signature:139')
            self.assertEqual(packed[-1]['input_shapes'], [[2, 16]])
            self.assertEqual(packed[0]['counters']['aic_mac_time(us)']['sum'], 2500)
            self.assertEqual(packed[0]['counters']['aic_mac_time(us)']['values']['omitted_sample_count'], 2000)
            self.assertNotIn('unused_raw_payload', packed[0])
            self.assertGreater(result['embedded_evidence']['counter_samples_omitted'], 0)
            self.assertLessEqual(len(result['evidence_catalog']), 2)
            # Bound the compressed evidence independently of the evolving UI template.
            embedded = re.search(r'<script id="workload-data" type="application/json">(.*?)</script>',
                                 target.read_text(encoding='utf-8'), re.S)[1]
            self.assertLess(len(embedded.encode('utf-8')), 15_000)
            self.assertLess(len(json.dumps(result).encode('utf-8')), 800_000)
            self.assertEqual(len(data['views'][0]['operators'][0]['signatures'][0]['source_event_ids']), 1200)

    @unittest.skipUnless(shutil.which('node'), 'Node.js not available for JS syntax validation')
    def test_embedded_javascript_syntax(self):
        with scratch_directory() as directory:
            html = render_report(fixture(), directory).read_text(encoding='utf-8')
            scripts = re.findall(r'<script(?: [^>]*)?>(.*?)</script>', html, re.S)
            script = Path(directory) / 'workload-script.js'
            script.write_text(scripts[-1], encoding='utf-8')
            result = subprocess.run([shutil.which('node'), '--check', str(script)],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class WorkloadHtmlBrowserTests(unittest.TestCase):
    def test_variant_hotspots_keep_shapes_and_drilldown_in_browser(self):
        from tests import test_workload_data as workload
        events,model,kernels,add=workload.fixture()
        add('MatMul',0,5)
        add('MatMul',100,10,step=1)
        add('MatMul',115,20,step=1)
        kernels[-1]['Input Shapes']='8,4;4,8'
        data=workload.WorkloadDataTests().build(events,model,kernels)
        with scratch_directory() as directory,self.playwright_factory() as p:
            path=render_report(data,directory)
            browser=p.chromium.launch_persistent_context(str(Path(directory)/'browser-profile'),
                executable_path=self.executable,headless=True,args=['--disable-background-networking','--no-first-run'])
            try:
                page=browser.new_page();errors=[]
                page.on('pageerror',lambda error:errors.append(str(error)))
                page.goto(path.as_uri())
                page.wait_for_selector('#pareto-chart svg')
                bars=page.locator('#pareto-chart [data-variant-id]')
                self.assertEqual(bars.count(),2)
                self.assertEqual(len(set(bars.evaluate_all('(rows)=>rows.map(r=>r.dataset.variantId)'))),2)
                self.assertIn('8,4;4,8',page.locator('#pareto-table').inner_text())
                self.assertIn('2,4;4,8',page.locator('#pareto-table').inner_text())
                page.locator('#pareto-table .operator-button').first.click()
                self.assertIn('MatMul',page.locator('#operator-heading').inner_text())
                self.assertFalse(errors)
            finally:browser.close()

    @classmethod
    def setUpClass(cls):
        cls.executable = browser_executable()
        if not cls.executable:
            raise unittest.SkipTest('No existing supported browser; no download performed')
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise unittest.SkipTest('Playwright not installed; no dependency installation performed')
        cls.playwright_factory = staticmethod(sync_playwright)

    def test_real_offline_browser_filters_drilldown_links_and_safe_labels(self):
        with scratch_directory() as directory, self.playwright_factory() as p:
            with patch('profiling_analyze.workload_html._COMPRESS_ABOVE_BYTES', 1):
                path = render_report(fixture(), directory)
            self.assertIn('gzip-base64', path.read_text(encoding='utf-8'))
            browser = p.chromium.launch_persistent_context(
                str(Path(directory) / 'browser-profile'), executable_path=self.executable,
                headless=True, downloads_path=str(Path(directory) / 'downloads'),
                args=['--disable-background-networking', '--no-first-run'])
            try:
                page = browser.new_page()
                errors, external_requests = [], []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.on('request', lambda request: external_requests.append(request.url)
                        if request.url.startswith(('http:', 'https:')) else None)
                page.goto(path.as_uri())
                page.wait_for_selector('#pareto-chart svg')
                self.assertEqual(page.locator('#tracing-step-select').input_value(), 'overview')
                self.assertEqual(page.locator('#scope-select').input_value(), 'model')
                self.assertEqual(page.locator('#overview-statistics [data-metric=duration_ns]').get_attribute('data-total-ns'), '2000000')
                self.assertEqual(page.locator('#trace-preview [data-step]').count(), 1)
                self.assertEqual(page.locator('#trace-preview [data-step]').get_attribute('data-step'), SECOND)
                self.assertIn(str(ORIGIN + 3_000_000), page.locator('#trace-table').inner_text())
                self.assertIn('本轮开始-前一轮结束 1 ms', page.locator('#trace-preview').inner_text())
                self.assertEqual(page.locator('#pareto-chart [data-cumulative-final]').get_attribute('data-cumulative-final'), '100')
                self.assertIn(HOSTILE, page.locator('#operator-heading').inner_text())
                self.assertEqual(page.locator('img').count(), 0)
                self.assertIsNone(page.evaluate('window.injected'))
                self.assertNotIn('NaN', page.locator('body').inner_text())
                page.locator('#heatmap-table .operator-button').nth(1).click()
                self.assertIn('overview/model/Add', page.locator('#operator-heading').inner_text())
                self.assertIn('overview/model/signature-1', page.locator('#signature-table').inner_text())
                page.locator('#metric-tabs [data-metric="hbm"]').click()
                self.assertIn('HBM', page.locator('#contribution-note').inner_text())
                self.assertIn('2/2', page.locator('#contribution-note').inner_text())
                self.assertIn('不对各算子 ratio 求和', page.locator('#contribution-note').inner_text())
                page.locator('#metric-tabs [data-metric="communication"]').click()
                self.assertIn('通信算子耗时占比合计 10%', page.locator('#contribution-note').inner_text())
                self.assertEqual(page.locator('#contribution-chart [data-op]').count(), 2)
                self.assertIn('-', page.locator('#contribution-chart').inner_text())
                page.locator('#metric-tabs [data-metric="vector"]').click()
                self.assertEqual(page.locator('#contribution-chart [data-op]').count(), 0)
                self.assertIn('当前指标值均为 0', page.locator('#contribution-chart').inner_text())
                self.assertIn('已隐藏 2 个零值', page.locator('#contribution-note').inner_text())
                page.locator('#tracing .section-filter button').click()
                self.assertEqual(page.locator('#tracing-step-select').input_value(), FIRST)
                self.assertEqual(page.locator('#overview-step-select').input_value(), 'overview')
                self.assertEqual(page.locator('#overview-statistics [data-metric=duration_ns]').get_attribute('data-total-ns'), '2000000')
                page.select_option('#scope-select', 'draft')
                self.assertEqual(page.locator('#overview-statistics [data-metric=duration_ns]').get_attribute('data-total-ns'), '2200000')
                for element in ('#observations', '#operator-heading', '#signature-table',
                                '#contribution-note', '#coverage'):
                    self.assertIn('draft', page.locator(element).inner_text(), element)
                self.assertIn(FIRST, page.locator('#observations').inner_text())
                href = page.get_by_role('link', name='打开完整离线时间线').get_attribute('href')
                self.assertIn('step=rank0%3Aexecute%3A000', href)
                self.assertIn('scope=draft', href)
                self.assertEqual(page.locator('#metric-tabs [aria-pressed="true"]').get_attribute('data-metric'), 'bytes')
                self.assertEqual(page.locator('#trace-preview [data-step]').count(), 1)
                self.assertEqual(page.locator('#trace-preview [data-step]').get_attribute('data-step'), FIRST)
                with page.expect_download() as download_info:
                    page.get_by_role('button', name='下载当前紧凑视图 JSON').click()
                downloaded = Path(directory) / 'downloaded-view.json'
                download_info.value.save_as(downloaded)
                view = json.loads(downloaded.read_text(encoding='utf-8'))
                self.assertEqual((view['selection'], view['scope']), (FIRST, 'draft'))
                self.assertEqual(view['steps'][0]['draft_start_ns'], str(ORIGIN + 1_400_000))
                page.select_option('#tracing-step-select', SECOND)
                self.assertEqual(page.locator('#overview-statistics [data-metric=duration_ns]').get_attribute('data-total-ns'), '2200000')
                self.assertEqual(page.locator('#signatures-step-select').input_value(), 'overview')
                page.reload()
                self.assertEqual(page.locator('#tracing-step-select').input_value(), SECOND)
                self.assertEqual(page.locator('#scope-select').input_value(), 'draft')
                self.assertEqual(errors, [])
                self.assertEqual(external_requests, [])
            finally:
                browser.close()

    def test_overview_uses_sum_denominator_and_counter_values_stay_raw(self):
        data = fixture()
        third = copy.deepcopy(data['steps'][1])
        third['step_id'] = 'rank0:execute:002'
        for key in list(third):
            if key.endswith(('_start_ns', '_end_ns')):
                third[key] += 3_000_000
        data['steps'].append(third)
        data['metadata']['overview_step_ids'].append(third['step_id'])
        for view in data['views']:
            if view['selection'] == 'overview':
                view['step_ids'].append(third['step_id'])
                view['denominator_ns'] *= 2
                for op in view['operators']:
                    op['duration_ns'] *= 2
                view['resources']['counters'] = {
                    'aic_total_time': {'sum': 1200, 'valid_count': 2, 'missing_count': 3,
                                       'values': [600, 600], 'counter_time_semantics': 'unverified',
                                       'metric': metric(None, 'native', 'measured')}}
        with scratch_directory() as directory, self.playwright_factory() as p:
            path = render_report(data, directory)
            browser = p.chromium.launch_persistent_context(
                str(Path(directory) / 'browser-profile'), executable_path=self.executable, headless=True,
                args=['--disable-background-networking', '--no-first-run'])
            try:
                page = browser.new_page()
                page.goto(path.as_uri())
                page.wait_for_selector('#counter-summary table', state='attached')
                self.assertIn('轮均值', page.locator('#current-metrics').inner_text())
                self.assertIn('duration / span', page.locator('#formulas').inner_text())
                self.assertIn('1200', page.locator('#counter-summary').inner_text())
                self.assertIn('2 / 3', page.locator('#counter-summary').inner_text())
                self.assertIn('unverified', page.locator('#counter-summary').inner_text())
                self.assertIn('暂不换算为 time/span 利用率', page.locator('#counter-summary').inner_text())
                self.assertEqual(page.locator('#trace-preview [data-step]').count(), 2)
            finally:
                browser.close()

    def test_builder_schema_gaps_and_invalid_clock_ratios(self):
        from tests.test_workload_data import fixture as data_fixture, WorkloadDataTests
        events, model, kernels, add = data_fixture((0, 100, 200))
        add('First', 10, 5, step=0)
        add('MainValid', 110, 10, step=1)
        add('DraftValid', 140, 10, step=1, scope='draft')
        add('MainMixed', 210, 10, step=2, pid=9)
        add('DraftMixed', 230, 10, step=2, scope='draft', pid=10)
        data = WorkloadDataTests().build(events, model, kernels)
        overview = next(v for v in data['views'] if v['selection'] == 'overview' and v['scope'] == 'model')
        self.assertTrue(all(op['span_ratio_pct'] is None for op in overview['operators']))
        with scratch_directory() as directory, self.playwright_factory() as p:
            with patch('profiling_analyze.workload_html._COMPRESS_ABOVE_BYTES', 1):
                path = render_report(data, directory)
            browser = p.chromium.launch_persistent_context(
                str(Path(directory) / 'browser-profile'), executable_path=self.executable, headless=True,
                args=['--disable-background-networking', '--no-first-run'])
            try:
                page = browser.new_page()
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(path.as_uri())
                page.wait_for_selector('#pareto-chart svg')
                metrics = page.locator('#current-metrics').inner_text()
                self.assertIn('main→draft 间隔', metrics)
                self.assertIn('main 内部间隙', metrics)
                self.assertIn('draft 内部间隙', metrics)
                self.assertIn('有效 step：1 / 2', metrics)
                self.assertIn('duration/span 未提供', page.locator('#operator-heading').inner_text())
                rows = page.locator('#trace-table tbody tr')
                self.assertEqual(rows.nth(0).locator('td').nth(6).inner_text(), '0.02 ms')
                self.assertEqual(rows.nth(1).locator('td').nth(6).inner_text(), '未测量')
                page.select_option('#tracing-step-select', 'rank7:execute:001')
                self.assertEqual(page.locator('#trace-table tbody tr').count(), 1)
                page.select_option('#signatures-step-select', 'rank7:execute:001')
                self.assertIn('duration/span 50%', page.locator('#operator-heading').inner_text())
                self.assertIn('Valid', page.locator('#operator-heading').inner_text())
                self.assertEqual(errors, [])
            finally:
                browser.close()

    def test_browser_missing_fields_unknown_metrics_and_unsafe_assets(self):
        data = dict(schema_version=1, metadata=None, steps=[{'step_id': FIRST}],
                    views=[dict(selection='overview', scope='model', step_ids=[],
                                operators=None, metrics=None, resources=None, communication=None,
                                conclusions=None, coverage=None)],
                    hardware=None, assets={'timeline_html': '  javascript:alert(1)',
                                           'trace_json': '//example.test/trace.json'}, parameters=None)
        with scratch_directory() as directory, self.playwright_factory() as p:
            path = render_report(data, directory)
            browser = p.chromium.launch_persistent_context(
                str(Path(directory) / 'browser-profile'), executable_path=self.executable, headless=True,
                args=['--disable-background-networking', '--no-first-run'])
            try:
                page = browser.new_page()
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(path.as_uri())
                page.wait_for_selector('#overview-statistics tbody tr')
                self.assertEqual(page.locator('#overview-statistics tbody tr').count(), 7)
                self.assertNotIn('data-total-ns', page.locator('#overview-statistics').inner_html())
                self.assertEqual(page.locator('#trace-links a').count(), 0)
                self.assertNotIn('NaN', page.locator('body').inner_text())
                self.assertNotIn('undefined', page.locator('body').inner_text())
                page.locator('#tracing .section-filter button').click()
                page.select_option('#scope-select', 'draft')
                self.assertIn('当前范围无对应数据', page.locator('#tracing-filter-status').inner_text())
                self.assertEqual(page.locator('#overview-statistics tbody tr').count(), 7)
                self.assertNotIn('data-total-ns', page.locator('#overview-statistics').inner_html())
                self.assertEqual(errors, [])
            finally:
                browser.close()


if __name__ == '__main__':
    unittest.main()
