import contextlib
import hashlib
import io
import json
from pathlib import Path
import unittest
import zipfile
from unittest.mock import patch

from profiling_analyze.__main__ import main
from profiling_analyze.report_export import export_reports
from tests.support import scratch_directory


def fixture(root, name='report', batch=4):
    report = root / name
    (report/'assets/fonts').mkdir(parents=True)
    (report/'data').mkdir()
    (report/'ranks/0').mkdir(parents=True)
    (report/'workload_report.html').write_text(
        f'<html><title>模型 · BS{batch}（每 DP）</title><link href="assets/style.css" rel="stylesheet">'
        '<script src="data/overview.js"></script><script src="assets/report.js"></script>'
        '<a href="notes.json">核验</a><a href="https://example.org/docs">参考资料</a></html>',encoding='utf-8')
    (report/'assets/style.css').write_text('@font-face{src:url("fonts/font.woff2")}')
    (report/'assets/fonts/font.woff2').write_bytes(b'font data')
    (report/'assets/report.js').write_text('var rankFile="data/rank-0.js";')
    (report/'data/overview.js').write_text('window.REPORT_DATA='+json.dumps(dict(ranks=[dict(rank_id='0')],source_report='.'))+';')
    (report/'data/rank-0.js').write_text('window.registerReportRank("0",{"value":42});')
    (report/'notes.json').write_text('{"kept": true}')
    (report/'report_validation.json').write_text('{"checks_pass": true}')
    (report/'pmu_methodology.json').write_text('{"schema_version":"pipeline-pmu/2"}')
    (report/'report_data.json').write_text('{"large_raw_snapshot": true}')
    (report/'ranks/0/events.csv').write_text('id,time\n0,123\n')
    return report


class ReportExportTests(unittest.TestCase):
    def test_archive_aligned_names_are_preserved_without_profiling_token(self):
        with scratch_directory() as folder:
            root=Path(folder);report=fixture(root)
            stem='10t_e224_dp16_ep16_bs4_s7_api1_decode_1101'
            named=report/(stem+'.html')
            named.write_text((report/'workload_report.html').read_text(encoding='utf-8'),encoding='utf-8')
            (report/'report_presentation.json').write_text(json.dumps(dict(filename=named.name)))
            with contextlib.redirect_stdout(io.StringIO()):
                result=export_reports([report],root/(stem+'.zip'))
            self.assertEqual(result['reports'][0]['entry'],named.name)
            with zipfile.ZipFile(root/(stem+'.zip')) as archive:
                self.assertIn(named.name,archive.namelist())
                self.assertNotIn('profiling_report.html',archive.namelist())

    def test_each_report_has_its_own_zip_and_opens_directly(self):
        with scratch_directory() as folder:
            root=Path(folder);a=fixture(root,'one/report',4);b=fixture(root,'two/report',8)
            before={p:p.read_bytes() for r in (a,b) for p in r.rglob('*') if p.is_file()}
            for i,source in enumerate((a,b),1):
                output=root/f'profiling_case{i}.zip'
                with contextlib.redirect_stdout(io.StringIO()):result=export_reports([source],output)
                self.assertEqual(result['report_count'],1)
                self.assertTrue(result['crc_verified'] and result['archived_hashes_verified'])
                with zipfile.ZipFile(output) as z:
                    names=set(z.namelist())
                    prefix=''
                    manifest=json.loads(z.read(prefix+'package_manifest.json'))
                    self.assertIn(prefix+'profiling_report.html',names)
                    self.assertFalse(any('报告入口.html' in name or '/report_01/' in name for name in names))
                    self.assertFalse(any(name.startswith(output.stem+'/') for name in names))
                    self.assertIn('直接打开 profiling_report.html',z.read(prefix+'打开说明.txt').decode('utf-8-sig'))
                    self.assertIn(prefix+'assets/fonts/font.woff2',names)
                    self.assertIn(prefix+'data/rank-0.js',names)
                    self.assertIn(prefix+'pmu_methodology.json',names)
                    self.assertEqual(z.read(prefix+'notes.json'),(source/'notes.json').read_bytes())
                    self.assertNotIn(prefix+'report_data.json',names)
                    self.assertNotIn(prefix+'ranks/0/events.csv',names)
                    for item in manifest['files']:
                        self.assertEqual(hashlib.sha256(z.read(item['path'])).hexdigest(),item['sha256'])
            self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_full_mode_includes_original_snapshots_and_csv(self):
        with scratch_directory() as folder:
            root=Path(folder);report=fixture(root)
            with contextlib.redirect_stdout(io.StringIO()):export_reports([report],root/'profiling_full.zip',mode='full')
            with zipfile.ZipFile(root/'profiling_full.zip') as z:
                self.assertEqual(z.read('ranks/0/events.csv'),(report/'ranks/0/events.csv').read_bytes())
                self.assertIn('report_data.json',z.namelist())

    def test_missing_dynamic_rank_or_linked_file_prevents_publication(self):
        with scratch_directory() as folder:
            root=Path(folder)
            for i,missing in enumerate(('data/rank-0.js','notes.json')):
                report=fixture(root,'report'+str(i));(report/missing).unlink()
                out=root/f'profiling_missing{i}.zip'
                with self.assertRaises(ValueError):export_reports([report],out)
                self.assertFalse(out.exists())

    def test_external_file_and_remote_runtime_dependencies_are_rejected(self):
        with scratch_directory() as folder:
            root=Path(folder);report=fixture(root);(root/'outside.txt').write_text('outside input')
            for reference in ('../outside.txt','%2e%2e/outside.txt','https://example.org/runtime.js'):
                page=report/'workload_report.html'
                page.write_text('<script src="'+reference+'"></script>')
                with self.assertRaises(ValueError):export_reports([report],root/'profiling_invalid.zip')
                self.assertFalse((root/'profiling_invalid.zip').exists())

    def test_existing_zip_is_not_overwritten_and_cli_returns_error(self):
        with scratch_directory() as folder:
            root=Path(folder);report=fixture(root);out=root/'profiling_existing.zip';out.write_bytes(b'keep me')
            with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    main(['export','--input',str(report),'--output',str(out)])
            self.assertEqual(caught.exception.code,2)
            self.assertEqual(out.read_bytes(),b'keep me')
            with self.assertRaisesRegex(ValueError,'outside'):
                export_reports([report],report/'profiling_nested.zip')

    def test_cli_uses_named_report_and_keeps_large_linked_dependency(self):
        with scratch_directory() as folder:
            root=Path(folder);report=fixture(root)
            named=report/'Model_decode_BS4_Ascend-950DT_profiling_20261101_183117.html'
            named.write_text((report/'workload_report.html').read_text(encoding='utf-8')+'<a href="report_data.json">完整指标</a>',encoding='utf-8')
            (report/'report_presentation.json').write_text(json.dumps(dict(filename=named.name)))
            out=root/named.with_suffix('.zip').name
            with contextlib.redirect_stdout(io.StringIO()):
                code=main(['export','--input',str(report),'--output',str(out)])
            self.assertEqual(code,0)
            with zipfile.ZipFile(out) as z:
                self.assertIn(named.name,z.namelist())
                self.assertIn('report_data.json',z.namelist())

    def test_multiple_inputs_cannot_be_accidentally_combined(self):
        with scratch_directory() as folder:
            root=Path(folder);a=fixture(root,'a');b=fixture(root,'b')
            out=root/'profiling_combined.zip'
            with self.assertRaisesRegex(ValueError,'one report per ZIP'):
                export_reports([a,b],out)
            self.assertFalse(out.exists())

    def test_changed_input_during_export_does_not_publish_a_zip(self):
        with scratch_directory() as folder:
            root=Path(folder);report=fixture(root);out=root/'profiling_changed.zip'
            original=zipfile.ZipFile.writestr
            def concurrent_write(archive,name,data,*args,**kwargs):
                result=original(archive,name,data,*args,**kwargs)
                if str(name).endswith('package_manifest.json'):
                    (report/'notes.json').write_text('{"changed_after_read": true}')
                return result
            with patch.object(zipfile.ZipFile,'writestr',concurrent_write),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError,'source changed'):
                    export_reports([report],out)
            self.assertFalse(out.exists())
            self.assertFalse(list(root.glob('*.partial')))


if __name__=='__main__':unittest.main()
