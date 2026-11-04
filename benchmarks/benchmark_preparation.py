"""Compare independent report preparation with the shared rank pipeline.

Run from the repository root with PYTHONPATH=. . The supplied attribution is
validated against the full trace on each path. This measures report preparation,
not association construction, HTML/export time, or multi-process speedup.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

from profiling_analyze.analysis_context import AnalysisContext
from profiling_analyze.rank_resources import build_resource_report
from profiling_analyze.rank_timing import build_timing_report
from profiling_analyze.resource_estimates import load_hardware
from profiling_analyze.trace_index import TraceIndex, cache_path


def fingerprint(value):
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    for fragment in encoder.iterencode(value):
        digest.update(fragment.encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--associations', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--hardware-config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Exclusive creation prevents replacing a prior benchmark or source file.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as result_file:
        model = json.loads(args.associations.read_text(encoding='utf-8'))
        hardware = load_hardware(args.hardware_config)
        result = dict(scope='timing and resource preparation only; same optimized builders, independent vs shared context',
                      measurements=[], profile=str(args.profile.resolve()))
        source = args.profile/'trace_view.json'
        with TraceIndex(source, cache_path(source, args.cache_dir)) as events:
            result['events'] = len(events)
            result['index_reused'] = events.reused
            for shared in (False, True):
                started = time.perf_counter()
                context = AnalysisContext(events, model) if shared else None
                timing = build_timing_report(events, model, _context=context, include_drilldown=not shared)
                resource = build_resource_report(events, model, args.profile/'kernel_details.csv', hardware, _context=context)
                timing['drilldown'] = resource['drilldown']
                elapsed = time.perf_counter()-started
                print(json.dumps(dict(shared=shared, seconds=round(elapsed, 3))), flush=True)
                result['measurements'].append(dict(shared=shared, seconds=elapsed,
                    timing_digest=fingerprint(timing), resource_digest=fingerprint(resource)))
                del context, timing, resource
                gc.collect()
        first, second = result['measurements']
        result['equal'] = all(first[key] == second[key] for key in ('timing_digest', 'resource_digest'))
        result['speedup'] = first['seconds']/second['seconds']
        json.dump(result, result_file, indent=2)
        if not result['equal']:
            raise ValueError('Prepared reports differ')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
