"""Run with python -m profiling_analyze from the repository root."""
import argparse
import json
import sqlite3
from pathlib import Path
from . import communication, stages
from .io import load_trace
from .attribution import build_associations, export_associations, load_associations
from .trace_index import TraceIndex, cache_path


def _fresh_output(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output in source.parents or source in output.parents:
        raise ValueError('Input and output directories must be separate, not nested')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Output must be absent or empty; use a fresh directory')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyze the supported Ascend export locally (timestamps/durations: us).")
    commands = parser.add_subparsers(dest="command", required=True)
    extrapolate = commands.add_parser('ep-extrapolate', help='Parse native kernel CSV cases with the archived engine and build the interactive extrapolation report')
    extrapolate.add_argument('--cases', type=Path, required=True, help='Archived parser schema_version=2 cases JSON')
    extrapolate.add_argument('--engine-root', type=Path, required=True, help='Local ascend-ep-extrapolator checkout')
    extrapolate.add_argument('--output', type=Path, required=True, help='New separate output tree')
    extrapolate.add_argument('--workers', type=int, default=1)
    extrapolate.add_argument('--parallel', choices=('case','rank'), default='case')
    extrapolate.add_argument('--comm-reference', type=Path)
    extrapolate.add_argument('--title')
    ep_report = commands.add_parser('ep-report', help='Render an existing native model_architecture_report.json without parsing profiling again')
    ep_report.add_argument('--input', type=Path, required=True)
    ep_report.add_argument('--output', type=Path, required=True)
    ep_report.add_argument('--title')
    inv = commands.add_parser('inventory', help='Lightweight discovery; does not validate complete traces')
    inv.add_argument('--profile','--root',dest='profile',type=Path,required=True)
    inv.add_argument('--output',type=Path,help='New output directory; omit to print JSON')
    inv.add_argument('--max-dirs',type=int,default=4096)
    sources = commands.add_parser('sources', help='Read existing frontend traces, profiler databases and raw-source availability')
    sources.add_argument('--profile', type=Path, required=True, help='A profiling export or case directory')
    sources.add_argument('--output', type=Path, required=True, help='Separate, new output directory')
    export = commands.add_parser('export', help='Package one offline report into its own verified sharing ZIP')
    export.add_argument('--input', type=Path, action='append', required=True, help='One report directory or HTML per ZIP; export other reports separately')
    export.add_argument('--output', type=Path, required=True, help='Fresh ZIP outside the report; match its model/phase/BS/hardware/profiling-time name')
    export.add_argument('--mode', choices=('share', 'full'), default='share', help='share: page dependencies and linked attachments; full: entire report directories')
    mfu = commands.add_parser('estimate-mfu', help='Add analytical matrix MFU estimates to an existing device report')
    mfu.add_argument('--input', type=Path, required=True, help='Existing device report; update derived page data in place')
    mfu.add_argument('--runtime-root', type=Path, help='Confirmed runtime source root for optional reviewed MoE scenarios')
    mfu.add_argument('--runtime-script', type=Path, help='Actual script, read only, for force-EPLB confirmation')
    device_report = commands.add_parser('device-report', help='Model-constrained device cycles without requiring Host Python Steps')
    device_report.add_argument('--manifest', type=Path, required=True, help='Explicit adapter, conditions, source root and rank exports')
    device_report.add_argument('--output', type=Path, required=True, help='Separate new output directory')
    device_report.add_argument('--analysis-scope', choices=('npu', 'host_npu'), default='npu', help='Default npu omits Host cards; host_npu also displays available Host evidence')
    device_template = commands.add_parser('device-template', help='Apply the approved report layout to an audited device report')
    device_template.add_argument('--input', type=Path, required=True, help='Existing device report directory or report_data.json')
    device_template.add_argument('--output', type=Path, required=True, help='Separate new output directory')
    device_template.add_argument('--analysis-scope', choices=('npu', 'host_npu'), default='npu', help='Default npu omits Host cards; host_npu also displays available Host evidence')
    summary = commands.add_parser('summary', help='Project a compact summary from existing report_data.json')
    summary.add_argument('--input',type=Path,required=True)
    summary.add_argument('--output',type=Path,help='New output directory; omit to print JSON')
    summary.add_argument('--top',type=int,default=10)
    diagnostic = commands.add_parser('diagnose', help='Evidence-backed candidates from an existing report')
    diagnostic.add_argument('--input',type=Path,required=True)
    diagnostic.add_argument('--output',type=Path)
    diagnostic.add_argument('--gap-ratio',type=float,default=0.25)
    diagnostic.add_argument('--rank-ratio',type=float,default=1.5)
    diagnostic.add_argument('--min-calls',type=int,default=3)
    diagnostic.add_argument('--limit',type=int,default=20)
    index = commands.add_parser('index', help='Build a complete, reusable disk-backed trace index')
    index.add_argument('--profile',type=Path,required=True)
    index.add_argument('--output',type=Path,required=True)
    multi = commands.add_parser('multi-rank', help='Analyze raw rank traces, align steps, select a common cohort and report timing')
    multi.add_argument('--manifest', type=Path, required=True, help='JSON rank inputs and alignment/clock field contracts')
    multi.add_argument('--output', type=Path, required=True, help='Separate output directory; empty unless --resume')
    multi.add_argument('--cache-dir',type=Path,help='Reusable trace cache outside raw inputs and output')
    multi.add_argument('--workers', type=int, help='Rank worker processes; default manifest workers or 2; use 1 for serial')
    multi.add_argument('--resume', action='store_true', help='Revalidate complete saved rank snapshots and resume only aggregation/export in the same output')
    for option in ('timeline', 'association-details', 'detail-csv'):
        multi.add_argument('--no-'+option, dest='export_'+option.replace('-', '_'), action='store_false', default=None,
                           help='Skip reference-report '+option+' exports')
    for name in ("steps", "timeline", "stages", "copies", "communication", "report"):
        command = commands.add_parser(name)
        command.add_argument("--profile", type=Path, required=True, help="ASCEND_PROFILER_OUTPUT directory")
        command.add_argument("--output", type=Path, required=True, help="Separate, empty output directory")
        command.add_argument("--rank-id", default="local", help="Rank-local namespace; does not align ranks")
        command.add_argument("--associations", type=Path, help="Existing step_attribution.json; validated against the full trace")
        command.add_argument('--trace-index',type=Path,help='Explicit reusable SQLite trace index')
        command.add_argument('--cache-dir',type=Path,help='Trace cache directory; default output-parent/.profiling-cache')
        if name in ("steps", "report"):
            command.add_argument("--runtime-root", type=Path, help="User-confirmed runtime source/config tree; opt-in source contract verification")
            command.add_argument("--runtime-script", type=Path, help="Actual run script (read only, never executed)")
            command.add_argument("--runtime-config", type=Path, help="Model config under runtime root")
        if name == "timeline":
            command.add_argument("--step", action="append", dest="step_ids", help="Canonical CPU step ID to display; repeat for multiple steps, default all")
        if name in ("communication", "report"):
            command.add_argument("--communication-config", type=Path, help="Validated communication rule JSON; defaults to ascend_default")
        if name == "report":
            for option in ('timeline', 'association-details', 'detail-csv'):
                command.add_argument('--no-'+option, dest='export_'+option.replace('-', '_'), action='store_false',
                                     help='Skip '+option+' exports (report JSON retains audit data)')
            command.add_argument("--test-conditions", type=Path, help="User-provided benchmark conditions JSON, including dummy load and static model configuration")
            command.add_argument("--model-config", type=Path, help="Independent target model JSON; displayed as configuration, not runtime attribution evidence")
            command.add_argument("--batch-size", type=int, help="User-confirmed per-rank batch size assumption, not a measurement")
            command.add_argument("--hardware-config", type=Path, help="Explicit hardware specification JSON; default DV200 1.8G is an estimate assumption")
            command.add_argument("--template", choices=("workload",), default="workload")
        if name == "stages":
            command.add_argument("--config", type=Path, required=True)
            command.add_argument("--main-stream")
    top = commands.add_parser("top", help="Export rankings from existing stage CSVs")
    top.add_argument("--input", type=Path, required=True)
    top.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    events = None
    try:
        if args.command == 'ep-extrapolate':
            from .extrapolation_report import run_cases
            result = run_cases(args.cases,args.engine_root,args.output,args.workers,args.parallel,args.comm_reference,args.title)
            print(json.dumps(result,ensure_ascii=True))
            return 0
        if args.command == 'ep-report':
            from .extrapolation_report import render_report
            result = render_report(args.input,args.output,args.title)
            print(json.dumps(result,ensure_ascii=True))
            return 0
        if args.command == 'estimate-mfu':
            from .mfu_estimates import augment_report
            result = augment_report(args.input, args.runtime_root, args.runtime_script)
            print(json.dumps(dict(ranks=len(result['ranks']),overall=result['overall']),ensure_ascii=True))
            return 0
        if args.command == 'export':
            from .report_export import export_reports
            result = export_reports(args.input, args.output, mode=args.mode)
            print(json.dumps(result, ensure_ascii=True))
            return 0
        if args.command == 'device-template':
            from .device_template_report import analyze
            analyze(args.input, args.output, analysis_scope=args.analysis_scope)
            print(str(args.output/'workload_report.html'))
            return 0
        if args.command == 'device-report':
            from .device_report import analyze
            result = analyze(args.manifest, args.output, analysis_scope=args.analysis_scope)
            print(f'Device report complete: {len(result["ranks"])} ranks; '+str(args.output/'workload_report.html'))
            return 0
        if args.command == 'sources':
            from .capture_sources import analyze
            output = _fresh_output(args.profile, args.output)
            analyze(args.profile, output)
            print(str(output/'capture_sources.html'))
            return 0
        if args.command in ('inventory','summary','index','diagnose'):
            source = (args.input if args.command in ('summary','diagnose') else args.profile).resolve()
            source_dir = source.parent if source.is_file() else source
            output = _fresh_output(source_dir,args.output) if args.output else None
            if args.command=='inventory':
                from .inventory import inventory
                result=inventory(source,max_dirs=args.max_dirs)
                filename='inventory.json'
            elif args.command in ('summary','diagnose'):
                from .summary import compact_summary, read_report
                path=source/'report_data.json' if source.is_dir() else source
                if args.command=='summary':
                    result=compact_summary(read_report(path),top=args.top)
                    result['references']['report']=str(path)
                    result['references']['html']=str(path.parent/'workload_report.html')
                    filename='summary.json'
                else:
                    from .diagnostics import diagnose
                    result=diagnose(read_report(path),gap_ratio=args.gap_ratio,rank_ratio=args.rank_ratio,
                                    min_calls=args.min_calls,limit=args.limit)
                    result['source_report']=str(path)
                    filename='candidates.json'
            else:
                with TraceIndex(source/'trace_view.json',output/'trace.sqlite3') as trace:
                    result=dict(trace.metadata,index_path=str(trace.path),reused=trace.reused)
                filename='index.json'
            if output:
                output.mkdir(parents=True,exist_ok=True)
                (output/filename).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
                print(str(output/filename))
            else:
                print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
            return 0
        if args.command == 'multi-rank':
            from .multi_rank import analyze
            result = analyze(args.manifest, args.output,cache_dir=args.cache_dir, workers=args.workers,
                             resume=args.resume,
                             export_timeline=args.export_timeline, export_association_details=args.export_association_details,
                             export_detail_csv=args.export_detail_csv)
            print(f"Multi-rank analysis complete: {result['rank_count']} ranks, {result['selected_step_count']} selected steps")
            return 0
        if args.command == "report" and args.batch_size is not None and args.batch_size <= 0:
            raise ValueError("--batch-size must be a positive integer")
        source = (args.input if args.command == "top" else args.profile).resolve()
        output = args.output.resolve()
        if not source.is_dir():
            raise ValueError(f"Input directory not found: {source}")
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("Input and output directories must be separate, not nested")
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("Output must be absent or empty; use a fresh directory")
        required = ("stage_operators.csv", "stages.csv") if args.command == "top" else ("trace_view.json",)
        if args.command in ("stages", "copies", "report"):
            required += ("kernel_details.csv",)
        for name in required:
            if not (source / name).is_file():
                raise ValueError(f"Missing input: {source / name}")
        if args.command == "stages" and not args.config.is_file():
            raise ValueError(f"Missing config: {args.config}")
        if args.command == "stages" and (args.config.resolve() == output or output in args.config.resolve().parents):
            raise ValueError("Config must be outside output directory")
        if args.command in ("steps", "report"):
            runtime_inputs = (args.runtime_root, args.runtime_script, args.runtime_config)
            if any(runtime_inputs) and not all(runtime_inputs):
                raise ValueError("--runtime-root, --runtime-script and --runtime-config must be provided together")
            if all(runtime_inputs):
                root = args.runtime_root.resolve()
                if output == root or root in output.parents or output in root.parents:
                    raise ValueError("Runtime inputs and output directories must be separate, not nested")
                for path in (args.runtime_script, args.runtime_config):
                    if not path.is_file() or root not in path.resolve().parents:
                        raise ValueError("Runtime script/config must exist inside runtime root")
        report_hardware = report_rules = None
        if args.command == "report":
            from .resource_estimates import load_hardware
            from .test_conditions import load_test_conditions
            for path in (args.hardware_config, args.communication_config, args.test_conditions, args.model_config):
                if path is not None and (path.resolve() == output or output in path.resolve().parents):
                    raise ValueError("Report configuration must be outside output directory")
            report_hardware = load_hardware(args.hardware_config)
            report_rules = communication.load_config(args.communication_config)
            report_conditions = load_test_conditions(args.test_conditions, args.model_config)
        if args.command != "top":
            if args.associations and (args.associations.resolve() == output or output in args.associations.resolve().parents):
                raise ValueError("Association input must be outside output directory")
            if args.trace_index and args.cache_dir:
                raise ValueError('Use either --trace-index or --cache-dir')
            index_path = (args.trace_index.resolve() if args.trace_index else
                          cache_path(source/'trace_view.json',args.cache_dir or output.parent/'.profiling-cache').resolve())
            if index_path == output or output in index_path.parents or index_path in output.parents:
                raise ValueError('Trace cache must be separate from analysis output')
            events = TraceIndex(source/'trace_view.json',index_path)
            model = load_associations(args.associations, events) if args.associations else build_associations(events, args.rank_id)
        if args.command == "top":
            stages.export_top20(source, output)
        elif args.command == "steps":
            if args.runtime_root:
                from .runtime_evidence import attach_runtime_evidence
                if "runtime_evidence" in model:
                    raise ValueError("Build new steps without --associations when changing runtime evidence")
                attach_runtime_evidence(model, events, args.runtime_root, args.runtime_script, args.runtime_config)
            export_associations(model, output)
        elif args.command == "report":
            from .workload_report import analyze as analyze_report
            if args.runtime_root:
                from .runtime_evidence import attach_runtime_evidence
                if "runtime_evidence" in model:
                    raise ValueError("Use existing runtime evidence or rebuild without --associations")
                attach_runtime_evidence(model, events, args.runtime_root, args.runtime_script, args.runtime_config)
            analyze_report(source, output, events, model, hardware=report_hardware, communication_config=report_rules,
                           batch_size=args.batch_size, test_conditions=report_conditions, export_timeline=args.export_timeline,
                           export_association_details=args.export_association_details, export_detail_csv=args.export_detail_csv)
        elif args.command == "timeline":
            from .timeline import analyze as analyze_timeline
            analyze_timeline(events, model, output, step_ids=args.step_ids)
            export_associations(model, output)
        elif args.command == "communication":
            config_path = args.communication_config
            if config_path is not None and (config_path.resolve() == output or output in config_path.resolve().parents):
                raise ValueError("Config must be outside output directory")
            communication.analyze(source, output, communication.load_config(config_path), associations=model, events=events)
        elif args.command == "copies":
            kernels = stages.read_kernels(source / "kernel_details.csv")
            stages.export_data_copies(events, output, kernels[0]["start"], associations=model)
        else:
            stages.analyze(args, associations=model, events=events)
        if isinstance(events,TraceIndex):
            events.verify_source()
        return 0
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error) as exc:
        parser.exit(2, f"error: {exc}\n")
    finally:
        if isinstance(events,TraceIndex):
            events.close()


if __name__ == "__main__":
    raise SystemExit(main())
