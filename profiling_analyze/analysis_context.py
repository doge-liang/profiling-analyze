"""Invocation-local preparation shared by rank report builders.

Create after runtime evidence is attached. The owning pipeline must not mutate
the model or events during its lifetime; this is not a persistent trust cache.
Public builders still validate inputs when no private context is supplied.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from .communication_rules import load_config
from .step_statistics import validate_model


class AnalysisContext:
    def __init__(self, events, model, communication_config=None):
        from .workload_data import _event_rows
        self.events, self.model = events, model
        self.tables = validate_model(model, events)
        self.config = load_config(communication_config)
        steps, devices, forwards = self.tables
        self.ordered = sorted(steps, key=lambda sid: (steps[sid]['execute_start_ns'], steps[sid]['source_index']))
        self.rows = _event_rows(events, devices, forwards, self.config)
        self.by_step = defaultdict(list)
        for row in self.rows:
            self.by_step[row['owner']].append(row)
        self._step_rows = self._kernels = self._drilldown = self._layers = None
        self.estimator = None
        self._supplementary = None
        self._phase_result = None

    def phases(self):
        from .phase_analysis import build_phases
        from .report_structure import host_dispatch
        if self._phase_result is None:
            self._phase_result = build_phases(self.events, self.model, self.rows,
                                               host_dispatch(self.events, self.model))
        return self._phase_result

    def check(self, events, model, communication_config):
        if events is not self.events or model is not self.model:
            raise ValueError('Analysis context belongs to different inputs')
        if load_config(communication_config).config_hash != self.config.config_hash:
            raise ValueError('Analysis context communication configuration changed')
        return self

    def timing_rows(self):
        from .workload_data import _timing_step_rows
        if self._step_rows is None:
            self._step_rows = _timing_step_rows(self.tables[0], self.events, self.model,
                                               self.rows, self.ordered, by_step=self.by_step)
        return self._step_rows

    def kernels(self, path, hardware, catalog, estimator=None):
        from .resource_estimates import ResourceEstimator
        from .workload_data import _EvidenceCatalog, _match_kernels
        path = Path(path).resolve()
        if self._kernels is None:
            self._kernel_path, self._hardware = path, deepcopy(hardware)
            self.estimator = estimator if estimator is not None else ResourceEstimator(self.model, hardware)
            self._kernel_catalog = _EvidenceCatalog()
            self._kernels = _match_kernels(path, self.rows, self.estimator, self._kernel_catalog)
        elif path != self._kernel_path or hardware != self._hardware:
            raise ValueError('Analysis context resource inputs changed')
        catalog.estimator_sources.update(deepcopy(self._kernel_catalog.estimator_sources))
        return self._kernels

    def layers(self, kernels):
        from .operator_layers import build_layer_samples
        if self._layers is None or kernels is not self._layer_kernels:
            self._layers = build_layer_samples(self.rows, kernels, self.ordered, self.model)
            self._layer_kernels = kernels
        return self._layers

    def drilldown(self, kernels, hardware, catalog):
        from .workload_data import _EvidenceCatalog
        from .report_structure import build_drilldown, host_dispatch
        from .dp_sync import build_dp_sync, attach_dp_sync
        # Timing-only contexts must not later reuse an empty-kernel drilldown.
        key = (id(kernels), hardware)
        if self._drilldown is None or key != self._drilldown_key:
            self._drilldown_catalog = _EvidenceCatalog()
            self._drilldown = build_drilldown(self.rows, kernels, self.model, self.config,
                hardware, self._drilldown_catalog, self.layers(kernels))
            self._drilldown['phase_samples'], self._drilldown['phase_audit'] = self.phases()
            attach_dp_sync(self._drilldown, build_dp_sync(self.events, self.model))
            self._drilldown_key = key
        catalog.evidence_sets.update(self._drilldown_catalog.evidence_sets)
        catalog.estimator_sources.update(self._drilldown_catalog.estimator_sources)
        return self._drilldown

    def supplementary(self, profile, rank_id=None):
        from .supplementary import collect, verify_sources
        from .report_structure import host_dispatch
        profile = Path(profile).resolve()
        if self._supplementary is None:
            samples, audit = self.phases()
            self._supplementary = collect(profile, self.model, self._kernels or [], samples, rank_id)
            from .device_coverage import collect_metadata, task_coverage
            from .supplementary import missing_data_ledger
            metadata, coverage = collect_metadata(profile), task_coverage(profile, self.rows)
            self._supplementary.update(device_metadata=metadata, device_coverage=coverage,
                                       phase_audit=audit, phase_samples=samples + coverage['samples'])
            from .kv_evidence import collect as collect_kv
            self._supplementary['kv_tensors'] = collect_kv(self.model, self._kernels or [])
            from .capture_sources import collect as collect_capture
            self._supplementary['capture_sources'] = collect_capture(profile)
            self._supplementary['missing_data'] = missing_data_ledger(self._supplementary)
            if self._drilldown is not None:
                self._drilldown['phase_samples'] = self._supplementary['phase_samples']
                self._drilldown['device_coverage'] = {k: v for k, v in coverage.items() if k != 'samples'}
            self._supplementary_profile = profile
        elif profile != self._supplementary_profile:
            raise ValueError('Supplementary context belongs to a different profile')
        verify_sources(self._supplementary)
        return self._supplementary


def prepare(events, model, communication_config=None, context=None):
    if context is None:
        return AnalysisContext(events, model, communication_config)
    return context.check(events, model, communication_config)
