"""SCCO I-01/I-02: an external, explicitly scoped committed-tick observer.
Optional shadow-local SEM growth; no host learning or feedback, no hidden clock advancement.
A session is single-owner, single-thread and must be recreated after host restore.
"""
from collections import deque
import weakref
import json
import numpy as np
from .core import Config, Edge
from .shadow_bridge import ShadowMesh, local_actuation_from_host
from .adaptive_runtime import AdaptiveMesh, AdaptiveConfig

class ShadowSession:
    def __init__(self, core, *, capacity=256, capture_inputs=False, edges=None, pairs=(), recurrent=(), adaptive=None):
        if adaptive is not None and not isinstance(adaptive, AdaptiveConfig):
            raise TypeError('adaptive must be AdaptiveConfig or None')
        if type(capacity) is not int or capacity < 1:
            raise ValueError('positive telemetry capacity required')
        if getattr(core, '_evaluation_depth', 0):
            raise RuntimeError('attach only outside evaluation')
        cortex = core.moe_cortex
        if int(core.chemistry.tick) != int(cortex.global_clock_tick):
            raise ValueError('host clock mismatch at attachment')
        # Only external lifecycle metadata; excluded by host runtime exporter.
        if not hasattr(core, "external_scco_epoch"):
            core.external_scco_epoch = 0
        self._epoch = core.external_scco_epoch
        self._owner = weakref.ref(core)
        self._cortex = weakref.ref(cortex)
        self._chemistry = weakref.ref(core.chemistry)
        self._life = weakref.ref(core._require_life())
        z, p = cortex.n_columns, cortex.neurons_per_column
        cfg = Config(zones=z, sources_per_zone=p, populations=p)
        # Diagnostic graph only: not a projection/migration of trained host weights.
        if edges is None:
            width = p if adaptive is None else p-adaptive.level1-adaptive.level2
            edges = [Edge(i*p+j,j,1.35) for i in range(z) for j in range(width)]
        edges, pairs, recurrent = tuple(edges), tuple(pairs), tuple(recurrent)
        mesh_type = ShadowMesh if adaptive is None else AdaptiveMesh
        kwargs = {} if adaptive is None else {"adaptive": adaptive}
        self.mesh = mesh_type(cfg, edges, **kwargs, stream_ids=('organism',), pairs=pairs,
                               recurrent=recurrent, start_tick=int(core.chemistry.tick)+1)
        self.capture_inputs = bool(capture_inputs)
        self.trace = deque(maxlen=capacity)
        self.frames = deque(maxlen=capacity)
        self.records = deque(maxlen=capacity)
        self.enabled = True
        self.error = None
        self.observed_ticks = 0
        self.input_spikes = 0
        self.output_spikes = 0
        self.host_nonzero = 0
        self.host_fractional = 0
        self.phase_counts = {}

    def check_owner(self, core):
        if self._owner() is not core:
            raise ValueError('shadow session belongs to another organism')
        if getattr(core, '_evaluation_depth', 0):
            raise RuntimeError('shadow observation forbidden during evaluation')
        if self._epoch != getattr(core, "external_scco_epoch", None):
            self.invalidate("host runtime restored; create a fresh session")
            return
        if (self._cortex() is not core.moe_cortex or self._chemistry() is not core.chemistry
                or self._life() is not core._require_life()):
            self.invalidate('host component replaced; create a fresh session')

    def invalidate(self, reason='session closed'):
        self.enabled = False
        self.error = str(reason)

    def observe_committed_tick(self, core, out):
        """Called exclusively after successful life.tick by explicit Flat.step.
        Fail closed: the already committed host tick remains authoritative.
        No exceptions from ordinary shadow errors propagate into the host.
        """
        if not self.enabled:
            return
        before = None
        try:
            self.check_owner(core)
            if not self.enabled:
                return
            frames = out.zone_event_frames
            if len(frames) != 1:
                raise ValueError('one source frame per committed life tick required')
            frame = frames[0]
            tick = int(core.chemistry.tick)
            if frame.chemistry is None or not (tick == core.moe_cortex.global_clock_tick
                    == frame.tick_id == frame.chemistry.tick_id == self.mesh.next_tick):
                raise ValueError('host/shadow clock discontinuity or missing chemistry')
            x = frame.spikes_by_zone.detach().cpu().numpy().copy()
            host = frame.mesh_activity.detach().cpu().numpy().copy()
            if host.shape != (1, self.mesh.cfg.populations) or not np.isfinite(host).all():
                raise ValueError('invalid host output')
            before = self.mesh.snapshot()
            act = local_actuation_from_host(frame.chemistry)
            result = self.mesh.step(x, act,
                                    stream_ids=('organism',))
            if result.tick_id != tick or result.activity.shape != host.shape:
                raise ValueError('invalid shadow output')
            ins, outs = int(x.sum()), int(result.activity.sum())
            nz, frac = int(np.count_nonzero(host)), int(np.count_nonzero((host!=0)&(host!=1)))
            phase = str(frame.chemistry.phase)
            if self.capture_inputs:
                zone_state = frame.chemistry.zone_state.detach().cpu().numpy().copy()
                zone_weights = frame.zone_weights.detach().cpu().numpy().copy()
                for value in (x, host, zone_state, zone_weights):
                    value.setflags(write=False)
                self.trace.append(dict(tick=tick, phase=phase, spikes=x, host=host,
                                       shadow=result.activity, zone_state=zone_state,
                                       zone_weights=zone_weights,
                                       global_state=dict(frame.chemistry.global_state),
                                       reference_state=dict(frame.chemistry.reference_state),
                                       mesh_phasic_da_enabled=bool(frame.chemistry.mesh_phasic_da_enabled)))
            self.frames.append(result)
            self.records.append(dict(tick=tick, phase=phase, input_spikes=ins,
                                     output_spikes=outs, host_nonzero=nz, host_fractional=frac))
            self.observed_ticks += 1
            self.input_spikes += ins
            self.output_spikes += outs
            self.host_nonzero += nz
            self.host_fractional += frac
            self.phase_counts[phase] = self.phase_counts.get(phase, 0) + 1
        except Exception as exc:
            if before is not None:
                try:
                    self.mesh.restore(before)
                except Exception as restore_exc:
                    self.invalidate(f'rollback failed: {restore_exc!r}; original: {exc!r}')
                    return
            self.invalidate(f'{type(exc).__name__}: {exc}')

    def export_trace(self, path):
        """Export bounded source frames and graph specification, without pickle.

        complete_prefix=false means replay needs a separate initial shadow state.
        No host state or runtime checkpoint is exported here.
        """
        if isinstance(self.mesh,AdaptiveMesh) and self.mesh.imported_memory:
            raise ValueError("cold-memory replay requires initial graph; not supported by this trace format")
        if not self.trace:
            raise ValueError("no captured input frames")
        from dataclasses import asdict
        rows = list(self.trace)
        comp = self.mesh._streams[0]
        meta = dict(schema=1, start_tick=self.mesh.start_tick,
                    complete_prefix=rows[0]["tick"]==self.mesh.start_tick,
                    config=asdict(self.mesh.cfg),
                    edges=[asdict(e) for e in comp.edges],
                    pairs=[asdict(e) for e in comp.pairs],
                    recurrent=[asdict(e) for e in comp.recurrent],
                    population_zones=comp.population_zones.tolist(),
                    chemistry_mapping="lab_atp_ado_v1",
                    chemicals=[dict(phase=r["phase"],global_state=r["global_state"],
                                    reference_state=r["reference_state"],
                                    mesh_phasic_da_enabled=r["mesh_phasic_da_enabled"]) for r in rows])
        if isinstance(self.mesh,AdaptiveMesh):
            if any(b['last_receipt']>=0 for b in self.mesh.banks):
                raise ValueError('REC-bearing adaptive traces not supported')
            meta.update(schema=2, adaptive=asdict(self.mesh.adaptive), final_graph=self.mesh.graph(), graph_digest=self.mesh.graph_digest())
        with open(path,"wb") as f:
            np.savez_compressed(f, metadata=np.asarray(json.dumps(meta,allow_nan=False)),
                                ticks=np.asarray([r["tick"] for r in rows],dtype=np.int64),
                                **{k:np.stack([r[k] for r in rows]) for k in
                                   ("spikes","host","shadow","zone_state","zone_weights")})

    def report(self):
        return dict(enabled=self.enabled, error=self.error, observed_ticks=self.observed_ticks,
                    next_tick=self.mesh.next_tick, input_spikes=self.input_spikes,
                    output_spikes=self.output_spikes, host_nonzero=self.host_nonzero,
                    host_fractional=self.host_fractional, phase_counts=dict(self.phase_counts),
                    retained_frames=len(self.frames), telemetry_capacity=self.frames.maxlen,
                    captured_inputs=len(self.trace),
                    adaptive=self.mesh.report() if isinstance(self.mesh,AdaptiveMesh) else None)
