"""Read-only complete stock role-window physical observation sidecar.

Legacy recovery may emit only the final recovery frames as stock Window/Event
receipts. This separate bounded observer records actual *live* tick frames and
actual appended deliveries before that aggregation, verifies the original
stock receipt subset, and never reconstructs missing Event objects. Current
external cut/clock/owner qualification is mandatory and does not establish a
HKB fact association. No scheduler, hook installed here, or execution right.
"""
from dataclasses import dataclass
import math
from .goa_native import _sha
from .live_cut_guard import _int,LIVE,FIXTURE

MAX_TICKS=1024

@dataclass(frozen=True,slots=True,eq=False)
class PhysicalSessionCut:
    origin:str
    authority:object
    clock_incarnation:object
    owner:object
    bank:object
    epoch:int  # externally provided monotonic session admission cut
    start_tick:int
    bank_revision:int
    source:str
    lineage:str
    context_epoch:int
    @property
    def execution_permitted(self):return False

@dataclass(frozen=True,slots=True,eq=False)
class _BeforeTick:
    tick:int
    window:object
    offset:int

@dataclass(frozen=True,slots=True)
class LocalObservation:
    zone:int
    spikes:int
    mesh_tags:int
    atp:float
    ado:float
    load:float
    energy:float

@dataclass(frozen=True,slots=True)
class FrameObservation:
    tick:int
    active:tuple[int,...]
    spikes_sha:str
    mesh_sha:str
    final_source_sha:str
    chemistry_sha:str
    physical_sha:str
    phase:str
    local:tuple[LocalObservation,...]

@dataclass(frozen=True,slots=True)
class CompletePhysicalAudit:
    origin:str
    session_ticks:int
    observed_role_ticks:int
    delivery_rows:int
    positive_dose_rows:int
    stock_frame_rows:int
    stock_event_rows:int
    missing_stock_event_rows:int
    raw_local_eventful_rows:int
    stock_local_eventful_rows:int
    raw_coverage_complete:bool
    stock_event_coverage_complete:bool
    observer_digest:str
    @property
    def production_association_permitted(self):return False
    @property
    def execution_permitted(self):return False

class _WindowLedger:
    def __init__(self,w,plan):
        self.window=w;self.plan=plan;self.frames=[];self.rows=[]

class PhysicalWindowSidecar:
    """Integrate only inside the actual owner-local stock role session.

    Call ``begin_tick`` at the existing physical tick seam, then
    ``observe_tick`` with its actual result. No hook or tick is installed or
    executed by this object. Caller supplies independently verified current
    owner/session/clock cut authority; fixture mode explicitly remains detached.
    Seal reads the actual stock Session.windows/events before scope closes.
    Actual raw frame counts can qualify a separate diagnostic observation but
    are not newly created stock Event identities. A partial stock Event ledger
    always remains partial (and cannot supply production association).
    """
    def __init__(self,*,owner,bank,view,lease,cut:PhysicalSessionCut,qualify_cut,authenticate_frame,max_ticks=MAX_TICKS,allow_fixture=False):
        from ziwago.memory import native_knowledge_port as port
        from ziwago.memory.native_knowledge_core import NativeKnowledgeCore
        from ziwago.memory.native_knowledge_coordinates import CoordinateView,CoordinateLease
        if (type(bank) is not NativeKnowledgeCore or type(view) is not CoordinateView or type(lease) is not CoordinateLease or
            type(cut) is not PhysicalSessionCut or cut.origin not in (LIVE,FIXTURE) or cut.authority is None or cut.clock_incarnation is None or
            cut.owner is not owner or cut.bank is not bank or not callable(qualify_cut) or not callable(authenticate_frame) or type(max_ticks) is not int or not 1<=max_ticks<=MAX_TICKS or
            type(allow_fixture) is not bool):raise ValueError('explicit current native physical owner cut required')
        if cut.origin==FIXTURE and not allow_fixture:raise ValueError('fixture cannot qualify a live physical observer')
        if cut.origin==LIVE:
            from ziwago.organism.physiology import OrganismPhysiology
            if type(owner.chemistry) is not OrganismPhysiology:raise ValueError('actual native physiology owner required')
        for n in (cut.epoch,cut.start_tick,cut.bank_revision,cut.context_epoch):_int(n)
        _sha(cut.source);_sha(cut.lineage)
        s=port._SESSION.get()
        if (type(s) is not port.Session or s.owner is not owner or s.core is not bank or s.mode not in ('observe','CB') or
            s.source.fingerprint!=cut.source or port._WINDOW.get() is not None or s.windows or s.events or
            cut.bank_revision!=bank.revision or (cut.lineage,cut.context_epoch)!=(lease.lineage,lease.context_epoch) or
            view.validate(lease,owner=owner,bank=bank).fingerprint!=cut.source):raise ValueError('foreign or already-used stock role session')
        self.owner=owner;self.bank=bank;self.view=view;self.lease=lease;self.cut=cut;self.qualify_cut=qualify_cut;self.authenticate_frame=authenticate_frame;self.session=s
        self._chem=owner.chemistry;self._cortex=owner.moe_cortex;self._mode=s.mode;self._gain=s.max_gain;self._budget=s.budget
        self.max_ticks=max_ticks;self.bank_pin=bank.fingerprint();self.timeline=[];self.windows=[];self.pending=None;self.closed=False
        self._guard(cut.start_tick)

    def _guard(self,tick):
        from ziwago.memory import native_knowledge_port as port
        o=self.owner;c=self.cut;s=self.session
        if (port._SESSION.get() is not s or s.owner is not o or s.core is not self.bank or s.source.fingerprint!=c.source or s._closed or s.core_revision!=c.bank_revision or
            (s.mode,s.max_gain,s.budget)!=(self._mode,self._gain,self._budget) or o.chemistry is not self._chem or o.moe_cortex is not self._cortex or
            self.bank.revision!=c.bank_revision or self.lease.bank_revision!=c.bank_revision or
            self.lease.lineage!=c.lineage or self.lease.context_epoch!=c.context_epoch or
            _int(o.chemistry.tick)!=tick or _int(o.moe_cortex.global_clock_tick)!=tick or
            self.qualify_cut(c,tick) is not True or o.chemistry is not self._chem or o.moe_cortex is not self._cortex or
            _int(o.chemistry.tick)!=tick or _int(o.moe_cortex.global_clock_tick)!=tick or self.bank.revision!=c.bank_revision):raise ValueError('stale or foreign physical owner/cut/clock')

    def begin_tick(self):
        try:return self._begin_tick()
        except BaseException:self.closed=True;self.pending=None;raise

    def _begin_tick(self):
        from ziwago.memory import native_knowledge_port as port
        from ziwago.memory.native_role_resonance import RoleWindow
        from ziwago.memory.native_knowledge_coordinates import plan_role_read
        if self.closed or self.pending is not None or len(self.timeline)>=self.max_ticks:raise ValueError('closed, overlapping or overbudget physical observer')
        tick=self.cut.start_tick+len(self.timeline);self._guard(tick)
        w=port._WINDOW.get()
        if w is not None:
            if (type(w) is not RoleWindow or w.session is not self.session or w.binding[1] is not self.view or w.binding[2] is not self.lease or
                w.binding[3] is not None or w.binding[4] is not None or w.binding[6] is not None):raise ValueError('noncanonical or foreign stock role window')
            if not self.windows or self.windows[-1].window is not w:
                if (w.start!=tick or w.delivered or any(x.window is w for x in self.windows) or
                    (self.windows and w.position!=self.windows[-1].window.position+1)):
                    raise ValueError('replayed or noncontiguous stock role window')
                plan=plan_role_read(self.view,self.lease,w.plan)
                if plan.deferred or plan.operator_calls!=0 or not plan.routes:raise ValueError('incomplete stock role geometry plan')
                self.windows.append(_WindowLedger(w,plan))
            ledger=self.windows[-1]
            if len(w.delivered)!=len(ledger.rows) or self.timeline and ledger.frames and ledger.frames[-1].tick!=tick:
                raise ValueError('role window delivery/frame gap')
        token=_BeforeTick(tick,w,len(w.delivered) if w is not None else 0);self.pending=token;return token

    def observe_tick(self,token,out):
        try:return self._observe_tick(token,out)
        except BaseException:self.closed=True;self.pending=None;raise

    def _observe_tick(self,token,out):
        from ziwago.memory import native_knowledge_port as port
        from ziwago.cortex.moe_cortex import ZoneEventFrame,MeshChemicalSnapshot
        from ziwago.organism.trainer_handoff import data_sha256
        from ziwago.memory.native_knowledge_core import digest
        if self.closed or self.pending is None or token is not self.pending:raise ValueError('foreign/replayed physical observer token')
        self.pending=None;t=token.tick+1;self._guard(t)
        if port._WINDOW.get() is not token.window:raise ValueError('physical window owner changed during tick')
        fs=tuple(out.zone_event_frames)
        if len(fs)!=1 or type(fs[0]) is not ZoneEventFrame or type(fs[0].chemistry) is not MeshChemicalSnapshot:raise ValueError('one actual stock physical frame required')
        f=fs[0]
        # External local observer must attest actual object origin, not merely
        # that a caller supplied a matching Event/Frame value. This callback is
        # mandatory and cannot be synthesized from receipt hashes.
        if self.authenticate_frame(self.cut,token,out,f) is not True:raise ValueError('actual physical frame origin not independently authenticated')
        self._guard(t)
        c=f.chemistry;active=tuple(f.active_zone_ids)
        if (_int(f.tick_id)!=t or _int(c.tick_id)!=t or any(type(z) is not int or not 0<=z<self.bank.zones for z in active) or len(set(active))!=len(active) or
            f.mesh_final_source is None or f.mesh_activity is None or tuple(c.zone_state.shape)!=(self.bank.zones,3) or
            f.spikes_by_zone.ndim!=3 or f.spikes_by_zone.shape[0]!=self.bank.zones):raise ValueError('foreign physical frame/clock/topology')
        counts=(f.spikes_by_zone!=0).sum(dim=(1,2));local=[]
        for z in active:
            a,d,l=(float(c.zone_state[z,i]) for i in range(3))
            if not all(math.isfinite(x) for x in (a,d,l)) or not 0<=a<=1 or not 0<=d<=1 or l<0:raise ValueError('invalid native frame chemistry')
            local.append(LocalObservation(z,int(counts[z]),int((f.mesh_final_source==z).sum()),a,d,l,max(0.,min(1.,a*(1-d)))))
        frame=FrameObservation(t,active,port._hash_tensor(f.spikes_by_zone),port._hash_tensor(f.mesh_activity),port._hash_tensor(f.mesh_final_source),
            data_sha256((c.tick_id,c.phase,c.zone_state,c.global_state,c.reference_state,c.mesh_phasic_da_enabled)),
            data_sha256((active,f.zone_weights,f.spikes_by_zone,f.mesh_activity,f.mesh_final_source,f.zone_afferents,f.router_input)),str(c.phase),tuple(local))
        self.timeline.append(frame)
        w=token.window
        if w is None:return
        ledger=self.windows[-1];stock=ledger.plan
        new=w.delivered[token.offset:]
        if type(new) is not list:raise ValueError('actual stock delivery sequence required')
        zones={r.zone for r in stock.routes}&set(active);seen=set()
        for row in new:
            if type(row) is not dict:raise ValueError('invalid stock delivery row')
            z=_int(row['zone'])
            if row['tick']!=t or z not in zones or z in seen:raise ValueError('missing/foreign/replayed physical delivery slot')
            seen.add(z);group=tuple(r for r in stock.routes if r.zone==z)
            route=group[(t-w.start-1+5*w.position+3*z)%len(group)]
            lane=route.lane;address=route.address
            if (row['record'],row['kind'],row['tile'],row['geometry'],row['lane_count'])!=(address.key,address.role,lane.index,digest(lane.values),len(group)):
                raise ValueError('actual ordered role/source/geometry mismatch')
            _sha(row['base']);_sha(row['afferent'])
            dose,bnorm,e=row['dose'],row['base_norm'],row['energy']
            if any(type(x) not in (float,int) or not math.isfinite(x) or x<0 for x in (dose,bnorm,e)) or e>1:raise ValueError('invalid actual physical dose')
            if dose==0:
                if row['base']!=row['afferent']:raise ValueError('zero dose changed afferent')
            else:
                expected=bnorm*min(self.session.max_gain,self.bank.gain(z))*min(e,w.plan.energy[z])*lane.weight
                if (self.session.mode=='observe' or e<self.bank.min_energy or bnorm<=0 or row['base']==row['afferent'] or
                    not math.isclose(dose,expected,rel_tol=1e-7,abs_tol=1e-12)):raise ValueError('actual dose differs from stock cap')
            ledger.rows.append(dict(row))
        if seen!=zones:raise ValueError('actual routed delivery observation missing')
        ledger.frames.append(frame)

    def seal(self):
        from ziwago.memory import native_knowledge_port as port
        from ziwago.memory.native_knowledge_core import Event,digest
        from ziwago.organism.trainer_handoff import data_sha256
        if self.closed or self.pending is not None or not self.timeline:raise ValueError('no bounded complete actual physical observation')
        self.closed=True;t=self.cut.start_tick+len(self.timeline);self._guard(t)
        if (port._WINDOW.get() is not None or self.bank.fingerprint()!=self.bank_pin or
            self.view.validate(self.lease,owner=self.owner,bank=self.bank).fingerprint!=self.cut.source or
            len(self.windows)!=len(self.session.windows) or not self.windows):raise ValueError('physical session not current and complete')
        allslots={};stock_keys=set();role_ticks=stock_frames=positive=raw_eventful=stock_eventful=0
        for ledger,report in zip(self.windows,self.session.windows):
            w=ledger.window;fs=ledger.frames;stock=ledger.plan
            if not fs or tuple(f.tick for f in fs)!=tuple(range(w.start+1,w.start+1+len(fs))):raise ValueError('actual physical window frame gap')
            role_ticks+=len(fs);by_tick={f.tick:f for f in fs}
            if (report['start']!=w.start or report['position']!=w.position or report['activation_source']!=self.cut.source or
                report['role_addressed'] is not True or report['acquired'] is not True or report['phase_calibrated'] is not False or
                report['operator_calls']!=0 or report['deferred']!=[] or report['eligible_pairs']!=list(stock.interaction_indices) or
                (tuple(report['active']),tuple(report['weights']),tuple(report['energy']))!=(w.plan.zones,w.plan.weights,w.plan.energy) or
                report['resonances']!=[dict(record=r.address.key,role=r.address.role,zone=r.zone,geometry=digest(r.lane.values)) for r in stock.routes] or
                report['deliveries']!=ledger.rows or w.delivered!=ledger.rows):raise ValueError('stock receipt/window mutated or incomplete delivery ledger')
            rr=report['frames'];stock_frames+=len(rr)
            if report['ticks']!=len(rr) or not rr or [r['tick'] for r in rr]!=sorted(set(r['tick'] for r in rr)):
                raise ValueError('invalid stock frame receipt subset')
            for r in rr:
                f=by_tick.get(r['tick'])
                if f is None or (r['spikes'],r['mesh'],r['final_source'],tuple(r['active']))!=(f.spikes_sha,f.mesh_sha,f.final_source_sha,f.active):
                    raise ValueError('stock frame receipt differs from actual live observer')
            for row in ledger.rows:
                key=(row['tick'],row['zone']);f=by_tick[key[0]];local=next(l for l in f.local if l.zone==key[1])
                if key in allslots:raise ValueError('duplicate actual delivered slot')
                allslots[key]=(w,row,local,f.phase);positive+=int(row['dose']>0);raw_eventful+=int(local.spikes>0 and local.mesh_tags>0)
        for a,e in self.session.events:
            if type(e) is not Event:raise ValueError('only actual stock Event values accepted')
            key=e.tick,e.zone;item=allslots.get(key)
            if item is None or key in stock_keys:raise ValueError('orphan or replayed stock Event')
            w,row,local,phase=item
            if (phase!='awake' or a is not w.plan or e.source!=self.cut.source or (e.spikes,e.mesh_tags)!=(local.spikes,local.mesh_tags) or
                not math.isclose(e.energy,local.energy,rel_tol=1e-12,abs_tol=1e-12) or
                e.local_delivery!=(row['dose']>0 or self.session.mode=='observe') or
                e.read_record!=('observed_source' if self.session.mode=='observe' else row['record'])):
                raise ValueError('stock Event differs from actual observed local frame/source')
            stock_keys.add(key);stock_eventful+=int(e.local_delivery and e.spikes>0 and e.mesh_tags>0)
        missing=len(allslots)-len(stock_keys)
        # Diagnostic digest includes compact actual frame data and retained
        # stock rows; it is not an acquisition proof or current owner token.
        from dataclasses import asdict
        pin=data_sha256((self.cut.source,self.cut.lineage,self.cut.bank_revision,self.cut.context_epoch,self.cut.epoch,self.cut.start_tick,t,self.session.mode,tuple(asdict(f) for f in self.timeline),tuple(tuple(x.rows) for x in self.windows),tuple(asdict(e) for a,e in self.session.events)))
        self._guard(t)
        return CompletePhysicalAudit(self.cut.origin,len(self.timeline),role_ticks,len(allslots),positive,stock_frames,len(stock_keys),missing,raw_eventful,stock_eventful,True,missing==0,pin)
