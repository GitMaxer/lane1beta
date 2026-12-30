"""V15b exact occurrence and refusal controls; fixture only, V15 immutable.
Stock unknown baseline is explicitly distinct from a refused scoped request.
"""
from __future__ import annotations
import contextlib,json,os,threading
from dataclasses import dataclass
from pathlib import Path
from typed_geometry import require,sha,canon
from source_admission_v15 import Policy,Registry,Witness,witness,retained,Contract,tsha,tensor64,verify_pins as v15pins
from g12_source_panel import parse,key
from source_panel import Source
from relation_gate import digest,TELEMETRY
from unified_kernel_v14 import current_task
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cognition.language.parts.readout_math import ReadoutMath

def verify_pins():
    p=Path(__file__).with_name('V15B_SOURCE_PINS.json');root=Path(__file__).resolve().parents[3];rows=json.loads(p.read_text())
    require(all(sha((root/n).read_bytes())==v for n,v in rows.items()),'exact frozen V15b source/native fixture pins')
    return len(rows)

@dataclass(frozen=True)
class Occurrence:
    source_sha:str;packet_sha:str;sites:tuple;ids:tuple;stage:str
    @property
    def digest(self):return sha(canon(self.__dict__))

def ordered_occurrence(full_ids,sites,ids):
    """Strict ordered subsequence. Repeated token ID is allowed only at distinct
    observed source positions, never duplicate position or reordered occurrence.
    ID membership alone is not proof; indices and exact multiplicity mandatory.
    """
    require(type(full_ids)is tuple and type(sites)is tuple and type(ids)is tuple and len(sites)==len(ids)and all(type(i)is int and 0<=i<len(full_ids)for i in sites)and all(a<b for a,b in zip(sites,sites[1:])), 'exact ordered unique source occurrence indices')
    require(tuple(full_ids[i]for i in sites)==ids,'exact source occurrence token ID and multiplicity')
    return True

def stock_occurrence(core,w,actual_ids,actual_sites):
    """Pinned native clause filter plus independent exact occurrence replay.
    No inferred subset accepted from a mere multiset of IDs.
    """
    require(type(w)is Witness and core.clause_content_ids.__func__ is Flat.clause_content_ids,'actual pinned native clause filter')
    # exact method/source pin checked by V15 and V15b manifests; all occurrences
    # of identical BPE ID share deterministic native lexical predicate.
    full=w.bpe.token_ids;native=tuple(core.clause_content_ids(list(full)))
    strip=" .,!?;:'()[]{}"+chr(34)
    expected=tuple(j for j,t in enumerate(full)if len(core.decode_token(t).strip(strip))>=3 and core.decode_token(t).strip(strip).lower()not in core.CONTENT_STOP)
    require(tuple(full[j]for j in expected)==native,'independent occurrence replay of actual native filter')
    require(ordered_occurrence(full,actual_sites,actual_ids)and actual_ids==native and actual_sites==expected,'actual stock retained exact occurrence order and repetition count')
    return Occurrence(w.source.digest,w.bpe.digest,actual_sites,actual_ids,'stock_primary')

def actual_stock(core,w):
    full=w.bpe.token_ids;ids=tuple(core.clause_content_ids(list(full)));selected=set(ids)
    sites=tuple(j for j,t in enumerate(full)if t in selected)
    return stock_occurrence(core,w,ids,sites)

def protected_plan(w,stock,preserve):
    require(type(stock)is Occurrence and stock.stage=='stock_primary'and stock.source_sha==w.source.digest and stock.packet_sha==w.bpe.digest,'same exact source occurrence proof')
    require(ordered_occurrence(w.bpe.token_ids,stock.sites,stock.ids),'exact stock proof')
    p=retained(w,stock.ids,preserve);require(p['stock_sites']==stock.sites,'no inferred reordered/repeated occurrence')
    return Occurrence(w.source.digest,w.bpe.digest,p['sites'],p['ids'],'protected_primary'if preserve else 'stock_primary_delivery')

def exact_delivery(w,planned,stage,sites,ids):
    require(stage in ('stimulus','sdr')and type(planned)is Occurrence and planned.source_sha==w.source.digest and planned.packet_sha==w.bpe.digest,'exact planned source occurrence receipt')
    require(ordered_occurrence(w.bpe.token_ids,sites,ids)and sites==planned.sites and ids==planned.ids,'actual delivered ordered exact occurrence multiplicity matches plan')
    return Occurrence(w.source.digest,w.bpe.digest,sites,ids,stage)

def bank_snapshot(core):
    ro=core.dendritic_plateau_readout
    return dict(bank=digest(ro),telemetry=tuple(getattr(ro,f,None)for f in TELEMETRY),tick=int(core.chemistry.tick))

@dataclass(frozen=True)
class Refusal:
    status:str;source_sha:str;bank_before:str;bank_after:str;telemetry_unchanged:bool;tick_unchanged:bool
    selected_row:None=None;actual_foreign_fallback:bool=False;native_cleanup_calls:int=0;native_activation:bool=False;source_authority:bool=False;output_authority:bool=False;experiment_executed:bool=False

class StrictFixture:
    """Exact once-only scoped request. Unknown refuses *before native cleanup*.
    Separate bare baseline API explicitly permits ordinary stock retrieval.
    No implicit fallback, no production authority, no native activation.
    """
    def __init__(self,reg,policy,*,fixture=False):
        if fixture is not True:raise RuntimeError('V15b native activation hard-closed')
        require(type(reg)is Registry and type(policy)is Policy and policy.keyed,'explicit scoped keyed policy, not bare stock or unscoped preserve-only')
        v15pins();verify_pins();self._reg=reg;self._policy=policy;self._lease=None;self._owner=None
    @contextlib.contextmanager
    def request(self,core,source,rows,*,training=False):
        require(self._lease is None and (self._owner is None or self._owner is core),'exact one fixture owner/source lease');self._owner=core;lease=(os.getpid(),threading.get_ident(),current_task(),object());self._lease=lease
        try:
            before=bank_snapshot(core);reason=None;r=None;rowsets=tuple(frozenset(r)for r in rows)
            require(len(rowsets)==len(core.dendritic_plateau_readout.w_ca3_attractors),'actual native row-sidecar cardinality')
            if type(source)is not Source or parse(source.raw)is None or not self._reg.known(source):reason='unknown_or_revision_refused_before_any_native_experiment'
            else:
                r=self._reg.route(source,self._policy.sham)
                if r is None:reason='unlearned_scoped_route_refused_before_any_native_experiment'
                elif training and not self._reg.enrolled_train(source):reason='held_teacher_refused_before_any_native_experiment'
                elif not training and not any(r in rr for rr in rowsets):reason='scoped_read_without_actual_eligible_row_refused_before_native_experiment'
            if reason:
                after=bank_snapshot(core);require(before==after,'unknown scoped request exact owner bank/telemetry/tick untouched')
                yield Refusal(reason,source.digest if type(source)is Source else 'unsupported',before['bank'],after['bank'],True,True)
                require(bank_snapshot(core)==before,'refused scope must not mutate actual native bank/telemetry/tick');return
            c=Contract(self._reg,self._policy,fixture=True)
            with c.scope(core,source,rowsets,training=training)as t:
                yield ScopedOccurrence(self,lease,t,core)
        finally:self._lease=None

class ScopedOccurrence:
    def __init__(self,owner,lease,t,core):self.owner=owner;self.lease=lease;self.t=t;self.core=core;self.stock=None;self.plan=None;self.deliveries={}
    def own(self):require(self.owner._lease is self.lease and self.lease[:3]==(os.getpid(),threading.get_ident(),current_task()),'exact live strict source lease')
    def begin(self,sites,ids):
        self.own();require(self.stock is None,'single primary plan');w=self.t.w;self.stock=stock_occurrence(self.core,w,ids,sites);self.plan=protected_plan(w,self.stock,self.owner._policy.preserve)
        d=self.t.plan_filter(self.stock.ids);require(d==self.plan.ids,'exact V15 plan matches strict occurrence proof');return self.plan
    def delivery(self,stage,sites,ids):
        self.own();require(self.plan is not None and stage not in self.deliveries,'single planned actual delivery stage')
        p=exact_delivery(self.t.w,self.plan,stage,sites,ids);self.deliveries[stage]=p;return p
    def cleanup(self,q,sdr):
        self.own();require(set(self.deliveries)=={'stimulus','sdr'},'both actual delivery stages mandatory before any native cleanup')
        require(self.t.source_admitted,'strict scoped source refused before cleanup')
        if self.owner._policy.cue and not all(j in self.plan.sites for g in self.t.w.sites for j in g):
            b=bank_snapshot(self.core);return Refusal('actual_literal_occurrence_incomplete_refused_before_any_native_experiment',self.t.s.digest,b['bank'],b['bank'],True,True)
        self.t.delivered(self.deliveries['stimulus'].ids,self.deliveries['sdr'].ids,q,sdr);out,row=self.t.cleanup();self.t.prepared(out,row);return out,row

def bare_stock_unknown_baseline(core,q):
    """Separate explicit diagnostic baseline, never a scoped fallback.
    A foreign row may actually influence stock; authority remains false.
    """
    q=tensor64(q);ro=core.dendritic_plateau_readout;before=digest(ro);pole,info=ReadoutMath.clean_up_stimulus_in_ca3_attractor(ro,q)
    got=ReadoutMath.resolve_episode_pole(ro,pole);row=int(ro.last_top_pole_idx);row=None if row<0 else row
    trace=ro.episode_trace(got[0])if got[0]is not None else[]
    status=ro.episode_trace_status(got[0])if got[0]is not None else 'no_poles';ctx=dict(pole_idx=got[0],resonance=got[1],trace=trace,trace_status=status)
    actual_cue=Flat._language_apical_cue(core,ctx,0)
    require(digest(ro)==before,'stock read does not write bank')
    return dict(status='explicit_off_policy_bare_stock_unknown',actual_row=row,actual_resolved_row=got[0],trace=trace,trace_status=status,actual_apical_resonance=float(got[1]),actual_cue_sha=None if actual_cue is None else tsha(actual_cue),actual_selected_pole_sha=tsha(pole),actual_foreign_row_possible=row is not None,native_cleanup_calls=1,source_authority=False,output_authority=False,native_activation=False)
