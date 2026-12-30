"""V10 opt-in orchestration contract. No native owner construction or implicit hooks.
Source -> exact filter/address/sidecar/optional transport -> physical adapter receipt
-> observed ledger only. V7 and V8 source laws never silently mix.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import base64,contextlib,copy,hashlib,importlib.util,inspect,json,math,os,re,sys,threading
from pathlib import Path
import numpy as np
from typed_geometry import require,canon,sha
from compact_v7 import DirectionV7,gate_key as v7_key
from crossed_v7 import parse as parse_v7
from lifecycle_v8 import LifecycleV8,Config as LifecycleConfig,parse as parse_v8
from salience_v9 import SalienceV9,Config as SalienceConfig,TokenInput
from salience_marker_v9 import MarkerSalienceV9,PooledMarkerSalienceV9

G8_SHA='92758358efc79c60513edddd4d5603d56f4e9cf3bfbf456b64041a5bc7faeb2c'
G7_SHA='4e9f8587b03a392f5951e8b299c093707291c49f2e7ca902bc2066fb9b13a612'
WITNESS_SHA='078fef22056f952ea92c7470ae01ec4ddf0b143c3e94419bf08c5e273647078a'
POLICIES={'category':SalienceV9,'field_marker':MarkerSalienceV9,'pooled_marker':PooledMarkerSalienceV9}
POINTS=('primary_clause','fallback_stimulus','fallback_sdr')
def _hex(s):return type(s)is str and bool(re.fullmatch('[0-9a-f]{64}',s))
def _bytes64(q):
    x=np.asarray(q);require(x.dtype==np.dtype('float32')and x.shape==(64,)and np.isfinite(x).all(),'exact native float32[64]')
    return np.asarray(x,dtype='<f4').tobytes()
def _file_sha(obj):
    try:return sha(Path(inspect.getsourcefile(type(obj))).read_bytes())
    except (TypeError,OSError):return None
def _g8():
    name='_blue_v10_pinned_g8'
    path=Path(__file__).resolve().parent.parent/'blue_hmce_typed_filter/typed_filter.py'
    require(path.is_file()and sha(path.read_bytes())==G8_SHA,'frozen G8 source plan required')
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return sys.modules[name]

@dataclass(frozen=True)
class Flags:
    filter:bool=False
    filter_mode:str='preserve' # preserve/sham
    sidecar:bool=False
    weighting:bool=False
    weight_mode:str='adaptive' # fixed explicitly separate
    weight_control:str='candidate' # or exact positive budget weight sham; angle sham is NOT a weight realization
    transport:bool=False
    transport_mode:str='canonical' # global_sham
    transport_angle:float=.25
    address_provenance:bool=False
    observation:bool=False
    observe_unknown:bool=False # explicit raw pending ledger only; unknown candidate always stock
    max_sources:int=2048
    max_observations:int=4096
    max_snapshot_bytes:int=12*1024*1024
    def __post_init__(self):
        require(all(type(getattr(self,k))is bool for k in ('filter','sidecar','weighting','transport','address_provenance','observation','observe_unknown')),'independent explicit flags')
        require(self.filter_mode in ('preserve','sham')and self.weight_mode in ('adaptive','fixed')and self.weight_control in ('candidate','weight_sham')and self.transport_mode in ('canonical','global_sham'),'declared controls')
        require(type(self.transport_angle)in(float,int)and 0<=self.transport_angle<=.35,'bounded transport angle')
        require(type(self.max_sources)is int and 1<=self.max_sources<=65536 and type(self.max_observations)is int and 1<=self.max_observations<=65536 and type(self.max_snapshot_bytes)is int and 1024<=self.max_snapshot_bytes<=64*1024*1024,'bounded observation/state budget')
    @property
    def digest(self):return sha(canon(asdict(self)))

@dataclass(frozen=True)
class BPEInput:
    source_id:str;revision:int;scheme:str;raw:bytes
    token_ids:tuple[int,...];pieces:tuple[bytes,...]
    def validate(self):
        require(type(self.source_id)is str and 0<len(self.source_id)<=256 and type(self.revision)is int and 0<=self.revision<2**31,'exact source revision')
        require(self.scheme in ('v7','v8')and type(self.raw)is bytes and 0<len(self.raw)<=16384,'declared source-law scheme')
        require(type(self.token_ids)is tuple and 0<len(self.token_ids)<=512 and all(type(i)is int and 0<=i<50257 and i!=50256 for i in self.token_ids),'exact full BPE inventory')
        require(type(self.pieces)is tuple and len(self.pieces)==len(self.token_ids)and all(type(p)is bytes and p for p in self.pieces)and b''.join(self.pieces)==b' '+self.raw,'actual decoded pieces must reconstruct bytes')
        seen={}
        for i,p in zip(self.token_ids,self.pieces):
            require(i not in seen or seen[i]==p,'BPE ID piece inconsistency');seen[i]=p
        return self
    @property
    def raw_sha(self):return sha(self.raw)
    @property
    def digest(self):return sha(canon({'source_id':self.source_id,'revision':self.revision,'scheme':self.scheme,'raw_sha':self.raw_sha,'ids':self.token_ids,'piece_shas':[sha(p)for p in self.pieces]}))

@dataclass(frozen=True)
class FilterPlan:
    point:str
    status:str
    source_sha:str
    stock_ids:tuple[int,...]
    stock_sites:tuple[int,...]
    actual_ids:tuple[int,...]
    actual_sites:tuple[int,...]
    protected_sites:tuple[int,...]
    receipt_bytes:bytes
    digest:str
    @property
    def receipt(self):return json.loads(self.receipt_bytes)

@dataclass(frozen=True)
class Sidecar:
    source_sha:str
    status:str
    query_bytes:bytes
    payload_bytes:bytes
    digest:str
    @property
    def query(self):return np.frombuffer(self.query_bytes,dtype='<f4')
    @property
    def payload(self):return json.loads(self.payload_bytes)

@dataclass(frozen=True)
class ClauseDiagnostic:
    source_sha:str
    payload_bytes:bytes
    preserve_all:bool
    routing_authority:bool
    digest:str
    @property
    def payload(self):return json.loads(self.payload_bytes)

@dataclass(frozen=True)
class WeightPlan:
    point:str
    status:str
    control:str
    source_sha:str
    input_sha:str
    weights_bytes:bytes
    analog_bytes:bytes
    sham_weights_bytes:bytes
    sham_analog_bytes:bytes
    angle_sham_analog_bytes:bytes
    proposal_sha:str|None
    digest:str
    @property
    def weights(self):return np.frombuffer(self.weights_bytes,dtype='<f8')
    @property
    def analog(self):return np.frombuffer(self.analog_bytes,dtype='<f4')

@dataclass(frozen=True)
class Transport:
    source_sha:str
    status:str
    base_sha:str
    query_bytes:bytes
    matched_sham_bytes:bytes
    angle:float
    norm:float
    changed:bool
    direction_sha:str|None
    digest:str
    @property
    def query(self):return np.frombuffer(self.query_bytes,dtype='<f4')
    @property
    def matched_sham(self):return np.frombuffer(self.matched_sham_bytes,dtype='<f4')

@dataclass(frozen=True)
class Address:
    status:str
    source_sha:str
    actual_selected_row:int|None
    pole_sha:str|None
    live_bank_version:int|None
    evidence:str
    output_authority:bool
    digest:str

@dataclass(frozen=True)
class Physical:
    status:str
    payload_bytes:bytes
    digest:str
    @property
    def payload(self):return json.loads(self.payload_bytes)

class _Owner:
    """Ephemeral actual core identity/thread and digest callback; never serialized."""
    def __init__(self,core,digest_fn,provider_sha,evidence):
        require(core is not None and callable(digest_fn)and _hex(provider_sha)and evidence in ('native_adapter','fixture'),'actual owner adapter or explicit fixture')
        self.core=core;self.digest_fn=digest_fn;self.provider_sha=provider_sha;self.evidence=evidence
        self.thread=(os.getpid(),threading.get_ident());self.closed=False
        self.start_sha=self.current()
    def check(self):require(not self.closed and self.thread==(os.getpid(),threading.get_ident()),'live owner/thread scope')
    def current(self):
        self.check();d=self.digest_fn(self.core);require(_hex(d),'actual owner digest callback')
        return d

class CandidateV10:
    def __init__(self,flags=Flags()):
        require(type(flags)is Flags,'exact config flags');self.flags=flags
        self._v7=None;self._v8=None;self._v9=None;self._v9_policy='category';self._v9_scheme=None
        self._owner=None;self._tx=None
        self._sources={};self._history={};self._raw_owner={};self._observations=[]
    def _no_active(self):require(self._owner is None and self._tx is None,'cannot alter candidate inside owner/source transaction')
    def enroll_v7(self,sources,*,seed=0):
        self._no_active();require(self._v7 is None,'single prospective V7 enrollment')
        m=DirectionV7(enabled=True,seed=seed);r=m.enroll(tuple(sources))
        self._budget(v7=m);self._v7=m;return r
    def attach_v7_property(self,bridge):
        self._no_active();require(self._v7 is not None,'V7 direction source enrollment required')
        m=copy.deepcopy(self._v7);m.attach_property(bridge);self._budget(v7=m);self._v7=m
    def configure_v8(self,config=LifecycleConfig()):
        self._no_active();require(self._v8 is None,'single V8 source-law lifecycle')
        m=LifecycleV8(config);self._budget(v8=m);self._v8=m
    def append_v8_window(self,sources,window,**kwargs):
        self._no_active();require(self._v8 is not None,'V8 lifecycle not configured')
        m=copy.deepcopy(self._v8);r=m.append_window(sources,window,**kwargs);self._budget(v8=m);self._v8=m;return r
    def _actual_observed_v8(self,source_id,revision):
        s=self._history.get((source_id,revision))
        require(s is not None and s.scheme=='v8','exact committed V8 source observation')
        evidence=[r for r in self._observations if r['observation_kind']=='actual_adapter_observed_only'
                  and r['physical']['source_id']==source_id and r['physical']['source_revision']==revision
                  and r['physical']['raw_sha']==s.raw_sha and r['physical']['eventful']
                  and r['physical']['evidence']=='native_adapter']
        require(evidence,'no independently recorded actual eventful source observation; fixtures cannot promote')
        return s
    def admit_observed_v8_window(self,assignments,window,**kwargs):
        # Explicit source-only calibration split assignment; never automatically inferred from generation.
        self._no_active()
        from lifecycle_v8 import Source as V8Source
        rows=[]
        for sid,rev,split in assignments:
            require(split in ('fit','cal','observed')and rev==0,'fresh V8 source qualification assignment')
            s=self._actual_observed_v8(sid,rev)
            rows.append(V8Source(s.source_id,s.revision,s.raw,split,window))
        return self.append_v8_window(rows,window,**kwargs)
    def correct_observed_v8(self,source_id,expected_revision,new_revision):
        self._no_active();require(new_revision==expected_revision+1,'exact observed correction revision')
        s=self._actual_observed_v8(source_id,new_revision)
        return self.revise_v8('correct',source_id,expected_revision,s.raw)
    def revise_v8(self,action,source_id,expected_revision,new_raw=None):
        self._no_active();require(self._v8 is not None and action in ('correct','revoke','restore'),'actual source lifecycle action')
        m=copy.deepcopy(self._v8)
        r=m.correct(source_id,expected_revision,new_raw)if action=='correct'else getattr(m,action)(source_id,expected_revision)
        self._budget(v8=m);self._v8=m;return r
    def configure_v9(self,policy='category',config=SalienceConfig(enabled=True),*,inputs=(),scheme='v7'):
        """Rebuild from exact supplied actual TokenInput receipts; no executable imported snapshot."""
        self._no_active();require(self._v9 is None and policy in POLICIES and scheme in ('v7','v8'),'single declared salience policy and source scheme')
        m=POLICIES[policy](config);rows=tuple(inputs)
        for w in rows:
            require((parse_v7(w.raw)if scheme=='v7'else parse_v8(w.raw))is not None,'salience calibration source scheme mismatch')
            m.observe(w)
        if rows:m.fit()
        oldscheme=self._v9_scheme;self._v9_scheme=scheme
        try:self._budget(v9=m)
        except Exception:self._v9_scheme=oldscheme;raise
        self._v9=m;self._v9_policy=policy;return m.summary()
    def _payload(self,*,v7=None,v8=None,v9=None,history=None,observations=None):
        a=self._v7 if v7 is None else v7;b=self._v8 if v8 is None else v8;c=self._v9 if v9 is None else v9
        hist=self._history if history is None else history;obs=self._observations if observations is None else observations
        va=None if a is None else dict(model_sha=a._model_sha,gate=a._gate,source_ledger=[{'id':s.source_id,'revision':s.revision,'raw':s.prompt,'raw_sha':s.digest,'split':s.split}for s in sorted(a._ledger.values(),key=lambda z:z.source_id)],
                    sketches={k:v.receipt()for k,v in a.core.s.items()},sham=[a._perm.tolist(),a._sign.tolist()],property=None if a._property is None else a._property.snapshot(),property_residual_auto_mixed=False)
        vb=None if b is None else b.snapshot()
        vc=None if c is None else dict(scheme=self._v9_scheme,summary=c.summary(),sources=[dict(receipt=w.digest,raw_sha=sha(w.raw),raw=w.raw.decode(),ids=w.token_ids,pieces=[base64.b64encode(x).decode()for x in w.pieces],retained=w.retained,
                    vector_b64=base64.b64encode(w.vector_bytes).decode(),weights_b64=base64.b64encode(w.weight_bytes).decode(),analog_b64=base64.b64encode(w.base_analog_bytes).decode(),evidence=w.evidence,provider=w.provider_sha,owner=w.owner_sha,revision=w.revision,split=w.split,source_id=w.source_id)for w in c._rows])
        return dict(flags=asdict(self.flags),v7=va,v8=vb,v9=vc,observed_source_history=[dict(source=s.source_id,revision=s.revision,scheme=s.scheme,raw=s.raw.decode(),raw_sha=s.raw_sha,bpe_receipt=s.digest,token_ids=s.token_ids,pieces_b64=[base64.b64encode(x).decode()for x in s.pieces])for k,s in sorted(hist.items())],
                    physical_observations=obs,execution_permitted=False,output_authority=False)
    def _budget(self,**kwargs):
        p=self._payload(**kwargs);require(len(canon(p))<=self.flags.max_snapshot_bytes,'logical persistent snapshot budget')
    def snapshot(self):
        p=self._payload();return dict(p,sha256=sha(canon(p)))
    def verify_snapshot(self,snapshot):return type(snapshot)is dict and snapshot==self.snapshot()
    @contextlib.contextmanager
    def owner_scope(self,core,digest_fn,provider_sha,*,evidence='native_adapter'):
        self._no_active();owner=_Owner(core,digest_fn,provider_sha,evidence);self._owner=owner
        try:yield owner
        finally:
            if self._tx is not None:self._tx.closed=True
            self._tx=None;owner.closed=True;self._owner=None
    def begin_source(self,owner,bpe,*,expected_revision=None):
        require(owner is self._owner and self._tx is None,'one actual source per owner scope');owner.check()
        require(type(bpe)is BPEInput,'exact BPE source witness');bpe.validate()
        previous=self._sources.get(bpe.source_id)
        if previous is None:
            require(bpe.revision==0 and expected_revision is None,'new source must begin at revision0')
        elif bpe.revision==previous.revision:
            require(bpe.raw==previous.raw and bpe.scheme==previous.scheme and bpe.digest==previous.digest and expected_revision is None,'exact repeated source')
        else:
            require(expected_revision==previous.revision and bpe.revision==previous.revision+1 and bpe.raw!=previous.raw and bpe.scheme==previous.scheme,'explicit exact source correction')
        require(bpe.raw_sha not in self._raw_owner or self._raw_owner[bpe.raw_sha]==bpe.source_id,'raw evidence belongs to another source')
        tx=SourceTransaction(self,owner,bpe);self._tx=tx;return tx
    def _known(self,bpe):
        f=parse_v7(bpe.raw)if bpe.scheme=='v7'else parse_v8(bpe.raw)
        if f is None:return None,'unknown_grammar',None
        refs={p.identity.text(bpe.raw)for p in f.participants};context=f.situation.text(bpe.raw)
        if bpe.scheme=='v7':
            a=self._v7
            if a is None:return f,'unconfigured_v7',None
            if not refs<=a._refs:return f,'unknown_ref',None
            if context not in a._contexts:return f,'unknown_context',None
            k=v7_key(bpe.raw)
        else:
            a=self._v8
            if a is None:return f,'unconfigured_v8',None
            if not all(r in a.ref_first and r in a.live_ref_counts for r in refs):return f,'unknown_ref',None
            if not any(parse_v8(s.raw).situation.text(s.raw)==context for s,v in a.live.values()):return f,'unknown_context',None
            # Explicitly separate V8 partition; never import V7 core/teacher assumptions.
            k=('V8.literal.property.v1',context,tuple((p.identity.text(bpe.raw),p.measurement.text(bpe.raw),p.kind.text(bpe.raw),p.texture.text(bpe.raw))for p in f.participants),f.query_marker.text(bpe.raw),f.property_marker.text(bpe.raw))
        return f,'known_source',sha(canon(k))
    def _commit(self,tx,physical):
        require(tx is self._tx and tx.owner is self._owner,'active transaction')
        if not self.flags.observation:return 'observation_disabled'
        pending=tx.source_status!='known_source'
        if pending and not(self.flags.observe_unknown and tx.frame is not None):return 'unknown_source_observation_refused'
        bpe=tx.bpe;hist=dict(self._history);obs=list(self._observations)
        if (bpe.source_id,bpe.revision) not in hist:
            require(len(hist)<self.flags.max_sources,'source history capacity');hist[(bpe.source_id,bpe.revision)]=bpe
        require(len(obs)<self.flags.max_observations,'physical observation capacity')
        require(all(x['physical_sha']!=physical.digest and x['physical']['adapter_receipt_sha']!=physical.payload['adapter_receipt_sha']for x in obs),'duplicate actual physical receipt')
        obs.append(dict(physical_sha=physical.digest,physical=physical.payload,source_key_sha=tx.key_sha,
                        enrolled_for_training=False,unqualified_pending=pending,observation_kind='actual_adapter_observed_only'if tx.owner.evidence=='native_adapter'else'fixture_observed_only'))
        self._budget(history=hist,observations=obs)
        self._history=hist;self._observations=obs;self._sources[bpe.source_id]=bpe;self._raw_owner[bpe.raw_sha]=bpe.source_id
        return 'observed_unqualified_pending_no_authority'if pending else'observed_no_training_authority'

class SourceTransaction:
    def __init__(self,controller,owner,bpe):
        self.c=controller;self.owner=owner;self.bpe=bpe;self.owner_before=owner.current();self.closed=False
        self.frame,self.source_status,self.key_sha=controller._known(bpe)
        self.filters={};self.deliveries={};self.weight=None;self.transport=None;self.address=None;self.sidecars=[];self.clauses=[]
    def _check(self):require(not self.closed and self.c._tx is self and self.c._owner is self.owner,'active source transaction');self.owner.check()
    def filter_plan(self,point,stock_ids,stock_sites):
        self._check();require(point in POINTS and point not in self.filters,'one declared source filter point')
        ids=tuple(stock_ids);sites=tuple(stock_sites)
        require(tuple(sorted(set(sites)))==sites and all(type(i)is int and 0<=i<len(self.bpe.token_ids)for i in sites)
                and tuple(self.bpe.token_ids[i]for i in sites)==ids,'exact adapter stock occurrence order')
        actual=ids;actual_sites=sites;protected=();status='disabled_or_stock';r={}
        if self.c.flags.filter:
            if self.source_status!='known_source':status=self.source_status
            else:
                g=_g8();spans=[(s.start,s.end)for p in self.frame.participants for s in(p.identity,p.measurement)]
                try:
                    src=g.source_witness(self.bpe.raw,self.bpe.token_ids,self.bpe.pieces,spans)
                    out,rec=g.choose(src,list(ids),self.c.flags.filter_mode)
                    require(tuple(rec['stock_sites'])==sites,'actual stock sites inconsistent with G8 selection')
                    protected=tuple(rec['protected_sites']);r=rec
                    if rec['status']=='qualified':actual=tuple(out);actual_sites=tuple(rec['actual_sites']);status='qualified_g8_'+self.c.flags.filter_mode
                    else:status='g8_no_matched_budget_or_missing'
                except (RuntimeError,ValueError,TypeError):
                    actual=ids;actual_sites=sites;status='g8_occurrence_or_budget_refused'
        fields=dict(point=point,status=status,source_sha=self.bpe.raw_sha,stock_ids=ids,stock_sites=sites,actual_ids=actual,actual_sites=actual_sites,protected_sites=protected)
        rb=canon(r);p=FilterPlan(**fields,receipt_bytes=rb,digest=sha(canon(dict(fields,receipt_sha=sha(rb)))))
        self.filters[point]=p;return p
    def sidecar_plan(self,base_query):
        self._check();base=_bytes64(base_query);status='disabled_or_stock';p={}
        if self.c.flags.sidecar:
            if self.source_status!='known_source':status=self.source_status
            elif self.bpe.scheme=='v7':
                r=self.c._v7.direction(self.bpe.raw)
                status=r.status
                p=dict(scheme='v7',direction_sha=r.digest,raw_geometry_b64=None if r.raw_geometry_bytes is None else base64.b64encode(r.raw_geometry_bytes).decode(),
                       unit_direction_b64=None if r.direction_bytes is None else base64.b64encode(r.direction_bytes).decode(),anchor_sha=r.anchor_sha,
                       property_residual_b64=None if r.property_residual_bytes is None else base64.b64encode(r.property_residual_bytes).decode(),property_residual_auto_mixed=False)
            else:
                r=self.c._v8.sidecar(self.bpe.raw,np.frombuffer(base,dtype='<f4'));require(r.vector_bytes==base,'V8 sidecar changed native query')
                status=r.payload['status'];p=dict(scheme='v8',receipt_sha=r.digest,observed=r.payload)
        pb=canon(p);r=Sidecar(self.bpe.raw_sha,status,base,pb,sha(canon([self.bpe.digest,status,sha(base),sha(pb)])))
        self.sidecars.append(r.digest);return r
    def diagnose_clauses(self,actual_spans):
        """Actual adapter byte spans, finite grammar diagnostic only.
        Never drops, reorders, selects poles or infers that a second event is a query.
        Unsupported multi-event syntax remains untyped; preserve all actual clauses.
        """
        self._check();spans=tuple(tuple(s)for s in actual_spans)
        require(spans and all(len(s)==2 and type(s[0])is int and type(s[1])is int and 0<=s[0]<s[1]<=len(self.bpe.raw)for s in spans)
                and all(a[1]<=b[0]for a,b in zip(spans,spans[1:])),'exact ordered non-overlapping adapter clause byte spans')
        intervals=[];i=0
        for p in self.bpe.pieces:intervals.append((i,i+len(p)));i+=len(p)
        records=[];f=self.frame
        for a,b in spans:
            raw=self.bpe.raw[a:b];l=a+len(raw)-len(raw.lstrip());r=b-(len(raw)-len(raw.rstrip()))
            kind='unknown_or_untyped_clause'
            if f is not None and l<r:
                q=f.question
                if q.start<=l and r<=q.end:kind='literal_task_query_only'
                elif l<q.start<r:kind='mixed_event_and_task'
                elif r<=q.start:
                    witnessed=[s for p in f.participants for s in (p.name,p.identity,p.measurement,p.kind,p.texture,p.role_marker)]
                    if any(s.start<r and s.end>l for s in witnessed):kind='observed_entity_event_clause'
                    elif f.situation.start<=l and r<=f.situation.end:kind='literal_context_only'
                    else:kind='untyped_event_body_fragment'
            indices=tuple(i for i,(l0,r0)in enumerate(intervals)if l0<b+1 and r0>a+1)
            records.append(dict(span=(a,b),raw_sha=sha(raw),literal=raw.decode('utf-8','strict'),kind=kind,full_occurrence_indices=indices))
        p=canon(dict(source_sha=self.bpe.raw_sha,clauses=records,scope='grammar-witnessed diagnostic only; no native clause routing',preserve_all=True,routing_authority=False))
        receipt=ClauseDiagnostic(self.bpe.raw_sha,p,True,False,sha(p));self.clauses.append(receipt.digest);return receipt
    def weight_plan(self,point,token_input):
        self._check();require(self.weight is None and point in self.filters and type(token_input)is TokenInput,'actual filter/weight join')
        w=token_input;w.validate();f=self.filters[point]
        require(w.source_id==self.bpe.source_id and w.revision==self.bpe.revision and w.raw==self.bpe.raw and w.token_ids==self.bpe.token_ids and w.pieces==self.bpe.pieces and w.retained==f.actual_sites,'exact actual retained occurrence join')
        # Weighting may never reinterpret fixture evidence as actual native input.
        owner_match=w.owner_sha==self.owner.current() and w.provider_sha==self.owner.provider_sha and (
            (w.evidence=='native_adapter'and self.owner.evidence=='native_adapter')or(w.evidence=='synthetic_fixture'and self.owner.evidence=='fixture'))
        status='disabled_or_stock';a=w.weight_bytes;q=w.base_analog_bytes;b=a;z=q;t=q;proposal=None
        if self.c.flags.weighting:
            if not owner_match:status='owner_provider_or_evidence_refused'
            elif self.source_status!='known_source':status=self.source_status
            elif self.c._v9 is None:status='unconfigured_salience'
            elif self.c._v9_scheme!=self.bpe.scheme:status='incompatible_salience_scheme'
            else:
                p=self.c._v9.propose(w,self.c.flags.weight_mode);status=p.status
                a=p.weight_bytes;q=p.analog_bytes;b=p.weight_sham_bytes;z=p.weight_sham_analog_bytes;t=p.angle_sham_analog_bytes;proposal=p.digest
                if self.c.flags.weight_control=='weight_sham'and p.status=='bounded_source_salience':a=b;q=z;status='matched_positive_weight_sham'
        fields=dict(point=point,status=status,control=self.c.flags.weight_control,source_sha=self.bpe.raw_sha,input_sha=w.digest,proposal_sha=proposal)
        self.weight=WeightPlan(**fields,weights_bytes=a,analog_bytes=q,sham_weights_bytes=b,sham_analog_bytes=z,angle_sham_analog_bytes=t,
            digest=sha(canon(dict(fields,weight=sha(a),analog=sha(q),sham_weight=sha(b),sham_analog=sha(z),angle_sham=sha(t)))))
        return self.weight
    def transport_plan(self,actual_base_query):
        self._check();require(self.transport is None,'one actual transport seam')
        base=_bytes64(actual_base_query);q=np.frombuffer(base,dtype='<f4').astype(float);norm=float(np.linalg.norm(q))
        out=base;sh=base;theta=0.;status='disabled_or_stock';direction=None
        if self.c.flags.transport:
            if self.source_status!='known_source':status=self.source_status
            elif self.bpe.scheme!='v7':status='incompatible_v8_property_sidecar_no_transport'
            else:
                a=self.c._v7.direction(self.bpe.raw,'canonical');b=self.c._v7.direction(self.bpe.raw,'global_sham')
                if a.direction is None or b.direction is None:status='unqualified_v7_direction'
                elif norm<=1e-12 or self.c.flags.transport_angle==0:status='degenerate_or_zero_angle'
                else:
                    u=q/norm;x=a.direction.astype(float);y=b.direction.astype(float)
                    tx=x-(x@u)*u;ty=y-(y@u)*u
                    if min(np.linalg.norm(tx),np.linalg.norm(ty))<=1e-10:status='degenerate_matched_tangent'
                    else:
                        angle=self.c.flags.transport_angle
                        def move(t):return np.asarray(norm*(math.cos(angle)*u+math.sin(angle)*t/np.linalg.norm(t)),dtype='<f4')
                        aa,bb=move(tx),move(ty)
                        for v in (aa,bb):
                            vn=v.astype(float);require(abs(np.linalg.norm(vn)-norm)<=1e-6*max(1.,norm)
                                and abs(math.acos(float(np.clip((vn@u)/np.linalg.norm(vn),-1,1)))-angle)<=1e-6,'matched physical angle/norm')
                        chosen=a if self.c.flags.transport_mode=='canonical'else b
                        out=aa.tobytes()if self.c.flags.transport_mode=='canonical'else bb.tobytes();sh=bb.tobytes()
                        theta=angle;status='qualified_v7_'+self.c.flags.transport_mode;direction=chosen.digest
        fields=dict(source_sha=self.bpe.raw_sha,status=status,base_sha=sha(base),angle=theta,norm=float(np.linalg.norm(np.frombuffer(out,dtype='<f4').astype(float))),changed=out!=base,direction_sha=direction)
        self.transport=Transport(**fields,query_bytes=out,matched_sham_bytes=sh,digest=sha(canon(dict(fields,query=sha(out),matched_sham=sha(sh)))))
        return self.transport
    def accept_cleanup(self,g7,actual_selected_object):
        """Actual live G7 cleanup certificate only. No external row number or serialized proof accepted.
        Metadata only: V10 never routes output/apical state by this row.
        """
        self._check();row=None;pole=None;version=None;status='disabled_or_stock'
        if self.c.flags.address_provenance:
            if self.source_status!='known_source':status=self.source_status
            elif self.transport is not None and self.transport.changed:status='transport_invalidates_selected_address'
            elif type(g7).__name__!='AddressProvenance'or _file_sha(g7)!=G7_SHA:status='not_actual_g7_live_certificate'
            else:
                try:
                    require(type(g7.witness).__name__=='Witness'and _file_sha(g7.witness)==WITNESS_SHA,'actual pinned G7 witness')
                    g7.check();require(g7.core is self.owner.core and g7.source_sha==self.bpe.raw_sha,'exact owner/source')
                    require(g7.selected is not None and g7.prepared is actual_selected_object and g7.selected[0]is actual_selected_object,'actual selected/prepared object identity')
                    r=g7.valid();require(type(r)is int and r==g7.selected[1]and g7.witness.selected_row(actual_selected_object)==r,'actual live selected row certificate')
                    array=actual_selected_object.detach().cpu().contiguous().numpy()
                    pole=sha(_bytes64(array));row=r;version=int(g7.ro.w_ca3_attractors._version)
                    status='actual_g7_selected_object_telemetry_only'if self.owner.evidence=='native_adapter'else'fixture_g7_selected_object_telemetry_only'
                except (ValueError,RuntimeError,TypeError,AttributeError,IndexError):
                    row=None;pole=None;version=None;status='stale_or_wrong_g7_certificate'
        fields=dict(status=status,source_sha=self.bpe.raw_sha,actual_selected_row=row,pole_sha=pole,live_bank_version=version,evidence=self.owner.evidence,output_authority=False)
        self.address=Address(**fields,digest=sha(canon(fields)));return self.address
    def record_delivery(self,point,actual_ids,actual_sites):
        self._check();require(point in self.filters and point not in self.deliveries,'one actual delivery per planned point')
        f=self.filters[point];ids=tuple(actual_ids);sites=tuple(actual_sites)
        require(ids==f.actual_ids and sites==f.actual_sites,'actual delivered token occurrence plan mismatch')
        p=dict(point=point,actual_ids=ids,actual_sites=sites,filter_sha=f.digest)
        self.deliveries[point]=dict(p,digest=sha(canon(p)))
        return copy.deepcopy(self.deliveries[point])
    def physical_receipt(self,*,point,actual_ids,actual_sites,actual_query,tick_before,tick_after,eventful,adapter_receipt_sha,
                         actual_pretemporal_analog=None,actual_weights=None):
        """Actual source seam receipt supplied by native adapter; not itself physical authentication."""
        self._check();require(point in self.filters and self.transport is not None,'actual filter and transport seam plans required')
        require(_hex(adapter_receipt_sha)and type(eventful)is bool and type(tick_before)is int and type(tick_after)is int and 0<=tick_before<=tick_after and (not eventful or tick_after>tick_before),'actual physical telemetry fields')
        f=self.filters[point];ids=tuple(actual_ids);sites=tuple(actual_sites)
        require(ids==f.actual_ids and sites==f.actual_sites,'actual delivered token occurrence plan mismatch')
        if point not in self.deliveries:self.record_delivery(point,ids,sites)
        require(set(self.deliveries)==set(self.filters),'unverified planned source filter delivery')
        q=_bytes64(actual_query);require(q==self.transport.query_bytes,'actual delivered query mismatch')
        pre=None;wb=None
        if self.weight is not None:
            require(actual_weights is not None,'actual delivered positive weight bytes required')
            actual_w=np.asarray(actual_weights);require(actual_w.dtype.kind=='f'and actual_w.shape==self.weight.weights.shape and np.isfinite(actual_w).all(),'actual delivered weight shape')
            wb=np.asarray(actual_w,dtype='<f8').tobytes();require(wb==self.weight.weights_bytes,'actual delivered weight vector mismatch')
            require(actual_pretemporal_analog is not None and self.weight.point==point,'actual separate pre-temporal weight output receipt')
            pre=_bytes64(actual_pretemporal_analog)
            require(np.max(np.abs(np.frombuffer(pre,dtype='<f4')-np.frombuffer(self.weight.analog_bytes,dtype='<f4')))<=2e-6,'actual pre-temporal weighted analog mismatch')
        after=self.owner.current()
        # Prior cleanup certificate only telemetry; if transport changed q, no final address attestation.
        ad=self.address if self.address is not None and not self.transport.changed and self.address.pole_sha==sha(q)else None
        payload=dict(source_id=self.bpe.source_id,source_revision=self.bpe.revision,raw_sha=self.bpe.raw_sha,bpe_receipt=self.bpe.digest,source_status=self.source_status,source_key_sha=self.key_sha,
                     owner_before=self.owner_before,owner_after=after,provider_sha=self.owner.provider_sha,evidence=self.owner.evidence,point=point,actual_ids=ids,actual_sites=sites,
                     delivered_query_sha=sha(q),delivered_query_b64=base64.b64encode(q).decode(),pretemporal_analog_sha=None if pre is None else sha(pre),pretemporal_analog_b64=None if pre is None else base64.b64encode(pre).decode(),actual_weights_b64=None if wb is None else base64.b64encode(wb).decode(),filter_sha=f.digest,weight_sha=None if self.weight is None else self.weight.digest,
                     transport_sha=self.transport.digest,sidecar_sha=self.sidecars,clause_diagnostics=self.clauses,all_filter_deliveries=self.deliveries,all_filter_plans={k:{'digest':p.digest,'stock_ids':p.stock_ids,'stock_sites':p.stock_sites,'actual_ids':p.actual_ids,'actual_sites':p.actual_sites,'protected_sites':p.protected_sites,'status':p.status,'g8_receipt':p.receipt}for k,p in self.filters.items()},actual_cleanup_telemetry=None if ad is None else asdict(ad),
                     tick_before=tick_before,tick_after=tick_after,eventful=eventful,adapter_receipt_sha=adapter_receipt_sha,
                     output_authority=False,training_authority=False)
        pb=canon(payload);receipt=Physical('actual_adapter_receipt'if self.owner.evidence=='native_adapter'else'fixture_receipt',pb,sha(pb))
        result=self.c._commit(self,receipt)
        self.closed=True;self.c._tx=None
        return receipt,result
