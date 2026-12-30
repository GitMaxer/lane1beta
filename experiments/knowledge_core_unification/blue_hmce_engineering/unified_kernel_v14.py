"""Blue V14 owner-scoped opt-in integration of frozen components.
No new native owner, no runtime source edits, no default actuation.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import asyncio,base64,contextlib,functools,inspect,json,math,threading,os,sys
from types import MappingProxyType
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=HERE.parent
for p in (BASE/'next_native',BASE/'blue_hmce_native',BASE/'blue_hmce_research'):sys.path.insert(0,str(p))
import numpy as np
from typed_geometry import require,sha,canon
from candidate_v10 import CandidateV10,Flags,BPEInput
from native_read_v11 import NativeReadScope,bpe_from_actual,provider_digest,FLAT_SHA
from acquisition_v12 import ResidualModel,Join,h,vec
from packed_bridge_v13 import Shape,byte_sha
from packed_batch_v13b import BoundedBatchBridge
from crossed_v7 import Source,parse as parse_v7
import run_native as rn
from chronology_native_bridge import ChronologyScope
from chronology_transition import observation_from_receipts,paired_physical_audit
from packed_chronology_v14 import fit_packed_detached,unit as pole_unit
from run_acquisition_v12b import train as ordinary_train, BareScope
from passive_acquisition_v12c import PassiveScope,source_scope_no_reencode
EOS=50256

@dataclass(frozen=True)
class Policy:
    source:str='stock' # stock / observe / preserve / sham
    sidecar:bool=False
    learning:str='off' # off / observe / matched / residual / deranged
    chronology:str='off' # off / observe / packed_detached
    max_sources:int=2048
    max_records:int=4096
    max_ledger_bytes:int=8*1024*1024
    def __post_init__(self):
        require(self.source in ('stock','observe','preserve','sham')and type(self.sidecar)is bool and
                self.learning in ('off','observe','matched','residual','deranged')and self.chronology in ('off','observe','packed_detached'),'explicit independent experimental policy')
        require(type(self.max_sources)is int and 1<=self.max_sources<=65536 and type(self.max_records)is int and 1<=self.max_records<=65536 and
                type(self.max_ledger_bytes)is int and 4096<=self.max_ledger_bytes<=64*1024*1024,'bounded append-only ledger')
    @property
    def digest(self):return sha(canon(asdict(self)))
    @property
    def read_digest(self):return sha(canon({'source':self.source,'sidecar':self.sidecar,'transport':False,'weighting':False,'chronology':self.chronology}))
RESERVED={
 'G12_precleanup_admission':{'enabled':False,'stage':'prospective separate positive actual native cleanup and new cue authority; not a retrieved row'},
 'G14_score_context':{'enabled':False,'stage':'prospective separate context/score evidence; never injected logits or teacher answers'},
 'V9_weighting':{'enabled':False,'stage':'no verified native delivered weight seam'},
 'V11_post_transport':{'enabled':False,'stage':'separate actual parity/effect qualification before composition'},
 'G7_row_provenance':{'enabled':False,'stage':'actual live certificate required; no row authority'},
 'V13_native_transition_transport':{'enabled':False,'stage':'actual ordered source observation, independent packed CAL and native intervention qualification required'},
 'R14_uncertainty_sidecar':{'enabled':False,'stage':'native source type/branch witness and independent proper-score CAL absent; detached hypothesis distribution only, never token/logit/row authority'},
}

def pins():
    p=json.loads((HERE/'V14_SOURCE_PINS.json').read_text())
    for k,v in p.items():require(sha((BASE/k).read_bytes())==v,'exact frozen component '+k)
    return p
def current_task():
    try:return asyncio.current_task()
    except RuntimeError:return None
def _hex(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def _exact_shape_bytes(row,n=64):
    b=base64.b64decode(row['b64'],validate=True)
    require(row['shape']==[n]and row['dtype']=='float32'and sha(b)==row['sha256']and len(b)==4*n,'exact physical float32 bytes')
    require(np.isfinite(np.frombuffer(b,dtype='<f4')).all(),'finite actual tensor');return b
@dataclass(frozen=True)
class SourceSpec:
    kind:str;source_id:str;revision:int;raw:bytes;split:str;packet:bytes;v7:Source|None
    @property
    def raw_sha(self):return sha(self.raw)
    @property
    def digest(self):return sha(canon(dict(kind=self.kind,source=self.source_id,revision=self.revision,raw_sha=self.raw_sha,split=self.split,packet_sha=sha(self.packet))))
    @property
    def chronology_packet(self):return json.loads(self.packet)if self.kind=='chronology'else None
@dataclass(frozen=True)
class Stamp:
    owner_sha:str;w_sha:str;tick:int;provider_sha:str
@dataclass(frozen=True)
class Evidence:
    source_id:str;revision:int;source_sha:str;occurrence_sha:str;policy_sha:str;before:Stamp;after:Stamp
    observation_sha:str;first_read:bytes|None;physical_sha:str|None;eventful:bool;actual:bool;kind:str;scope_status:str
    @property
    def digest(self):
        return sha(canon(dict(source=self.source_id,revision=self.revision,source_sha=self.source_sha,occurrence=self.occurrence_sha,policy=self.policy_sha,
                       before=asdict(self.before),after=asdict(self.after),observation=self.observation_sha,first_read_sha=None if self.first_read is None else sha(self.first_read),
                       physical_sha=self.physical_sha,eventful=self.eventful,actual=self.actual,kind=self.kind,status=self.scope_status)))
class Ledger:
    def __init__(self,max_records,max_bytes):
        self.rows=[];self.bytes=0;self.max_records=max_records;self.max_bytes=max_bytes;self.head='0'*64
    def append(self,stage,**payload):
        row=dict(stage=stage,previous=self.head,index=len(self.rows),**payload)
        body=canon(row);digest=sha(body);record=canon(dict(row,receipt_sha=digest))
        require(len(self.rows)<self.max_records and self.bytes+len(record)<=self.max_bytes,'bounded V14 ledger')
        self.rows.append(record);self.bytes+=len(record);self.head=digest;return digest
    def reserve(self,n=3,b=65536):require(len(self.rows)+n<=self.max_records and self.bytes+b<=self.max_bytes,'bounded source transaction ledger reserve')
    def snapshot(self):return dict(head=self.head,bytes=self.bytes,rows=[json.loads(r)for r in self.rows])
    def verify(self,snap):
        if type(snap)is not dict:return False
        head='0'*64;size=0
        try:
            for i,r in enumerate(snap['rows']):
                q=dict(r);h0=q.pop('receipt_sha')
                if q['previous']!=head or q['index']!=i or sha(canon(q))!=h0:return False
                size+=len(canon(r));head=h0
            return head==snap['head']==self.head and size==snap['bytes']==self.bytes and len(snap['rows'])==len(self.rows)
        except (KeyError,ValueError,TypeError):return False
@dataclass(frozen=True,init=False)
class Runtime:
    """Actual pinned imports only; does not instantiate a native organism."""
    pins:object;torch:object;Flat:object;Pair:object;GenerationCase:object;score_raw:object;nr:object;observe:object;runtime_sha:str
    def __init__(self,repo,assets):
        object.__setattr__(self,'pins',MappingProxyType(pins()))
        vals=rn.ar.source(Path(repo).resolve(),Path(assets).resolve())
        for k,v in zip(('torch','Flat','Pair','GenerationCase','score_raw','nr','observe'),vals):object.__setattr__(self,k,v)
        object.__setattr__(self,'runtime_sha',rn.ar.RUNTIME)

class Kernel:
    """Private component facade, fixed lifetime policy. Owner/task/thread/PID
    lease guards public ordinary API misuse, not adversarial Python reflection.
    Frozen V11 insists on exact CandidateV10 type; Wave7 subclass cannot be
    supplied to it. Instead the owner coordinator privately contains V10.
    """
    def __init__(self,policy=Policy(),*,seed=0):
        require(type(policy)is Policy,'exact V14 policy');self._policy=policy;self._seed=seed;self._registry={};self._raw_owner={};self._enrollment=();self._candidate=None;self._stock_candidate=None
        self._ledger=Ledger(policy.max_records,policy.max_ledger_bytes);self._owner=None;self._bound_core=None;self._v7_stale=False;self._v7_qualified=False
        self._lock=threading.RLock();self._phase='idle';self._config_task=None
        # These are not caller flags. Single-seam native V11 and V12c have
        # not passed actual independent owner qualification as of assembly.
        self._native_filter_gate=False;self._native_passive_gate=False;self._native_active_credit_gate=False
        self._ledger.append('kernel_created',policy=asdict(policy),policy_sha=policy.digest,reserved=RESERVED,output_authority=False)
    @property
    def policy(self):return self._policy
    @property
    def seed(self):return self._seed
    @property
    def registry(self):return MappingProxyType(self._registry)
    @property
    def enrollment(self):return self._enrollment
    def status(self):
        return dict(policy=asdict(self._policy),owner_scope=self._phase,source_count=len(self._registry),native_source_filter_qualified=self._native_filter_gate,
                    native_passive_writer_qualified=self._native_passive_gate,native_active_credit_qualified=self._native_active_credit_gate,reserved=json.loads(canon(RESERVED)))
    def source_inventory(self):
        return [dict(kind=s.kind,source=s.source_id,revision=s.revision,raw=s.raw.decode(),raw_sha=s.raw_sha,source_sha=s.digest,split=s.split)for s in self._registry.values()]
    def ledger_snapshot(self):return self._ledger.snapshot()
    def verify_ledger(self,snap):return self._ledger.verify(snap)
    @contextlib.contextmanager
    def _configuration(self):
        require(self._lock.acquire(blocking=False),'competing owner/config lease')
        entered=False
        try:
            require(self._phase=='idle','live/opening owner prohibits registration/configuration')
            self._phase='configuring';self._config_task=current_task();entered=True
            yield
        finally:
            if entered:self._phase='idle';self._config_task=None
            self._lock.release()
    def _register(self,s):
        require(self._phase=='configuring'and self._config_task is current_task(),'exact configuration lease');prev=self._registry.get(s.source_id)
        require(type(s.source_id)is str and len(s.source_id)<=256 and 0<len(s.raw)<=16384 and type(s.revision)is int and s.revision>=0,'bounded exact source')
        require(s.raw_sha not in self._raw_owner or self._raw_owner[s.raw_sha]==s.source_id,'raw evidence alias forbidden')
        if prev is None:require(s.revision==0 and len(self._registry)<self._policy.max_sources,'initial revision0')
        else:require(s.revision==prev.revision+1 and s.kind==prev.kind and s.split==prev.split and s.raw_sha!=prev.raw_sha,'explicit monotonic changed source revision')
        self._ledger.append('source_registered',kind=s.kind,source=s.source_id,revision=s.revision,raw_sha=s.raw_sha,source_sha=s.digest,split=s.split,
                           previous_revision=None if prev is None else prev.revision,no_reconstructed_source=True)
        self._registry[s.source_id]=s;self._raw_owner[s.raw_sha]=s.source_id
        if prev is not None and s.source_id in self._enrollment:self._v7_stale=True
    def register_v7(self,s):
        with self._configuration():
            require(type(s)is Source and s.split in ('fit','cal','heldout'),'V7 literal source type/split')
            self._register(SourceSpec('v7',s.source_id,s.revision,s.raw,s.split,b'',s))
    def register_chronology(self,row):
        with self._configuration():
            require(type(row)is dict and type(row.get('raw'))is str and sha(row['raw'].encode())==row['raw_sha']and row['split']in ('fit','cal','heldout'),'exact R10 source packet')
            require(not any(k in row for k in ('target','answer','response','teacher','response_ids')),'source-only chronology packet')
            packet=json.loads((BASE/'blue_hmce_research/R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text())
            require(any(canon(q)==canon(row)for q in packet['rows']),'exact frozen independently source-split chronology inventory')
            self._register(SourceSpec('chronology',row['source_id'],int(row.get('revision',0)),row['raw'].encode(),row['split'],canon(row),None))
    def enroll_v7(self,ids):
        with self._configuration():
            ids=tuple(ids);require(len(set(ids))==len(ids)and ids,'unique source-only FIT/CAL enrollment')
            ss=[self._registry[i]for i in ids];require(all(s.kind=='v7'and s.split in ('fit','cal')and parse_v7(s.raw)is not None and s.revision==0 for s in ss),'V11 unchanged source revision source-only fit/cal')
            c=CandidateV10(Flags(filter=self._policy.source in ('preserve','sham'),filter_mode='sham'if self._policy.source=='sham'else'preserve',sidecar=self._policy.sidecar,observation=False))
            stock=CandidateV10(Flags(sidecar=self._policy.sidecar,observation=False))
            r=c.enroll_v7([s.v7 for s in ss],seed=self._seed);r0=stock.enroll_v7([s.v7 for s in ss],seed=self._seed)
            require(r==r0,'same source geometry active and stock monitor')
            self._ledger.append('v7_enrollment',qualified=r['qualified'],source_ids=ids,source_geometry_sha=c.snapshot()['sha256'],read_policy_sha=self._policy.read_digest)
            self._candidate=c;self._stock_candidate=stock;self._enrollment=ids;self._v7_stale=False;self._v7_qualified=bool(r['qualified'])
            return r
    @contextlib.contextmanager
    def owner_scope(self,core,*,runtime=None,fixture_digest=None,fixture_provider=None):
        require(self._lock.acquire(blocking=False),'competing owner/config lease');entered=False;lease=None
        try:
            require(self._phase=='idle'and self._owner is None,'competing or reentrant owner/config lease')
            self._phase='opening';entered=True
            fixture=runtime is None
            if fixture:require(callable(fixture_digest)and _hex(fixture_provider),'explicit synthetic fixture')
            else:
                require(type(runtime)is Runtime and type(core)is runtime.Flat and sha(Path(inspect.getsourcefile(type(core))).read_bytes())==FLAT_SHA,'exact actual Flat owner/runtime')
                require(fixture_digest is None and fixture_provider is None,'no fixture evidence in native owner')
            require(self._bound_core is None or self._bound_core is core,'one actual owner object for candidate lifetime; fresh kernel across independent owners')
            lease=Owner(self,core,runtime,fixture_digest,fixture_provider);self._owner=lease
            self._ledger.append('owner_begin',owner=asdict(lease.stamp()),fixture=fixture,runtime=None if fixture else runtime.runtime_sha,policy_sha=self._policy.digest)
            self._bound_core=core;self._phase='live'
            yield lease
        finally:
            try:
                if entered and lease is not None:
                    require(not lease._active,'no leaked source turn')
                    self._ledger.append('owner_end',fixture=lease.fixture,owner=asdict(lease.stamp()),native_acquisition_authority=False)
            finally:
                if entered:
                    if lease is not None:lease._closed=True
                    self._owner=None;self._phase='idle'
                self._lock.release()

class Capture:
    def __init__(self,s,before,effective,fixture):
        self.s=s;self.before=before;self.effective=effective;self.fixture=fixture;self.events=None;self.scope=None;self.logs=[];self.eventful=False;self.fin=None;self.tick_after=None
    def changed(self):
        return any(r['stage']=='v11_filter_plan'and r['stock_ids']!=r['actual_ids']for r in self.logs)
    def physical_sha(self):
        if self.fin is not None and self.fin.get('stage')=='v11_physical_receipt':return self.fin['physical_sha']
        if self.events is None or self.tick_after is None:return None
        # Cap-only stock physical receipt distinct from joined V11 delivery.
        return sha(canon({'fixture':self.fixture,'source':self.s.raw_sha,'events':[x for x in self.events if x['stage']in ('raw_query','selected_query','preparation','physical','stimulus_vector','ca3_cleanup')]}))

class Owner:
    def __init__(self,k,core,runtime,fixture_digest,fixture_provider):
        self._k=k;self._core=core;self._runtime=runtime;self._fixture=runtime is None;self._digest=fixture_digest if self.fixture else runtime.nr.digest
        self._provider_sha=fixture_provider if self.fixture else provider_digest(core,runtime.nr,runtime.runtime_sha)
        self._thread=(os.getpid(),threading.get_ident());self._task=current_task();self._active=False;self._closed=False;self._occ={};self._reads={};self._teachers={};self._chron={};self._cal=None;self._trained=False;self._transition=None
    @property
    def k(self):return self._k
    @property
    def core(self):return self._core
    @property
    def runtime(self):return self._runtime
    @property
    def fixture(self):return self._fixture
    @property
    def provider(self):return self._provider_sha
    @property
    def digest(self):return self._digest
    def _own(self,allow_closed=False):
        require(self._thread==(os.getpid(),threading.get_ident())and self._task is current_task()and (not self._closed or allow_closed),'live exact native owner/thread')
        if not allow_closed:require(self.k._owner is self,'one owner-scoped kernel')
    def stamp(self,allow_closed=False):
        self._own(allow_closed);q=self.digest(self.core)
        if self.fixture:
            w=getattr(getattr(self.core,'spiking_language_loop',None),'w_projector',None);wsha=h(w)if w is not None else sha(b'fixture-no-native-W')
        else:wsha=self.runtime.nr.data_sha256(self.core.spiking_language_loop.w_projector)
        require(_hex(q)and _hex(wsha)and type(self.core.chemistry.tick)is int,'exact owner stamp')
        return Stamp(q,wsha,int(self.core.chemistry.tick),self.provider)
    def _provider(self):
        self._own()
        if not self.fixture:require(provider_digest(self.core,self.runtime.nr,self.runtime.runtime_sha)==self.provider,'native VSA provider identity changed')
    def preflight(self):
        """Actual source BPE cache fill before first source operation, no training or query."""
        self._own();require(not self._active and not self._occ,'single preflight per owner lease')
        before=self.stamp();temp={}
        for s in self.k.registry.values():
            if s.kind=='v7':
                b=bpe_from_actual(self.core,s.v7);temp[s.source_id]=b
            else:
                p=s.chronology_packet;actual=list(self.core.encode_text(p['raw']))
                require(actual==p['bpe']['ids'],'actual full R10 BPE parity')
                from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
                pieces=tuple(bytes(_GPT2_BYTE_DECODER[c]for c in self.core._id_to_token_raw[t])for t in actual)
                require(b''.join(pieces)==b' '+s.raw,'exact chronology source BPE bytes')
                for e in (*p['events'],p['query']):require(list(self.core.encode_text(e['span']['literal']))==e['standalone_expected_bpe']['ids'],'actual standalone BPE parity')
                temp[s.source_id]=sha(canon({'source':s.digest,'ids':actual,'piece_shas':[sha(x)for x in pieces]}))
        after=self.stamp();require(before.w_sha==after.w_sha and before.tick==after.tick,'preflight no W or clock change')
        self.k._ledger.append('actual_source_preflight',fixture=self.fixture,owner_before=asdict(before),owner_after=asdict(after),
                            occurrences=[dict(source=s,receipt=temp[s].digest if type(temp[s])is BPEInput else temp[s])for s in sorted(temp)])
        self._occ=temp
    def source_occurrence_receipts(self):
        self._own();out=[]
        for sid,o in sorted(self._occ.items()):
            s=self._spec(sid)
            if type(o)is BPEInput:
                out.append(dict(source=sid,revision=s.revision,source_sha=s.raw_sha,occurrence_sha=o.digest,ids=list(o.token_ids),pieces_b64=[base64.b64encode(b).decode()for b in o.pieces],evidence='fixture'if self.fixture else'native_tokenizer_preflight'))
            else:
                p=s.chronology_packet;out.append(dict(source=sid,revision=s.revision,source_sha=s.raw_sha,occurrence_sha=o,ids=p['bpe']['ids'],pieces_b64=p['bpe']['pieces_b64'],evidence='fixture'if self.fixture else'native_tokenizer_preflight'))
        return out
    def _occ_sha(self,sid):
        o=self._occ[sid];return o.digest if type(o)is BPEInput else o
    def _spec(self,sid):
        require(sid in self._occ and sid in self.k.registry,'actual source preflight required')
        s=self.k.registry[sid];o=self._occ[sid]
        if s.kind=='v7':require(type(o)is BPEInput and o.raw==s.raw and o.revision==s.revision,'exact unchanged preflight source revision')
        return s
    def _effective(self,s,force_stock=False):
        p=self.k.policy
        if force_stock:return 'stock_fallback'
        if s.kind=='chronology':return 'chronology_observe'if p.chronology!='off'and s.revision==0 else'stock'
        requested=p.source!='stock'or p.sidecar
        if not requested:return 'stock'
        if self.k._candidate is None or not self.k._v7_qualified or self.k._v7_stale or s.revision!=0:return 'stock_unqualified_source_revision_or_enrollment'
        if not self.fixture and p.source in ('preserve','sham')and not self.k._native_filter_gate:return 'v11_stock_monitor_filter_unqualified'
        return 'v11'
    @contextlib.contextmanager
    def _capture(self,s,force_stock=False,outer_start=None):
        self._own();self._provider();self.k._ledger.reserve();require(not self._active,'single non-overlapping native source transaction')
        live_before=self.stamp();before=live_before if outer_start is None else outer_start
        require(live_before.w_sha==before.w_sha and live_before.tick==before.tick and live_before.provider_sha==before.provider_sha,'actual capture begins at same W/tick/provider; evaluation policy may alter live digest')
        effective=self._effective(s,force_stock);c=Capture(s,before,effective,self.fixture);c.capture_before=live_before;self._active=True
        try:
            with contextlib.ExitStack()as outer:
                if effective in ('v11','v11_stock_monitor_filter_unqualified'):
                    selected_candidate=self.k._stock_candidate if effective=='v11_stock_monitor_filter_unqualified'else self.k._candidate
                    c.scope=outer.enter_context(NativeReadScope(self.core,selected_candidate,self._occ[s.source_id],self.digest,self.provider,c.logs.append,fixture=self.fixture).scope())
                with contextlib.ExitStack()as inner:
                    c.events=inner.enter_context(rn.cap.observe_source(self.core,'stock'))
                    if effective=='chronology_observe':
                        # Deliberately never overlap V11 source hooks with G13.
                        inner.enter_context(ChronologyScope(self.core,s.chronology_packet,c.logs.append,'stock').scope())
                    yield c
                c.tick_after=int(self.core.chemistry.tick)
                raw=[x for x in c.events if x['stage']=='raw_query'];selected=[x for x in c.events if x['stage']=='selected_query']
                frames=[x for x in c.events if x['stage']=='physical']
                require(len(raw)==len(selected)==1 and raw[0]['prompt'].encode()==s.raw,'actual native cap exact source')
                require([x['tick']for x in frames]==list(range(before.tick+1,c.tick_after+1))and all(x['before']==x['tick']-1 for x in frames),'actual cap physical tick/frame sequence')
                require(len([x for x in c.events if x['stage']=='preparation'])==1,'one actual native preparation')
                if c.scope is not None:
                    c.fin=c.scope.finalize(c.events,tick_after=c.tick_after,eventful=bool(c.eventful))
                    if c.changed():require(c.fin['stage']=='v11_physical_receipt','source actuation without complete actual receipt: rollback')
                c.live=self.stamp();require(c.live.tick==c.tick_after,'live actual tick receipt')
        finally:self._active=False
    def _read_event(self,c,ranks,receipts):
        if not ranks or not ranks[0]['eventful']:return None
        require(ranks[0]['position']==0 and ranks[0]['prefix']==[]and ranks[0]['full_vocabulary_count']==50257,'actual first full-vocabulary native event')
        nr=self.runtime.nr;torch=self.runtime.torch
        q=None
        for e in c.events:
            if e['stage']=='decoder_component'and e['pos']==0 and e['prefix']==[]:
                b=_exact_shape_bytes(e['read'],self.core.spiking_language_loop.d_features)
                if nr.data_sha256(torch.from_numpy(np.frombuffer(b,dtype='<f4').copy()))==ranks[0]['feature_sha256']:q=b
        require(q is not None,'actual independent cap/read feature exact join');return q
    def _record_evidence(self,s,c,after,kind,obs_sha,first,eventful,actual,detail):
        ev=Evidence(s.source_id,s.revision,s.raw_sha,self._occ_sha(s.source_id),self.k.policy.read_digest,c.before,after,obs_sha,first,c.physical_sha(),bool(eventful),actual,kind,
                    c.effective if c.fin is None else c.effective+':'+c.fin['stage'])
        self.k._ledger.append('native_source_receipt',evidence_sha=ev.digest,kind=kind,source=s.source_id,revision=s.revision,raw_sha=s.raw_sha,
              occurrence_sha=ev.occurrence_sha,policy_sha=ev.policy_sha,before=asdict(c.before),capture_before=asdict(c.capture_before),live_after=asdict(c.live),after=asdict(after),
              eventful=eventful,evidence='actual_native'if actual else'fixture_only',physical_sha=ev.physical_sha,physical_kind='v11_complete_delivered_occurrences'if c.fin is not None and c.fin.get('stage')=='v11_physical_receipt'else'cap_only_not_delivery_authority',first_read_sha=None if first is None else sha(first),
              effective=c.effective,scope_status=ev.scope_status,source_transform=c.changed(),detail=detail,output_authority=False,acquisition_claim=False)
        return ev
    def fixture_read(self,sid,callback,restore):
        """Only explicit test adapter. Never enters native calibration registry."""
        self._own();require(self.fixture and callable(callback)and callable(restore),'fixture path only')
        s=self._spec(sid);start=self.stamp()
        try:
            try:
                with self._capture(s)as c:
                    result=callback(self.core);c.eventful=False
            finally:
                restore(self.core)
                require(self.stamp()==start,'fixture owner/tick rollback')
        except BaseException as e:
            self.k._ledger.append('fixture_source_refused',source=sid,reason=type(e).__name__,rollback=True);raise
        ev=self._record_evidence(s,c,start,'fixture_read',sha(canon({'events':c.events,'source_logs':c.logs})),None,False,False,
                                 dict(fixture=True,scope_receipt=c.fin))
        return result,c.events,c.logs,ev
    def read_native(self,sid,*,max_tokens=2):
        """Actual one-source free generation, no target IDs in observer/geometry.
        If changed delivery cannot be verified, discard it and restore then stock read.
        """
        self._own();require(not self.fixture and type(max_tokens)is int and 1<=max_tokens<=4,'actual bounded native read')
        s=self._spec(sid);start=self.stamp();r=self.runtime;core=self.core;ids=list(range(50257));r.nr.check_vocab(core,ids)
        def run(force_stock):
            with core.evaluation_context():
                with self._capture(s,force_stock,outer_start=start)as c:
                    with r.observe(core,[],ids,1)as(ranks,receipts):
                        gen=core.pure_neural_generate_response(s.raw.decode(),max_tokens=max_tokens,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
                    end=int(core.chemistry.tick);ref=r.GenerationCase(s.source_id,s.source_id,s.raw.decode(),('diagnostic-only',))
                    checked=r.nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=start.tick,end_tick=end,max_tokens=max_tokens,recovery=1,release=True)
                    actual=r.score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-start.tick,max_tokens=max_tokens,expected_vocab_count=50257);actual.update(checked)
                    c.eventful=bool(ranks and ranks[0]['eventful']);first=self._read_event(c,ranks,receipts)
                require(c.before==start,'same actual read start owner')
            after=self.stamp();require(after==start,'actual read exact owner/W/tick rollback')
            panel=dict(key=s.source_id,raw_sha=s.raw_sha,actual=actual,ranks=ranks,receipts=receipts,events=c.events,source_logs=c.logs,owner_after=after.owner_sha,W_after=after.w_sha)
            return c,after,panel,first
        try:c,after,panel,first=run(False)
        except (RuntimeError,ValueError,AssertionError,KeyError,TypeError)as err:
            require(self.stamp()==start,'cannot fallback after failed owner rollback')
            self.k._ledger.append('source_read_refused',source=s.source_id,revision=s.revision,reason_type=type(err).__name__,reason=str(err)[:256],owner=asdict(start),discarded_candidate_output=True)
            if self._effective(s)=='stock':raise
            c,after,panel,first=run(True)
        ev=self._record_evidence(s,c,after,'free_read',sha(canon(panel)),first,c.eventful,True,dict(changed=c.changed(),fallback=c.effective=='stock_fallback'))
        self._reads[sid]=(ev,canon(panel))
        if s.kind=='chronology'and c.effective=='chronology_observe':
            ob=observation_from_receipts(s.chronology_packet,c.logs,panel,start.owner_sha,start.w_sha)
            if ob is not None:
                ob.first.setflags(write=False);ob.second.setflags(write=False);self._chron[sid]=(ev,ob);self.k._ledger.append('chronology_source_observed',source=sid,source_sha=s.raw_sha,evidence_sha=ev.digest,receipt=ob.receipt_sha,physical_receipt=ob.physical_receipt_sha,train_authority=False)
            else:self.k._ledger.append('chronology_refused',source=sid,evidence_sha=ev.digest,reason='missing_actual_two_protected_distinct_selected_event_authority')
        return panel,ev
    def _lesson(self,s,response_ids,wave,temporary):
        """Target IDs are ordinary native teacher-only, never placed in source/geometry."""
        require(s.kind=='v7'and s.split in ('fit','cal')and s.revision==0 and type(response_ids)is tuple and response_ids and all(type(i)is int and 0<=i<EOS for i in response_ids),'ordinary teacher on exact registered FIT/CAL source')
        require(type(wave)is int and wave>=0,'explicit training wave ID')
        return dict(key=s.source_id,prompt=s.raw.decode(),prompt_ids=self._occ[s.source_id].token_ids,response_ids=response_ids,split='train')
    def _credit_mode(self,s,start,temporary):
        p=self.k.policy
        if p.learning=='off'and not temporary:return 'bare_stock',None,None,'exact_off_policy'
        if not self.k._native_passive_gate:return 'bare_stock',None,None,'actual_V12c_passive_parity_not_qualified'
        if temporary or p.learning=='observe':return 'stock_passive_original',None,None,'temporary_or_passive'
        if not self.k._native_active_credit_gate:return 'stock_passive_original',None,None,'actual_active_writer_parity_not_qualified'
        a=self._cal
        if a is None or not a['qualified']or self.fixture or self._trained:return 'stock_passive_original',None,None,'no_live_native_CAL_or_consumed'
        # Policy/provider/owner exact. No held source, no revised occurrence.
        if a['start']!=start or a['policy']!=p.read_digest or s.source_id not in a['model'].sources or a['model'].sources[s.source_id]!=s.v7:
            return 'stock_passive_original',None,None,'changed_owner_source_or_read_policy_CAL_refused'
        name={'matched':'stock_matched','residual':'source_residual','deranged':'source_deranged'}[p.learning]
        return name,a['model'],a['cap'],'qualified_live_actual_native_CAL'
    def train_native_one(self,sid,response_ids,*,wave,temporary=False,guard=lambda:None):
        """Single-source ordinary teacher lesson. Whole snapshot rollback on failed
        provenance or temporary witness. No extra forward during native teacher credit.
        """
        self._own();require(not self.fixture,'real native training only')
        require(not temporary or self.k._native_passive_gate,'actual V12c passive parity gate closed; no temporary native calibration lesson')
        s=self._spec(sid);row=self._lesson(s,response_ids,wave,temporary);r=self.runtime;core=self.core;start=self.stamp();raw_w_before=h(core.spiking_language_loop.w_projector)
        mode,model,cap,reason=self._credit_mode(s,start,temporary)
        # Native V12 wrapper never caps an unqualified residual (it would otherwise
        # modify stock dose even when proposal abstains).
        self.k._ledger.append('training_admission',source=sid,source_sha=s.raw_sha,temporary=temporary,requested=self.k.policy.learning,effective=mode,reason=reason,
                             owner=asdict(start),teacher_ids_in_geometry=False)
        saved=core.export_runtime_state();log=[]
        def restore():
            core.load_runtime_state(saved,remove_missing_attributes=True);require(self.stamp()==start,'exact actual training rollback')
        try:
            with self._capture(s)as c:
                if mode=='stock_passive_original':
                    scope=PassiveScope(core.spiking_language_loop,{f'wave{wave}-0-{sid}':s.v7})
                    with source_scope_no_reencode(core,scope,[row],{sid:s.v7},log.append,rn.ar.hook):
                        tr=rn.ar.train(core,r.Pair,[row],wave,scope,log.append,guard)
                    wr=scope.rows
                else:
                    tr,wr=ordinary_train(core,r.Pair,[row],wave,mode,{sid:s.v7},log.append,guard,model=model,cap=cap)
                require(len(wr)==len(response_ids)+1 and wr[0]['position']==0,'actual native teacher inventory')
                first=None
                if mode!='bare_stock':
                    require(wr[0]['source_sha']==s.raw_sha and wr[0]['w_before']==raw_w_before,'actual source and first prewrite W start')
                    if wr[0]['scored']:
                        first=base64.b64decode(wr[0]['teacher_read_b64'],validate=True);require(sha(first)==wr[0]['teacher_read_sha'],'actual native teacher read bytes')
                        cap0=[e for e in c.events if e['stage']=='decoder_component'and e['pos']==0 and e['prefix']==[]]
                        require(any(e['read']['sha256']==sha(first)for e in cap0),'actual cap/teacher prewrite feature identity')
                    if mode in ('source_residual','source_deranged'):
                        require(wr[0]['scored'] and wr[0]['candidate_status']=='qualified_source_residual','active first event lacked qualified actual source residual; entire attempt rolled back')
                c.eventful=bool(wr[0]['scored'])
            if temporary:restore()
            after=self.stamp()
            if temporary:require(after==start,'temporary same-owner lesson restored')
        except BaseException:
            restore();self.k._ledger.append('training_receipt_refused',source=sid,owner=asdict(start),discarded=True);raise
        record=dict(training=tr,teacher_receipts=wr,cap=c.events,source_logs=c.logs,teacher_log=log,temporary=temporary)
        try:
            ev=self._record_evidence(s,c,after,'temporary_teacher'if temporary else'ordinary_teacher',sha(canon(record)),first,c.eventful,True,
                dict(temporary=temporary,mode=mode,score_error_sha=wr[0].get('error_sha'),actual_delta_norm=wr[0].get('actual_delta_norm',wr[0].get('w_applied',0.)),qualification_reason=reason,teacher_answer_excluded_from_geometry=True))
        except BaseException:
            restore();raise
        if temporary and mode=='stock_passive_original':self._teachers[sid]=(ev,canon(record))
        elif not temporary:self._trained=True
        return record,ev
    def qualify_credit(self):
        """Only actual live same-owner free + restored ordinary teacher witnesses
        manufactured by this lease. No externally supplied/calibration fixture objects.
        """
        self._own();require(not self._active and self._cal is None,'single calibration per lease')
        if self.fixture or not self.k.enrollment or self.k.policy.learning=='off' or not self.k._native_passive_gate:
            self.k._ledger.append('V12_CAL_refused',reason='actual_native_owner_and_source_geometry_required');return False
        start=self.stamp();rows=[];norms=[]
        for sid in self.k.enrollment:
            if sid not in self._reads or sid not in self._teachers:continue
            f,fr0=self._reads[sid];t,tr0=self._teachers[sid];fr=json.loads(fr0);tr=json.loads(tr0);s=self._spec(sid)
            if not (sha(fr0)==f.observation_sha and sha(tr0)==t.observation_sha and f.actual and t.actual and f.before==t.before==f.after==t.after==start and f.eventful and t.eventful and f.first_read is not None and t.first_read is not None and
                     f.policy_sha==t.policy_sha==self.k.policy.read_digest and f.scope_status==t.scope_status and f.occurrence_sha==t.occurrence_sha==self._occ_sha(sid) and
                     'stock_fallback'not in f.scope_status and 'v11_physical_receipt_refused'not in f.scope_status and
                     t.kind=='temporary_teacher'and f.kind=='free_read'):continue
            # Before-W and actual prewrite native cap already joined in native step.
            w=tr['teacher_receipts'][0];rows.append(Join(s.v7,0,t.first_read,f.first_read,w['receipt_sha'],f.digest))
            norms.extend(x['raw_dose']for x in tr['teacher_receipts']if x['scored']and x.get('optimizer_supported')and x['raw_dose']>0)
        # Physical evidence independence prior to fitting; duplicated
        # teacher+free read pair across FIT/CAL is not a new native witness.
        pairs={k:set()for k in ('fit','cal')};source_inputs={}
        for j in rows:
            key=(sha(j.teacher_read),sha(j.free_read));pairs[j.source.split].add(key)
            s_key=sha(canon({'raw_sha':j.source.digest,'teacher_read_sha':key[0]}))
            if s_key in source_inputs and source_inputs[s_key]!=key[1]:
                self.k._ledger.append('V12_CAL_refused',reason='contradictory exact physical/source read observation');return False
            source_inputs[s_key]=key[1]
        if pairs['fit']&pairs['cal']:
            self.k._ledger.append('V12_CAL_refused',reason='cross-split identical actual teacher/free physical read pair');return False
        model=ResidualModel([self.k.registry[sid].v7 for sid in self.k.enrollment],seed=self.k.seed,dim=self.core.spiking_language_loop.d_features)
        report=model.fit(rows);cap=min(.05,.5*min(norms))if norms else 0.
        ok=report['qualified']and cap>=1e-4
        self._cal=dict(qualified=ok,start=start,policy=self.k.policy.read_digest,model=model,cap=cap)
        self.k._ledger.append('V12_CAL',qualified=ok,fit_sha=model.fit_sha,n=len(rows),start=asdict(start),read_policy=self.k.policy.read_digest,cap=cap,reasons=report.get('reasons',[]),
                             evidence='actual_same_owner_read_and_restored_teacher',expression_claim=False)
        return bool(ok)

    def qualify_packed_chronology(self):
        """Actual strict G13 source pair evidence -> separate V13 detached fit.
        No externally supplied observations/certificates or held outcomes.
        """
        self._own();require(not self._active and self._transition is None,'single detached chronology qualification per lease')
        if self.fixture or self.k.policy.chronology!='packed_detached':
            self.k._ledger.append('packed_chronology_refused',reason='actual_native_owner_and_explicit_detached_policy_required');return False
        start=self.stamp();cohort=[];panels={};scopes={}
        for sid,(ev,o) in self._chron.items():
            s=self._spec(sid)
            if s.split not in ('fit','cal')or s.revision!=0:continue
            if not (ev.actual and ev.before==ev.after==start and ev.scope_status=='chronology_observe'and ev.source_sha==o.source_sha and self._occ_sha(sid)==ev.occurrence_sha):continue
            fp,raw=self._reads[sid]
            if fp!=ev or sha(raw)!=ev.observation_sha:continue
            p=json.loads(raw);cohort.append(o);panels[sid]=p;scopes[sid]=p['source_logs']
        pkt=json.loads((BASE/'blue_hmce_research/R10_CHRONOLOGICAL_SOURCE_PROTOCOL.json').read_text())
        audit=paired_physical_audit(pkt['certificate'],cohort,panels,scopes);coverage={}
        for split in ('fit','cal'):
            for axis in ('chronology','template','query'):
                rr=[r for r in audit if r['split']==split and r['axis']==axis and r['qualified']]
                coverage[split+':'+axis]=dict(pairs=len(rr),groups=len({r['group']for r in rr}))
        if not all(q['pairs']>=4 and q['groups']>=2 for q in coverage.values()):
            self.k._ledger.append('packed_chronology_refused',reason='actual independent protected chronology/template/query coverage insufficient',coverage=coverage);return False
        model,report=fit_packed_detached(cohort,seed=self.k.seed);digest=sha(canon(report))
        self._transition=(model,canon(report),start)
        self.k._ledger.append('packed_chronology_CAL',qualified=bool(model),report_sha=digest,coverage=coverage,owner=asdict(start),
                             regime='V13 packed .02 detached, separate from R12 .01',native_transport_enabled=False,expression_claim=False)
        require(self.stamp()==start,'detached model no actual owner state mutation');return bool(model)
    def packed_latent_diagnostic(self,sid):
        """No native action; qualified actual source witness required even for latent evaluation."""
        self._own()
        if self._transition is None or self._transition[0]is None or sid not in self._chron:return None
        m,report,start=self._transition;ev,o=self._chron[sid]
        if self.stamp()!=start or not ev.actual or ev.before!=start or ev.after!=start:return None
        z=m.predict(pole_unit(o.first))
        return dict(source=sid,source_sha=o.source_sha,latent_b64=base64.b64encode(z.tobytes()).decode(),latent_sha=byte_sha(z),report_sha=sha(report),native_authority=False)

    def uncertainty_receipt(self,sid):
        """Non-authoritative status only until actual conditional type + proper
        score CAL exists. R14 detached distributions are NOT native calibration.
        Missing or contradictory observations never force a deterministic output.
        """
        self._own();s=self._spec(sid)
        reason='native_conditional_type_and_independent_proper_score_CAL_required'
        if s.kind=='v7':
            if parse_v7(s.raw)is None:reason='missing_literal_type_witness'
            elif self.k._candidate is not None and not self.k._v7_stale and s.revision==0:
                _,status,_=self.k._candidate._known(self._occ[sid])
                if status!='known_source':reason='missing_source_authority:'+status
        else:
            if sid not in self._chron:reason='missing_actual_protected_event_chronology_and_type_witness'
            elif self._transition is not None:
                rep=json.loads(self._transition[1])
                if 'contradictory' in rep.get('refusal',''):reason='contradictory_actual_observed_transition'
                elif 'identical physical' in rep.get('refusal',''):reason='nonindependent_repeated_physical_source_evidence'
        row=dict(source=sid,source_sha=s.raw_sha,source_revision=s.revision,occurrence_sha=self._occ_sha(sid),
            reason=reason,uncertainty_calibrated=False,positive_probability_hypotheses=None,proper_score_CAL=None,
            deterministic_authority=False,output_authority=False,native_transport=False)
        row['receipt_sha']=self.k._ledger.append('R14_uncertainty_pending',**row);return row
