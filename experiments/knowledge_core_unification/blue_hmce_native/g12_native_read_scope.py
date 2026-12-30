"""Opt-in native read-only post-Mesh read bridge, no native owner creation.

This scope does not train W or native physical state, create source rows,
select answer IDs, modify history or restrict the output vocabulary. It
intercepts *only* the actual first full-vocabulary predict's decoder_input
return. The ordinary cortical_features/last_features commit always occurs.
A real isolated owner, observed row provenance and exact same-owner snapshots
must be supplied by a future prospective runner; never use arbitrary labels.
"""
from __future__ import annotations
import base64,contextlib,functools,hashlib,inspect,json,random
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
import torch
from ziwago.cortex.spiking_language import SpikingLanguageLoop,require_quiescent_prediction_credit,without_prediction_credit
from ziwago.organism.evaluation_ownership import require_evaluation_access
from g12_read_bridge import Observation,vec,norm,angle,sha

NATIVE_ARCH='mesh-coincidence-v1-64x2-history';VOCAB=50257
MODES=('observe','stock','candidate','angle_sham','deranged')
COHORTS=('fit','cal','held','known_alias_control','safety')
BLOCKS=((0,64),(64,128),(128,384),(384,512),(512,516))
METHOD_PINS={
    '_prepare_language_query':'f9316e179f2a5d199daa54afbbbca685c9361abdc4fb1c2408e5348cdd6edade',
    '_language_token_components':'4296c41f230a2ea8c5f821694c89f8ec781132daae0b9b3bc50128be34ec5cfb',
    'pure_neural_generate_response':'197d98d2738603dc9e34987149bfd792d17cd9da8fec5d396427dd8086ce7e7a',
    'predict':'43ab30f9fca90b1a58560be99322768b73ab0bc1dd6e5e73de15ba81497781ee',
    'base_predict':'d3118b999227cceba7f571525169101db27ed02f277e06780783acb743823632',
    'decoder_input':'778a8f011ec6e093f5d31e1bc5284234661dc10f7a1d3750cc294cf7bddc2aca',
    'cortical_features':'68a1984eb88b7d47b3995940be3ce41fab25d0a86a6dd3908be166b9fd888f88',
    '_event_code':'e7193aa00fb2febe781b39d79bb9cc77fc9864f1d27aca18b19fff01ae58c05d',
}


def check(v,m):
    if not v:raise RuntimeError(m)
def hash_bytes(v):return hashlib.sha256(v).hexdigest()
def t_sha(t):return hash_bytes(t.detach().contiguous().cpu().numpy().tobytes())
def tensor_np(t,n):
    check(isinstance(t,torch.Tensor)and t.dtype==torch.float32 and t.shape==(n,)and bool(torch.isfinite(t).all()),'actual native finite FP32 tensor shape')
    return t.detach().contiguous().cpu().numpy().copy()
def rng_sha():
    # No random values drawn; digest the exact three RNG streams used by CPU owner.
    import pickle
    return hash_bytes(pickle.dumps((random.getstate(),np.random.get_state(),torch.get_rng_state().numpy().tobytes()),protocol=5))
def full_hash(x):return hash_bytes(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
def same_owner(core,owner,owner_digest):return owner_digest(core)==owner
def pin_method(obj,name):
    check(hash_bytes(inspect.getsource(inspect.unwrap(getattr(obj,name))).encode())==METHOD_PINS[name],'exact pinned native method source: '+name)
def array_receipt(x):return dict(dtype="float32",shape=list(x.shape),sha256=sha(x),b64=base64.b64encode(x.tobytes()).decode())

@dataclass(frozen=True)
class PairedTrainingRead:
    split:str
    prior:Observation
    current:Observation
    def __post_init__(self):
        a,b=self.prior,self.current
        check(self.split in ('fit','cal')and a.raw==b.raw and a.eventful and b.eventful and a.row==b.row>=0 and np.array_equal(a.q,b.q),'actual TRAIN-only same-source paired stable native q/row read')
        check(norm(a.read)>1e-8 and norm(b.read)>1e-8,'genuine paired physical onset')

class PhysicalNovelty:
    """Immutable FIT+CAL physical fingerprint ledger, independent of responses."""
    def __init__(self,pairs):
        pairs=tuple(pairs);check(pairs and all(isinstance(x,PairedTrainingRead)for x in pairs),'actual paired TRAIN witness ledger')
        groups={s:{hash_bytes(x.current.raw)for x in pairs if x.split==s}for s in ('fit','cal')}
        check(groups['fit']and groups['cal']and not groups['fit']&groups['cal']and len(groups['fit'])+len(groups['cal'])==len(pairs),'disjoint exact raw TRAIN source FIT/CAL; no repeated source lesson')
        own={x.current.owner for x in pairs};check(len(own)==1,'one actual current owner in paired read ledger');self.owner=next(iter(own))
        # Conservative: include prior and current actual FIT/CAL state; report
        # q-row novelty separately, not required when the anchor stays stable.
        self.fingerprints=frozenset((sha(o.q),o.row,sha(o.read))for x in pairs for o in (x.prior,x.current))
        self.reads=frozenset(t[2]for t in self.fingerprints);self.q_rows=frozenset((q,r)for q,r,h in self.fingerprints);self.train_raw=frozenset(groups['fit']|groups['cal'])
        self.digest=full_hash(dict(owner=self.owner,rows=sorted(self.fingerprints),fit_sources=sorted(groups['fit']),cal_sources=sorted(groups['cal'])))
    def assess(self,o):
        check(isinstance(o,Observation),'actual captured observation');q,h=sha(o.q),sha(o.read);f=(q,o.row,h)
        tuple_new=f not in self.fingerprints;read_new=h not in self.reads;qr_new=(q,o.row) not in self.q_rows;raw_new=hash_bytes(o.raw)not in self.train_raw
        return dict(tuple_new=tuple_new,read_new=read_new,q_row_new=qr_new,raw_new=raw_new,physical_novel=bool(raw_new and tuple_new and read_new and o.eventful and o.owner==self.owner),ledger_sha=self.digest)

@dataclass(frozen=True)
class SourcePlan:
    raw:bytes
    cohort:str
    def __post_init__(self):check(type(self.raw)is bytes and self.raw and self.cohort in COHORTS,'exact frozen source plan')

class FrozenSourceRoster:
    """Immutable source byte/split roster, declared before any native outcome."""
    def __init__(self,plans):
        plans=tuple(plans);check(plans and all(isinstance(p,SourcePlan)for p in plans),'frozen literal source plans')
        self.by_raw=MappingProxyType({p.raw:p for p in plans});check(len(self.by_raw)==len(plans),'distinct raw source plans without role or cohort rewriting')
        self.digest=full_hash(sorted((hash_bytes(p.raw),p.cohort)for p in plans))
    def exact(self,raw):
        check(raw in self.by_raw,'source outside preregistered exact raw roster');return self.by_raw[raw]

def native_bank_sha(ro):
    h=hashlib.sha256()
    for field in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage'):
        t=getattr(ro,field);check(isinstance(t,torch.Tensor)and t.dtype==torch.float32 and bool(torch.isfinite(t).all()),'actual native four-field CA3 bank')
        h.update(field.encode());h.update(str(tuple(t.shape)).encode());h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()

def source_rows_sha(rows):return hash_bytes(json.dumps([sorted(repr(k)for k in r)for r in rows],sort_keys=True).encode())

def _check_tensor_receipt(r,n):
    check(r['shape']==[n]and np.dtype(r['dtype'])==np.dtype('float32'),'actual native writer receipt FP32 shape')
    b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=np.float32)
    check(a.shape==(n,)and np.isfinite(a).all()and hash_bytes(b)==r['sha256'],'actual native writer receipt bytes')
    return r['sha256']

class RowAuthority:
    """Current-owner actual writer provenance view.

    Live use requires `from_actual_writes` on exact relation_write + native
    CA3 writer observer pairs from pristine bank to current owner. Standalone
    constructor is for detached component testing only, not a live authority.
    Caller still must independently audit original native observer chronology.
    """
    def __init__(self,owner,bank_sha,provenance_sha,row_keys):
        check(isinstance(owner,str)and owner and isinstance(bank_sha,str)and len(bank_sha)==64 and isinstance(provenance_sha,str)and len(provenance_sha)==64,'exact current owner/bank/provenance pins')
        x={int(i):frozenset(ks)for i,ks in row_keys.items()};check(all(type(i)is int and i>=0 for i in row_keys),'actual native row index key')
        self.owner=owner;self.bank_sha=bank_sha;self.provenance_sha=provenance_sha;self.row_keys=MappingProxyType(x);self.full_bank_sha=None;self.verified_write_count=0;self.actual_write_receipts_verified=False;self._seal()
    def _seal(self):self.digest=full_hash(dict(owner=self.owner,bank=self.bank_sha,full_bank=self.full_bank_sha,provenance=self.provenance_sha,verified_write_count=self.verified_write_count,keys={str(i):sorted(repr(k)for k in ks)for i,ks in sorted(self.row_keys.items())}))
    @classmethod
    def from_actual_writes(cls,core,owner,raw_by_id,key_fn,write_pairs):
        # No teacher fields inspected. Exact source-route witness and actual
        # native writer row/shape/q bytes; both full-bank and true sidecar
        # hashes must chain all the way from known pristine to current live.
        rows=[];prev_bank=None;count=0
        for rel,native in write_pairs:
            check(rel['stage']=='relation_write'and native['stage']=='ca3_write'and rel['source']==native['key'],'actual joined native source writer receipts')
            raw=raw_by_id[rel['source']];k=key_fn(raw);check(type(raw)is bytes and k is not None and hash_bytes(raw)==rel['raw_sha']and repr(k)==rel['source_key']==rel['route_key'],'exact literal source route, no deranged writer authority')
            n=len(rows);i=rel['row'];new=bool(rel['new']);check(type(i)is int and native['n_before']==n and native['n_after']==n+int(new)and native['selected']==i,'actual native append or existing row index')
            check(_check_tensor_receipt(native['q'],64)==rel['query_sha'],'actual native writer q bytes')
            _check_tensor_receipt(native['pole_after'],64)
            check(rel['side_before']==source_rows_sha(rows)and (prev_bank is None or rel['bank_before']==prev_bank),'exact source provenance and native full bank chronology')
            if new:check(i==n,'actual native row append');rows.append({k})
            else:check(0<=i<n,'actual existing native row');rows[i].add(k)
            check(rel['side_after']==source_rows_sha(rows),'actual writer joined source provenance after')
            prev_bank=rel['bank_after'];count+=1
        ro=core.dendritic_plateau_readout
        check(count>0 and len(rows)==len(ro.w_ca3_attractors)and prev_bank==native_bank_sha(ro),'complete actual native writer chronology reaches exact current live full bank')
        self=cls(owner,t_sha(ro.w_ca3_attractors),source_rows_sha(rows),dict(enumerate(rows)));self.full_bank_sha=prev_bank;self.verified_write_count=count;self.actual_write_receipts_verified=True;self._seal();return self
    def admits(self,row,key):
        # Exactly one qualified literal relation key; multiple raw paraphrases
        # of that key are fine, but an aliased competing identity/role/facet
        # in the same actual row must abstain. No foreign-row substitution.
        return row>=0 and key is not None and self.row_keys.get(row,frozenset())==frozenset((key,))

def _return_matches(x,proposals):
    """Independent geometry check, no score or answer access."""
    check(all(k in proposals and vec(proposals[k],516)for k in ('candidate','angle_sham','deranged')),'complete exact 516D candidate and both matched controls')
    ys=[proposals[k]for k in ('candidate','angle_sham','deranged')]
    for y in ys:
        check(np.array_equal(y[384:],x[384:])and np.all(y[128:384]>=0),'preserve observed population/rates bytes and positive binding')
        check(all(abs(norm(y[a:b])-norm(x[a:b]))<=2e-6 for a,b in BLOCKS),'actual matched per-block norms')
    ang=[]
    for a,b in BLOCKS[:3]:
        vals=[angle(x[a:b],y[a:b])for y in ys];check(max(vals)-min(vals)<=2e-5 and max(vals)<=.2501,'matched actual read angle, bounded .25 rad')
        ang.append(vals)
    return ang

class ReadDecision:
    """Observation-only policy inputs. No output target or external role truth."""
    def __init__(self,roster,raw,owner,key_fn,authority,novelty,mode,propose):
        check(isinstance(roster,FrozenSourceRoster)and mode in MODES and callable(key_fn),'declared narrow read policy');source=roster.exact(raw)
        check(authority is None or isinstance(authority,RowAuthority)and authority.owner==owner,'source writer authority owner')
        check(novelty is None or isinstance(novelty,PhysicalNovelty)and novelty.owner==owner,'paired TRAIN novelty ledger owner')
        if mode not in ('observe','stock'):
            check(authority is not None and novelty is not None and callable(propose),'candidate requires verified same-owner provenance+FIT/CAL ledger')
        self.roster=roster;self.source=source;self.owner=owner;self.key_fn=key_fn;self.authority=authority;self.novelty=novelty;self.mode=mode;self.propose=propose
    def decide(self,o):
        key=self.key_fn(o.raw);status='observe_only'if self.mode=='observe'else'stock'
        check(o.raw==self.source.raw and o.owner==self.owner,'exact actual source and owner decision')
        n=self.novelty.assess(o)if self.novelty is not None else None
        details=dict(mode=self.mode,cohort=self.source.cohort,source_sha=hash_bytes(o.raw),source_key=repr(key),row=o.row,q_sha=sha(o.q),native_read_sha=sha(o.read),eventful=o.eventful,physical_novelty=n,writer_authority_sha=self.authority.digest if self.authority else None,source_roster_sha=self.roster.digest,held_physical_eligible=False)
        if self.mode not in ('observe','stock'):
            status='unqualified_source'
            if key is not None and self.authority.admits(o.row,key) and o.eventful and norm(o.read)>1e-8:
                c=self.source.cohort
                if c=='held'and not n['physical_novel']:status='held_physical_alias_exact_stock'
                elif c=='known_alias_control'and n['physical_novel']:status='alias_control_not_alias_exact_stock'
                elif c not in ('held','known_alias_control'):status='fit_cal_or_safety_exact_stock'
                else:
                    proposals,why=self.propose(o)
                    if proposals is None or why!='admitted_detached':status='candidate_abstain:'+str(why)
                    else:
                        ang=_return_matches(o.read,proposals);out=proposals[self.mode].copy();details.update(status='admitted_native_read_proposal',used_read_sha=sha(out),angles=ang,held_physical_eligible=c=='held'and n['physical_novel'],known_alias_mechanical_only=c=='known_alias_control')
                        return out,details
        details.update(status=status,used_read_sha=sha(o.read),angles=None,known_alias_mechanical_only=False)
        return o.read.copy(),details

@contextlib.contextmanager
def _replace(obj,name,fn):
    own=name in vars(obj);old=vars(obj).get(name);setattr(obj,name,fn)
    try:yield
    finally:
        check(vars(obj).get(name) is fn,'research hook ownership changed during scope')
        if own:setattr(obj,name,old)
        else:delattr(obj,name)

@contextlib.contextmanager
def projector_scope(loop,decision,make_observation,emit):
    """Exactly one actual native predict component, scoped by actual Flat pos0.
    The raw last_features (and history64:128) remain as native physiology;
    only decoder_input return may differ. No substitute score calculation.
    """
    check(loop.architecture_id==NATIVE_ARCH and loop.d_features==516 and loop.mode=='normal'and getattr(loop,'decoder_axis',None)is None,'exact stock native 516D coincidence decoder (no alternate projection)')
    check(loop.learning_enabled is False and loop.w_projector.shape==(516,VOCAB)and loop.w_projector.dtype==torch.float32 and len(loop.token_ids)==VOCAB and set(loop.token_ids)==set(range(VOCAB)),'full native vocabulary immutable read-only W')
    require_quiescent_prediction_credit(loop,'research native decoder read-only entry');pin_method(loop,'predict');pin_method(loop,'decoder_input');check(hash_bytes(inspect.getsource(inspect.unwrap(SpikingLanguageLoop.predict)).encode())==METHOD_PINS['base_predict'],'exact pinned actual parent native predict')
    original_predict=loop.predict;original_decoder=loop.decoder_input;state=dict(predict_calls=0,decode_calls=0,active=False,raw=None,used=None,receipt=None);W=loop.w_projector;wsha=t_sha(W)
    @functools.wraps(original_decoder)
    def decoder(features):
        base=original_decoder(features)
        if not state['active']:return base
        state['decode_calls']+=1;check(state['decode_calls']==1,'one actual decision-bearing decoder_input call')
        check(torch.equal(base,features)and torch.equal(loop.last_features,features),'actual physiological features/history already committed by native predict')
        raw=tensor_np(features,516);event=bool(loop.last_spike_nonzero);obs=make_observation(raw,event);check(obs.eventful==event,'actual native final-event witness')
        used,r=decision.decide(obs);check(vec(used,516),'exact proposed native decoder input')
        state.update(raw=raw,used=used,receipt=r);r.update(actual_selected_q=array_receipt(obs.q),actual_native_read=array_receipt(raw),actual_used_read=array_receipt(used))
        return base if np.array_equal(used,raw) else torch.from_numpy(used.copy()).to(features)
    @functools.wraps(original_predict)
    def predict(cortical_out,token_ids,mode=None):
        state['predict_calls']+=1;check(state['predict_calls']==1 and (mode or loop.mode)=='normal'and list(token_ids)==list(loop.token_ids),'exact one full ordered native pos0 predict')
        check(loop.learning_enabled is False and loop.w_projector is W,'same read-only live W')
        require_quiescent_prediction_credit(loop,'native pre-predict no teacher credit');state['active']=True
        try:
            with without_prediction_credit(loop):scores=original_predict(cortical_out,token_ids,mode)
        finally:state['active']=False
        check(state['decode_calls']==1 and state['raw']is not None and tuple(scores.shape)==(VOCAB,)and bool(torch.isfinite(scores).all()),'actual native 50257 score receipt')
        check(np.array_equal(tensor_np(loop.last_features,516),state['raw']),'native physical features/history unchanged by bridge')
        check(loop.w_projector is W and t_sha(loop.w_projector)==wsha,'actual native W unchanged during predict')
        require_quiescent_prediction_credit(loop,'native post-predict no teacher credit')
        state['receipt'].update(stage='native_read_bridge_pos0',score_sha=t_sha(scores),full_vocab=VOCAB,W_sha=wsha,history_sha=sha(state['raw'][64:128]),native_features_sha=sha(state['raw']),no_teacher_credit=True,native_read_committed_unchanged=True)
        emit(state['receipt']);return scores
    with _replace(loop,'predict',predict),_replace(loop,'decoder_input',decoder):
        yield state
    check(state['predict_calls']==state['decode_calls']==1,'one actual native first predict/read scope')

class NativeReadScope:
    """Exact Flat preparation and position-zero scope. No owner creation.

    Future runner supplies native owner digest callback, verified writer sidecar
    digest callback and source plan. Must run inside real evaluation_context.
    """
    def __init__(self,core,decision,owner_digest,provenance_digest,emit):
        self.core=core;self.d=decision;self.digest=owner_digest;self.provenance_digest=provenance_digest;self.emit=emit;self.prep=None;self.calls=0
    def _active(self):
        c=self.core;require_evaluation_access(c);check(getattr(c,'_evaluation_depth',0)>0 and c.learning_enabled is False and c.spiking_language_loop.learning_enabled is False,'actual live native evaluation transaction only')
    def _make(self,read,event):
        check(self.prep is not None,'actual source preparation observed before physical read');q,row=self.prep
        return Observation(self.d.source.raw,self.d.owner,row,q,read,event)
    @contextlib.contextmanager
    def attach(self):
        self._active();c=self.core;d=self.d;loop=c.spiking_language_loop
        for name in ('_prepare_language_query','_language_token_components','pure_neural_generate_response'):pin_method(c,name)
        for name in ('cortical_features','_event_code'):pin_method(loop,name)
        old_prepare=c._prepare_language_query;old_component=c._language_token_components
        w_sha=t_sha(loop.w_projector);history_before=t_sha(loop.last_features[64:128]);bank=c.dendritic_plateau_readout.w_ca3_attractors
        if d.authority is not None:
            check(d.authority.actual_write_receipts_verified and d.authority.verified_write_count>0,'live source authority requires joined actual native writer receipts')
            check(t_sha(bank)==d.authority.bank_sha and native_bank_sha(c.dendritic_plateau_readout)==d.authority.full_bank_sha and self.provenance_digest(c)==d.authority.provenance_sha,'actual live owner row/provenance/full bank pins before read')
        @functools.wraps(old_prepare)
        def prepare(prompt,q_raw,*args,**kw):
            self._active();check(self.prep is None and type(prompt)is str and prompt.encode()==d.source.raw,'one exact actual source bytes preparation')
            check(kw.get('query_preparation_mode','native')=='native'and not kw.get('enable_multi_hop',False)and not kw.get('use_ngrams',False),'same actual stock query preparation contract')
            from ziwago.app.tokenizer import _GPT2_BYTE_DECODER
            ids=list(c.encode_text(prompt));bits=[bytes(_GPT2_BYTE_DECODER[z]for z in c._id_to_token_raw[t])for t in ids];check(b''.join(bits)==b' '+d.source.raw,'exact actual native GPT2 byte witness')
            result=old_prepare(prompt,q_raw,*args,**kw);q=tensor_np(result[0],64);rows=list(c.last_selected_ca3_pole_indices);row=-1
            # No nearest-pole inference: a reported live native row is accepted
            # only if its returned vector is the unique byte-equal bank row.
            # Equal physical duplicates without object provenance abstain.
            current=c.dendritic_plateau_readout.w_ca3_attractors
            if len(rows)==len(result[1])==1 and 0<=rows[0]<len(current)and torch.equal(result[0],result[1][0]):
                matches=torch.eq(current,result[0]).all(1).nonzero().flatten().tolist()
                if matches==rows:row=rows[0]
            self.prep=(q,row);self.emit(dict(stage='native_read_bridge_prepare',source_sha=hash_bytes(d.source.raw),prompt_ids=ids,q_sha=sha(q),actual_reported_rows=rows,verified_unique_native_row=row))
            return result
        sig=inspect.signature(old_component)
        @functools.wraps(old_component)
        def component(*args,**kw):
            self._active();b=sig.bind(*args,**kw);b.apply_defaults();v=b.arguments
            if int(v['pos'])!=0:return old_component(*args,**kw)
            self.calls+=1;check(self.calls==1 and not v['prefix']and v['include_auxiliary_heads']is False,'one actual free onset, native single decoder (no auxiliary score)')
            check(self.prep is not None and np.array_equal(tensor_np(v['q_vec'],64),self.prep[0]),'same actual prepared query at first native component')
            with projector_scope(loop,d,self._make,self.emit):return old_component(*args,**kw)
        with _replace(c,'_prepare_language_query',prepare),_replace(c,'_language_token_components',component):yield self
        check(self.prep is not None and self.calls==1,'one actual source prep and first native decision')
        check(t_sha(loop.w_projector)==w_sha,'immutable full W during read-only scope')
        if d.authority is not None:check(t_sha(c.dendritic_plateau_readout.w_ca3_attractors)==d.authority.bank_sha and native_bank_sha(c.dendritic_plateau_readout)==d.authority.full_bank_sha and self.provenance_digest(c)==d.authority.provenance_sha,'immutable actual row authority and full bank during read')
        self.emit(dict(stage='native_read_bridge_scope_complete',source_sha=hash_bytes(d.source.raw),W_sha=w_sha,history_before_sha=history_before,history_after_ordinary_generation_sha=t_sha(loop.last_features[64:128]),no_replacement_of_native_history=True))


def read_once(core,decision,owner_digest,provenance_digest,cache_digest,emit,max_tokens=2):
    """Public opt-in research entry; strict native evaluation + exact rollback.
    Fresh native cache each run; no external cache reused. Caller must verify
    source plan and row authority from prior actual writer observations and
    provide a fingerprint of live native cache state (not external cache).
    """
    check(type(max_tokens)is int and 1<=max_tokens<=4 and callable(cache_digest),'bounded autonomous free native response and actual native cache fingerprint')
    check(getattr(core,'_evaluation_depth',0)==0 and same_owner(core,decision.owner,owner_digest),'exact current owner before native read')
    loop=core.spiking_language_loop;require_quiescent_prediction_credit(loop,'research native pre-evaluation');w=t_sha(loop.w_projector);h=t_sha(loop.last_features);clock=int(core.chemistry.tick);rng=rng_sha();provenance=provenance_digest(core)if decision.authority is not None else None;cache=cache_digest(core);completed=False
    try:
        # No external backup cache: native strict_content guards actual large
        # weight bytes and native snapshot restores dynamics, cache and RNG.
        with core.evaluation_context(external_backup_cache=None,strict_content=True):
            with NativeReadScope(core,decision,owner_digest,provenance_digest,emit).attach():
                out=core.pure_neural_generate_response(decision.source.raw.decode('utf-8'),max_tokens=max_tokens,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
        completed=True
    finally:
        # The native strict rollback must be verified even after a hook or
        # generation exception. Never swallow or report failed read as success.
        require_quiescent_prediction_credit(loop,'research native post-evaluation')
        check(core.spiking_language_loop is loop and same_owner(core,decision.owner,owner_digest)and int(core.chemistry.tick)==clock and t_sha(loop.w_projector)==w and t_sha(loop.last_features)==h and rng_sha()==rng and cache_digest(core)==cache,'exact native owner/W/history/clock/CPU RNG/cache restored')
        if decision.authority is not None:check(provenance_digest(core)==provenance,'exact true writer sidecar restored')
        emit(dict(stage='native_read_bridge_exact_restore',owner=decision.owner,W_sha=w,history_sha=h,clock=clock,RNG_sha=rng,provenance_sha=provenance,cache_sha=cache,native_strict_content=True,external_backup_cache_reused=False,read_completed=completed))
    return out
