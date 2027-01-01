"""Wave23: independent acquired single-relation skills -> two-pole composition.

Source qualification uses HKB current source + lexical spans, not output token
ids; native CAL eligibility requires an actual single-skill completion and
repeated exact historical row. The same combined prompt in all four factorial
arms: physical pole order (AB/BA) x control orientation (A/B). Motor prep,
post-query SON, and l5 are clamped together, independently of pole order. The
first two actual physiology ticks are untouched. Full-vocabulary native beam
and EOS remain untouched. Candidate/research only.
"""
import argparse,contextlib,json,random,time,math,itertools
from pathlib import Path
from collections import Counter
from hashlib import sha256
from functools import wraps
import numpy as np
import torch
import torch.nn.functional as F
from ..blue_wave17_hypergraph.native_candidate import Flat,ASSETS,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair,hasharray
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from .native_context import construct
from .fixture import source_fixture,WORD_A,WORD_B,CONTEXTS
from .context_reference_lease import compile,encode,ALL
from .reference_lens import project
from .native_reserve_growth import SourceIndex
from .learned_lexicon import learn

SEEDS=(11831,11837,11839)
CAL_FORM='Find the badge on module {a} carrying marker {b} in chamber {c}.'
HELD_FORM='In chamber {c} read the label for module {a} with marker {b}.'
def text(k,template):
    x,y,c=k
    return template.format(a=WORD_A[x],b=WORD_B[y],c=CONTEXTS[c])

def prepare(seed,assets):
    rows,codes,_,prov,source=construct(seed,assets)
    M,C,_,_=source_fixture(seed+17000);req(M.digest()==source.owner.digest(),'canonical source')
    lease=compile(source,tuple(c[2]for c in C),seed)
    lex=learn(tuple((r['key'],r['prompt'],tuple(r['visible']))for r in rows if r['split']=='train'),codes.enc,codes.dec,source.model.source_pin)
    idx={}
    for k in ALL:
        status,z=encode(source,lease,k);req(status=='encoded','source lease')
        idx[k]=project(source,lease,z,beta=.7)
    code=SourceIndex(source,lex,codes.enc,codes.dec,codes.basis,index=idx,authority=lease,mode='canonical_source')
    train=[dict(r,visible=tuple(r['visible']))for r in rows if r['key'].endswith('-0')]
    states={k:int(np.argmax(source.posterior(k)))for k in ALL}
    words=tuple(prov['codebook']) if seed==11831 else tuple(np.random.default_rng(seed+781).permutation(('gold','silver','stone')))
    if seed!=11831:
        for r in train:r['answer']=words[states[r['visible']]]
    req(all(r['answer']==words[states[r['visible']]] for r in train),'teacher = independently observed source law')
    req(all(code.visible(text(k,CAL_FORM))[0]==k and code.visible(text(k,HELD_FORM))[0]==k for k in ALL),'actual literal compiler parity')
    # Deterministic complete directed pairs in each context; no native output
    # or HELD label used to decide the test panel. Truth is independent source
    # law already verified in construct, not an output inserted at inference.
    rng=np.random.default_rng(seed+779)
    combined=[]
    for c in range(3):
        ks={j:[k for k in ALL if k[2]==c and states[k]==j]for j in range(3)}
        order={v:list(rng.permutation(len(vv)))for v,vv in ks.items()}
        for a,b in itertools.permutations(range(3),2):
            k1=ks[a][order[a][b%3]];k2=ks[b][order[b][a%3]]
            p=text(k1,HELD_FORM)+'; '+text(k2,HELD_FORM)
            combined.append(dict(key=f'{c}-{a}-{b}',prompt=p,keys=(k1,k2),expected=words[a]+' '+words[b],states=(a,b)))
    req(len(combined)==18 and len(set(r['prompt']for r in combined))==18,'predeclared directed held pair set')
    return train,code,states,words,combined,dict(prov,lease_pin=lease.digest(),compiler=lex.digest(),native_codebook=words)

def bank_capture(core,code,train,records,cal,cal_records):
    """Actual current CA3 row and source compatibility; calibration outputs
    may gate availability, never choose output IDs or add training signals."""
    bank={};audit=[]
    good={r['case_id'] for r in cal['rows'] if r['completed_correct']}
    for r in train:
        k=r['visible'];prompt=r['prompt'];rec=[]
        with core.evaluation_context():
            with source_scope(core,code,'bound',None,rec):
                poles=[x.detach().cpu().clone()for x in core.compute_clause_attractor_poles(prompt)]
            indices=tuple(core.last_selected_ca3_pole_indices)
            sal=tuple(core.last_selected_ca3_pole_resonances)
        if len(poles)!=1 or len(indices)!=1 or indices[0]<0 or len(rec)<1:
            audit.append(dict(key=k,qualified=False,reason='not_single_native_pole'));continue
        p=poles[0].detach().cpu().clone();sha=hasharray(p.numpy());i=indices[0]
        n=sum(x['prompt']==prompt and x['selected_index']==i and x['selected_sha']==sha for x in records)
        cal_match=any(x['prompt']==text(k,CAL_FORM) and x['selected_index']==i and x['selected_sha']==sha for x in cal_records)
        ok=n>=3 and r['key'] in good and cal_match
        audit.append(dict(key=k,index=i,sha=sha,repeats=n,cal_complete=r['key']in good,cal_physical_match=cal_match,qualified=ok))
        if ok:bank[k]=(p,i,sha,float(sal[0]) if sal else 1.)
    # Do not use any physical address that qualified for multiple distinct
    # source classes; conflict checked separately before native test.
    return bank,audit

@contextlib.contextmanager
def factorial(core,code,bank,mode,receipt,score_ids=None):
    """Restrict hooks to this disposable owner and combined lexical prompt.
    For the controlled arms, the stock motor step is replaced at the third
    actual sensory call. Other actual calls retain original ordering. SON and
    l5 are set to the same independently chosen anchor for that arm."""
    req(mode in ('stock','natural','AB_A','AB_B','BA_A','BA_B','AA_A','BB_B','SUM_A','SUM_B','AZ_A','ZB_A','BZ_A','ZA_A'),'declared arm')
    C=type(core);S=type(core.son_column)
    cl0=C.compute_clause_attractor_poles;seq0=C._prepare_language_sequence
    step0=C._single_tick_cortical_step;query0=C._prepare_language_query
    son0=S.reset_for_new_stimulus;beam0=C._synthesize_neural_beam_search
    dec0=C._decoder_query;dec_descriptor=C.__dict__['_decoder_query'];dist0=C._language_token_distribution
    active=[];inside=[]
    @wraps(cl0)
    def clause(self,prompt,*a,**kw):
        raw=cl0(self,prompt,*a,**kw)
        if self is not core:return raw
        active.clear()
        if '; ' not in prompt:return raw
        parts=prompt.split('; ')
        if len(parts)!=2:return raw
        resolved=[code.visible(p)for p in parts]
        if any(v is None or v[0]not in bank for v in resolved):
            receipt.append(dict(prompt=prompt,mode=mode,qualified=False,reason='source_or_cal_skill_refused'));return raw
        keys=tuple(v[0]for v in resolved);A,B=(bank[k]for k in keys)
        if A[1]==B[1] or A[2]==B[2]:
            receipt.append(dict(prompt=prompt,mode=mode,qualified=False,reason='same_physical_address'));return raw
        q=dict(prompt=prompt,mode=mode,qualified=True,keys=keys,bank_indices=[A[1],B[1]],bank_sha=[A[2],B[2]],raw_indices=list(self.last_selected_ca3_pole_indices),step_inputs=[])
        receipt.append(q)
        if mode=='stock':return raw
        order=(B,A)if mode.startswith('BA')else(A,A)if mode.startswith('AA')else(B,B)if mode.startswith('BB')else(A,B)
        control=A if mode.endswith('_A')else B
        q['order']=[x[1]for x in order];q['control']=control[1];q['ordered_sha']=[x[2]for x in order]
        out=[v[0].to(raw[0]) for v in order]
        a_vec,b_vec=A[0].to(raw[0]),B[0].to(raw[0])
        z=F.normalize(F.normalize(a_vec,p=2,dim=0)+F.normalize(b_vec,p=2,dim=0),p=2,dim=0)
        req(float(z.norm())>.99,'nonzero common symmetric query')
        positional={'SUM_A':(z,z),'SUM_B':(z,z),'AZ_A':(a_vec,z),'ZB_A':(z,b_vec),'BZ_A':(b_vec,z),'ZA_A':(z,a_vec)}
        if mode in positional:
            out=list(positional[mode]);q['ordered_sha']=[hasharray(x.detach().cpu().numpy())for x in out]
            q['explicit_positional_control']=True
        self._record_pole_telemetry_from_vectors(out,[v[3]for v in order])
        if mode not in positional:req(self.last_selected_ca3_pole_indices==[v[1]for v in order],'exact qualified physical bank indices')
        q['common_query_sha']=hasharray(z.detach().cpu().numpy())
        active.append((q,control[0].to(raw[0]),z))
        return out
    @wraps(seq0)
    def seq(self,q,poles=None,**kw):
        if self is not core or not active or mode=='natural':return seq0(self,q,poles,**kw)
        if poles is None or len(poles)!=2:return seq0(self,q,poles,**kw)
        r,control,_=active[-1];inside.append([r,control,0])
        try:return seq0(self,q,poles,**kw)
        finally:
            req(inside[-1][2]==3,'two original actual sensory ticks and one controlled motor tick')
            req(r['step_inputs'][:2]==r['ordered_sha'],'exact independently ordered first two physical inputs');inside.pop()
    @wraps(step0)
    def step(self,x,*a,**kw):
        if self is core and inside:
            r,control,n=inside[-1];inside[-1][2]+=1
            if n==2:x=F.normalize(torch.roll(control,1,-1),p=2,dim=-1)
            r['step_inputs'].append(hasharray(x.detach().cpu().numpy()))
        return step0(self,x,*a,**kw)
    @wraps(query0)
    def query(self,prompt,*a,**kw):
        ret=query0(self,prompt,*a,**kw)
        if self is core and active and active[-1][0]['prompt']==prompt and mode!='natural':
            r,control,_=active[-1];return control,ret[1],ret[2]
        return ret
    @wraps(son0)
    def son(self,x,*a,**kw):
        if self is core.son_column and active and mode!='natural':
            r,control,_=active[-1];x=control;r['son_sha']=hasharray(x.detach().cpu().numpy())
        return son0(self,x,*a,**kw)
    def decoder(q_vec,poles):
        if active and mode!='natural':
            r,control,z=active[-1]
            return z.to(q_vec)
        return dec0(q_vec,poles)
    @wraps(dist0)
    def distribution(self,*args,**kw):
        raw=dist0(self,*args,**kw)
        if self is core and score_ids is not None and receipt:
            tokens,logits,_,_=raw
            if len(tokens)==50257 and all(t in tokens for t in score_ids):
                x=logits.detach().cpu().contiguous().numpy()
                pos=int(args[2] if len(args)>2 else kw['pos'])
                prefix=list(args[1] if len(args)>1 else kw['prefix'])
                receipt[-1].setdefault('scores',[]).append(dict(position=pos,prefix=prefix,eventful=bool(core.spiking_language_loop.last_spike_nonzero),score_sha=hasharray(x),scores={str(t):float(x[tokens.index(t)])for t in score_ids},argmax=int(tokens[int(np.argmax(x))])))
        return raw
    @wraps(beam0)
    def beam(self,q_vec,l5_vec,*a,**kw):
        if self is core and active:
            r,control,_=active[-1]
            if mode!='natural':l5_vec=F.normalize(torch.roll(control,1,-1),p=2,dim=-1)
            r['mesh_query_sha']=hasharray(q_vec.detach().cpu().numpy());r['mesh_query']=q_vec.detach().cpu().reshape(64).tolist();r['l5_sha']=hasharray(l5_vec.detach().cpu().numpy())
        try:return beam0(self,q_vec,l5_vec,*a,**kw)
        finally:
            if self is core and active:active.pop()
    C.compute_clause_attractor_poles=clause;C._prepare_language_sequence=seq;C._single_tick_cortical_step=step
    C._prepare_language_query=query;S.reset_for_new_stimulus=son;C._synthesize_neural_beam_search=beam
    C._decoder_query=staticmethod(decoder);C._language_token_distribution=distribution
    try:yield
    finally:
        C.compute_clause_attractor_poles=cl0;C._prepare_language_sequence=seq0;C._single_tick_cortical_step=step0
        C._prepare_language_query=query0;S.reset_for_new_stimulus=son0;C._synthesize_neural_beam_search=beam0
        C._decoder_query=dec_descriptor;C._language_token_distribution=dist0

def run(seed,assets,out,deadline=None,pilot=False):
    req(seed in SEEDS,'predeclared fresh seed');torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    train,code,states,words,combined,prov=prepare(seed,assets)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,source=prov,combined=combined,arms={},status='training',candidate_only=True,pilot=pilot)
    begun=time.monotonic()
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,allow_nan=False));t.replace(out)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);result['pristine']=data_sha256(core.export_runtime_state())
        for r in train:
            ids=core.encode_text(r['prompt']);tid=core.encode_text(r['answer']);req(len(tid)==1 and tid[0]not in ids,'hidden token')
        for r in combined:
            ids=core.encode_text(r['prompt']);tid=core.encode_text(r['expected']);req(len(tid)==2 and not set(tid)&set(ids),'hidden joint tokens')
        rec=[];phase=[];tick=int(core.chemistry.tick)
        with phase_scope('phase_split',seed+291,phase):
            with source_scope(core,code,'bound',None,rec):
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500)
                    schedule=[train[i]for i in rng.permutation(len(train))]+[train[i]for i in rng.permutation(len(train))]
                    pairs=[TokenizedDialogPair('blue23-acquire-single-skills',core.encode_text(r['prompt']),core.encode_text(r['answer']))for r in schedule]
                    weights=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    result.setdefault('weights',[]).append({k:v for k,v in weights.items() if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k)})
                    result['train_ticks']=int(core.chemistry.tick)-tick;save();print('wave',wave+1,result['train_ticks'],flush=True)
            frozen=data_sha256(core.export_runtime_state());result['frozen_pin']=frozen
            cal_cases=[GenerationCase(r['key'],'cal_single',text(r['visible'],CAL_FORM),(r['answer'],))for r in train]
            cal_rec=[]
            with source_scope(core,code,'bound',None,cal_rec):cal=run_native_generation_probe(core,cal_cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
            req(data_sha256(core.export_runtime_state())==frozen,'same owner after CAL')
            result['cal']=cal;save();print('cal',cal['completed_correct'],flush=True)
            bank,audit=bank_capture(core,code,train,rec,cal,cal_rec)
            # If an address associates with different source states, discard
            # all those physical rows, irrespective of test outcomes.
            index_states={}
            for k,(_,i,_,_) in bank.items():index_states.setdefault(i,set()).add(states[k])
            bank={k:v for k,v in bank.items()if len(index_states[v[1]])==1}
            req(data_sha256(core.export_runtime_state())==frozen,'same full native owner after bank capture')
            result['bank_audit']=audit;result['qualified_bank_size']=len(bank);save()
            # Independent HMT-4 audit uses the very same frozen disposable owner;
            # not mixed into order outcomes or learned weights.
            from .wave23_hmt4_native import audit as hmt4_audit
            try:
                if pilot:raise RuntimeError('predeclared second-owner pilot omits HMT4 repeat')
                hmt_result=hmt4_audit(core,code,train,seed,out.with_name(out.stem+'_hmt4.json'))
                result['hmt4_audit']=dict(status=hmt_result['status'],native_ticks=hmt_result['native_ticks'])
            except Exception as e:
                result['hmt4_audit']=dict(status='refused_or_failed',error=type(e).__name__+': '+str(e))
            req(data_sha256(core.export_runtime_state())==frozen,'same native owner after separate HMT4 audit');save()
            cases=[GenerationCase(r['key'],'held_two_skill',r['prompt'],(r['expected'],))for r in combined]
            with core.evaluation_context():
                score_ids=tuple(core.encode_text(w)[0]for w in words)+(core.eos_token_id,)
            req(data_sha256(core.export_runtime_state())==frozen,'score-only registry preparation exact rollback')
            result['score_ids']=score_ids
            positional_cases=[c for c,r in zip(cases,combined,strict=True) if r['states'][1]==(r['states'][0]+1)%3]
            arm_set=('stock','natural','AB_A','AB_B','BA_A','BA_B','SUM_A')if pilot else ('stock','natural','AB_A','AB_B','BA_A','BA_B','AA_A','BB_B','SUM_A','SUM_B','AZ_A','ZB_A','BZ_A','ZA_A')
            for arm in arm_set:
                transport=[]
                selected=positional_cases if arm in ('AZ_A','ZB_A','BZ_A','ZA_A')else cases
                with factorial(core,code,bank,arm,transport,score_ids):
                    post=run_native_generation_probe(core,selected,max_tokens=4,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==frozen,'same frozen full owner after factorial')
                result['arms'][arm]=dict(post=post,transport=transport);result['status']='evaluation';save();print(arm,post['completed_correct'],post['learned_eos'],sum(x['qualified']for x in transport),flush=True)
        result.update(status='complete',total_actual_ticks=result['train_ticks']+result['cal']['physical_ticks']+sum(x['post']['physical_ticks']for x in result['arms'].values()),wall_seconds=time.monotonic()-begun);save()
        if not pilot and deadline is not None and time.time()+360<deadline:
            from .wave23_pair_learning import measure
            q=measure(core,code,train,combined,bank,cal,seed,out.with_name(out.stem+'_pair_learning.json'),deadline=deadline)
            result['pair_learning_status']=q['status'];save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--deadline',type=float);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    run(a.seed,a.assets,a.out,a.deadline,a.pilot)
