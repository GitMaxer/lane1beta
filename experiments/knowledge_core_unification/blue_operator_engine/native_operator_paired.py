"""Paired physical calibration of operator preferences, then frozen native reads.
No target enters any candidate forward or choice. Labels from reserved CAL
source observations are revealed only after four fixed-W physical onsets.
A/B native learning uses a shared source-CAL fixed plan, not the fitted policy.
"""
from __future__ import annotations
import argparse,contextlib,inspect,json,random,time
from collections import Counter
from dataclasses import asdict,dataclass
from functools import wraps
from hashlib import sha256,sha1
from pathlib import Path
import numpy as np
import torch
from .native_operator import base,Geometry,GenerationCase,TokenizedDialogPair,PROFILES,scoped,corpus_plan,summary_evaluation,weights_subset
from .native_operator_bank import PLANS,build
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,hasharray,run_native_generation_probe
from ..blue_zone_activation.geometry import unit
from .engine import Cost
from .native_operator_checkpoint import persist_current_owner
from ziwago.evaluation.native_generation_probe import _observe_raw_eos

SEEDS=(12241,12243)
NATIVE_OBJECTS=tuple(range(8));CAL_OBJECTS=tuple(range(8,12))
LAMBDA=.5;MIN_MARGIN=.02

def freeze(a):
    z=np.asarray(a,dtype='<f8');return np.frombuffer(z.tobytes(),dtype='<f8').reshape(z.shape)

def chosen_fixed(correct,utility,costs):
    return max(range(len(PLANS)),key=lambda j:(int(correct[:,j].sum()),float(utility[:,j].mean()),-float(costs[:,j].mean()),-j))

def ridge(X,Y):
    reg=np.eye(X.shape[1])*LAMBDA;reg[-1,-1]=1e-8
    return np.linalg.solve(X.T@X+reg,X.T@Y)

def fit_relative(H,U,C,index):
    return ridge(np.c_[H,np.ones(len(H))],U-U[:,[index]]),np.mean(C,axis=0)/max(float(np.mean(C,axis=0).max()),1.)

def propose(h,H,W,cost,index):
    x=np.asarray(h,float);supports=float(np.max(unit(H)@unit(x)))
    contexts=float(np.max(unit(H[:,48:])@unit(x[48:])))
    values=np.r_[x,1.]@W-.02*(cost-cost[index]);best=int(np.argmax(values));delta=float(values[best]-values[index])
    if contexts<.75:return index,'unseen_context',supports,contexts,delta
    if supports<.30:return index,'unseen_source',supports,contexts,delta
    if best==index or delta<MIN_MARGIN:return index,'no_qualified_advantage',supports,contexts,delta
    return best,'qualified_relative_margin',supports,contexts,delta

@dataclass(frozen=True)
class PairedModel:
    global_index:int
    weights:np.ndarray
    prototypes:np.ndarray
    normalized_cost:np.ndarray
    qualification:bool
    def __post_init__(self):
        w,h,c=(freeze(a)for a in (self.weights,self.prototypes,self.normalized_cost))
        req(w.shape==(65,4) and h.ndim==2 and h.shape[1]==64 and c.shape==(4,) and self.global_index in range(4),'paired model dimensions')
        req(all(np.isfinite(a).all()for a in (w,h,c)),'finite paired model')
        object.__setattr__(self,'weights',w);object.__setattr__(self,'prototypes',h);object.__setattr__(self,'normalized_cost',c)
    @property
    def nbytes(self):return self.weights.nbytes+self.prototypes.nbytes+self.normalized_cost.nbytes
    @property
    def pin(self):
        h=sha256();h.update(self.weights.tobytes()+self.prototypes.tobytes()+self.normalized_cost.tobytes());h.update(str((self.global_index,self.qualification)).encode());return h.hexdigest()
    def choose(self,frame):
        before=frame.digest
        best,why,support,ctx,delta=propose(frame.h,self.prototypes,self.weights,self.normalized_cost,self.global_index)
        if not self.qualification:best,why=self.global_index,'crossfit_gate_refusal'
        req(before==frame.digest,'paired choice mutated source representation')
        return PLANS[best],dict(reason=why,support=support,context_support=ctx,predicted_delta=delta)
    @classmethod
    def fit(cls,H,U,correct,C,groups):
        H=np.asarray(H,float);U=np.asarray(U,float);correct=np.asarray(correct,bool);C=np.asarray(C,float);groups=np.asarray(groups,int)
        req(H.shape==(len(groups),64) and U.shape==correct.shape==C.shape==(len(groups),4) and len(set(groups))>=3 and len(H)>=8,'paired CAL input card')
        req(all(np.isfinite(a).all()for a in (H,U,C)),'finite actual CAL outcomes')
        folds=[];samples=[]
        for g in sorted(set(groups)):
            ti=groups!=g;vi=np.where(~ti)[0];j=chosen_fixed(correct[ti],U[ti],C[ti]);W,cp=fit_relative(H[ti],U[ti],C[ti],j)
            row=[]
            for i in vi:
                k,reason,support,ctx,delta=propose(H[i],H[ti],W,cp,j)
                r=dict(i=int(i),group=int(g),baseline=PLANS[j],proposed=PLANS[k],chosen_alternative=k!=j,reason=reason,
                    source_support=support,context_support=ctx,predicted_delta=delta,actual_delta=float(U[i,k]-U[i,j]),
                    correct_baseline=bool(correct[i,j]),correct_proposed=bool(correct[i,k]));row.append(r);samples.append(r)
            folds.append(dict(group=int(g),n=len(row),delta=float(np.mean([r['actual_delta']for r in row])),
                accuracy_delta=sum(int(r['correct_proposed'])-int(r['correct_baseline'])for r in row),samples=row))
        alternatives=sum(r['chosen_alternative']for r in samples);delta=float(np.mean([r['actual_delta']for r in samples]));good=sum(r['delta']>0 for r in folds)
        correct_delta=sum(r['accuracy_delta']for r in folds)
        qual=bool(alternatives>=3 and good>=2 and delta>=MIN_MARGIN and correct_delta>=0 and all(r['accuracy_delta']>=0 for r in folds))
        j=chosen_fixed(correct,U,C);W,cp=fit_relative(H,U,C,j)
        model=cls(j,W,H,cp,qual)
        return model,dict(qualified=qual,criteria='>=3 alternatives, >=2 positive groups, mean actual utility improvement >=.02, total and every group first accuracy nonworse',alternatives=alternatives,positive_groups=good,mean_actual_utility_delta=delta,correct_delta=correct_delta,folds=folds)

class FrozenProvider:
    """Physical operator route given only a predeclared plan per source frame."""
    def __init__(self,source,mapping,model_bytes=0):
        self.source=source;self.mapping=dict(mapping);self.nbytes=source.nbytes+model_bytes
    def read(self,frame,atp,ado,pos):
        p=self.mapping[frame.digest];r,idx,g,c=self.source.readers[p].read(frame,atp,ado)
        return r,dict(plan=p,pages=idx.tolist(),g=g.tolist(),operator_bytes=self.nbytes,operator_cost=asdict(c),plan_scope='frozen_onset_assignment')
    def finish(self,scores,eventful):pass
    def observe(self,target,native_result=None):raise RuntimeError('frozen physical CAL/HELD unexpectedly modified native W')

def prep(log):return [r for r in log if r['kind']in ('ca3_observation','ca3_prepared','prep_tick')]

@contextlib.contextmanager
def capture_raw_distribution(core):
    name='_language_token_distribution';original=getattr(core,name);had=name in vars(core);prior=vars(core).get(name);rows=[]
    @wraps(original)
    def wrap(*args,**kw):
        ret=original(*args,**kw);tokens,logits=ret[:2]
        req(tokens==list(range(50257)) and logits.shape==(50257,) and torch.isfinite(logits).all(),'actual finite full native vocabulary logits')
        rows.append(logits.detach().float().cpu().contiguous().numpy().copy());return ret
    setattr(core,name,wrap)
    try:yield rows
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)

def onset(core,prompt,frame,provider,basis):
    # No label argument. Fixed-budget production onset; exact evaluation rollback.
    before=data_sha256(core.export_runtime_state());tick=int(core.chemistry.tick)
    logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
    with core.evaluation_context():
        with scoped(core,provider,{prompt:frame},basis,'post',logs,timing,np.eye(64)):
            with capture_raw_distribution(core) as raw:
                with _observe_raw_eos(core,strict=True,recovery_cap=0) as receipts:
                    result=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,release_adaptation=False)
                req(len(raw)==len(receipts)==1,'one physical onset distribution')
                req(result.get('generation_route')=='beam_decoder' and result.get('main_beam_entered') is True and result.get('online_dopamine_imprinted_tokens')==0,'native no-learning CAL route')
                r=receipts[0];end=int(core.chemistry.tick);scores=raw[0]
                req(end-tick==sum(timing['physical_ticks']) and end>tick,'exact actual CAL tick ledger')
                req(r['tick_after']-r['tick_before']==4,'one fixed native component window')
                req(r['vocabulary']==50257 and int(scores.argmax())==r['argmax'],'raw distribution argmax receipt')
                q=dict(logs=logs,physical_ticks=end-tick,clock_ledger=sum(timing['physical_ticks']),score_hash=hasharray(scores),winner=int(scores.argmax()),
                    observed_eventful=r['eventful'],native_receipt={k:r[k]for k in ('tick_before','tick_after','frame_ticks','vocabulary','argmax')},owner_pin=before)
    req(before==data_sha256(core.export_runtime_state()) and int(core.chemistry.tick)==tick,'exact calibration owner rollback')
    return q,scores

def reveal_score(scores,record,target):
    # Teacher target is unavailable to onset and only used on completed receipts.
    req(hasharray(scores)==record['score_hash'] and 0<=target<len(scores),'frozen score receipt')
    z=scores.astype(float);competitor=z.copy();competitor[target]=-np.inf;comp=int(competitor.argmax());margin=float(z[target]-z[comp]);sd=max(float(z.std()),1e-8)
    norm=float(np.clip(margin/sd,-8.,8.));event=bool(record['observed_eventful']);correct=event and record['winner']==target
    utility=float(correct)+.25*float(np.tanh(norm)) if event else -.25
    work=sum(Cost(**row['operator_cost']).counted for row in record['logs']if row['kind']=='post_read')
    return dict(correct=bool(correct),target_score=float(z[target]),competing_id=comp,competing_score=float(z[comp]),raw_margin=margin,score_std=sd,normalized_margin=norm,utility=utility,measured_work=work)

def histogram_sham(mapping,seed):
    values=list(mapping.values());keys=list(mapping)
    if len(set(values))<2:return None,0
    # Deterministic matched assignment; maximize changed positions without any labels.
    rng=np.random.default_rng(seed);best=None;changed=-1
    for _ in range(64):
        v=list(rng.permutation(values));n=sum(a!=b for a,b in zip(values,v))
        if n>changed:best=v;changed=n
    req(Counter(best)==Counter(values) and changed>0,'histogram-matched sham assignment')
    return dict(zip(keys,best)),changed

def read_policy(core,source,frames,basis,cases,mapping,model_bytes,owner_pin):
    req(owner_pin==data_sha256(core.export_runtime_state()),'identical held policy owner')
    provider=FrozenProvider(source,mapping,model_bytes);logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
    with scoped(core,provider,frames,basis,'post',logs,timing,np.eye(64)):
        post=run_native_generation_probe(core,cases,max_tokens=4,max_physical_ticks=15000,max_seconds=420.,release_adaptation=False)
    req(owner_pin==data_sha256(core.export_runtime_state()),'exact held policy rollback')
    req(post['physical_ticks']==sum(timing['physical_ticks']),'actual held clock ledger')
    obs={r['frame']:r['plan']for r in logs if r['kind']=='post_read' and r['pos']==0}
    req(obs==mapping,'frozen policy assignment reached native physical read')
    return dict(assignment=mapping,evaluation=post,metrics=summary_evaluation(post,core,cases),logs=logs,physical_ticks=post['physical_ticks'],owner_pin=owner_pin,
         reader_us=float(np.median(timing['reader_ns'])/1000.),operator_bytes=provider.nbytes)


def run(seed,assets,out,checkpoint):
    req(seed in SEEDS,'predeclared fresh paired CAL seed')
    core=base.make_core(seed,assets);geo=Geometry(seed+12150)
    rows,prov,words,a_train,b_train,a_held,b_held,casesA,casesB=corpus_plan(core,seed,True,NATIVE_OBJECTS)
    cal=sorted([r for r in rows if r['split']=='cal' and r['stage']=='A' and r['key'][0]in CAL_OBJECTS],key=lambda r:r['key'])
    # These CAL labels are NOT source gate or source fixed-plan calibration.
    source_rows=[r for r in rows if not (r['split']=='cal' and r['key'][0]in CAL_OBJECTS)]
    req(set(NATIVE_OBJECTS).isdisjoint(CAL_OBJECTS) and len(cal)>=8 and len({r['key'][0]for r in cal})>=3,'reserved physical CAL identity inventory')
    req(not {r['key']for r in cal}&{r['key']for r in source_rows},'physical CAL source exclusion')
    known={r['key']for r in a_train+b_train+a_held+b_held};ceiling=[]
    for c in range(4):
        ceiling+=sorted([r for r in rows if r['split']=='held' and r['key'][0]in NATIVE_OBJECTS and r['key'][2]==c and r['key']not in known],key=lambda r:r['key'])[:2]
    req(6<=len(ceiling)<=8,'separate fresh source ceiling panel')
    ceiling_cases=[GenerationCase('CEILING-'+str(r['key']),'independent_ceiling',base.prompt(r,1),(words[r['y']],))for r in ceiling]
    basis=np.linalg.qr(np.random.default_rng(seed+392).normal(size=(64,24)))[0].T
    _,shape,modules=PROFILES['fullwindow_bank'];fr={tuple(r['key']):geo.frame(r['roles'],'factorized') for r in rows}
    frames={base.prompt(r,f):fr[tuple(r['key'])]for r in rows for f in (0,1)}
    import ziwago.organism.integrated as integ
    def gitblob(p):
        b=Path(p).read_bytes();return sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    d=dict(seed=seed,status='preflight',source=prov,words=words,full_vocab=50257,native_ids=NATIVE_OBJECTS,physical_cal_ids=CAL_OBJECTS,
        cal_keys=[r['key']for r in cal],ceiling_keys=[r['key']for r in ceiling],stages={},scope='paired_actual_onset_credit_same_W_frozen_read_only',shape=shape,
        runtime_blobs={'flat':gitblob(inspect.getfile(type(core))),'integrated':gitblob(integ.__file__)},runtime_versions={'torch':torch.__version__,'cuda_available':torch.cuda.is_available()},
        source_pins={x.name:sha256(x.read_bytes()).hexdigest()for x in Path(__file__).parent.glob('*.py') if x.name in ('native_operator_paired.py','native_operator_checkpoint.py','native_operator.py','native_operator_bank.py','engine.py','prepared.py','selector.py','phasors.py','tensor_sketch.py')})
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(d,allow_nan=False));t.replace(out)
    save()
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete native vocabulary');core.configure_online_learning(enabled=False)
        for r in a_train+b_train+a_held+b_held+cal+ceiling:
            for form in (0,1):
                ids=core.encode_text(base.prompt(r,form));target=core.encode_text(words[r['y']]);req(len(target)==2 and not set(target)&set(ids),'teacher token absent from source prompt')
                for i in ids:core.get_vec64(i)
        snap=core.export_runtime_state();pin=data_sha256(snap);tstate=torch.random.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        d.update(status='running',initial_owner_pin=pin,initial_projector_pin=hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy()));save();previous=None;model=None
        for stage,train,cases,waves in [('A',a_train,casesA,3),('B',b_train,casesA+casesB,1)]:
            src=build(stage,'strong_fixed',seed,geo,source_rows,fr,previous,eos_id=int(core.eos_token_id));src.training=True
            rec=dict(status='training',source_fixed=src.fixed,train_ticks=0,weights=[],cal_metrics=src.cal_metrics);d['stages'][stage]=rec
            tick=int(core.chemistry.tick);logs=[];timing={'reader_ns':[],'physical_ns':[],'physical_ticks':[]}
            with scoped(core,src,frames,basis,'post',logs,timing,np.eye(64)):
                for wave in range(waves):
                    rr=np.random.default_rng(seed+500+wave+(100 if stage=='B' else 0));schedule=[train[i]for _ in range(2)for i in rr.permutation(len(train))]
                    pairs=[TokenizedDialogPair('blue-paired-source',core.encode_text(base.prompt(r,0)),core.encode_text(words[r['y']]))for r in schedule]
                    w=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+(4 if stage=='B' else 1),training_modules=modules)
                    rec['weights'].append(weights_subset(w));rec['train_ticks']=int(core.chemistry.tick)-tick;save();print(seed,stage,'train',rec['train_ticks'],flush=True)
            req(rec['train_ticks']==sum(timing['physical_ticks']),'actual native training tick ledger');src.begin_eval();rec['train_transport']=logs
            owner=data_sha256(core.export_runtime_state());rec['learned_owner_pin']=owner;rec['projector_pin']=hasharray(core.spiking_language_loop.w_projector.detach().float().cpu().numpy())
            if stage=='A':
                # Persist and reload the exact just-trained owner before any CAL.
                # No cross-run reuse, no digest relaxation.
                d['A_checkpoint']=persist_current_owner(core,checkpoint)
                req(d['A_checkpoint']['owner_pin']==owner,'same exact A owner before CAL')
                save();print(seed,'A checkpoint exact',d['A_checkpoint']['file_bytes'],flush=True)
                raw_rows=[];H=[];U=[];C=[];correct=[];groups=[];refused=[]
                for r in cal:
                    frame=fr[tuple(r['key'])];prompt=base.prompt(r,1);outcomes=[];score_arrays=[]
                    for p in PLANS:
                        q,scores=onset(core,prompt,frame,FrozenProvider(src,{frame.digest:p}),basis);outcomes.append(q);score_arrays.append(scores)
                        req(owner==data_sha256(core.export_runtime_state()),'same CAL owner')
                    matched=all(prep(q['logs'])==prep(outcomes[0]['logs']) and q['physical_ticks']==outcomes[0]['physical_ticks'] for q in outcomes)
                    if not matched:
                        refused.append(dict(key=r['key'],prompt=prompt,physical={p:q for p,q in zip(PLANS,outcomes)},reason='physical tick/prep mismatch; no target scoring'))
                        d['physical_cal_refused']=refused;save();continue
                    # Scoring only after all four observed physical distributions.
                    y=int(core.encode_text(words[r['y']])[0]);observations=[reveal_score(z,q,y)for z,q in zip(score_arrays,outcomes)]
                    receipt=dict(key=r['key'],prompt=prompt,frame=frame.digest,h=frame.h.tolist(),target_revealed_after_forward=y,
                        physical={p:{**q,'observed_outcome':obs}for p,q,obs in zip(PLANS,outcomes,observations)},ca3_prep_exact=True)
                    H.append(frame.h);groups.append(r['key'][0]);U.append([x['utility']for x in observations]);C.append([x['measured_work']for x in observations]);correct.append([x['correct']for x in observations])
                    raw_rows.append(receipt);d['physical_cal_rows']=raw_rows;save()
                model,qual=PairedModel.fit(H,U,correct,C,groups);H,U,C,correct=map(np.asarray,(H,U,C,correct))
                ranking=sorted(range(4),key=lambda j:(int(correct[:,j].sum()),float(U[:,j].mean()),-float(C[:,j].mean()),-j),reverse=True)
                d['calibration']=dict(model_pin=model.pin,model_bytes=model.nbytes,global_physical_fixed=PLANS[model.global_index],ranking=[PLANS[j]for j in ranking],
                    physical_ticks=sum(q['physical_ticks']for r in raw_rows for q in r['physical'].values()),reused_physical_ticks=0,
                    refused_physical_ticks=sum(q['physical_ticks']for r in refused for q in r['physical'].values()),qual=qual,weights=model.weights.tolist(),prototypes=model.prototypes.tolist(),normalized_cost=model.normalized_cost.tolist(),
                    metrics={p:dict(correct=int(correct[:,j].sum()),n=len(H),mean_utility=float(U[:,j].mean()),mean_work=float(C[:,j].mean()))for j,p in enumerate(PLANS)})
                print(seed,'CAL',d['calibration']['metrics'],qual['qualified'],flush=True);save()
            req(model is not None and model.pin==d['calibration']['model_pin'],'frozen A CAL predictor')
            fs=[frames[c.prompt]for c in cases];decisions={f.digest:model.choose(f)for f in fs};adaptive={k:v[0]for k,v in decisions.items()}
            rec['paired_decisions']={k:v[1]for k,v in decisions.items()};mappings=dict(source_fixed={f.digest:src.fixed for f in fs},physical_cal_fixed={f.digest:PLANS[model.global_index]for f in fs},paired_relative=adaptive)
            sham,n=histogram_sham(adaptive,seed+(0 if stage=='A' else 1));rec['histogram_changed']=n
            if sham is not None:mappings['paired_histogram_sham']=sham
            else:rec['histogram_status']='abstained_single_plan'
            rec['policies']={}
            for name,mapping in mappings.items():
                p=read_policy(core,src,frames,basis,cases,mapping,model.nbytes,owner);rec['policies'][name]=p
                print(seed,stage,name,p['metrics']['total']['complete'],p['physical_ticks'],flush=True);save()
            req(all(prep(p['logs'])==prep(rec['policies']['source_fixed']['logs'])for p in rec['policies'].values()),'policy CA3/motor/prep parity')
            rec['ca3_prep_exact']=True;rec['status']='complete';previous=src;save()
        # Distinct diagnostic panel selected BEFORE training. No plan selection
        # feedback from this ceiling, and no new training. Two strongest CAL plans.
        owner=data_sha256(core.export_runtime_state());d['ceiling']={'policies':{},'independent':True,'owner_pin':owner}
        fs=[frames[c.prompt]for c in ceiling_cases]
        for p in d['calibration']['ranking'][:2]:
            d['ceiling']['policies'][p]=read_policy(core,src,frames,basis,ceiling_cases,{f.digest:p for f in fs},model.nbytes,owner);save()
        pp=list(d['ceiling']['policies'].values());req(prep(pp[0]['logs'])==prep(pp[1]['logs']),'ceiling same CA3/motor prep')
        success=[{r['case_id']for r in q['evaluation']['rows']if r['completed_correct']}for q in pp]
        d['ceiling'].update(n=len(ceiling_cases),union_correct=len(success[0]|success[1]),best_fixed=max(map(len,success)),both_correct=len(success[0]&success[1]),ca3_prep_exact=True)
        core.load_runtime_state(snap,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
        req(data_sha256(core.export_runtime_state())==pin,'initial owner exact rollback')
        d['physical_ticks']=d['calibration']['physical_ticks']-d['calibration']['reused_physical_ticks']+d['calibration']['refused_physical_ticks']+sum(p['train_ticks']+sum(q['physical_ticks']for q in p['policies'].values())for p in d['stages'].values())+sum(q['physical_ticks']for q in pp)
        d.update(status='complete',restored_exact=True);save();print(seed,'COMPLETE',d['physical_ticks'],flush=True)
    except BaseException as e:
        d.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out,a.checkpoint)
