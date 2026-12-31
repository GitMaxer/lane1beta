"""Wave18D: actual frozen-owner post-CA3 conflict intervention.

A qualified source posterior may disagree with the actual retrieved CA3 row.
Only a source-qualified conflict can change the returned 64D pole. No target,
teacher word, or correct row index is ever supplied to the intervention.
The original native CA3 selection remains recorded; a bypass is not a new
bank selection. All training is ordinary bound+phase SLL with full vocabulary.
"""
import argparse,contextlib,json,random,time
from pathlib import Path
from functools import wraps
from hashlib import sha256
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import (Flat,ASSETS,GAIN,design,
    scoped as pre_scope,req,compile_sham,interact,unit,hasharray,
    data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair)
from ..blue_wave17_hypergraph.benchmark import fixture,FACETS
from ..blue_wave17_hypergraph.hypergraph import fit
from ..blue_wave17_hypergraph.spectral import fit_spectral,joint
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from .gate import qualify,classify
ARMS=('baseline','conflict_source','conflict_gram','conflict_bypass','global_source')

def acquire_sources(seed,provenance,rows):
    owner,fq,cq,_,_,_=fixture(seed+10000,'parity',144,72,144)
    model,_,_=fit(owner,fq,cq,FACETS);plan=fit_spectral(owner,model,fq,cq)
    req(model.current(owner) and model.digest()==provenance['model'] and
        plan.digest()==provenance['spectrum'],'current source acquisition exact')
    a,b,c=(FACETS[i] for i in provenance['compared_partition'])
    p={}
    for r in rows:
        x,y=r['visible'];status,v=joint(owner,model,plan,{a:x,b:y},(c,),location=model.location)
        req(status=='inferred_candidate_only','source posterior refused')
        p[r['prompt']]=v.tolist()
    return owner,model,p

@contextlib.contextmanager
def post_scope(core,codes,posterior,model,owner,witness,mode,receipt,rotation=None):
    """Wrap actual clause output, preserving original cleanup receipts.
    An intervention must follow exactly one selected and witnessed pole.
    """
    C=type(core);R=type(core.dendritic_plateau_readout)
    clause0=C.compute_clause_attractor_poles;clean0=R.clean_up_stimulus_in_ca3_attractor
    stack=[]
    @wraps(clean0)
    def clean(self,q,*a,**kw):
        if self is not core.dendritic_plateau_readout or not stack:return clean0(self,q,*a,**kw)
        prompt,records=stack[-1]
        x=q.detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
        y=torch.as_tensor(interact(x,codes[prompt][0],GAIN),dtype=q.dtype,device=q.device)
        result=clean0(self,y,*a,**kw)
        records.append((y.detach().clone(),result[0].detach().clone(),int(getattr(self,'last_top_pole_idx',-1))))
        return result
    @wraps(clause0)
    def clause(self,prompt,*a,**kw):
        if self is not core or prompt not in codes:return clause0(self,prompt,*a,**kw)
        records=[];stack.append((prompt,records))
        try:out=clause0(self,prompt,*a,**kw)
        finally:stack.pop()
        matches=[(y,p,i) for y,p,i in records if len(out)==1 and torch.equal(p,out[0])]
        if len(matches)!=1:
            receipt.append(dict(prompt=prompt,status='unqualified_multiple',changed=False));return out
        y,p,i=matches[0]
        x=p.detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
        d=None;status='unqualified'
        if model.current(owner):status,d=classify(witness,i,hasharray(x),posterior[prompt],model.source_digest)
        z=x;changed=False
        if status=='source_conflict' or (mode=='global_source' and status=='consistent'):
            if mode in ('conflict_source','global_source'):z=interact(x,codes[prompt][0],GAIN)
            elif mode=='conflict_gram':
                req(rotation is not None and np.max(abs(rotation@unit(x)-unit(x)))<1e-7,'current selected cue left frozen sham span')
                z=interact(x,rotation@codes[prompt][0],GAIN)
            elif mode=='conflict_bypass':
                raw=y.detach().float().cpu().numpy().reshape(64).astype(float)
                z=unit(raw)*np.linalg.norm(x)
            changed=mode!='baseline'
        actual=torch.as_tensor(z,dtype=out[0].dtype,device=out[0].device) if changed else out[0]
        receipt.append(dict(prompt=prompt,index=i,selected_sha=hasharray(x),selected=x.tolist(),
            incoming_sha=hasharray(y.detach().cpu().numpy()),output_sha=hasharray(actual.detach().cpu().numpy()),
            output=actual.detach().cpu().numpy().reshape(64).astype(float).tolist(),status=status,tv=d,changed=changed,
            angle=float(np.arccos(np.clip(unit(x)@unit(actual.detach().cpu().numpy().reshape(64).astype(float)),-1.,1.))),
            original_ca3_selection_retained_for_telemetry=True))
        return [actual] if changed else out
    C.compute_clause_attractor_poles=clause;R.clean_up_stimulus_in_ca3_attractor=clean
    try:yield
    finally:C.compute_clause_attractor_poles=clause0;R.clean_up_stimulus_in_ca3_attractor=clean0

def run(seed,assets,out):
    req(seed in (11213,11239,11261,11273,11279),'bounded seed');torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'BPE hash')
    rows,codes,provenance=design(seed);owner,model,posterior=acquire_sources(seed,provenance,rows)
    cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    started=time.monotonic();result=dict(seed=seed,cases=rows,source=provenance,arms={},candidate_only=True)
    def save():out.write_text(json.dumps(result,indent=2,allow_nan=False))
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocabulary')
        core.configure_online_learning(enabled=False);snap=core.export_runtime_state();pin=data_sha256(snap)
        tstate=torch.random.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
            req(data_sha256(core.export_runtime_state())==pin,'exact initial owner rollback')
        for r in rows:
            q=core.encode_text(r['prompt']);answer=core.encode_text(r['answer']);req(len(answer)==1 and answer[0] not in q,'hidden one-token teacher')
        cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],)) for r in rows]
        training=[r for r in rows if r['split']=='train'];req(len(training)==6,'six observed training sources')
        # Match prior native baseline, including preflight and pre-generation.
        traces=[]
        with pre_scope(core,codes,'stock',None,traces,preflight=True):
            for r in rows:core.compute_clause_attractor_poles(r['prompt'])
        restore();result['pristine']=pin;result['preflight']=traces
        phase_records=[];records=[];weights=[]
        with phase_scope('phase_split',seed+291,phase_records):
            with pre_scope(core,codes,'bound',None,records):
                pre=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
                records.clear()
                tick=int(core.chemistry.tick)
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500)
                    schedule=[training[i] for i in rng.permutation(len(training))]+[training[i] for i in rng.permutation(len(training))]
                    pairs=[TokenizedDialogPair('blue17-observed-teacher',core.encode_text(r['prompt']),core.encode_text(r['answer'])) for r in schedule]
                    report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    weights.append({k:v for k,v in report.items() if isinstance(v,(int,float)) and ('delta_norm' in k or 'spiking_updates' in k or 'tokens_trained' in k or 'eos_targets' in k)})
                    result.update(status='training',weights=weights,train_ticks=int(core.chemistry.tick)-tick,pre=pre,train_records=records);save()
            witness=qualify(tuple(r['prompt'] for r in training),posterior,records,model.source_digest)
            trained=data_sha256(core.export_runtime_state());result.update(trained_pin=trained,witnesses={i:vars(w) for i,w in witness.items()})
            # Actual final native clause preflight from exact rollback per case.
            final=[]
            with post_scope(core,codes,posterior,model,owner,witness,'baseline',final):
                for r in rows:
                    with core.evaluation_context():core.compute_clause_attractor_poles(r['prompt'])
            result.update(final_preflight=final);save()
            req(len(final)==18 and all('selected'in r for r in final),'one actual selected pole per frozen prompt')
            cue=np.asarray([r['selected'] for r in final]);rotation,rank,dim=compile_sham(cue,seed+941)
            actual=np.stack([interact(np.asarray(r['selected']),codes[r['prompt']][0],GAIN) if r['status']=='source_conflict' else r['selected'] for r in final])
            sham=np.stack([interact(np.asarray(r['selected']),rotation@codes[r['prompt']][0],GAIN) if r['status']=='source_conflict' else r['selected'] for r in final])
            gram=float(np.max(abs(actual@actual.T-sham@sham.T)));req(gram<1e-9,'whole Gram mismatch')
            result.update(gram=dict(rank=rank,dim=dim,delta=gram));save()
            for mode in ARMS:
                rec=[]
                with post_scope(core,codes,posterior,model,owner,witness,mode,rec,rotation):
                    post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==trained,'frozen trained owner rollback')
                result['arms'][mode]=dict(post=post,transport=rec)
                result.update(status='evaluation',phase_records=phase_records);save()
            base=result['arms']['baseline']['post']['rows']
            result['known_exact_parity']={mode:sum(data_sha256(a)==data_sha256(b) for a,b in zip(base,result['arms'][mode]['post']['rows']) if a['family_id']!='newpair') for mode in ARMS}
        result.update(status='complete',wall_seconds=time.monotonic()-started,total_actual_ticks=result['train_ticks']+pre['physical_ticks']+sum(a['post']['physical_ticks'] for a in result['arms'].values()),frozen_owner_rollback=True);save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e),wall_seconds=time.monotonic()-started);save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
