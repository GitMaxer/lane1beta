"""Prospective actual Flat CPU experiment, no runtime source edit.

HKB learns a hidden co-occurrence law from independently attested synthetic
sources. Native lessons teach an arbitrary lexical codebook for three category
states; only visible textual cue fields and inferred posterior enter transport.
The evaluation does not supply answer tokens to the organism. Whole-Gram sham
fixes raw native cue span. Flat dense is an equal-information comparator.
No claim of autonomous natural-language parsing or native acquisition of the
HKB law; this tests native expression and causal transport of acquired geometry.
"""
import argparse,contextlib,json,random,time,resource
from functools import wraps
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..hkb.bound_world import HOME
from ..hmce.vsa2_projector.native_probe import ASSETS
from ..blue_distributed_tangent.gram_sham import compile_sham,interact,unit
from .benchmark import fixture,FACETS
from .hypergraph import fit,observations,predict
from .spectral import fit_spectral,joint
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(11213,11239)
ARMS=('stock','bound','gram_sham','dense')
GAIN=.35
WORD_A=('amber','ivory','indigo');WORD_B=('circle','triangle','square');ANSWER=('copper','marble','velvet')
FORMS=('Module {a} carries marker {b}. Report the badge.', 'Read the badge for marker {b} on module {a}.')

def req(ok,msg):
    if not ok:raise RuntimeError(msg)

def hasharray(x):return sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest()

def design(seed):
    # All model learning isolated from the native answer word mapping.
    owner,fq,cq,held,hq,order=fixture(seed+10000,'parity',144,72,144)
    model,models,cal=fit(owner,fq,cq,FACETS);plan=fit_spectral(owner,model,fq,cq)
    req(model.method=='hypergraph','source hypergraph CAL did not qualify')
    # Select a discovered triple by deterministic order, not HELD outcomes.
    triple=next(b.axes for b in model.blocks if len(b.axes)==3)
    a,b,c=tuple(FACETS[i] for i in triple);loc=model.location
    truth={}
    for r in observations(held,hq,FACETS,'validate'):
        x,y,z=(r.labels[FACETS.index(i)] for i in (a,b,c));key=x,y
        req(key not in truth or truth[key]==z,'ambiguous teacher fixture');truth[key]=z
    req(len(truth)==9,'held source inventory must cover nine pairs')
    # Answer words assigned independently of the HKB geometry and never passed
    # to the source producer. Only native teacher/evaluator sees this codebook.
    words=tuple(np.random.default_rng(seed+781).permutation(ANSWER));basis=np.linalg.qr(np.random.default_rng(seed+91).normal(size=(64,3)))[0].T
    rows=[];codes={};audit=[]
    for x in range(3):
        for y in range(3):
            cue={a:x,b:y};state,prob=joint(owner,model,plan,cue,(c,),location=loc)
            status,full=predict(owner,models['dense'],cue,location=loc)
            req(state=='inferred_candidate_only' and status=='inferred_candidate_only','candidate refuses before native run')
            z=unit((prob-1/3)@basis);zflat=unit((np.array(full[c])-1/3)@basis)
            for i,form in enumerate(FORMS):
                prompt=form.format(a=WORD_A[x],b=WORD_B[y]);split='train' if i==0 and x!=y else 'newform' if x!=y else 'newpair'
                # Truth is read from independent held source events. No truth
                # or answer is included in codes/transform callback.
                rows.append(dict(key=f'{x}-{y}-{i}',prompt=prompt,split=split,answer=words[truth[x,y]],visible=(x,y)))
                codes[prompt]=(z,zflat)
            audit.append(dict(cue=cue,posterior=prob.tolist(),dense=list(full[c]),prediction=int(prob.argmax()),observed_held_label=truth[x,y]))
    req(len(codes)==18 and len([r for r in rows if r['split']=='train'])==6,'frozen prompt inventory')
    return rows,codes,dict(model=model.digest(),source_model=model.source_digest,spectrum=plan.digest(),structure=model.structure_digest,fit=model.fit_rows,cal=model.cal_rows,compared_partition=triple,cal_metrics=cal,source_rows=audit,codebook=words)

@contextlib.contextmanager
def scoped(core,codes,mode,rotation,rows,*,preflight=False):
    """Only the actual CA3 input during named clause calls, never teacher or motor.

    Class hooks are temporary and restricted to this exact disposable owner;
    native runtime serialization stays untouched. Stock path byte passes.
    """
    C=type(core);R=type(core.dendritic_plateau_readout);original_clause=C.compute_clause_attractor_poles;original_clean=R.clean_up_stimulus_in_ca3_attractor;stack=[]
    @wraps(original_clause)
    def clause(self,prompt,*args,**kwargs):
        if self is not core or prompt not in codes:return original_clause(self,prompt,*args,**kwargs)
        stack.append(prompt)
        try:return original_clause(self,prompt,*args,**kwargs)
        finally:stack.pop()
    @wraps(original_clean)
    def clean(self,q,*args,**kwargs):
        if self is not core.dendritic_plateau_readout or not stack:return original_clean(self,q,*args,**kwargs)
        prompt=stack[-1];x=q.detach().float().cpu().contiguous().numpy().reshape(64).astype(float);req(np.linalg.norm(x)>1e-12,'zero raw native cue')
        if mode=='stock' or preflight:y=q
        else:
            z=codes[prompt][1 if mode=='dense' else 0]
            # Refuse the Gram claim when a new native raw cue exits frozen span.
            if mode=='gram_sham':
                req(np.max(abs(rotation@unit(x)-unit(x)))<1e-7,'raw cue not in frozen Gram span');z=rotation@z
            yy=interact(x,z,GAIN);req(abs(np.linalg.norm(yy)-np.linalg.norm(x))<1e-7,'norm budget')
            y=torch.as_tensor(yy,dtype=q.dtype,device=q.device)
        out=original_clean(self,y,*args,**kwargs)
        p=out[0].detach().float().cpu().contiguous().numpy().reshape(64)
        data=dict(prompt=prompt,raw_sha=hasharray(x),presented_sha=hasharray(y.detach().cpu().numpy()),selected_sha=hasharray(p),selected_index=int(getattr(self,'last_top_pole_idx',-1)),norm=float(np.linalg.norm(x)),angle=float(np.arccos(np.clip(unit(x)@unit(y.detach().cpu().numpy().astype(float)),-1.,1.))))
        if preflight:data['raw']=x.tolist()
        rows.append(data);return out
    C.compute_clause_attractor_poles=clause;R.clean_up_stimulus_in_ca3_attractor=clean
    try:yield
    finally:C.compute_clause_attractor_poles=original_clause;R.clean_up_stimulus_in_ca3_attractor=original_clean


def run(seed,assets,out,arms=ARMS,waves=3):
    req(seed in SEEDS and type(waves) is int and 1<=waves<=3,'predeclared bounded run')
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'BPE hash')
    rows,codes,provenance=design(seed);started=time.monotonic()
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,arms={},source=provenance,cases=rows,gain=GAIN,shape=(2,128),full_vocab=50257,scope='native_expression_of_source_inferred_geometry_not_native_law_acquisition',candidate_only=True)
    def save():out.write_text(json.dumps(result,indent=2,allow_nan=False))
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocabulary')
        core.configure_online_learning(enabled=False);snap=core.export_runtime_state();pin=data_sha256(snap);tstate=torch.random.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
        def restore():
            core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tstate);random.setstate(py);np.random.set_state(npr)
            req(data_sha256(core.export_runtime_state())==pin,'exact initial owner rollback')
        # BPE control: answers never occur in any source prompt, no token mask.
        for r in rows:
            q=core.encode_text(r['prompt']);answer=core.encode_text(r['answer']);req(len(answer)==1 and answer[0] not in q,'hidden one-token teacher')
        req(len({tuple(core.encode_text(r['prompt'])) for r in rows})==18,'unique native source IDs')
        traces=[]
        with scoped(core,codes,'stock',None,traces,preflight=True):
            for r in rows:
                core.compute_clause_attractor_poles(r['prompt'])
        restore();req({r['prompt'] for r in traces}==set(codes),'actual preflight coverage')
        cue=np.asarray([r['raw'] for r in traces]);rotation,rank,dim=compile_sham(cue,seed+341)
        A=np.stack([interact(np.asarray(r['raw']),codes[r['prompt']][0],GAIN) for r in traces]);B=np.stack([interact(np.asarray(r['raw']),rotation@codes[r['prompt']][0],GAIN) for r in traces]);err=float(np.max(abs(A@A.T-B@B.T)));req(err<1e-9,'whole Gram mismatch')
        result.update(pristine=pin,gram=dict(rank=rank,dim=dim,delta=err,fp32_delta=float(np.max(abs(A.astype('<f4').astype(float)@A.astype('<f4').astype(float).T-B.astype('<f4').astype(float)@B.astype('<f4').astype(float).T)))),preflight=traces);save()
        cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['answer'],)) for r in rows]
        training=[r for r in rows if r['split']=='train']
        for mode in arms:
            restore();physical=[];weights=[];tick_before=int(core.chemistry.tick);records=[]
            with scoped(core,codes,mode,rotation,records):
                pre=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
                for wave in range(waves):
                    # balanced identical lexical schedule, two repetitions per wave.
                    rng=np.random.default_rng(seed+wave+500);schedule=[training[i] for i in rng.permutation(len(training))]+[training[i] for i in rng.permutation(len(training))]
                    pairs=[TokenizedDialogPair('blue17-observed-teacher',core.encode_text(r['prompt']),core.encode_text(r['answer'])) for r in schedule]
                    t=int(core.chemistry.tick);report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=('spiking','hippocampus'))
                    physical.append(int(core.chemistry.tick)-t)
                    weights.append({k:v for k,v in report.items() if isinstance(v,(int,float)) and ('delta_norm' in k or 'spiking_updates' in k or 'tokens_trained' in k or 'eos_targets' in k)})
                    result['arms'][mode]=dict(status='in_progress',physical=physical,weights=weights,pre=pre,transport_records=records);save()
                post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=5000,max_seconds=300.,release_adaptation=False)
            result['arms'][mode]=dict(status='complete',physical=physical,weights=weights,pre=pre,post=post,transport_records=records,train_ticks=int(core.chemistry.tick)-tick_before,final_owner=data_sha256(core.export_runtime_state()));restore();save()
        result.update(rollback_exact=True,wall_seconds=time.monotonic()-started,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,status='complete');save()
    except BaseException as e:
        result.update(status='failed',error=type(e).__name__+': '+str(e),wall_seconds=time.monotonic()-started);save();raise
    finally:core.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--waves',type=int,default=3);p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS);a=p.parse_args();run(a.seed,a.assets,a.out,tuple(a.arms),a.waves)
