"""Native skill for expressing calibrated source uncertainty, with fixed W.
Experimental source-only policy vs simple typed four-state carrier. Expected
evaluation labels are independent HELD empirical observation distributions.
M0 trains on source-only calibrated sets; M1 revises new context at fixed W.
'uncertain' is a taught skill, never inserted into free generation or logits.
"""
import argparse,json,math,random,time
from pathlib import Path
from collections import Counter
from hashlib import sha256
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import Flat,ASSETS,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from ..global_merge.experience_core import ExperienceCore
from .native_context import construct
from .fixture import source_fixture
from .context_reference_lease import compile as exact_compile,ALL
from .wave22_fixed_theta import refit
from .wave22_probabilistic_lease import compile,query
from .wave22_uncertainty import extract,partial
from ..hkb.bound_world import paired
from .native_reserve_growth import SourceIndex
from .learned_lexicon import learn
from .reference_lens import basis

SEEDS=(11807,11809,11813,11817)
UNKNOWN='unknown'
def selective_revision(owner,context,axes,salt):
    """Fixed prospective tuple groups, identical rule for independently observed sources.
    x=0: mixed, x=1: full rotation, x=2: untouched. No held label used."""
    _,body=owner.views(); packets=[]; events=set()
    a,b,z=axes
    for _,r in body._active.values():
        if r.context!=context:continue
        row=dict(r.after); x=row[a].index(1.0); y=row[b].index(1.0)
        if x==2:continue
        if x==0 and int(sha256(f'{salt}:{r.event}'.encode()).hexdigest()[:16],16)/2**64>=.5:continue
        label=row[z].index(1.0);row[z]=tuple(float(j==(label+1)%3) for j in range(3));events.add(r.event)
        packets.append(paired(r.event,r.group,r.partition,r.left,r.predicate,r.right,dict(r.before),row,place=(r.scope,r.context,r.time),revision=r.revision+1))
    req(len(packets)==2*len(events) and bool(events),'paired selective source revisions')
    for i in range(0,len(packets),256):owner.revise(tuple(packets[i:i+256]),expected_digest=owner.digest())
    return len(packets)

def _prepare(seed,assets):
    rows,codes,_,prov,initial=construct(seed,assets);Mbase,C,Ubase,H=source_fixture(seed+17000);req(Mbase.digest()==initial.owner.digest(),'canonical source')
    original=exact_compile(initial,tuple(c[2]for c in C),seed)
    M0=ExperienceCore.restore(Mbase.snapshot());U0=ExperienceCore.restore(Ubase.snapshot());n0=partial(M0,initial.locations[0][1],initial.axes[2],.45,seed+551);h0=partial(U0,initial.locations[0][1],initial.axes[2],.45,seed+551)
    s0,r0=refit(initial,M0,C)
    M1=ExperienceCore.restore(M0.snapshot());U1=ExperienceCore.restore(U0.snapshot());n1=selective_revision(M1,initial.locations[1][1],initial.axes,seed+951);h1=selective_revision(U1,initial.locations[1][1],initial.axes,seed+951)
    s1,r1=refit(s0,M1,C)
    M2=ExperienceCore.restore(M1.snapshot());U2=ExperienceCore.restore(U1.snapshot());n2=h2=0
    for _ in range(2):
        n2+=selective_revision(M2,initial.locations[1][1],initial.axes,seed+951);h2+=selective_revision(U2,initial.locations[1][1],initial.axes,seed+951)
    s2,r2=refit(s1,M2,C)
    # Independent reserved confidence coordinate; all typed source blocks
    # preserve their direction. A fixed energy budget and class-only control.
    g=original.calibration
    frame=np.concatenate([np.asarray(b.embedding)for b in g.frame.blocks]+[np.asarray(g.radii).T],axis=1)
    Q=np.linalg.qr(frame,mode='complete')[0];confidence=Q[:,frame.shape[1]]
    E,k=basis(original,'relation')
    class_basis=np.linalg.qr(np.random.default_rng(seed+707).normal(size=(64,4)))[0].T
    cb=tuple(prov['codebook'])+(UNKNOWN,)
    lexical=tuple((r['key'],r['prompt'],tuple(r['visible']))for r in rows if r['split']=='train')
    stages=[]
    for src,U in ((s0,U0),(s1,U1),(s2,U2)):
        L=compile(src,original,C);idx={};hard={};label={};truth={};details=[]
        for c,h in enumerate(H):
            obs=extract(U,h,src,'validate',c);counts=Counter((k,z)for k,z,_ in obs)
            for key in ALL:
                if key[2]!=c:continue
                cc=np.array([counts[key,j]for j in range(3)]);n=cc.sum();req(n>=6,'independent held support')
                # Predeclared empirical uncertainty, not the model prediction.
                truth[key]=int(cc.argmax())if cc.max()/n>=.8 else 3
                status,ps,z=query(src,L,key);req(z is not None,'probabilistic authority refused fixture: '+status)
                label[key]=ps[0]if len(ps)==1 else 3
                a=E@(E.T@z);b=z-a;v=math.sqrt(k*.7)*a+math.sqrt(k*.3/(k-1))*b
                # Confidence is an inference from calibrated set, not a token.
                sign=1. if len(ps)==1 else -1.
                y=math.sqrt(.7)*v+math.sqrt(.3)*sign*confidence
                req(abs(np.linalg.norm(y)-1)<1e-8,'same unit energy');idx[key]=y;hard[key]=class_basis[label[key]]
                details.append(dict(key=key,status=status,set=ps,source_label=label[key],held_distribution=cc.tolist(),held_label=truth[key]))
        comp=learn(lexical,codes.enc,codes.dec,src.model.source_pin);mk=lambda index,mode:SourceIndex(src,comp,codes.enc,codes.dec,codes.basis,index=index,authority=L,mode=mode)
        stages.append(dict(source=src,lease=L,idx=idx,hard=hard,source_label=label,truth=truth,geometry=mk(idx,'probability_geometry'),typed=mk(hard,'four_state_typed'),details=details))
    st0,st1,st2=stages
    req(all(np.array_equal(st0['idx'][key],st2['idx'][key]) and st0['source_label'][key]==st2['source_label'][key]for key in ALL),'exact M2 restored geometry and source decision')
    req(all(np.array_equal(st0['idx'][key],st1['idx'][key]) and st0['source_label'][key]==st1['source_label'][key]for key in ALL if key[2]!=1),'protected confidence and geometry')
    output=[]
    for r in rows:
        key=tuple(r['visible']);form=int(r['key'].rsplit('-',1)[1]);output.append(dict(r,split='train'if form==0 else 'newform',affected=key[2]==1,revision_group=('mixed','rotated','protected')[key[0]] if key[2]==1 else 'outside',teacher=cb[st0['source_label'][key]],expected=[cb[s['truth'][key]]for s in stages],source_expected=[cb[s['source_label'][key]]for s in stages]))
    cnt=Counter(r['teacher']for r in output if r['split']=='train');req(set(cnt)==set(cb)and min(cnt.values())>=3,'all four native skills have independent source support')
    return output,stages,dict(seed=seed,codebook=cb,source_pins=[s['source'].model.source_pin for s in stages],owners=[s['source'].owner.digest()for s in stages],calibration=original.digest(),leases=[s['lease'].digest()for s in stages],guards=[s['lease'].guard for s in stages],refits=[r0,r1,r2],real_revisions=[n0,n1,n2],held_revisions=[h0,h1,h2],details=[s['details']for s in stages],training_counts=dict(cnt))

def prepare(seed,assets):
    from .wave23_local_state import compile as slow_compile
    from .wave23_local_state_fast import compile_fast as local_compile,query_batch
    rows,stages,prov=_prepare(seed,assets)
    _,C,_,_=source_fixture(seed+17000)
    audits={}
    for policy,name in (('fit_threshold','local_state'),('fit_cal_corroborated','local_cal')):
        audits[name]=[]
        for stage in stages:
            L=local_compile(stage['source'],C,policy=policy)
            if name=='local_state'and stage is stages[1]:
                req(L.digest()==slow_compile(stage['source'],C,policy=policy).digest(),'native fixture direct and fast authority exact parity')
            stage[name+'_lease']=L
            stage[name]={k:s for k,_,s in query_batch(stage['source'],L)}
            audits[name].append(dict(pin=L.digest(),rows=L.rows,guards=L.guards))
    prov['local_audit']=audits
    for r in rows:
        k=r['visible']
        r['local_source_state']=[s['local_state'][k] for s in stages]
        r['local_cal_source_state']=[s['local_cal'][k] for s in stages]
    return rows,stages,prov

def run(seed,assets,out,mode,prepared=None):
    req(seed in SEEDS and mode in ('geometry','typed'),'bounded predeclared arms');torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    rows,stages,prov=prepare(seed,assets)if prepared is None else prepared;cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,mode=mode,source=prov,cases=rows,arms={},status='training',candidate_only=True)
    st=time.monotonic()
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,allow_nan=False));t.replace(out)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);result['pristine']=data_sha256(core.export_runtime_state())
        train=[r for r in rows if r['split']=='train'];groups={w:[r for r in train if r['teacher']==w]for w in prov['codebook']}
        for r in rows:
            q=core.encode_text(r['prompt']);req(all(len(core.encode_text(w))==1 and core.encode_text(w)[0]not in q for w in set(r['expected'])|{r['teacher']}),'hidden actual BPE')
        phase=[];records=[];tick=int(core.chemistry.tick)
        with phase_scope('phase_split',seed+291,phase):
            with source_scope(core,stages[0][mode],'bound',None,records):
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500);schedule=[]
                    for group in groups.values():
                        # Exactly 12 exposures per acquired source class, each
                        # source witnessed before revisiting; same in both arms.
                        ids=[]
                        while len(ids)<12:ids+=list(rng.permutation(len(group))[:12-len(ids)])
                        schedule += [group[i]for i in ids]
                    schedule=[schedule[i]for i in rng.permutation(len(schedule))]
                    pairs=[TokenizedDialogPair('blue23-selective-local-source',core.encode_text(r['prompt']),core.encode_text(r['teacher']))for r in schedule]
                    report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    result.setdefault('weights',[]).append({k:v for k,v in report.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k)})
                    result['train_ticks']=int(core.chemistry.tick)-tick;save();print('wave',wave+1,flush=True)
            frozen=data_sha256(core.export_runtime_state());result['frozen_pin']=frozen;save()
            for i,s in enumerate(stages[:2]):
                rec=[];cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['expected'][i],))for r in rows]
                with source_scope(core,s[mode],'bound',None,rec):post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==frozen,'same frozen native owner')
                result['arms'][f'M{i}']=dict(post=post,transport=rec);result['status']='evaluation';save();print('M',i,post['completed_correct'],flush=True)
            from .wave23_selective_retrieval_v2 import acquire,scoped as repair_scope,certify_bank
            w,bank,actual=acquire(core,stages[0],train,records,mode);req(data_sha256(core.export_runtime_state())==frozen,'same frozen physical bank')
            certified,cert_audit=certify_bank(w,bank,train,result['arms']['M0'])
            result['repair_bank']=dict(witnesses={i:vars(v)for i,v in w.items()},bank=bank,actual=actual,certified=cert_audit);result['repair_arms']={};save()
            for pol in ('qualified','local_certified','qualified_certified','context_certified','local_state','nearest','context_only','wrong_state','local_cal'):
                rec=[];subset=rows if pol in ('qualified','local_certified') else [r for r in rows if r['affected']]
                cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['expected'][1],))for r in subset]
                with repair_scope(core,stages[0],stages[1],pol,rec,witness=w,bank=certified if pol.endswith('_certified')else bank,carrier=mode):post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==frozen,'frozen native owner after source state routing')
                result['repair_arms'][pol]=dict(post=post,transport=rec);save();print('repair',pol,post['completed_correct'],flush=True)
            s=stages[2];rec=[];cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['expected'][2],))for r in rows]
            with source_scope(core,s[mode],'bound',None,rec):post=run_native_generation_probe(core,cases,max_tokens=3,max_physical_ticks=15000,max_seconds=600.,release_adaptation=False)
            req(data_sha256(core.export_runtime_state())==frozen,'same frozen native owner after real M2 restoration')
            result['arms']['M2']=dict(post=post,transport=rec);save();print('M',2,post['completed_correct'],flush=True)
        result.update(status='complete',total_actual_ticks=result['train_ticks']+sum(x['post']['physical_ticks']for x in result['arms'].values())+sum(x['post']['physical_ticks']for x in result['repair_arms'].values()),wall_seconds=time.monotonic()-st);save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('geometry','typed','both'),default='geometry');p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if a.preflight:
        try:
            r,s,d=prepare(a.seed,a.assets);a.out.write_text(json.dumps(dict(status='ready',source=d,cases=r,native_ticks=0),indent=2,allow_nan=False));print('ready',d['training_counts'],flush=True)
        except Exception as e:
            a.out.write_text(json.dumps(dict(status='refused',seed=a.seed,error=type(e).__name__+': '+str(e),native_ticks=0),indent=2));raise
    elif a.mode=='both':
        try:
            prepared=prepare(a.seed,a.assets);r,s,d=prepared
            a.out.write_text(json.dumps(dict(status='ready',source=d,cases=r,native_ticks=0),indent=2,allow_nan=False))
        except Exception as e:
            a.out.write_text(json.dumps(dict(status='refused',seed=a.seed,error=type(e).__name__+': '+str(e),native_ticks=0),indent=2));raise
        for mode in ('geometry','typed'):
            run(a.seed,a.assets,a.out.with_name(a.out.stem+'_'+mode+a.out.suffix),mode,prepared)
    else:run(a.seed,a.assets,a.out,a.mode)
