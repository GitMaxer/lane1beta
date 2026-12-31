"""Two independent observed HKB relations -> two-token native composition.
At fixed W revise only one factor in one context. Query contains four typed
visible factors and context, distinct from both hidden target tokens.
Control: equally energetic typed joint class, no token IDs in carrier.
"""
import argparse,itertools,json,math,random,time
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256
from collections import Counter
import numpy as np
import torch
from ..blue_wave17_hypergraph.native_candidate import Flat,ASSETS,scoped as source_scope,req,data_sha256,GenerationCase,run_native_generation_probe,TokenizedDialogPair
from ..blue_wave17_native_policy.native_profiles import PROFILES
from ..blue_wave17_phase_isolation.projection import scoped as phase_scope
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave18_context_charts.charts import fit,infer
from ..blue_wave17_hypergraph.benchmark import FACETS
from ..blue_wave17_hypergraph.hypergraph import observations
from ..blue_wave18_ca3_source_gate.native_dynamic import codec
from .fixture import source_fixture
from .wave21_revision import revise_context
from .learned_lexicon import learn
from .native_reserve_growth import SourceIndex
from .authority import issue
from .factor_frame import SIMPLEX
from .wave22_factor_local import posterior as factor_posterior

SEEDS=(11543,11549)
LITERALS=(('amber','ivory','indigo'),('circle','triangle','square'),('delta','gamma','sigma'),('red','blue','green'),('north','south','east'))
WORDS=(('copper','marble','velvet'),('gold','silver','stone'))
FORMS=('Module {a} carries marker {b} in chamber {e} with sensor {c} channel {d}. Report both badges.',
       'For channel {d} and sensor {c}, read both badges on module {a} with marker {b} in chamber {e}.')
@dataclass(frozen=True)
class Authority:
    source_pin:str
    owner_pin:str
    geometry_pin:str
    def digest(self):return sha256(json.dumps(vars(self),sort_keys=True).encode()).hexdigest()

class Joint:
    def __init__(self,owner,model,axes):self.owner=owner;self.model=model;self.axes=axes;self._cache={}
    def probs(self,key):
        x,y,u,v,c=key;out=[]
        for (i,j,z),q in zip(self.axes,((x,y),(u,v)),strict=True):
            cache=(i,j,z,q,c)
            if cache not in self._cache:
                p=factor_posterior(self.owner,self.model,(i,j,z),q,c)
                status,global_p=infer(self.owner,self.model,{i:q[0],j:q[1]},z,self.model.locations[c]);req(status=='inferred_candidate_only'and np.max(abs(p-global_p))<1e-12,'isolated and full joint posterior parity');self._cache[cache]=p
            out.append(self._cache[cache])
        return out

def prepare(seed,assets):
    M0,C,U0,H=source_fixture(seed+17000,h=144);models,_=fit(M0,C,FACETS);m0=models['local_shared_theta'];triples=[tuple(FACETS[i]for i in a)for a,s in m0.topology if len(a)==3]
    req(len(triples)==2 and not set(triples[0])&set(triples[1]),'two independently learned source triples')
    axes=tuple(triples);initial=Joint(M0,m0,axes);allkeys=tuple(itertools.product(range(3),repeat=5));P={k:initial.probs(k)for k in allkeys}
    # Covariate support only from independent held observers. No held label
    # or output influences choosing the six training joint classes/three
    # strictly unseen joint classes. Prospective coverage design.
    support=set()
    for c,h in enumerate(H):
        for r in observations(U0,h,FACETS,'validate'):
            a,b=(r.labels[FACETS.index(v)]for v in axes[0][:2]);u,v=(r.labels[FACETS.index(v)]for v in axes[1][:2]);support.add((a,b,u,v,c))
    rng=np.random.default_rng(seed+617);train=[];novel=[];test=[]
    offset=seed%3;missing={(a,(a+offset)%3)for a in range(3)}
    for c in range(3):
        cats={}
        for key in allkeys:
            if key[4]!=c or key not in support:continue
            pp=P[key];label=tuple(int(z.argmax())for z in pp);cats.setdefault(label,[]).append(key)
        req(len(cats)==9 and min(map(len,cats.values()))>=2,'full independently observed covariate support')
        for label,keys in sorted(cats.items()):
            order=rng.permutation(len(keys))
            if label in missing:novel.append(keys[order[0]])
            else:
                train.append(keys[order[0]])
                if (label[0]+c)%2==0:test.append(keys[order[1]])
    req(len(train)==18 and len(novel)==9,'strict unseen joint classes')
    keys=tuple(train+novel+test);ctx=m0.locations[1][1];M1=ExperienceCore.restore(M0.snapshot());U1=ExperienceCore.restore(U0.snapshot());n1=revise_context(M1,ctx,axes[0][2]);h1=revise_context(U1,ctx,axes[0][2])
    M2=ExperienceCore.restore(M1.snapshot());U2=ExperienceCore.restore(U1.snapshot());n2=h2=0
    for _ in range(2):n2+=revise_context(M2,ctx,axes[0][2]);h2+=revise_context(U2,ctx,axes[0][2])
    m1=fit(M1,C,FACETS)[0]['local_shared_theta'];m2=fit(M2,C,FACETS)[0]['local_shared_theta'];req(m0.topology==m1.topology==m2.topology,'fixed actual theta')
    sources=(initial,Joint(M1,m1,axes),Joint(M2,m2,axes));words=tuple(tuple(rng.permutation(w))for w in WORDS);enc,dec=codec(assets)
    # Distinct geometry, fixed norm. Posterior simplex norms may vary with
    # source counts; normalize each block without changing orientation.
    E=np.linalg.qr(np.random.default_rng(seed+816).normal(size=(64,18)))[0];J=np.linalg.qr(np.random.default_rng(seed+818).normal(size=(64,9)))[0].T
    unit=lambda x:np.asarray(x,float)/np.linalg.norm(x)
    rows=[]
    for i,k in enumerate(keys):
        vals=tuple(LITERALS[j][v]for j,v in enumerate(k));a,b,c,d,e=vals
        for form,f in enumerate(FORMS):
            rows.append(dict(key=f'{i}-{form}',visible=k,prompt=f.format(a=a,b=b,c=c,d=d,e=e),split='train'if i<18 and form==0 else 'newform'if i<18 else 'newjoint'if i<27 else 'newpair',affected=k[4]==1))
    lexical=tuple((r['key'],r['prompt'],r['visible'])for r in rows if r['split']=='train');stages=[]
    for s,U in zip(sources,(U0,U1,U2),strict=True):
        truth={};held_count=0
        for c,h in enumerate(H):
            for r in observations(U,h,FACETS,'validate'):
                a,b,z=(r.labels[FACETS.index(v)]for v in axes[0]);u,v,w=(r.labels[FACETS.index(v)]for v in axes[1]);key=a,b,u,v,c
                if key not in keys:continue
                req(key not in truth or truth[key]==(z,w),'independent held relation law');truth[key]=(z,w);held_count+=1
        req(len(truth)==len(keys),'prospective joint keys independently observed')
        geo={};typed={};pp={}
        for k in keys:
            p,q=s.probs(k);label=int(p.argmax()),int(q.argmax());req(label==truth[k],'qualified both actual source factors');pp[k]=(p,q)
            x=unit(p@SIMPLEX);y=unit(q@SIMPLEX);v=np.concatenate([SIMPLEX[j]for j in k]);v=unit(v)
            # relation1 + relation2 + typed visible/context + interaction;
            # fixed dimension/energy, no arbitrary class-token map.
            z=math.sqrt(.30)*E[:,:2]@x+math.sqrt(.30)*E[:,2:4]@y+math.sqrt(.25)*E[:,4:14]@v+math.sqrt(.15)*E[:,14:18]@np.kron(x,y)
            req(abs(np.linalg.norm(z)-1)<1e-8,'unit multidimensional carrier');geo[k]=z;typed[k]=J[label[0]*3+label[1]]
        comp=learn(lexical,enc,dec,s.model.source_pin,dimensions=5)
        def mk(idx,name):
            pin=sha256(json.dumps([(k,v.tolist())for k,v in sorted(idx.items())],separators=(',',':')).encode()).hexdigest()
            auth=issue(Authority(s.model.source_pin,s.owner.digest(),pin))
            return SourceIndex(s,comp,enc,dec,E[:,:3].T,index=idx,authority=auth,mode=name)
        stages.append(dict(source=s,geo=geo,typed_index=typed,geometry=mk(geo,'joint_geometry'),typed=mk(typed,'typed_joint_class'),truth=truth,pp=pp,held_count=held_count))
    for k in keys:
        req(np.array_equal(stages[0]['geo'][k],stages[2]['geo'][k]) and np.array_equal(stages[0]['typed_index'][k],stages[2]['typed_index'][k]),'M2 exact carrier restore')
        req(np.array_equal(stages[0]['pp'][k][1],stages[1]['pp'][k][1]),'other relation posterior exact under revision')
        if k[4]!=1:req(np.array_equal(stages[0]['geo'][k],stages[1]['geo'][k]),'protected context geometry exact')
    for r in rows:
        k=r['visible'];r['expected']=[' '.join(words[j][v]for j,v in enumerate(s['truth'][k]))for s in stages];r['teacher']=' '.join(words[j][int(np.argmax(p))]for j,p in enumerate(stages[0]['pp'][k]));r['expected_factors']=[s['truth'][k]for s in stages]
    return rows,stages,dict(seed=seed,axes=axes,theta=m0.topology,codebook=words,source_pins=[s['source'].model.source_pin for s in stages],owners=[s['source'].owner.digest()for s in stages],held_observations=[s['held_count']for s in stages],source_revisions=[n1,n2],held_revisions=[h1,h2],other_relation_preserved=len(keys),unseen_joint_classes=sorted(missing),training_joint_counts=dict(Counter(r['teacher']for r in rows if r['split']=='train')))

def run(seed,assets,out,mode,prepared=None):
    req(seed in SEEDS and mode in ('geometry','typed'),'bounded joint-expression candidate');torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    for f,h in ASSETS.items():req(sha256((assets/'data/gpt2'/f).read_bytes()).hexdigest()==h,'exact BPE')
    rows,stages,prov=prepare(seed,assets)if prepared is None else prepared;cfg,shape,modules=PROFILES['fullwindow_bank'];core=Flat(assets,workers=1,cpu_threads=1,seed=seed,integration_config=cfg,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
    result=dict(seed=seed,mode=mode,source=prov,cases=rows,arms={},status='training',candidate_only=True)
    begun=time.monotonic()
    def save():
        t=out.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,allow_nan=False));t.replace(out)
    try:
        core.spiking_language_loop.ensure_tokens(list(range(50257)));req(list(core.spiking_language_loop.token_ids)==list(range(50257)),'complete vocab');core.configure_online_learning(enabled=False);result['pristine']=data_sha256(core.export_runtime_state())
        for r in rows:
            p=core.encode_text(r['prompt'])
            req(all(len(core.encode_text(w))==2 and not set(core.encode_text(w))&set(p)for w in set(r['expected'])),'hidden two-token teacher')
        train=[r for r in rows if r['split']=='train'];req(set(Counter(r['teacher']for r in train).values())=={3},'six equally balanced joint outputs')
        phase=[];tick=int(core.chemistry.tick)
        with phase_scope('phase_split',seed+291,phase):
            with source_scope(core,stages[0][mode],'bound',None,[]):
                for wave in range(3):
                    rng=np.random.default_rng(seed+wave+500);schedule=[train[i]for i in rng.permutation(len(train))]+[train[i]for i in rng.permutation(len(train))]
                    pairs=[TokenizedDialogPair('blue22-observed-two-factor',core.encode_text(r['prompt']),core.encode_text(r['teacher']))for r in schedule]
                    report=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave+1,training_modules=modules)
                    result.setdefault('weights',[]).append({k:v for k,v in report.items()if isinstance(v,(int,float))and ('delta_norm'in k or 'spiking_updates'in k)})
                    result['train_ticks']=int(core.chemistry.tick)-tick;save();print('wave',wave+1,result['train_ticks'],flush=True)
            frozen=data_sha256(core.export_runtime_state());result['frozen_pin']=frozen;save()
            for i,s in enumerate(stages):
                cases=[GenerationCase(r['key'],r['split'],r['prompt'],(r['expected'][i],))for r in rows];rec=[]
                with source_scope(core,s[mode],'bound',None,rec):post=run_native_generation_probe(core,cases,max_tokens=4,max_physical_ticks=15000,max_seconds=800.,release_adaptation=False)
                req(data_sha256(core.export_runtime_state())==frozen,'same native full owner')
                result['arms'][f'M{i}']=dict(post=post,transport=rec);result['status']='evaluation';save();print('M',i,post['completed_correct'],post['learned_eos'],flush=True)
                if i==0:
                    # Predeclared floor: enough already acquired two-token
                    # skills to support a meaningful source revision.
                    result['baseline_qualified']=bool(sum(r['completed_correct']for r in post['rows']if r['family_id']=='train')>=12 and sum(r['completed_correct']for r in post['rows']if r['family_id']=='newjoint')>=6)
                    if not result['baseline_qualified']:break
        result.update(status='complete',total_actual_ticks=result['train_ticks']+sum(x['post']['physical_ticks']for x in result['arms'].values()),wall_seconds=time.monotonic()-begun);save()
    except BaseException as e:result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('geometry','typed','both'),default='geometry');p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if a.preflight:
        try:r,s,d=prepare(a.seed,a.assets);a.out.write_text(json.dumps(dict(status='ready',source=d,cases=r,native_ticks=0),indent=2,allow_nan=False));print('ready',d['training_joint_counts'],flush=True)
        except Exception as e:a.out.write_text(json.dumps(dict(status='refused',seed=a.seed,error=type(e).__name__+': '+str(e),native_ticks=0),indent=2));raise
    elif a.mode=='both':
        prepared=prepare(a.seed,a.assets)
        for mode in ('geometry','typed'):
            run(a.seed,a.assets,a.out.with_name(a.out.stem+'_'+mode+a.out.suffix),mode,prepared)
    else:run(a.seed,a.assets,a.out,a.mode)
