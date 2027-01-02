"""R19 unified exact source measurements, dev/CAL/HELD phases."""
from __future__ import annotations
import argparse,hashlib,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_hybrid_screen as hsrc
from . import benchmark_mhealth_consolidation as mh
from .benchmark_multi_screen import CountingBank
from .fixtures import activation,records
from .reading import LocalReadingSession
from .hybrid_screen import HybridScreenSession
from .multi_screen import MultiScreenSession
from .residual_screen import ResidualScreenSession
from .projection_screen import ProjectionScreenSession,allocate_ranks
from .plan_cost_selector import ARMS,retained_upper,fit_models
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout

POLICY_SHA='4a373b797cc2e86626d8a909c48c901b356d9a6e8b5e13ea12f6d2ccd2b0bb48'
THRESHOLDS=(.2,.6,.85,.96);SCOPES=('all','contiguous_half','alternating_half')

def load_policy():
    p=Path(__file__).with_name('R19_PLAN_COST_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=POLICY_SHA:raise ValueError('R19 locked policy modified')
    return json.loads(p.read_bytes())

def plan(bank,c,scope,j):
    if scope=='all':return activation(bank,c)
    if scope=='contiguous_half':allowed=[float((k<bank.zones//2)==(j%2==0))for k in range(bank.zones)]
    else:allowed=[float(k%2==j%2)for k in range(bank.zones)]
    return bank.plan(c,allowed,[0.]*bank.zones,[.5]*4,bank.zones)

def workload_scope(pages,activations):
    counts={z:0 for z in range(max(p.zone for p in pages)+1)}
    for p in pages:counts[p.zone]+=1
    populated=tuple(z for z,n in sorted(counts.items())if n>0);fractions=[];runs=[]
    for a in activations:
        sel=set(a.zones);fractions.append(sum(n for z,n in counts.items()if z in sel)/len(pages));r=0;last=False
        for z in populated:
            active=z in sel
            if active and not last:r+=1
            last=active
        runs.append(r)
    return dict(selected_fraction=statistics.mean(fractions),runs=statistics.mean(runs))

def source_profile(bank,first):
    """Actual source-only sampled pair energy profile; caller charges it."""
    a=activation(bank,first);allowed=set(a.zones);before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();pages=bank.pages
    sampled=[]
    for z in sorted(allowed):
        ps=[p for p in pages if p.zone==z]
        if ps:
            idx=np.linspace(0,len(ps)-1,min(8,len(ps)),dtype=int);sampled.extend(ps[int(i)]for i in idx)
    if not sampled:raise ValueError('empty authorized source profile')
    dims=tuple(bank.layout.slices[k+3].stop-bank.layout.slices[k+3].start for k in range(3));fractions={str(w):{'coord':[],'pca':[]}for w in (16,32)};source=0
    ranks={}
    for w in (16,32):
        cap=retained_upper('pca'+str(w),len(pages),bank.layout.width,dims);role=retained_upper('hybrid',len(pages),bank.layout.width,dims)
        ranks[w]=allocate_ranks(dims,len(pages),cap-role)[0]
    for k,d in enumerate(dims):
        sl=bank.layout.slices[k+3];mat=np.stack([p.payload[sl]for p in sampled]).astype(np.float64);source+=len(sampled)*d*4
        cov=mat.T@mat;e=np.maximum(np.linalg.eigvalsh(cov),0.);diag=np.maximum(np.diag(cov),0.);total=max(float(diag.sum()),1e-300)
        for w in (16,32):
            fractions[str(w)]['coord'].append(float(np.sort(diag)[-min(w,d):].sum()/total));fractions[str(w)]['pca'].append(float(e[-ranks[w][k]:].sum()/total))
    out={k:{m:float(np.mean(v))for m,v in row.items()}for k,row in fractions.items()}
    return dict(fractions=out,sampled_rows=len(sampled),source_bytes=source,cpu_ms=(time.process_time_ns()-ct)/1e6,wall_ms=(time.perf_counter_ns()-st)/1e6,authority_calls=bank.calls-before)

def setup(bank,first,mode,n):
    if mode=='direct':return LocalReadingSession(bank),None,None,0,0
    cap=retained_upper(mode,n,bank.layout.width);a=activation(bank,first)
    if mode=='hybrid':
        s=HybridScreenSession(bank,max_prepared_bytes=cap);p=tuple(s.prepare_role(i,first,a,storage='fp32',packing='slab')for i in range(3));return s,p,None,sum(x.logical_bytes for x in p),sum(x.build_source_bytes for x in p)
    if mode=='full':
        s=MultiScreenSession(bank,max_prepared_bytes=cap);p=s.prepare_C(first,a,storage='fp32',packing='slab');return s,p,None,p.logical_bytes,p.build_source_bytes
    width=int(mode[-2:])
    if mode.startswith('energy'):
        s=ResidualScreenSession(bank,max_prepared_bytes=cap);p=tuple(s.prepare_role(i,first,a,storage='fp32',packing='slab')for i in range(3));r=s.prepare_residual(first,a,coordinates=width,selection_policy='energy')
    else:
        s=ProjectionScreenSession(bank,max_prepared_bytes=cap);p=tuple(s.prepare_role(i,first,a,storage='fp32',packing='slab')for i in range(3));r=s.prepare_projection(first,a)
    return s,p,r,s.prepared_bytes,sum(x.build_source_bytes for x in p)+r.build_source_bytes

def read(s,p,r,c,a,mode,scope,t):
    if mode=='direct':return s.read(c,a,threshold=t,limit=2),None
    if mode=='hybrid':x=s.read_hybrid_C(p,c,a,threshold=t,limit=2)
    elif mode=='full':x=s.read_screened_C(p,c,a,threshold=t,limit=2)
    elif mode.startswith('energy'):x=s.read_residual_C(p,r,c,a,threshold=t,limit=2,reuse_query_context=scope=='alternating_half',lazy_pair_threshold=t>=.96)
    else:x=s.read_projected_C(p,r,c,a,threshold=t,limit=2)
    return x.receipt,x.stats

def measure_panel(bank,cases,label,phase):
    pages=bank.pages;n=len(pages);first=cases[0];pin=bank.fingerprint();regimes={};truth={}
    for scope in SCOPES:
        activations=[plan(bank,c,scope,j)for j,c in enumerate(cases)];scope_info=workload_scope(pages,activations)
        for t in THRESHOLDS:regimes[scope+'/'+str(t)]=dict(scope=scope,threshold=t,queries=len(cases),**scope_info)
    tracemalloc.start();probe=source_profile(bank,first);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
    profile=source_profile(bank,first);profile['peak_bytes']=peak
    result=dict(label=label,phase=phase,pages=n,width=bank.layout.width,regimes=regimes,profile=profile,arms={})
    # Direct oracle first; other arms separately resident, fixed order rotated
    # by deterministic panel label to reduce sequential allocation bias.
    shift=int.from_bytes(hashlib.sha256(label.encode()).digest()[:2],'little')%6;rest=ARMS[1:];order=('direct',)+rest[shift:]+rest[:shift]
    for mode in order:
        tracemalloc.start();probe=setup(bank,first,mode,n);_,setup_peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
        before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();s,p,r,retained,build=setup(bank,first,mode,n);setup_cpu=(time.process_time_ns()-ct)/1e6;setup_wall=(time.perf_counter_ns()-st)/1e6
        arm=dict(retained_bytes=retained,setup_peak_bytes=setup_peak,setup_cpu_ms=setup_cpu,setup_wall_ms=setup_wall,setup_source_bytes=build,setup_authority_calls=bank.calls-before,regimes={})
        for key,info in regimes.items():
            scope,t=info['scope'],info['threshold'];m=dict(score_cpu=[],qual_cpu=[],wall=[],exact=0,source_payload=0,source_hash=0,qualifier_hash=0,local=0,promotion=0,query_gather=0,query_projection=0,pair_gather=0,basis_reads=0,query_indices=0,query_interactions=0,score_authority=0,qualifier_authority=0,empty=0)
            for j,c in enumerate(cases):
                a=plan(bank,c,scope,j);before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();v,z=read(s,p,r,c,a,mode,scope,t);m['score_cpu'].append((time.process_time_ns()-ct)/1e6);m['wall'].append((time.perf_counter_ns()-st)/1e6);m['score_authority']+=bank.calls-before
                before=bank.calls;ct=time.process_time_ns();s.qualify_result(v,activation=a);m['qual_cpu'].append((time.process_time_ns()-ct)/1e6);m['qualifier_authority']+=bank.calls-before
                rec=records(v)
                if mode=='direct':truth[(key,j)]=rec
                else:assert rec==truth[(key,j)],(label,mode,key,j)
                m['exact']+=1;m['source_payload']+=v.counts.payload_bytes_read;m['source_hash']+=v.counts.source_fingerprint_bytes;m['qualifier_hash']+=sum(h.page.payload.nbytes for h in v.hits);m['query_interactions']+=v.counts.query_interactions;m['empty']+=int(not v.hits)
                if z is not None:
                    m['local']+=z.local_matrix_bytes_read;m['promotion']+=z.promotion_bytes_total;m['query_gather']+=getattr(z,'query_gather_bytes',0);m['query_projection']+=getattr(z,'query_projection_bytes',0);m['pair_gather']+=getattr(z,'prepared_pair_gather_bytes',0);m['basis_reads']+=getattr(z,'basis_bytes_read',0);m['query_indices']+=getattr(z,'query_index_bytes',0)
            qpeak=0
            for j,c in enumerate(cases[:2]):
                a=plan(bank,c,scope,j);tracemalloc.start();v,z=read(s,p,r,c,a,mode,scope,t);s.qualify_result(v,activation=a);_,qp=tracemalloc.get_traced_memory();tracemalloc.stop();qpeak=max(qpeak,qp)
            m['query_peak_bytes']=qpeak;m['mean_query_cpu_ms']=statistics.mean(m['score_cpu'])+statistics.mean(m['qual_cpu']);m['mean_score_cpu_ms']=statistics.mean(m.pop('score_cpu'));m['mean_qual_cpu_ms']=statistics.mean(m.pop('qual_cpu'));m['mean_score_wall_ms']=statistics.mean(m.pop('wall'));arm['regimes'][key]=m
        result['arms'][mode]=arm;del s,p,r,v,z
    assert bank.fingerprint()==pin;result['bank_unchanged']=True;return result

def synthetic(seed,n,width,kind,phase):
    rng=np.random.default_rng(seed);lay=Layout(width=width);b=CountingBank(8,lay,capacity=n,seed=seed);bases=[np.linalg.qr(rng.normal(size=(d,4)))[0]for d in lay.roles]
    for i in range(n):
        if kind=='skew':
            z=i if i<8 else int(rng.choice(8,p=[.35,.2,.1,.1,.08,.07,.05,.05]))
        else:z=i%8
        correlated=kind in ('correlated','shifted')or kind in ('mixed','skew')and z%2==0
        fields=[u@rng.normal(size=4)+.04*rng.normal(size=u.shape[0])for u in bases]if correlated else[rng.normal(size=d)for d in lay.roles]
        c=HarmonicCode.from_fields(lay,fields);a=b.plan(c,[float(k==z)for k in range(8)],[0.]*8,[.5]*4,1);assert b.acquire(f's{seed}-{i}',c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    pages=b.pages;cases=[]
    shift=kind in ('shifted','skew','isotropic_shift')
    for j in range(12):
        if j%(2 if shift else 4)==0:c=HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles])
        else:
            p=pages[int(rng.integers(0,n))];c=HarmonicCode.from_fields(lay,[v+rng.normal(0,.25 if shift else .10,size=len(v))for v in p.code.fields])
        cases.append(c)
    return measure_panel(b,cases,f'{kind}_{seed}',phase)

def mhealth_panels(path,part):
    policy=mh.load_policy();rows=mh.load(path)
    for split in policy['splits']:
        fit=mh.sample(rows,set(split['fit']),16,withhold=12);bank,encode=mh.make_source(fit,split['seed'])
        windows=mh.sample(rows,set(split[part]),6);rng=np.random.default_rng(split['seed']+(19019 if part=='cal'else 19020));ids=rng.choice(len(windows),36,replace=False);cases=[encode(windows[int(i)])for i in ids]
        p=measure_panel(bank,cases,f'MHEALTH_{split["seed"]}_{part.upper()}',part);p.update(source_sha=mh.MHEALTH_SHA,actors=split,fit_windows=len(fit),query_window_count=len(cases));yield p

def hapt_panel(path):
    def eval_hapt(bank,cases,active,label,measure_peak=True):
        rng=np.random.default_rng(19018);ids=rng.choice(len(cases),36,replace=False);q=[cases[int(i)][0]for i in ids];return measure_panel(bank,q,'HAPT_actor_HELD','held')
    hsrc.evaluate=eval_hapt
    return hsrc.hapt(path)

def save_json(path,x):path.write_text(json.dumps(x,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('dev','cal','held'),required=True);p.add_argument('--hapt',type=Path);p.add_argument('--mhealth',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--frozen-model',type=Path);p.add_argument('--frozen-gate',type=Path);a=p.parse_args()
    policy=load_policy();result=dict(policy_sha=POLICY_SHA,phase=a.phase,panels=[])
    if a.phase!='dev':
        if not a.frozen_model:raise ValueError('independent phase needs frozen dev model')
        m=json.loads(a.frozen_model.read_text())
        if m['policy_sha']!=POLICY_SHA or m['fit_phase']!='dev':raise ValueError('wrong frozen model provenance')
        result['frozen_model_sha']=hashlib.sha256(a.frozen_model.read_bytes()).hexdigest()
    if a.phase=='held':
        if not a.frozen_gate:raise ValueError('held needs frozen CAL gate')
        gate=json.loads(a.frozen_gate.read_text())
        if gate['policy_sha']!=POLICY_SHA or gate['model_sha']!=result['frozen_model_sha']:raise ValueError('CAL gate mismatch')
        result['frozen_gate_sha']=hashlib.sha256(a.frozen_gate.read_bytes()).hexdigest()
    def save(row):
        result['panels'].append(row);save_json(a.output,result);print('complete',row['label'],flush=True)
    splitkey={'dev':'development','cal':'calibration','held':'held_shifted'}[a.phase]
    for seed,n,width,kind in policy[splitkey]:save(synthetic(seed,n,width,kind,a.phase))
    if a.phase in ('cal','held'):
        if not a.mhealth:raise ValueError('independent MHEALTH workload required')
        for row in mhealth_panels(a.mhealth,a.phase):save(row)
    if a.phase=='held':
        if not a.hapt:raise ValueError('independent HAPT held workload required')
        save(hapt_panel(a.hapt))
    if a.phase=='dev':
        st=time.process_time_ns();model=fit_models(result['panels']);elapsed=(time.process_time_ns()-st)/1e6
        model_path=a.output.with_name('R19_FROZEN_DEV_MODEL.json');save_json(model_path,dict(policy_sha=POLICY_SHA,fit_phase='dev',dev_measurement_sha=hashlib.sha256(a.output.read_bytes()).hexdigest(),offline_fit_cpu_ms=elapsed,model=model))
        print('frozen dev model',hashlib.sha256(model_path.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':main()
