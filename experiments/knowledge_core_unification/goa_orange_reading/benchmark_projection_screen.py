"""R18 locked learned contractive projection vs equal-cap R13 source energy."""
from __future__ import annotations
import argparse,hashlib,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_hybrid_screen as src
from .benchmark_multi_screen import CountingBank
from .fixtures import activation,records
from .reading import LocalReadingSession
from .residual_screen import ResidualScreenSession
from .projection_screen import ProjectionScreenSession
from . import benchmark_mhealth_consolidation as mh
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout

POLICY_SHA='a89046142abad8281942f5911e594f897390aed2c69bd87add4366c9ef291188'
THRESHOLDS=(.2,.6)
SCOPES=('all','alternating')

def load_policy():
    p=Path(__file__).with_name('R18_PROJECTION_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=POLICY_SHA:raise ValueError('R18 policy changed')
    return json.loads(p.read_bytes())

def plan(bank,c,scope,j):
    if scope=='all':return activation(bank,c)
    return bank.plan(c,[float(i%2==j%2)for i in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)

def reference_cap(bank,n,width):
    pair_dims=[bank.layout.slices[k+3].stop-bank.layout.slices[k+3].start for k in range(3)]
    role=n*(64*4+12)
    return role+sum(n*(min(width,d)*4+20)+2*d for d in pair_dims)

def metrics():
    return dict(cpu=[],wall=[],qual_cpu=[],exact=0,source_payload=0,source_hash=0,qualifier_hash=0,local=0,promotion=0,query_gather=0,basis_reads=0,query_projection=0,query_transforms=0,query_indices=0,exact_rows=0,pair_reads=0,query_interactions=0,score_authority=0,qualifier_authority=0,empty=0,max_residual=0.,candidate_upper_peak=0)

def add(m,v,z,cpu,wall,qcpu,score_calls,qual_calls):
    m['cpu'].append(cpu);m['wall'].append(wall);m['qual_cpu'].append(qcpu);m['exact']+=1;m['source_payload']+=v.counts.payload_bytes_read;m['source_hash']+=v.counts.source_fingerprint_bytes;m['qualifier_hash']+=sum(h.page.payload.nbytes for h in v.hits);m['query_interactions']+=v.counts.query_interactions;m['pair_reads']+=v.counts.interaction_blocks_read;m['score_authority']+=score_calls;m['qualifier_authority']+=qual_calls;m['empty']+=int(not v.hits)
    if z is not None:
        m['local']+=z.local_matrix_bytes_read;m['promotion']+=z.promotion_bytes_total;m['query_gather']+=getattr(z,'query_gather_bytes',0);m['query_indices']+=getattr(z,'query_index_bytes',0);m['basis_reads']+=getattr(z,'basis_bytes_read',0);m['query_projection']+=getattr(z,'query_projection_bytes',0);m['query_transforms']+=getattr(z,'query_transform_calls',0);m['exact_rows']+=z.pages_exact_roles;m['max_residual']=max(m['max_residual'],z.max_residual_radius);m['candidate_upper_peak']=max(m['candidate_upper_peak'],z.candidate_upper_bytes)

def finish(m,setup_cpu,setup_wall,direct=None):
    for k in ('cpu','wall','qual_cpu'):
        m['median_'+k+'_ms']=statistics.median(m[k]);m['mean_'+k+'_ms']=statistics.mean(m.pop(k))
    m['logical_score_byte_proxy']=m['source_payload']+m['local']+2*m['promotion']+m['query_gather']+m['query_projection']
    m['one_off_score_and_setup_ms']=setup_wall+m['median_wall_ms'];m['one_off_cpu_ms']=setup_cpu+m['median_cpu_ms']
    if direct is not None:
        saving=direct['mean_cpu_ms']-m['mean_cpu_ms'];m['cpu_break_even_queries']=setup_cpu/saving if saving>0 else None
    return m

def prepare(bank,first,mode,cap,width):
    a=activation(bank,first)
    if mode=='energy_R13':
        s=ResidualScreenSession(bank,max_prepared_bytes=cap);p=tuple(s.prepare_role(i,first,a,storage='fp32',packing='slab')for i in range(3));r=s.prepare_residual(first,a,coordinates=width,selection_policy='energy')
        ranks=[len(b.coords)for b in r.blocks];basis=0;indices=sum(b.index_bytes for b in r.blocks);grams=[];source_energy=[1.-float(np.sum(b.residual64**2)/max(np.sum(b.norm64**2),1e-300))for b in r.blocks]
    else:
        s=ProjectionScreenSession(bank,max_prepared_bytes=cap);p=()if mode=='pca_all'else tuple(s.prepare_role(i,first,a,storage='fp32',packing='slab')for i in range(3));r=s.prepare_projection(first,a,project_roles=mode=='pca_all')
        ranks=list(r.ranks);basis=sum(b.basis_bytes for b in r.blocks);indices=0;grams=[b.gram_upper for b in r.blocks];source_energy=[1.-float(np.sum(b.residual64**2)/max(np.sum(b.norm64**2),1e-300))for b in r.blocks]
    meta=dict(retained=s.prepared_bytes,unused_cap=cap-s.prepared_bytes,build_source=sum(x.build_source_bytes for x in p)+r.build_source_bytes,ranks=ranks,basis_bytes=basis,index_bytes=indices,gram_upper=grams,source_energy_fraction_proxy=source_energy,project_roles=mode=='pca_all')
    return s,p,r,meta

def read(s,p,r,c,a,mode,scope,t,kw):
    if mode=='energy_R13':x=s.read_residual_C(p,r,c,a,threshold=t,limit=2,reuse_query_context=scope=='alternating',**kw)
    else:x=s.read_projected_C(p,r,c,a,threshold=t,limit=2,**kw)
    return x.receipt,x.stats

def evaluate(bank,partitions,label,active=(0,1,2),measure_peak=True):
    assert active==(0,1,2);n=len(bank.pages);first=next(iter(partitions.values()))[0][0];truth={};baseline={}
    begin=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();ds=LocalReadingSession(bank);setup_cpu=(time.process_time_ns()-ct)/1e6;setup_wall=(time.perf_counter_ns()-st)/1e6;direct_setup_authority=bank.calls-begin
    for part,cases in partitions.items():
        for scope in SCOPES:
            for t in THRESHOLDS:
                m=metrics()
                for j,(c,_,_,kw)in enumerate(cases):
                    a=plan(bank,c,scope,j);before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();v=ds.read(c,a,threshold=t,limit=2,**kw);cpu=(time.process_time_ns()-ct)/1e6;wall=(time.perf_counter_ns()-st)/1e6;sc=bank.calls-before
                    before=bank.calls;ct=time.process_time_ns();ds.qualify_result(v,activation=a);qcpu=(time.process_time_ns()-ct)/1e6;qc=bank.calls-before
                    truth[(part,scope,t,j)]=records(v);add(m,v,None,cpu,wall,qcpu,sc,qc)
                baseline.setdefault(part,{})[scope+'/'+str(t)]=finish(m,setup_cpu,setup_wall)
    del ds,v
    panels={}
    for width in (16,32):
        cap=reference_cap(bank,n,width);models={}
        order=('energy_R13','pca_pairs','pca_all')if width==16 else('pca_all','pca_pairs','energy_R13')
        for mode in order:
            tracemalloc.start();probe=prepare(bank,first,mode,cap,width);_,setup_peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
            before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();s,p,r,row=prepare(bank,first,mode,cap,width);setup_cpu=(time.process_time_ns()-ct)/1e6;setup_wall=(time.perf_counter_ns()-st)/1e6
            row.update(setup_cpu_ms=setup_cpu,setup_ms=setup_wall,setup_peak=setup_peak,setup_authority=bank.calls-before,partitions={})
            for part,cases in partitions.items():
                for scope in SCOPES:
                    for t in THRESHOLDS:
                        m=metrics()
                        for j,(c,_,_,kw)in enumerate(cases):
                            a=plan(bank,c,scope,j);before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();v,z=read(s,p,r,c,a,mode,scope,t,kw);cpu=(time.process_time_ns()-ct)/1e6;wall=(time.perf_counter_ns()-st)/1e6;sc=bank.calls-before
                            before=bank.calls;ct=time.process_time_ns();s.qualify_result(v,activation=a);qcpu=(time.process_time_ns()-ct)/1e6;qc=bank.calls-before
                            assert records(v)==truth[(part,scope,t,j)],(label,mode,width,part,scope,t,j)
                            add(m,v,z,cpu,wall,qcpu,sc,qc)
                        key=scope+'/'+str(t);row['partitions'].setdefault(part,{})[key]=finish(m,setup_cpu,setup_wall,baseline[part][key])
                # Example actual query allocation under both scopes, no query
                # or source mutation. Not peak RSS/physical memory traffic.
                c,_,_,kw=cases[0]
                for scope in SCOPES:
                    a=plan(bank,c,scope,0);tracemalloc.start();v,z=read(s,p,r,c,a,mode,scope,.2,kw);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
                    row['partitions'][part][scope+'/0.2']['query_allocation_peak_example']=peak
                    row['partitions'][part][scope+'/0.2']['retained_plus_query_peak_example']=row['retained']+peak
            models[mode]=row;del s,p,r,v,z
        assert models['energy_R13']['retained']==cap
        assert all(m['retained']<=cap for m in models.values())
        panels[str(width)]=dict(cap=cap,models=models)
    return dict(label=label,pages=n,width=bank.layout.width,partitions={k:len(v)for k,v in partitions.items()},direct=dict(setup_authority=direct_setup_authority,partitions=baseline),caps=panels)

def synthetic_correlated(seed,n,width,queries):
    rng=np.random.default_rng(seed);lay=Layout(width=width);b=CountingBank(8,lay,capacity=n,seed=seed)
    # Independent low-rank source-only physical roles, with small full-space
    # nuisance. Actual native CountSketch source pages remain stock.
    bases=[np.linalg.qr(rng.normal(size=(d,4)))[0]for d in lay.roles]
    for i in range(n):
        fields=[u@rng.normal(size=4)+.04*rng.normal(size=u.shape[0])for u in bases]
        c=HarmonicCode.from_fields(lay,fields);z=i%8;a=b.plan(c,[float(k==z)for k in range(8)],[0.]*8,[.5]*4,1);assert b.acquire(f'corr{i}',c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    pin=b.fingerprint();pages=b.pages;cases=[]
    for i in range(queries):
        if i%4==3:c=HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles])
        else:
            p=pages[int(rng.integers(0,n))];c=HarmonicCode.from_fields(lay,[v+.10*rng.normal(size=len(v))for v in p.code.fields])
        cases.append((c,.2,2,{}))
    out=evaluate(b,{'HELD':cases},f'correlated_{seed}');assert b.fingerprint()==pin;out['bank_unchanged']=True;return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--queries',type=int,default=16);a=p.parse_args()
    policy=load_policy();result=dict(policy_sha=POLICY_SHA,policy=policy,panels=[])
    def save(row):
        result['panels'].append(row);a.output.write_text(json.dumps(result,indent=2)+'\n');print('complete',row['label'],flush=True)
    src.evaluate=lambda bank,cases,active,label,measure_peak=True:evaluate(bank,{'HELD':cases},label,active,measure_peak)
    for seed,n,width in ((78501,512,256),(78507,2048,512)):
        save(src.synthetic(seed,width,n,(0,1,2),a.queries))
    for seed,n,width in ((8818,512,256),(8819,2048,512)):save(synthetic_correlated(seed,n,width,a.queries))
    save(src.hapt(a.hapt))
    mpolicy=mh.load_policy();rows=mh.load(a.mhealth)
    for split in mpolicy['splits']:
        fit=mh.sample(rows,set(split['fit']),16,withhold=12);bank,encode=mh.make_source(fit,split['seed']);pin=bank.fingerprint()
        partitions={k:[(encode(x),.2,2,{})for x in mh.sample(rows,set(split[k.lower()]),6)]for k in ('CAL','HELD')}
        row=evaluate(bank,partitions,'MHEALTH_'+str(split['seed']));assert bank.fingerprint()==pin
        row.update(source_sha=mh.MHEALTH_SHA,policy_sha=mh.POLICY_SHA,actors=split,fit_windows=len(fit),bank_unchanged=True);save(row)

if __name__=='__main__':main()
