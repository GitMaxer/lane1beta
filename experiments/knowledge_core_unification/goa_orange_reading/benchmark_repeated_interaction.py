"""R20 same actual serialized cue/ZAP sequences, exact native source controls."""
from __future__ import annotations
import argparse,hashlib,json,statistics,time,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_hybrid_screen as hsrc
from . import benchmark_mhealth_consolidation as mh
from .benchmark_multi_screen import CountingBank
from .fixtures import activation,records
from .reading import LocalReadingSession,LocalPhaseChart
from .residual_screen import ResidualScreenSession
from .projection_screen import ProjectionScreenSession
from .repeated_interaction import RepeatedInteractionSession,SequenceRequest
from .benchmark_projection_screen import reference_cap
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,ROLES

POLICY_SHA='589d055e5ba0181be0097035c8d2d8d5348f8e586b8c2df87de6d4fa1f41b380'
REGIMES=('nearby_all','nearby_fragmented','reversed_large','mask_phase_drift')
ARMS=('direct','anchor_R20','energy16','pca16','energy32','pca32')

def load_policy():
    p=Path(__file__).with_name('R20_REPEATED_INTERACTION_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=POLICY_SHA:raise ValueError('R20 protocol changed')
    return json.loads(p.read_bytes())

def make_sequences(bank,bases,length,seed):
    chart=LocalPhaseChart.gaussian(bank.layout,2,seed=seed+7);other=LocalPhaseChart.gaussian(bank.layout,2,seed=seed+19)
    rng=np.random.default_rng(seed);out={}
    directions=rng.normal(size=(len(bases),2));directions/=np.linalg.norm(directions,axis=1)[:,None]
    for regime in REGIMES:
        seqs=[]
        for j,c in enumerate(bases):
            full=activation(bank,c);req=[]
            for i in range(length):
                a=full;active=(0,1,2);zones=None;phase=ROLES;ch=chart;delta=np.zeros(2)if i<=1 else .01*(i-1)*directions[j]
                if regime=='nearby_fragmented'and i:
                    a=bank.plan(c,[float(k%2==i%2)for k in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
                elif regime=='reversed_large'and i>1:
                    delta=(-1)**i*(.8 if i%3 else 2.)*(i-1)*directions[j]
                elif regime=='mask_phase_drift'and i>1:
                    a=bank.plan(c,[float(k%2==i%2)for k in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
                    active=((0,1,2),(2,0),(1,))[i%3];phase=('object','context')if i%2 else('relation',);ch=other if i%4==0 else chart
                    delta=(-1)**i*.5*(i-1)*directions[j];zones=a.zones[::2]if i%5==0 else None
                req.append(SequenceRequest(c,a,chart=ch,delta=tuple(map(float,delta)),phase_roles=phase,active=active,zones=zones,threshold=.2 if i%2==0 else .6,limit=2))
            seqs.append(tuple(req))
        out[regime]=seqs
    return out

def setup(bank,first,mode,n):
    if mode=='direct':return LocalReadingSession(bank),None,None,0,0
    if mode=='anchor_R20':return RepeatedInteractionSession(bank,max_anchor_bytes=reference_cap(bank,n,16)),None,None,0,0
    width=int(mode[-2:]);cap=reference_cap(bank,n,width);a=activation(bank,first)
    if mode.startswith('energy'):
        s=ResidualScreenSession(bank,max_prepared_bytes=cap);p=tuple(s.prepare_role(i,first,a,storage='fp32',packing='slab')for i in range(3));r=s.prepare_residual(first,a,coordinates=width,selection_policy='energy')
    else:
        s=ProjectionScreenSession(bank,max_prepared_bytes=cap);p=tuple(s.prepare_role(i,first,a,storage='fp32',packing='slab')for i in range(3));r=s.prepare_projection(first,a)
    return s,p,r,s.prepared_bytes,sum(x.build_source_bytes for x in p)+r.build_source_bytes

def read_batch(s,p,r,seq,mode):
    """Same caller-serialized source-current batch; live qualify every item."""
    start=time.process_time_ns();wall=time.perf_counter_ns();before=s.bank.calls;items=[];anchor_bytes=0;validation=0.
    if mode=='anchor_R20':
        batch=s.read_sequence(seq);anchor_bytes=batch.anchor_retained_bytes;validation=batch.validation_cpu_ms
        for x in batch.items:
            z=x.stats;v=x.receipt
            items.append(dict(receipt=v,score_cpu=z.score_cpu_ms,qual_cpu=z.qualification_cpu_ms,local=z.local_anchor_bytes_read,delta_bytes=z.query_delta_bytes_read,relative_delta=z.max_relative_delta,
                              anchor_payload=z.anchor_payload_bytes,basis_reads=0,query_gather=0,query_projection=0,query_indices=0,promotion=0,pair_gather=0,exact_rows=z.exact_role_rows,fallback=0,candidate_upper=z.candidate_upper_bytes))
    else:
        for req in seq:
            kw=dict(chart=req.chart,delta=req.delta,phase_roles=req.phase_roles,active=req.active,zones=req.zones,threshold=req.threshold,limit=req.limit)
            st=time.process_time_ns();fallback=int(mode!='direct'and req.active!=(0,1,2))
            if mode=='direct'or fallback:v=s.read(req.code,req.activation,**kw);z=None
            else:
                kw.pop('active')
                if mode.startswith('energy'):
                    # Only actual caller selected subsets, no activation
                    # mutation. Fragmented current subsets use R14 opt-in.
                    frag=len(req.activation.zones)<s.bank.zones or req.zones is not None
                    x=s.read_residual_C(p,r,req.code,req.activation,reuse_query_context=frag,**kw)
                else:x=s.read_projected_C(p,r,req.code,req.activation,**kw)
                v=x.receipt;z=x.stats
            score=(time.process_time_ns()-st)/1e6;st=time.process_time_ns();s.qualify_result(v,activation=req.activation);qual=(time.process_time_ns()-st)/1e6
            items.append(dict(receipt=v,score_cpu=score,qual_cpu=qual,local=0 if z is None else z.local_matrix_bytes_read,delta_bytes=0,relative_delta=0.,
                              anchor_payload=0,basis_reads=getattr(z,'basis_bytes_read',0),query_gather=getattr(z,'query_gather_bytes',0),query_projection=getattr(z,'query_projection_bytes',0),query_indices=getattr(z,'query_index_bytes',0),promotion=getattr(z,'promotion_bytes_total',0),pair_gather=getattr(z,'prepared_pair_gather_bytes',0),exact_rows=getattr(z,'pages_exact_roles',0),fallback=fallback,candidate_upper=getattr(z,'candidate_upper_bytes',0)))
    total_cpu=(time.process_time_ns()-start)/1e6;total_wall=(time.perf_counter_ns()-wall)/1e6
    # All actual qualification calls included, no score/page-authority reads.
    calls=s.bank.calls-before;assert calls==len(seq),(mode,calls,len(seq))
    return dict(items=items,anchor_bytes=anchor_bytes,validation_cpu=validation,total_cpu=total_cpu,total_wall=total_wall,qualifier_calls=calls)

def evaluate(bank,bases,label,length,seed,source_meta=None):
    n=len(bank.pages);first=bases[0];pin=bank.fingerprint();seqs=make_sequences(bank,bases,length,seed);truth={};out={}
    working_cap=65536+32*n*bank.layout.width
    for mode in ARMS:
        tracemalloc.start();probe=setup(bank,first,mode,n);_,setup_peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
        before=bank.calls;st=time.perf_counter_ns();ct=time.process_time_ns();s,p,r,retained,build=setup(bank,first,mode,n);setup_cpu=(time.process_time_ns()-ct)/1e6;setup_wall=(time.perf_counter_ns()-st)/1e6
        mode_row=dict(retained_prepared=retained,setup_source_bytes=build,setup_cpu_ms=setup_cpu,setup_wall_ms=setup_wall,setup_peak_bytes=setup_peak,setup_authority=bank.calls-before,regimes={})
        for regime,ss in seqs.items():
            z=dict(sequences=len(ss),items=0,exact=0,batch_cpu=[],batch_wall=[],first_score_cpu=[],later_score_cpu=[],qual_cpu=[],validation_cpu=0.,source_first=0,source_later=0,source_hash=0,qualifier_hash=0,local_anchor_or_matrix=0,delta_bytes=0,anchor_payload=0,basis_reads=0,query_gather=0,query_projection=0,query_indices=0,promotion=0,pair_gather=0,exact_rows=0,query_interactions=0,qualifier_calls=0,fallback=0,max_relative_delta=0.,candidate_upper_peak=0,anchor_bytes_max=0)
            for j,seq in enumerate(ss):
                batch=read_batch(s,p,r,seq,mode);z['batch_cpu'].append(batch['total_cpu']);z['batch_wall'].append(batch['total_wall']);z['validation_cpu']+=batch['validation_cpu'];z['anchor_bytes_max']=max(z['anchor_bytes_max'],batch['anchor_bytes']);z['qualifier_calls']+=batch['qualifier_calls']
                for i,item in enumerate(batch['items']):
                    v=item['receipt'];key=(regime,j,i);rec=records(v)
                    if mode=='direct':truth[key]=rec
                    else:assert rec==truth[key],(label,mode,key)
                    z['items']+=1;z['exact']+=1
                    z['first_score_cpu'if i==0 else'later_score_cpu'].append(item['score_cpu']);z['qual_cpu'].append(item['qual_cpu'])
                    z['source_first'if i==0 else'source_later']+=v.counts.payload_bytes_read
                    z['source_hash']+=v.counts.source_fingerprint_bytes;z['qualifier_hash']+=sum(h.page.payload.nbytes for h in v.hits);z['query_interactions']+=v.counts.query_interactions
                    for dest,src in (('local_anchor_or_matrix','local'),('delta_bytes','delta_bytes'),('anchor_payload','anchor_payload'),('basis_reads','basis_reads'),('query_gather','query_gather'),('query_projection','query_projection'),('query_indices','query_indices'),('promotion','promotion'),('pair_gather','pair_gather'),('exact_rows','exact_rows'),('fallback','fallback')):z[dest]+=item[src]
                    z['max_relative_delta']=max(z['max_relative_delta'],item['relative_delta']);z['candidate_upper_peak']=max(z['candidate_upper_peak'],item['candidate_upper'])
            for k in ('batch_cpu','batch_wall','first_score_cpu','later_score_cpu','qual_cpu'):
                z['median_'+k+'_ms']=statistics.median(z[k]);z['mean_'+k+'_ms']=statistics.mean(z.pop(k))
            z['cold_sequence_cpu_ms']=setup_cpu+z['mean_batch_cpu_ms'];z['cold_sequence_wall_ms']=setup_wall+z['mean_batch_wall_ms']
            z['score_only_sequence_cpu_ms']=z['mean_batch_cpu_ms']
            z['logical_score_byte_proxy']=z['source_first']+z['source_later']+z['local_anchor_or_matrix']+z['delta_bytes']+2*z['promotion']+z['query_gather']+z['query_projection']+z['pair_gather']
            # Representative full batch allocation probe, same source, not a
            # second hidden timed/qualified result. R20 anchor is built inside
            # the measured batch, hence don't double count retained anchor.
            tracemalloc.start();probe=read_batch(s,p,r,ss[0],mode);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
            z['batch_allocation_peak_example']=peak;z['working_peak_example']=max(setup_peak,retained+peak);z['working_cap_passed_sample']=z['working_peak_example']<=working_cap
            mode_row['regimes'][regime]=z
        out[mode]=mode_row;del s,p,r,batch,v,item
    # Explicit invalid scope checks on current real fixture (no source scan).
    s=RepeatedInteractionSession(bank,max_anchor_bytes=reference_cap(bank,n,16));a=activation(bank,first);refused=0
    for reqs in ((SequenceRequest(first,a,active=(0,)),SequenceRequest(first,a,active=(0,1))),
                 (SequenceRequest(first,a,zones=a.zones[:1]),SequenceRequest(first,a))):
        try:s.read_sequence(reqs)
        except ValueError:refused+=1
        else:raise AssertionError('uncovered anchor request accepted')
    assert bank.fingerprint()==pin
    return dict(label=label,pages=n,width=bank.layout.width,bases=len(bases),length=length,retained_caps=dict(energy16=reference_cap(bank,n,16),energy32=reference_cap(bank,n,32)),working_cap=working_cap,
                uncovered_role_zone_refusals=refused,bank_unchanged=True,source_meta=source_meta,arms=out)

def synthetic(seed,n,width,correlated):
    rng=np.random.default_rng(seed);lay=Layout(width=width);b=CountingBank(8,lay,capacity=n,seed=seed);bases=[np.linalg.qr(rng.normal(size=(d,4)))[0]for d in lay.roles]
    for i in range(n):
        fields=[u@rng.normal(size=4)+.04*rng.normal(size=u.shape[0])for u in bases]if correlated else[rng.normal(size=d)for d in lay.roles]
        c=HarmonicCode.from_fields(lay,fields);z=i%8;a=b.plan(c,[float(k==z)for k in range(8)],[0.]*8,[.5]*4,1);assert b.acquire(f'r20-{seed}-{i}',c,a,Event(c.fingerprint,i+1,z,1,1,.95,True))
    pages=b.pages;q=[]
    for j in range(4):
        if j==3:q.append(HarmonicCode.from_fields(lay,[rng.normal(size=d)for d in lay.roles]))
        else:
            p=pages[int(rng.integers(0,n))];q.append(HarmonicCode.from_fields(lay,[v+.08*rng.normal(size=len(v))for v in p.code.fields]))
    return evaluate(b,q,f'{"correlated"if correlated else"isotropic"}_{seed}',16,seed)

def main():
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    policy=load_policy();result=dict(policy_sha=POLICY_SHA,policy=policy,panels=[])
    def save(row):
        result['panels'].append(row);a.output.write_text(json.dumps(result,indent=2)+'\n');print('complete',row['label'],flush=True)
    for seed,n,width,corr in ((20101,512,256,False),(20103,2048,512,False),(20107,512,256,True),(20109,2048,512,True)):save(synthetic(seed,n,width,corr))
    def eval_hapt(bank,cases,active,label,measure_peak=True):
        rng=np.random.default_rng(20018);ids=rng.choice(len(cases),8,replace=False);return evaluate(bank,[cases[int(i)][0]for i in ids],'HAPT_actor_HELD',12,20018)
    hsrc.evaluate=eval_hapt;save(hsrc.hapt(a.hapt))
    mpolicy=mh.load_policy();rows=mh.load(a.mhealth)
    for split in mpolicy['splits']:
        fit=mh.sample(rows,set(split['fit']),16,withhold=12);bank,encode=mh.make_source(fit,split['seed']);held=mh.sample(rows,set(split['held']),6);rng=np.random.default_rng(split['seed']+20019);ids=rng.choice(len(held),8,replace=False)
        row=evaluate(bank,[encode(held[int(i)])for i in ids],f'MHEALTH_{split["seed"]}_HELD',12,split['seed']+20019,dict(source_sha=mh.MHEALTH_SHA,policy_sha=mh.POLICY_SHA,actors=split));save(row)

if __name__=='__main__':main()
