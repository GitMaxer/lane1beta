"""R21 locked piecewise/nearby/mask-drift serialized exact read benchmarks."""
from __future__ import annotations
import argparse,hashlib,json,time,statistics,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_repeated_interaction as base
from . import benchmark_repeated_grouped as group
from . import benchmark_hybrid_screen as hsrc
from . import benchmark_mhealth_consolidation as mh
from .multi_anchor_interaction import MultiAnchorInteractionSession
from .fixtures import records,activation
from .reading import LocalPhaseChart
from .repeated_interaction import SequenceRequest
from .benchmark_projection_screen import reference_cap

SHA='87cdbcdfc924d40b53f5ef2f44f5c598d60a58d0508a6e1118adeb87bb01b890'
ARMS=('direct','anchor_R20','anchor2_R21','anchor4_R21','energy16','pca16','energy32','pca32')
def load_policy():
    p=Path(__file__).with_name('R21_MULTI_ANCHOR_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA:raise ValueError('R21 protocol changed')
    return json.loads(p.read_bytes())

def make_sequences(bank,bases,length,seed):
    ss=base.make_sequences(bank,bases,length,seed)
    chart=LocalPhaseChart.gaussian(bank.layout,2,seed=seed+71)
    rng=np.random.default_rng(seed+31)
    for name in ('piecewise_two','piecewise_four','alternating_two'):
        seqs=[]
        for c in bases:
            a=activation(bank,c);d=rng.normal(size=2);d/=np.linalg.norm(d);orth=np.array([-d[1],d[0]])
            centers=(np.zeros(2),3*d,-4*d,5*orth)
            seq=[]
            for j in range(length):
                if name=='piecewise_two':k=min(1,2*j//length);step=j%(length//2)
                elif name=='piecewise_four':k=min(3,4*j//length);step=j%(length//4)
                else:k=(j//3)%2;step=j%3
                delta=centers[k]+step*.01*orth
                seq.append(SequenceRequest(c,a,chart=chart,delta=tuple(map(float,delta)),threshold=.2 if j%2==0 else .6,limit=2))
            seqs.append(tuple(seq))
        ss[name]=seqs
    return ss

def setup(bank,first,mode,n):
    if mode in ('anchor2_R21','anchor4_R21'):
        return MultiAnchorInteractionSession(bank,max_anchor_bytes=reference_cap(bank,n,16),max_anchors=int(mode[6])),None,None,0,0
    return base.setup(bank,first,mode,n)

def prepared_group(s,p,r,seq,mode):
    before=s.bank.calls;st=time.process_time_ns();receipts=[];score_cpu=group_cpu=0.;group_bytes=fallback=local=0
    extras=dict(query_gather=0,query_indices=0,query_projection=0,promotion_bytes=0,basis_bytes=0)
    for req in seq:
        kw=dict(chart=req.chart,delta=req.delta,phase_roles=req.phase_roles,active=req.active,zones=req.zones,threshold=req.threshold,limit=req.limit)
        t=time.process_time_ns()
        if mode=='direct'or req.active!=(0,1,2):
            v=s.read(req.code,req.activation,**kw);fallback+=int(mode!='direct')
        else:
            kw.pop('active')
            if mode.startswith('energy'):
                x=s.read_residual_C(p,r,req.code,req.activation,reuse_query_context=len(req.activation.zones)<s.bank.zones or req.zones is not None,**kw)
            else:x=s.read_projected_C(p,r,req.code,req.activation,**kw)
            v=x.receipt;z=x.stats;local+=z.local_matrix_bytes_read
            for key,attr in [('query_gather','query_gather_bytes'),('query_indices','query_index_bytes'),('query_projection','query_projection_bytes'),('promotion_bytes','promotion_bytes_total'),('basis_bytes','basis_bytes_read')]:extras[key]+=getattr(z,attr,0)
        score_cpu+=(time.process_time_ns()-t)/1e6;receipts.append(v)
    groups=group.groups_for(seq,receipts)
    for act,rs in groups.values():
        t=time.process_time_ns();s.qualify_results(*rs,activation=act);group_cpu+=(time.process_time_ns()-t)/1e6
        unique={h.page.key:h.page for x in rs for h in x.hits};group_bytes+=sum(x.payload.nbytes for x in unique.values())
    grouped_total=(time.process_time_ns()-st)/1e6;group_calls=s.bank.calls-before;assert group_calls==len(groups)
    before=s.bank.calls;st=time.process_time_ns()
    for req,v in zip(seq,receipts):s.qualify_result(v,activation=req.activation)
    single=(time.process_time_ns()-st)/1e6;single_count=s.bank.calls-before;assert single_count==len(seq)
    return dict(receipts=receipts,grouped_cpu_ms=grouped_total,score_cpu_ms=score_cpu,group_qual_cpu_ms=group_cpu,single_qual_cpu_ms=single,
      grouped_censuses=group_calls,single_censuses=single_count,group_qual_hash_bytes=group_bytes,single_qual_hash_bytes=sum(h.page.payload.nbytes for v in receipts for h in v.hits),
      source_payload=sum(v.counts.payload_bytes_read for v in receipts),source_receipt_hash=sum(v.counts.source_fingerprint_bytes for v in receipts),
      stock_query_interactions=sum(v.counts.query_interactions for v in receipts),local_matrix_or_anchor=local,query_delta_bytes=0,anchor_bytes=0,fallback=fallback,**extras)

def read_batch(s,p,r,seq,mode):
    if mode not in ('anchor2_R21','anchor4_R21'):
        z=group.grouped_batch(s,p,r,seq,mode)if mode=='anchor_R20'else prepared_group(s,p,r,seq,mode)
        if mode=='anchor_R20':z.update(query_gather=0,query_indices=0,query_projection=0,promotion_bytes=0,basis_bytes=0)
        # R20 always builds its one retained snapshot, warm prepared views
        # are external to this batch, no snapshot write for them.
        z.update(anchor_builds=int(mode=='anchor_R20'),anchor_evictions=0,
                 anchor_write_bytes=z['anchor_bytes'],refresh_probe_cpu_ms=0.,probe_query_bytes=0,probe_query_interactions=0,refresh_indices=([0]if mode=='anchor_R20'else []))
        return z
    before=s.bank.calls;st=time.process_time_ns();b=s.read_sequence(seq,grouped_qualification=True);total=(time.process_time_ns()-st)/1e6;count=s.bank.calls-before
    receipts=[x.receipt for x in b.items];groups=group.groups_for(seq,receipts);assert count==len(groups)==b.qualification_censuses
    before=s.bank.calls;st=time.process_time_ns()
    for req,v in zip(seq,receipts):s.qualify_result(v,activation=req.activation)
    single=(time.process_time_ns()-st)/1e6;single_count=s.bank.calls-before;assert single_count==len(seq)
    return dict(receipts=receipts,grouped_cpu_ms=total,score_cpu_ms=b.validation_cpu_ms+sum(x.stats.score_cpu_ms for x in b.items),
      group_qual_cpu_ms=b.qualification_cpu_ms,single_qual_cpu_ms=single,grouped_censuses=count,single_censuses=single_count,
      group_qual_hash_bytes=b.qualification_source_bytes,single_qual_hash_bytes=sum(h.page.payload.nbytes for v in receipts for h in v.hits),
      source_payload=sum(v.counts.payload_bytes_read for v in receipts),source_receipt_hash=sum(v.counts.source_fingerprint_bytes for v in receipts),
      stock_query_interactions=sum(v.counts.query_interactions for v in receipts),local_matrix_or_anchor=sum(x.stats.local_anchor_bytes_read for x in b.items),
      query_delta_bytes=sum(x.stats.query_delta_bytes_read for x in b.items),anchor_bytes=b.anchor_retained_bytes,fallback=0,
      anchor_builds=b.anchor_builds,anchor_evictions=b.anchor_evictions,anchor_write_bytes=b.anchor_write_bytes,refresh_probe_cpu_ms=b.refresh_probe_cpu_ms,
      probe_query_bytes=b.probe_query_bytes,probe_query_interactions=b.probe_query_interactions,refresh_indices=b.refresh_indices,
      query_gather=0,query_indices=0,query_projection=0,promotion_bytes=0,basis_bytes=0)

def evaluate(bank,bases,label,length,seed,source_meta=None):
    n=len(bank.pages);first=bases[0];pin=bank.fingerprint();length=24 if label.startswith(('correlated','isotropic'))else 18
    seqs=make_sequences(bank,bases,length,seed);truth={};out={};working_cap=65536+32*n*bank.layout.width
    for mode in ARMS:
        before=bank.calls;st=time.process_time_ns();s,p,r,retained,build=setup(bank,first,mode,n);setup_cpu=(time.process_time_ns()-st)/1e6
        row=dict(retained=retained,setup_cpu_ms=setup_cpu,build_source=build,setup_authority=bank.calls-before,regimes={})
        for rg,ss in seqs.items():
            items=[]
            for i,seq in enumerate(ss):
                result=read_batch(s,p,r,seq,mode);receipts=result.pop('receipts');rec=tuple(records(v)for v in receipts)
                if mode=='direct':truth[rg,i]=rec
                else:assert rec==truth[rg,i],(label,mode,rg,i)
                result['exact']=len(seq)
                result['logical_score_bytes']=result['source_payload']+result['local_matrix_or_anchor']+result['query_delta_bytes']+result['probe_query_bytes']+result['anchor_write_bytes']+result['query_gather']+result['query_indices']+result['query_projection']+2*result['promotion_bytes']
                items.append(result)
            z={k:sum(x[k] for x in items)for k in items[0]if k not in ('refresh_indices','anchor_bytes')}
            z['retained_anchor_max']=max(x['anchor_bytes']for x in items);z['refresh_indices']=[x['refresh_indices']for x in items]
            z['warm_median_ms']=statistics.median(x['grouped_cpu_ms']for x in items);z['cold_median_ms']=setup_cpu+z['warm_median_ms']
            z['cold_logical_score_bytes']=z['logical_score_bytes']+len(items)*(build+retained)
            # Allocation diagnostic is separate and not counted as another result.
            tracemalloc.start();probe=read_batch(s,p,r,ss[0],mode);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
            z['working_peak_sample']=peak+retained;z['working_cap_passed_sample']=z['working_peak_sample']<=working_cap
            row['regimes'][rg]=z
        out[mode]=row;del s,p,r,receipts
    assert bank.fingerprint()==pin
    return dict(label=label,pages=n,width=bank.layout.width,length=length,bases=len(bases),source_meta=source_meta,arms=out,bank_unchanged=True,retained_cap=reference_cap(bank,n,16),working_cap=working_cap)

def main():
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    base.load_policy();policy=load_policy();result=dict(policy_sha=SHA,policy=policy,panels=[])
    def save(row):
        result['panels'].append(row);a.output.write_text(json.dumps(result,indent=2)+'\n');print('R21 complete',row['label'],flush=True)
    base.evaluate=evaluate
    for seed,n,width,corr in ((21101,512,256,False),(21103,2048,512,False),(21107,512,256,True),(21109,2048,512,True)):save(base.synthetic(seed,n,width,corr))
    def eval_hapt(bank,cases,active,label,measure_peak=True):
        rng=np.random.default_rng(20018);ids=rng.choice(len(cases),8,replace=False);return evaluate(bank,[cases[int(i)][0]for i in ids],'HAPT_actor_HELD',18,20018)
    hsrc.evaluate=eval_hapt;save(hsrc.hapt(a.hapt))
    policy_m=mh.load_policy();rows=mh.load(a.mhealth)
    for split in policy_m['splits']:
        fit=mh.sample(rows,set(split['fit']),16,withhold=12);bank,encode=mh.make_source(fit,split['seed']);held=mh.sample(rows,set(split['held']),6);rng=np.random.default_rng(split['seed']+20019);ids=rng.choice(len(held),8,replace=False)
        save(evaluate(bank,[encode(held[int(i)])for i in ids],f'MHEALTH_{split["seed"]}_HELD',18,split['seed']+20019,dict(source_sha=mh.MHEALTH_SHA,policy_sha=mh.POLICY_SHA,actors=split)))
if __name__=='__main__':main()
