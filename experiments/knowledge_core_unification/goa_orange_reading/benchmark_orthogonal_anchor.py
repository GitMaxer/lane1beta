"""R22 independent exact spherical-cap source screen qualification."""
from __future__ import annotations
import argparse,hashlib,json,time,statistics,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_repeated_interaction as base
from . import benchmark_repeated_grouped as group
from . import benchmark_multi_anchor_interaction as r21
from . import benchmark_hybrid_screen as hsrc
from . import benchmark_mhealth_consolidation as mh
from .orthogonal_anchor import OrthogonalAnchorSession,orthogonal_query,orthogonal_upper
from .repeated_interaction import SequenceRequest,build_anchor_block,anchor_upper
from .fixtures import records,activation
from .reading import _cos
from .benchmark_projection_screen import reference_cap
from ziwago.memory.native_knowledge_core import HarmonicCode

SHA='586e02de1de1d44a81df1113abd1381e2cda929a65b2ba0ab08909e0455f5d45'
ARMS=('direct','anchor_R20','anchor2_R21','anchor4_R21','orthogonal_R22','minimum_R22','energy16','pca16','energy32','pca32')
def load_policy():
    p=Path(__file__).with_name('R22_ORTHOGONAL_ANCHOR_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA:raise ValueError('R22 protocol changed')
    return json.loads(p.read_bytes())

def make_sequences(bank,bases,length,seed):
    ss=r21.make_sequences(bank,bases,length,seed);rng=np.random.default_rng(seed+301)
    for name in ('exact_sign_reverse','near_sign_reverse','mixed_role_reverse'):
        seqs=[]
        for c in bases:
            seq=[]
            for j in range(length):
                if j==0:q=c
                elif name=='mixed_role_reverse':
                    signs=tuple(-1 if k==j%3 else 1 for k in range(3));q=HarmonicCode(bank.layout,tuple(v*s for v,s in zip(c.fields,signs)))
                elif name=='exact_sign_reverse':
                    q=HarmonicCode(bank.layout,tuple(-v for v in c.fields))if j%2 else c
                else:
                    signs=-1 if j%2 else 1;q=HarmonicCode.from_fields(bank.layout,[signs*v+.005*rng.normal(size=len(v))for v in c.fields])
                if name=='mixed_role_reverse'and j>0 and j%4==0:
                    a=bank.plan(q,[float(k%2==j%3%2)for k in range(bank.zones)],[0.]*bank.zones,[.5]*4,bank.zones)
                    active=(0,2)if j%8==0 else(1,)
                else:a=activation(bank,q);active=(0,1,2)
                seq.append(SequenceRequest(q,a,active=active,threshold=.2 if j%2==0 else .6,limit=2))
            seqs.append(tuple(seq))
        ss[name]=seqs
    return ss

def setup(bank,first,mode,n):
    if mode in ('orthogonal_R22','minimum_R22'):
        return OrthogonalAnchorSession(bank,max_anchor_bytes=reference_cap(bank,n,16),mode=mode.split('_')[0]),None,None,0,0
    return r21.setup(bank,first,mode,n)

def read_batch(s,p,r,seq,mode):
    if mode not in ('orthogonal_R22','minimum_R22'):
        z=r21.read_batch(s,p,r,seq,mode);z.update(orthogonal_contexts=0,fallback_contexts=0,orthogonal_rows=0,fallback_rows=0,orthogonal_query_work_bytes=0,orthogonal_bound_cpu_ms=0.,orthogonal_context_cpu_ms=0.);return z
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
      anchor_builds=1,anchor_evictions=0,anchor_write_bytes=b.anchor_retained_bytes,refresh_probe_cpu_ms=0.,probe_query_bytes=0,probe_query_interactions=0,refresh_indices=[0],
      query_gather=0,query_indices=0,query_projection=0,promotion_bytes=0,basis_bytes=0,
      orthogonal_contexts=b.orthogonal_contexts,fallback_contexts=b.fallback_contexts,orthogonal_rows=b.orthogonal_rows,fallback_rows=b.fallback_rows,
      orthogonal_query_work_bytes=b.orthogonal_query_work_bytes,orthogonal_bound_cpu_ms=b.orthogonal_bound_cpu_ms,orthogonal_context_cpu_ms=b.orthogonal_context_cpu_ms)

def signature(v):
    pins=('origin_sha','oriented_sha','orientation_sha','bank_revision','activation_zones','activation_weights','zones_read','active_roles','threshold','limit','activation_pin')
    return tuple(getattr(v,k)for k in pins),records(v)

def evaluate(bank,bases,label,length,seed,source_meta=None):
    n=len(bank.pages);first=bases[0];pin=bank.fingerprint();is_syn=label.startswith(('correlated','isotropic'));length=16 if is_syn else 12;bases=bases[:2 if is_syn else 4]
    seqs=make_sequences(bank,bases,length,seed);truth={};out={};working_cap=65536+32*n*bank.layout.width
    for mode in ARMS:
        before=bank.calls;st=time.process_time_ns();s,p,r,retained,build=setup(bank,first,mode,n);setup_cpu=(time.process_time_ns()-st)/1e6
        row=dict(retained=retained,setup_cpu_ms=setup_cpu,build_source=build,setup_authority=bank.calls-before,regimes={})
        for rg,ss in seqs.items():
            items=[]
            for i,seq in enumerate(ss):
                result=read_batch(s,p,r,seq,mode);receipts=result.pop('receipts');rec=tuple(signature(v)for v in receipts)
                if mode=='direct':truth[rg,i]=rec
                else:assert rec==truth[rg,i],(label,mode,rg,i)
                result['exact']=len(seq)
                result['logical_score_bytes']=result['source_payload']+result['local_matrix_or_anchor']+result['query_delta_bytes']+result['probe_query_bytes']+result['anchor_write_bytes']+result['query_gather']+result['query_indices']+result['query_projection']+2*result['promotion_bytes']+result['orthogonal_query_work_bytes']
                items.append(result)
            z={k:sum(x[k] for x in items)for k in items[0]if k not in ('refresh_indices','anchor_bytes')}
            z['retained_anchor_max']=max(x['anchor_bytes']for x in items);z['refresh_indices']=[x['refresh_indices']for x in items]
            z['warm_median_ms']=statistics.median(x['grouped_cpu_ms']for x in items);z['cold_median_ms']=setup_cpu+z['warm_median_ms']
            z['cold_logical_score_bytes']=z['logical_score_bytes']+len(items)*(build+retained)
            tracemalloc.start();probe=read_batch(s,p,r,ss[0],mode);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
            z['working_peak_sample']=peak+retained;z['working_cap_passed_sample']=z['working_peak_sample']<=working_cap
            row['regimes'][rg]=z
        out[mode]=row;del s,p,r,receipts
    assert bank.fingerprint()==pin
    return dict(label=label,pages=n,width=bank.layout.width,length=length,bases=len(bases),source_meta=source_meta,arms=out,bank_unchanged=True,retained_cap=reference_cap(bank,n,16),working_cap=working_cap)

def microbench():
    result={}
    for d in (16,64,256,512):
        for seed in (22219,22223,22229):
            rng=np.random.default_rng(seed+d);q0=rng.normal(size=d).astype(np.float32)
            p=np.concatenate([rng.normal(size=(192,d)),q0[None,:]+.02*rng.normal(size=(32,d)),-q0[None,:]+.02*rng.normal(size=(32,d))]).astype(np.float32)
            a=build_anchor_block(0,q0,tuple(p))
            for name,q in [('same',q0),('nearby',(q0+.02*rng.normal(size=d)).astype(np.float32)),('reverse',-q0),('near_reverse',(-q0+.02*rng.normal(size=d)).astype(np.float32)),('independent',rng.normal(size=d).astype(np.float32)),('zero',np.zeros(d,np.float32))]:
                c=orthogonal_query(a,q);ch,_=anchor_upper(a,c.chord);u,_=orthogonal_upper(a,c);truth=np.array([_cos(q,v,np.linalg.norm(q))for v in p]);assert np.all(truth<=u+1e-14)
                z=result.setdefault(name,dict(rows=0,chord_gap=0.,orthogonal_gap=0.,minimum_gap=0.,orthogonal_tighter=0,orthogonal_looser=0))
                z['rows']+=len(p);z['chord_gap']+=float(np.sum(ch-truth));z['orthogonal_gap']+=float(np.sum(u-truth));z['minimum_gap']+=float(np.sum(np.minimum(u,ch)-truth));z['orthogonal_tighter']+=int(np.sum(u<ch));z['orthogonal_looser']+=int(np.sum(u>ch))
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    base.load_policy();r21.load_policy();policy=load_policy();result=dict(policy_sha=SHA,policy=policy,microbench=microbench(),panels=[])
    def save(row):
        result['panels'].append(row);a.output.write_text(json.dumps(result,indent=2)+'\n');print('R22 complete',row['label'],flush=True)
    base.evaluate=evaluate
    for seed,n,width,corr in ((22101,512,256,False),(22103,2048,512,False),(22107,512,256,True),(22109,2048,512,True)):save(base.synthetic(seed,n,width,corr))
    def eval_hapt(bank,cases,active,label,measure_peak=True):
        rng=np.random.default_rng(20018);ids=rng.choice(len(cases),8,replace=False);return evaluate(bank,[cases[int(i)][0]for i in ids],'HAPT_actor_HELD',12,20018)
    hsrc.evaluate=eval_hapt;save(hsrc.hapt(a.hapt))
    policy_m=mh.load_policy();rows=mh.load(a.mhealth)
    for split in policy_m['splits']:
        fit=mh.sample(rows,set(split['fit']),16,withhold=12);bank,encode=mh.make_source(fit,split['seed']);held=mh.sample(rows,set(split['held']),6);rng=np.random.default_rng(split['seed']+20019);ids=rng.choice(len(held),8,replace=False)
        save(evaluate(bank,[encode(held[int(i)])for i in ids],f'MHEALTH_{split["seed"]}_HELD',12,split['seed']+20019,dict(source_sha=mh.MHEALTH_SHA,policy_sha=mh.POLICY_SHA,actors=split)))
if __name__=='__main__':main()
