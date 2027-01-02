"""R25 exact bounded actual pattern inventory, short/long locked comparisons."""
from __future__ import annotations
import argparse,hashlib,json,time,statistics,tracemalloc
from pathlib import Path
import numpy as np
from . import benchmark_repeated_interaction as base
from . import benchmark_repeated_grouped as group
from . import benchmark_multi_anchor_interaction as r21
from . import benchmark_orthogonal_anchor as r22
from . import benchmark_slab_anchor as r23
from . import benchmark_joint_signed_group as r24
from . import benchmark_hybrid_screen as hsrc
from . import benchmark_mhealth_consolidation as mh
from .request_pattern_inventory import RequestInventorySession
from .benchmark_projection_screen import reference_cap

SHA='71f4f1ef4e0f5c01b27cca93de006fd26f80eb8c1e1a823b6de2147e128b8071'
ARMS=('direct','anchor_R20','orthogonal_R22','slab16_orthogonal','slab64_orthogonal','joint64_compact','joint64_full','inventory16_8','inventory64_2','inventory64_8','energy16','pca16')
INVENTORY_FIELDS=('inventory_cap','inventory_actual_requests','inventory_valid_requests','inventory_empty_requests','inventory_invalid_requests','inventory_distinct_patterns','inventory_selected_patterns','inventory_omitted_occurrences','inventory_budget_limited_patterns','inventory_preflight_query_bytes','inventory_preflight_stock_interactions','inventory_preflight_cpu_ms')
def load_policy():
    p=Path(__file__).with_name('R25_REQUEST_PATTERN_INVENTORY_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA:raise ValueError('R25 protocol changed')
    return json.loads(p.read_bytes())

def make_sequences(bank,bases,seed,is_syn):
    short=r24.make_sequences(bank,bases,12,seed)
    long=r24.make_sequences(bank,bases[:1 if is_syn else 2],48,seed+25051)
    good=('nearby_high','fragmented_high','generic_drift_high','mixed_role_reverse_high')
    return {**{'short_'+k:v for k,v in short.items()},**{'long_'+k:v for k,v in long.items()if k in good}}

def setup(bank,first,mode,n):
    if mode.startswith('inventory'):
        a,b=mode.split('_');return RequestInventorySession(bank,max_anchor_bytes=reference_cap(bank,n,16),group_size=int(a[9:]),max_patterns=int(b)),None,None,0,0
    return r24.setup(bank,first,mode,n)

def read_batch(s,p,r,seq,mode):
    if not mode.startswith('inventory'):
        z=r24.read_batch(s,p,r,seq,mode);z.update({k:0 for k in INVENTORY_FIELDS});return z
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
      orthogonal_query_work_bytes=b.orthogonal_query_work_bytes,orthogonal_bound_cpu_ms=b.orthogonal_bound_cpu_ms,orthogonal_context_cpu_ms=b.orthogonal_context_cpu_ms,
      **{k:getattr(b,k)for k in r23.EXTRA_FIELDS},**{k:getattr(b,k)for k in r24.JOINT_FIELDS},**{k:getattr(b,k)for k in INVENTORY_FIELDS})

def evaluate(bank,bases,label,length,seed,source_meta=None):
    n=len(bank.pages);first=bases[0];pin=bank.fingerprint();is_syn=label.startswith(('correlated','isotropic'));bases=bases[:2 if is_syn else 4]
    seqs=make_sequences(bank,bases,seed,is_syn);truth={};out={};working_cap=65536+32*n*bank.layout.width
    for mode in ARMS:
        before=bank.calls;st=time.process_time_ns();s,p,r,retained,build=setup(bank,first,mode,n);setup_cpu=(time.process_time_ns()-st)/1e6
        row=dict(retained=retained,setup_cpu_ms=setup_cpu,build_source=build,setup_authority=bank.calls-before,regimes={})
        for rg,ss in seqs.items():
            items=[]
            for i,seq in enumerate(ss):
                result=read_batch(s,p,r,seq,mode);receipts=result.pop('receipts');rec=tuple(r22.signature(v)for v in receipts)
                if mode=='direct':truth[rg,i]=rec
                else:assert rec==truth[rg,i],(label,mode,rg,i)
                if rg=='short_nearby_complete_threshold':assert all(v.complete_local_threshold_set for v in receipts)
                result['exact']=len(seq)
                result['logical_score_bytes']=result['source_payload']+result['local_matrix_or_anchor']+result['query_delta_bytes']+result['probe_query_bytes']+result['anchor_write_bytes']+result['query_gather']+result['query_indices']+result['query_projection']+2*result['promotion_bytes']+result['orthogonal_query_work_bytes']+result['group_build_local_bytes']+result['row_observation_bytes']+result['joint_build_local_bytes']+result['joint_query_work_bytes']+result['inventory_preflight_query_bytes']
                items.append(result)
            z={k:sum(x[k] for x in items)for k in items[0]if k not in ('refresh_indices','anchor_bytes')}
            z['sequences']=len(items);z['length']=len(ss[0]);z['retained_anchor_max']=max(x['anchor_bytes']for x in items);z['refresh_indices']=[x['refresh_indices']for x in items]
            z['max_joint_summary']=max(x['joint_summary_bytes']for x in items);z['max_selected_patterns']=max(x['inventory_selected_patterns']for x in items)
            z['max_total_group_metadata']=max(x['joint_summary_bytes']+x['group_summary_bytes']for x in items)
            z['warm_median_ms']=statistics.median(x['grouped_cpu_ms']for x in items);z['cold_median_ms']=setup_cpu+z['warm_median_ms']
            z['cold_logical_score_bytes']=z['logical_score_bytes']+len(items)*(build+retained)
            tracemalloc.start();probe=read_batch(s,p,r,ss[0],mode);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();del probe
            z['working_peak_sample']=peak+retained;z['working_cap_passed_sample']=z['working_peak_sample']<=working_cap
            row['regimes'][rg]=z
        out[mode]=row;del s,p,r,receipts
    assert bank.fingerprint()==pin
    return dict(label=label,pages=n,width=bank.layout.width,bases=len(bases),source_meta=source_meta,arms=out,bank_unchanged=True,retained_cap=reference_cap(bank,n,16),working_cap=working_cap)

def main():
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    base.load_policy();r21.load_policy();r22.load_policy();r23.load_policy();r24.load_policy();policy=load_policy();result=dict(policy_sha=SHA,policy=policy,panels=[])
    def save(row):
        result['panels'].append(row);a.output.write_text(json.dumps(result,indent=2)+'\n');print('R25 complete',row['label'],flush=True)
    base.evaluate=evaluate
    for seed,n,width,corr in ((25101,512,256,False),(25103,2048,512,False),(25107,512,256,True),(25109,2048,512,True)):save(base.synthetic(seed,n,width,corr))
    def eval_hapt(bank,cases,active,label,measure_peak=True):
        rng=np.random.default_rng(20018);ids=rng.choice(len(cases),8,replace=False);return evaluate(bank,[cases[int(i)][0]for i in ids],'HAPT_actor_HELD',12,20018)
    hsrc.evaluate=eval_hapt;save(hsrc.hapt(a.hapt))
    policy_m=mh.load_policy();rows=mh.load(a.mhealth)
    for split in policy_m['splits']:
        fit=mh.sample(rows,set(split['fit']),16,withhold=12);bank,encode=mh.make_source(fit,split['seed']);held=mh.sample(rows,set(split['held']),6);rng=np.random.default_rng(split['seed']+20019);ids=rng.choice(len(held),8,replace=False)
        save(evaluate(bank,[encode(held[int(i)])for i in ids],f'MHEALTH_{split["seed"]}_HELD',12,split['seed']+20019,dict(source_sha=mh.MHEALTH_SHA,policy_sha=mh.POLICY_SHA,actors=split)))
if __name__=='__main__':main()
