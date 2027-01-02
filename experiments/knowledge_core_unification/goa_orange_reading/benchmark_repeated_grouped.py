"""R20 separate strong grouped live qualification comparator."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from . import benchmark_repeated_interaction as base
from . import benchmark_hybrid_screen as hsrc
from . import benchmark_mhealth_consolidation as mh
from .fixtures import records
from .reading import _activation_pin

GROUP_POLICY_SHA='f959b77b8869cf7564c6747450c5e63930d43b85dcced583fca0336442eee7e2'

def load_group_policy():
    p=Path(__file__).with_name('R20_GROUPED_QUALIFICATION_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=GROUP_POLICY_SHA:raise ValueError('grouped protocol changed')
    return json.loads(p.read_bytes())

def groups_for(seq,receipts):
    out={}
    for req,v in zip(seq,receipts):
        pin=_activation_pin(req.activation)
        if pin not in out:out[pin]=(req.activation,[])
        out[pin][1].append(v)
    return out

def grouped_batch(s,p,r,seq,mode):
    before=s.bank.calls;st=time.process_time_ns();receipts=[];score_cpu=0.;group_cpu=0.;group_bytes=0;fallback=0;retained_anchor=0;delta_bytes=0;local=0
    if mode=='anchor_R20':
        batch=s.read_sequence(seq,grouped_qualification=True);receipts=[x.receipt for x in batch.items]
        score_cpu=batch.validation_cpu_ms+sum(x.stats.score_cpu_ms for x in batch.items);group_cpu=batch.qualification_cpu_ms;group_bytes=batch.qualification_source_bytes;retained_anchor=batch.anchor_retained_bytes
        groups=groups_for(seq,receipts);assert len(groups)==batch.qualification_censuses
        delta_bytes=sum(x.stats.query_delta_bytes_read for x in batch.items);local=sum(x.stats.local_anchor_bytes_read for x in batch.items)
    else:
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
                v=x.receipt;local+=x.stats.local_matrix_bytes_read
            score_cpu+=(time.process_time_ns()-t)/1e6;receipts.append(v)
        groups=groups_for(seq,receipts)
        for actual,rs in groups.values():
            t=time.process_time_ns();s.qualify_results(*rs,activation=actual);group_cpu+=(time.process_time_ns()-t)/1e6
            unique={h.page.key:h.page for x in rs for h in x.hits};group_bytes+=sum(x.payload.nbytes for x in unique.values())
    grouped_total=(time.process_time_ns()-st)/1e6;group_calls=s.bank.calls-before;assert group_calls==len(groups)
    # Independent stronger-comparator observation on SAME exact issued
    # receipts; per-item qualifiers actual, not bypassed, outside group total.
    before=s.bank.calls;st=time.process_time_ns()
    for req,v in zip(seq,receipts):s.qualify_result(v,activation=req.activation)
    single_cpu=(time.process_time_ns()-st)/1e6;single_calls=s.bank.calls-before;assert single_calls==len(seq)
    single_bytes=sum(h.page.payload.nbytes for v in receipts for h in v.hits)
    assert group_bytes<=single_bytes
    return dict(receipts=receipts,grouped_cpu_ms=grouped_total,score_cpu_ms=score_cpu,group_qual_cpu_ms=group_cpu,single_qual_cpu_ms=single_cpu,
                grouped_censuses=group_calls,single_censuses=single_calls,group_qual_hash_bytes=group_bytes,single_qual_hash_bytes=single_bytes,
                source_payload=sum(v.counts.payload_bytes_read for v in receipts),source_receipt_hash=sum(v.counts.source_fingerprint_bytes for v in receipts),stock_query_interactions=sum(v.counts.query_interactions for v in receipts),
                local_matrix_or_anchor=local,query_delta_bytes=delta_bytes,anchor_bytes=retained_anchor,fallback=fallback)

def evaluate(bank,bases,label,length,seed,source_meta=None):
    n=len(bank.pages);first=bases[0];pin=bank.fingerprint();seqs=base.make_sequences(bank,bases[:1],length,seed);truth={};out={}
    for mode in base.ARMS:
        before=bank.calls;st=time.process_time_ns();s,p,r,retained,build=base.setup(bank,first,mode,n);setup_cpu=(time.process_time_ns()-st)/1e6
        row=dict(retained=retained,setup_cpu_ms=setup_cpu,build_source=build,setup_authority=bank.calls-before,regimes={})
        for rg,ss in seqs.items():
            seq=ss[0];result=grouped_batch(s,p,r,seq,mode);receipts=result.pop('receipts')
            rec=tuple(records(v)for v in receipts)
            if mode=='direct':truth[rg]=rec
            else:assert rec==truth[rg]
            result['exact']=len(seq);result['cold_grouped_cpu_ms']=setup_cpu+result['grouped_cpu_ms'];result['single_qual_cpu_diagnostic_total_ms']=result['score_cpu_ms']+result['single_qual_cpu_ms']
            row['regimes'][rg]=result
        out[mode]=row;del s,p,r,receipts
    assert bank.fingerprint()==pin
    return dict(label=label,pages=n,width=bank.layout.width,length=length,source_meta=source_meta,arms=out,bank_unchanged=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--hapt',type=Path,required=True);p.add_argument('--mhealth',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    base.load_policy();policy=load_group_policy();result=dict(policy_sha=GROUP_POLICY_SHA,policy=policy,panels=[])
    def save(row):
        result['panels'].append(row);a.output.write_text(json.dumps(result,indent=2)+'\n');print('group complete',row['label'],flush=True)
    # Reuse EXACT base source generators and first predefined base sequence.
    base.evaluate=evaluate
    for seed,n,width,corr in ((20101,512,256,False),(20103,2048,512,False),(20107,512,256,True),(20109,2048,512,True)):save(base.synthetic(seed,n,width,corr))
    def eval_hapt(bank,cases,active,label,measure_peak=True):
        rng=np.random.default_rng(20018);ids=rng.choice(len(cases),8,replace=False);return evaluate(bank,[cases[int(i)][0]for i in ids],'HAPT_actor_HELD',12,20018)
    hsrc.evaluate=eval_hapt;save(hsrc.hapt(a.hapt))
    policy_m=mh.load_policy();rows=mh.load(a.mhealth)
    for split in policy_m['splits']:
        fit=mh.sample(rows,set(split['fit']),16,withhold=12);bank,encode=mh.make_source(fit,split['seed']);held=mh.sample(rows,set(split['held']),6);rng=np.random.default_rng(split['seed']+20019);ids=rng.choice(len(held),8,replace=False)
        save(evaluate(bank,[encode(held[int(i)])for i in ids],f'MHEALTH_{split["seed"]}_HELD',12,split['seed']+20019,dict(source_sha=mh.MHEALTH_SHA,policy_sha=mh.POLICY_SHA,actors=split)))

if __name__=='__main__':main()
