#!/usr/bin/env python3
"""Independent held V4 factor contrasts after frozen actual V3 FIT/CAL basis.

Exploratory held check after source-control pre-registration: use same
normalized pair contrast metric as V3 CAL, equal-rank nuisance-null sham,
and unrelated held factors. Held rows never fit or requalify basis. Any
failure retained; no native update or teacher.
"""
import argparse,collections,json
from pathlib import Path
import numpy as np
import crossed_panel as v4
import crossed_v4_adapter as v
from typed_credit_basis import TypedCreditBasis
from audit_native_v3 import iter_receipts,unpack,score,req

def run(path):
    start=None;srcs,cert=v.compact('A');src={s.source_id:s for s in srcs};w=collections.defaultdict(dict);done=set();restored=set()
    for r in iter_receipts(path):
        if r['stage']=='start':start=r;req(json.dumps(r['source_certificate'],sort_keys=True)==json.dumps(cert,sort_keys=True),'exact crossed source certificate')
        elif r['stage']=='arm_terminal'and r['status']=='COMPLETE':done.add(r['mode'])
        elif r['stage']=='arm_restored':restored.add(r['mode'])
        elif r['stage']=='panel'and 'arm'in r and r['tag']=='pre-first':
            s=src[r['key']];req(r['expected']is None and r['split']==s.split,'teacher-free source witness')
            d=[x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0];rr=[x for x in r['ranks']if x['position']==0]
            if len(d)!=1 or len(rr)!=1:continue
            z=rr[0];score(z);x=unpack(d[0]['read']).astype(np.float32)
            o=v4.read_witness(s,x,bool(z['eventful']),f"v4-native-{start['seed']}-{r['mode']}-{s.digest}-{z['score_f32_sha256']}")
            req(o.receipt_sha()and o.read_sha==d[0]['read']['sha256'],'exact native read byte witness');w[r['mode']][s.source_id]=o
    result={}
    for mode,rs in w.items():
        if mode not in done&restored:continue
        req(len(rs)==120,'all crossed physical read witnesses')
        basis=TypedCreditBasis(seed=start['seed'])
        for o in rs.values():
            if o.split in('fit','cal'):basis.observe(o)
        fitted=basis.fit();D={};pairs={}
        for fac,c in cert['splits']['heldout']['pair_coverage'].items():
            rows=[];receipts=[]
            for k1,k2 in c['pair_sources']:
                a,b=rs[k1],rs[k2];req(a.split==b.split=='heldout','held-only contrast')
                av,bv=a.validate(),b.validate();req([k for k in av if av[k]!=bv[k]]==[fac],'actual one-factor source contrast')
                if not(a.eventful and b.eventful):continue
                x=b.read.astype(np.float64)-a.read.astype(np.float64);n=float(np.linalg.norm(x));rows.append(x/max(n,1e-12));receipts.append(dict(sources=[k1,k2],witness_sha=[a.receipt_sha(),b.receipt_sha()],contrast_norm=n,exact_read_alias=n<=1e-12))
            D[fac]=np.stack(rows)if rows else np.zeros((0,516));pairs[fac]=receipts
        factors={}
        for fac,fit in basis._fit.items():
            mat=D[fac];others=[D[k]for k in D if k!=fac and len(D[k])];un=np.concatenate(others,axis=0)if others else np.zeros((0,516))
            capture=lambda X,Q:float(np.mean(np.sum((X@Q)**2,axis=1)))if len(X)else None
            c=capture(mat,fit.q);sh=capture(mat,fit.sham);other=capture(un,fit.q)
            status=bool(fit.qualified and len(mat)>=basis.min_pairs and c is not None and sh is not None and c>=basis.min_cal_capture and c-sh>=basis.min_cal_advantage and other is not None and other<=basis.max_cal_unrelated)
            factors[fac]=dict(CAL_qualified=fit.qualified,held_pairs=len(mat),held_exact_aliases=sum(p['exact_read_alias']for p in pairs[fac]),held_capture=c,held_rank_matched_sham_capture=sh,held_unrelated_capture=other,held_support_under_same_CAL_thresholds=status,pair_receipts=pairs[fac])
        result[mode]=dict(fit_sha=fitted['fit_sha'],factors=factors,held_fit=False,native_updates=0)
    return dict(scope='exploratory independent held physical read contrast certificate; no held fit/requalification or writer efficacy',seed=start['seed'],arms=result)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for m,r in d['arms'].items():print(m,{k:(v['CAL_qualified'],v['held_capture'],v['held_rank_matched_sham_capture'],v['held_unrelated_capture'],v['held_support_under_same_CAL_thresholds'])for k,v in r['factors'].items()})
if __name__=='__main__':main()
