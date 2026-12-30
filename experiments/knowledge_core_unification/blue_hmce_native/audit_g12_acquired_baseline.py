#!/usr/bin/env python3
"""G12 stock vs precleanup-only: actual pre-intervention A boundary parity.

Supplemental diagnostic; no outcome tuning. Distinguish exact observed
native training/read state and full owner digest. Do not equate exact
scores/weights/physical receipts with exact full hidden owner snapshot.
"""
import argparse,collections,hashlib,json
from pathlib import Path
from audit_native_v3 import iter_receipts,req
STAGES={'hmce_train_physical','writer','ca3_write','train_query','native_pair_credit','relation_write','relation_trace','training','wave_source_summary','dose_summary'}

def canonical(r):
    z={k:([{x:y for x,y in a.items()if x!='caller'}for a in v]if k=='events' else v)for k,v in r.items()if k not in ('arm','mode','g12_mode')}
    return hashlib.sha256(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def run(path):
    records=collections.defaultdict(list);p=collections.defaultdict(dict);ref=collections.Counter();ad=collections.Counter();initial={};rows=0
    for r in iter_receipts(path):
        rows+=1;s=r['stage'];a=r.get('arm');w=r.get('wave',99)
        if a not in ('stock','precleanup_only')or r.get('order')!='AB':continue
        if s=='arm_start':initial[a]={k:r[k]for k in ('owner','W','clock')}
        if s in STAGES and w<=3:records[(a,s)].append(canonical(r))
        if s=='g12_admission'and w<=3:ad[a]+=1
        if s=='g12_admission_refusal'and w<=3:ref[(a,r['reason'])]+=1
        if s=='panel'and r['tag']in('post-first','pre-second'):
            q={k:r[k]for k in ('actual','ranks','receipts','events')};p[(a,r['tag'])][r['key']]=dict(native=canonical(q),owner=r['owner_after'],W=r['W_after'],sidecar=r['sidecar_after'],exact=r['exact'],ids=r['actual']['decision_ids'])
    stats={}
    for s in sorted(STAGES):
        a=records[('stock',s)];b=records[('precleanup_only',s)];stats[s]=dict(stock=len(a),precleanup_only=len(b),exact_matched=sum(x==y for x,y in zip(a,b)))
    panels={}
    for tag in ('post-first','pre-second'):
        a=p[('stock',tag)];b=p[('precleanup_only',tag)];ks=set(a)&set(b);panels[tag]=dict(n=len(ks),stock=len(a),precleanup_only=len(b),exact_native=sum(a[k]['native']==b[k]['native']for k in ks),W_exact=sum(a[k]['W']==b[k]['W']for k in ks),sidecar_exact=sum(a[k]['sidecar']==b[k]['sidecar']for k in ks),full_owner_exact=sum(a[k]['owner']==b[k]['owner']for k in ks),stock_owner_hash=next(iter(a.values()))['owner']if a else None,precleanup_owner_hash=next(iter(b.values()))['owner']if b else None,stock_prior_exact=sorted(k for k in ks if a[k]['exact']is True),precleanup_prior_exact=sorted(k for k in ks if b[k]['exact']is True),same_exact_prior_pool={k for k in ks if a[k]['exact']is True}=={k for k in ks if b[k]['exact']is True})
    return dict(scope='observed first-phase exact native receipt parity; full owner digest separately, not claim hidden owner state exact',rows_read=rows,initial_pristine_equal=bool(initial.get('stock')==initial.get('precleanup_only')and initial.get('stock')),actual_A_admissions=dict(ad),A_refusals={'/'.join(k):v for k,v in ref.items()},training=stats,panels=panels)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:v for k,v in d.items()if k!='rows_read'})
if __name__=='__main__':main()
