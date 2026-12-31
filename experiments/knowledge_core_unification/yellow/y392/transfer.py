"""Actual committed swaps -> source-support spikes; no native inference."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y350.relation import drive
def classify(v,book):
    d=sorted(((float((v*mask).sum()),s) for s,mask in book.items()),reverse=True)
    return d[0][1] if len(d)>1 and d[0][0]>d[1][0] else None
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);m=d['capture']['manifest'];ar=d['capture']['arms']['factor'];out={};books={}
    for ctx in ('A','D','E'):
        books[ctx]={}
        for s in m['subjects']:
            mask=np.zeros((2,128),bool)
            for i in range(2):mask[i,drive(m['seed'],'factor',s,ctx,i)]=True
            books[ctx][s]=mask
    for mode in ('swap_keyed','swap_sham','swap_wrong','swap_zero'):
        n=dict(attempts=0,local_rows=0,eligible_donors=0,eligible_receivers=0,possible_pairs=0,checked_pairs=0,committed_swaps=0,actual_requested_support_delta=0,actual_delivered_support_delta=0,receiver_requested=0,donor_requested=0,actual_requested_id=0,counterfactual_requested_id=0,actual_delivered_id=0,counterfactual_delivered_id=0,actual_spikes=0,counterfactual_spikes=0,missing_counterfactual=0)
        for r in ar['read']:
            if r['mode']!=mode:continue
            n['attempts']+=1;book=books[r['context']];req=book[r['source']];deliv=req if r['drive_source'] is None else book[r['drive_source']]
            a_sum=np.zeros((2,128));c_sum=np.zeros_like(a_sum);missing=False
            for z in r['rows']:
                sp=unpack(z['lanes']['spikes'])>0
                for cid in z['active']:
                    rec=z['local_receipts'][str(cid)]
                    if not rec['admitted']:n['missing_counterfactual']+=1;missing=True;continue
                    a_sum[cid]+=sp[cid];c=unpack(rec['baseline_spikes']).astype(bool);c_sum[cid]+=c
                    g=unpack(rec['gap']).astype(float);k=unpack(rec['slope']).astype(float);e=unpack(rec['eligible']).astype(bool)
                    donors=c&e&(g-k*1.5<-1e-8);receivers=e&~c&(g+k*4.5>1e-8);n['local_rows']+=1;n['eligible_donors']+=int(donors.sum());n['eligible_receivers']+=int(receivers.sum());n['possible_pairs']+=int(donors.sum()*receivers.sum());n['checked_pairs']+=rec['checked'];n['committed_swaps']+=len(rec['swaps'])
                    for donor,receiver in rec['swaps']:
                        assert c[donor] and not c[receiver] and not sp[cid,donor] and sp[cid,receiver]
                        n['receiver_requested']+=int(req[cid,receiver]);n['donor_requested']+=int(req[cid,donor])
                    n['actual_requested_support_delta']+=int(sp[cid,req[cid]].sum()-c[req[cid]].sum())
                    if r['drive_source'] is not None:n['actual_delivered_support_delta']+=int(sp[cid,deliv[cid]].sum()-c[deliv[cid]].sum())
            if not missing:
                n['actual_requested_id']+=int(classify(a_sum,book)==r['source']);n['counterfactual_requested_id']+=int(classify(c_sum,book)==r['source'])
                if r['drive_source'] is not None:n['actual_delivered_id']+=int(classify(a_sum,book)==r['drive_source']);n['counterfactual_delivered_id']+=int(classify(c_sum,book)==r['drive_source'])
            n['actual_spikes']+=int(a_sum.sum());n['counterfactual_spikes']+=int(c_sum.sum())
        out[mode]=n
    return dict(seed=m['seed'],raw_sha256=sha,new_physical_ticks=0,modes=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
