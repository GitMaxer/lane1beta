import argparse,json,hashlib
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from .budget_profile import profile,compare
from ..y393.fast import fast
def counts(r):return np.array([[int(unpack(z['lanes']['spikes'])[i].sum()) for i in range(2)] for z in r['rows']],dtype=int)
def evaluate(raw,sha):
    assert hashlib.sha256(raw).hexdigest()==sha
    d=json.loads(raw);ar=d['capture']['arms']['factor'];pros={r['source']:r for r in ar['prototypes'] if r['mode']=='keyed'};held={r['source']:r for r in ar['read'] if r['mode']=='keyed'}
    assert len(pros)==len(held)==4 and set(pros)==set(held)==set(ar['probe_subjects'])
    rows=[]
    for s,r in held.items():
        # Leave held entity out of the calibration: other three sources only.
        fit=profile(np.stack([counts(v) for k,v in pros.items() if k!=s]));truth=counts(r);e=compare(fit['median'],truth,fit['minimum'],fit['maximum'])
        same_source=compare(counts(pros[s]),truth,counts(pros[s]),counts(pros[s]))
        actual=[v for v in ar['read'] if v['source']==s and v['mode']=='ref_keyed'];assert len(actual)==1
        feasible=optimal=top=unavailable=0
        for i,z in enumerate(actual[0]['rows']):
            for cid in z['active']:
                rec=z['local_receipts'][str(cid)]
                if not rec['admitted']:unavailable+=1;continue
                g=unpack(rec['gap']).astype(float);k=unpack(rec['slope']).astype(float);el=unpack(rec['eligible']).astype(bool);p=unpack(z['lanes']['basal'])[cid].astype(float);target=int(fit['median'][i,cid])
                q,status,skip=fast(g,k,el,p,target);feasible+=int(q is not None);optimal+=int(status=='optimal');top+=int(skip)
        rows.append(dict(source=s,leave_one_source_out=e,same_source_training_wording=same_source,detached_reference_states_feasible=feasible,detached_optimal=optimal,shortcut=top,local_unavailable=unavailable,predicted=fit['median'].tolist(),actual=truth.tolist()))
    return dict(seed=d['capture']['manifest']['seed'],raw_sha256=sha,new_physical_ticks=0,source='Y391 calibrated budget, detached local-state feasibility only',rows=rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    man={x['seed']:x['local_raw_sha256'] for x in json.loads(a.manifest.read_text())}
    result=[evaluate(f.read_bytes(),man[int(f.stem[4:])]) for f in a.paths];a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(result)
if __name__=='__main__':main()
