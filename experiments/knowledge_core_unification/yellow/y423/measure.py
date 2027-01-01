import argparse,json,hashlib
from pathlib import Path
import numpy as np
from .context_bank import ContextBank
from ..y381.receipt import unpack

def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--pins',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();pins=json.loads(a.pins.read_text());out=[]
 for x in a.paths:
    raw=x.read_bytes();pin=pins[f'{x.parent.name}/{x.name}'];assert len(raw)==pin['size'] and hashlib.sha256(raw).hexdigest()==pin['sha256'];c=json.loads(raw)['capture'];ar=c['arms']['factor'];ctxs=('A','D','E');b=ContextBank(ar['owner'],ctxs)
    for r in ar['prototypes']:
        if r['mode']!='keyed':continue
        schedule=np.array([[int(unpack(z['lanes']['spikes'])[i].sum()) for i in range(2)] for z in r['rows']],dtype=int);b.put(r['context'],r['source'],0,schedule[None,:,:],owner=ar['owner'],generation=b.generation)
    n=0
    for ctx in ctxs:
        for s in ar['probe_subjects']:
            y,proof=b.exclude(ctx,s,owner=ar['owner'],generation=b.generation);np.testing.assert_array_equal(y,ar['budgets'][ctx][s]);assert proof['context']==ctx and proof['execution_permitted'] is False;n+=1
    # Revocation test: rebuild each remaining budget excluding source and revoked peer.
    from ..y395.profile import conservative
    revoked=ar['probe_subjects'][0];b.revoke_source(revoked,{ctx:0 for ctx in ctxs},owner=ar['owner'],generation=b.generation);nv=0
    for ctx in ctxs:
        for s in ar['probe_subjects'][1:]:
            observed=[np.array([[int(unpack(z['lanes']['spikes'])[i].sum()) for i in range(2)] for z in r['rows']],dtype=int) for r in ar['prototypes'] if r['mode']=='keyed' and r['context']==ctx and r['source'] not in (revoked,s)];y,_=b.exclude(ctx,s,owner=ar['owner'],generation=b.generation);np.testing.assert_array_equal(y,conservative(np.stack(observed)));nv+=1
    out.append(dict(seed=c['manifest']['seed'],exact_context_schedules=n,exact_coordinates=n*16,after_global_source_revocation=nv,revocation_coordinates=nv*16,new_physical_ticks=0))
 a.out.write_text(json.dumps(out,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
