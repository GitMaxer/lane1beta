import argparse,json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory as HKB
from ..y286.bridge import qualified
from ..y295.native import unpack
from .prototype import Resolver

def evaluate(doc):
    c=doc['capture'];m=c['manifest'];seed=m['seed'];names=m['subjects'];arm='address' if 'address' in c['arms'] else 'static';a=c['arms'][arm];w=world(seed+20000,len(names)+4);mem=HKB.acquire(w.body,('sense',),width=256,seed=seed);assert mem.generation==m['memory256']
    train={s:[] for s in names}
    for part in ('old','new'):
        for r in a['phases'][part]['training']:
            s=r['source'];p,ps=qualified(mem,(*HOME,'sense','agent',s,'patient'));assert p==r['proof'];train[s].append(unpack(r['cue_input']).astype(float).reshape(64))
    X=np.stack([np.stack(train[s]) for s in names]);known=[(r['source'],unpack(r['cue_input']).astype(float).reshape(64)) for r in a['phases']['new']['read']]
    unknown=[unpack(r['cue_input']).astype(float).reshape(64) for r in m['cal']]
    models={k:Resolver(X,k) for k in ('raw','projected')};out={}
    for mode,model in models.items():
        stats=dict(eligible=int(np.isfinite(model.tau).sum()),closed_correct=0,correct=0,wrong=0,refused=0,unknown_accept=0,leave_key_out_accept=0)
        for s,x in known:
            i=names.index(s);q=model.predict(x,threshold=False);stats['closed_correct']+=int(q==i);q=model.predict(x)
            if q is None:stats['refused']+=1
            elif q==i:
                p,_=qualified(mem,(*HOME,'sense','agent',names[q],'patient'));assert p==m['truth'][s]['proof'];stats['correct']+=1
            else:stats['wrong']+=1
            stats['leave_key_out_accept']+=int(model.predict(x,exclude=i) is not None)
        for x in unknown:stats['unknown_accept']+=int(model.predict(x) is not None)
        out[mode]=stats
    p=out['projected'];gates=dict(known=p['correct']>=.9*len(known),no_wrong=p['wrong']==0,unknown=p['unknown_accept']==0,key_out=p['leave_key_out_accept']==0)
    return dict(seed=seed,arm=arm,known=len(known),unknown=len(unknown),results=out,gates=gates,qualified=all(gates.values()),new_physical_ticks=0)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[evaluate(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
