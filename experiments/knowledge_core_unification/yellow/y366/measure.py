import argparse,json,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y332.geometry import feature
from ..y360.monotone import update
from ..y362.geometry import Repair
from ..y362.scale import make
from .vector import fused,VectorRepair

def compare(X,Y):
    states={};stats={};times={}
    def run(mode,save=False):
        M=np.zeros((X.shape[1],Y.shape[1]));h=[];t=[];rep=Repair(*M.shape) if mode=='qr_scalar' else (VectorRepair(*M.shape) if mode=='qr_vector' else None);out=[];records=[]
        for x,y in zip(X,Y,strict=True):
            if rep is not None:r=rep.add(x,y);M=rep.M
            else:
                M,r=(update if mode=='direct' else fused)(M,x,y,h,t);h.append(x);t.append(y)
            if save:out.append(M.copy());records.append(r)
        return M,out,records,{} if rep is None else dict(qr=rep.qr,svd=rep.svd,rebuilds=rep.span.rebuilds)
    for mode in ('direct','qr_scalar','fused_vector','qr_vector'):
        M,ss,rr,st=run(mode,True);states[mode]=ss;stats[mode]=st;stats[mode]['repair_counts']=[r['repaired'] for r in rr];stats[mode]['fallback_counts']=[r['fallback'] for r in rr];stats[mode]['old_error']=max(r['old_increase'] for r in rr);stats[mode]['dose']=max(r['dose_increase'] for r in rr)
        tt=[]
        for _ in range(5):a=time.perf_counter();z,*_=run(mode);tt.append(time.perf_counter()-a);np.testing.assert_array_equal(z,M)
        times[mode]=float(np.median(tt))
    diffs={k:max(float(np.max(abs(a-b))) for a,b in zip(states['direct'],v,strict=True)) for k,v in states.items()}
    choices={k:all(stats['direct'][field]==v[field] for field in ('repair_counts','fallback_counts')) for k,v in stats.items()}
    return dict(rows=len(X),width=X.shape[1],fields=Y.shape[1],coordinates=len(X)*X.shape[1]*Y.shape[1],diffs=diffs,choices=choices,stats=stats,seconds=times,speed={k:times['direct']/v for k,v in times.items()},qr_vector_vs_qr_scalar=times['qr_scalar']/times['qr_vector'],qualified=max(diffs.values())<=1e-10 and all(choices.values()))
def actual(doc):
    c=doc['capture'];m=c['manifest'];out=[]
    for arm in ('address',) if 'address' in c['arms'] else ('static','minimax'):
        ac=c['arms'][arm];rows=[];labels=[]
        for part in ('old','new'):
            for r in ac['phases'][part]['training']:
                z=r['rows'][r['first']];assert z['current_events']>0
                x=feature(unpack(z['lanes']['basal']),'centered');rows.append(x);labels.append(m['truth'][r['source']]['target'])
        out.append(dict(seed=m['seed'],arm=arm,**compare(np.asarray(rows),np.asarray(labels)),new_physical_ticks=0))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='*',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--scale',action='store_true');a=p.parse_args()
    res=[]
    for f in a.paths:
        for v in actual(json.loads(f.read_text())):
            res.append(v);print(v['seed'],v['arm'],v['qualified'],v['speed'],v['diffs'],flush=True)
    if a.scale:
        for w,d,n,hard in ((64,8,24,True),(256,32,64,False),(256,32,128,False),(512,32,128,False),(512,128,128,False)):
            X,Y=make(w,d,n,36601+n,hard);v=dict(hard=hard,**compare(X,Y));res.append(v);print(w,d,n,hard,v['qualified'],v['speed'],v['diffs'],flush=True)
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
