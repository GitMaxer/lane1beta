import argparse,json,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y332.geometry import feature
from ..y360.monotone import update
from .geometry import fused,Repair

def compare(X,Y):
    states={};stats={};times={}
    def run(mode,save=False):
        M=np.zeros((X.shape[1],Y.shape[1]));h=[];t=[];rep=Repair(*M.shape) if mode=='qr' else None;out=[];records=[]
        for x,y in zip(X,Y,strict=True):
            if mode=='qr':r=rep.add(x,y);M=rep.M
            else:
                M,r=(update if mode=='direct' else fused)(M,x,y,h,t);h.append(x);t.append(y)
            if save:out.append(M.copy());records.append(r)
        return M,out,records,{} if rep is None else dict(qr=rep.qr,svd=rep.svd,rebuilds=rep.span.rebuilds)
    for mode in ('direct','fused','qr'):
        M,ss,rr,st=run(mode,True);states[mode]=ss;stats[mode]=st;stats[mode]['repair_counts']=[r['repaired'] for r in rr];stats[mode]['old_error']=max(r['old_increase'] for r in rr);stats[mode]['dose']=max(r['dose_increase'] for r in rr)
        tt=[]
        for _ in range(7):a=time.perf_counter();z,*_=run(mode);tt.append(time.perf_counter()-a);np.testing.assert_array_equal(z,M)
        times[mode]=float(np.median(tt))
    for a,b in zip(states['direct'],states['fused'],strict=True):np.testing.assert_array_equal(a,b)
    diff=max(float(np.max(abs(a-b))) for a,b in zip(states['direct'],states['qr'],strict=True))
    same=stats['direct']['repair_counts']==stats['qr']['repair_counts']
    return dict(rows=len(X),width=X.shape[1],fields=Y.shape[1],exact_fused_coordinates=sum(v.size for v in states['direct']),qr_max_difference=diff,qr_same_repair_counts=same,qr=stats['qr'],seconds=times,speed_fused=times['direct']/times['fused'],speed_qr=times['direct']/times['qr'],qr_qualified=diff<=1e-10 and same)

def actual(doc):
    c=doc['capture'];m=c['manifest'];ac=c['arms']['address'];rows=[];labels=[]
    for part in ('old','new'):
        for r in ac['phases'][part]['training']:
            z=r['rows'][r['first']];assert z['current_events']>0
            x=feature(unpack(z['lanes']['basal']),'centered');rows.append(x);labels.append(m['truth'][r['source']]['target'])
    return dict(seed=m['seed'],**compare(np.asarray(rows),np.asarray(labels)),new_physical_ticks=0)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[actual(json.loads(f.read_text())) for f in a.paths];print(res);a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
