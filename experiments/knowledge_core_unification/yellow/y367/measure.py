import argparse,json,time
from pathlib import Path
import numpy as np
from ..y295.native import unpack
from ..y332.geometry import feature,old_span
from ..y334.secant import step
from ..y360.monotone import update
from ..y362.scale import make
from ..y366.vector import VectorRepair
from .factor import Factor

def compare(X,Y,Z=None):
    if Z is None:
        Z=np.random.default_rng(36709).normal(size=(64,X.shape[1]));Z/=np.linalg.norm(Z,axis=1)[:,None]
    states={};stats={};times={}
    def run(mode,save=False):
        M=np.zeros((X.shape[1],Y.shape[1]));h=[];t=[];rep=VectorRepair(*M.shape) if mode=='qr_dense' else (Factor(*M.shape) if mode=='factor' else None);out=[];records=[]
        for x,y in zip(X,Y,strict=True):
            if rep is not None:
                r=rep.add(x,y)
                if save:M=rep.M if mode=='qr_dense' else rep.dense
            else:
                M,r=update(M,x,y,h,t);h.append(x);t.append(y)
            if save:out.append(M.copy());records.append(r)
        if rep is not None:M=rep.M if mode=='qr_dense' else rep.dense
        return M,out,records,rep
    for mode in ('direct','qr_dense','factor'):
        M,ss,rr,rep=run(mode,True);states[mode]=ss;stats[mode]=dict(repair_counts=[r['repaired'] for r in rr],fallback_counts=[r['fallback'] for r in rr],old_error=max(r['old_increase'] for r in rr),dose=max(r['dose_increase'] for r in rr))
        if mode=='factor':
            stats[mode]['bytes']=rep.bytes();stats[mode]['steps']={'factor':rep.factor_steps,'dense':rep.dense_steps};factor=rep
            # Verify finite certificate in physically represented dense coordinates too.
            prev=np.zeros_like(M);rows=[];labels=[];physical_error=physical_dose=physical_new=0.
            for x,y,W in zip(X,Y,ss,strict=True):
                if rows:
                    A=np.asarray(rows);B=np.asarray(labels);err=float(np.max(abs(B-A@W)-abs(B-A@prev)));assert err<=1e-10;physical_error=max(physical_error,err)
                base,_=step(prev,x,y,old_span(rows,len(x)),2);dose=float(np.max(np.linalg.norm(W-prev,axis=0)-np.linalg.norm(base-prev,axis=0)));new=float(np.max(abs(y-x@W)-abs(y-x@base)));assert dose<=1e-10 and new<=1e-10;physical_dose=max(physical_dose,dose);physical_new=max(physical_new,new)
                rows.append(x);labels.append(y);prev=W
            stats[mode]['dense_certificate']=dict(old_error=physical_error,dose=physical_dose,new_error=physical_new)
        tt=[]
        for _ in range(5):a=time.perf_counter();z,*_=run(mode);tt.append(time.perf_counter()-a);np.testing.assert_array_equal(z,M)
        times[mode]=float(np.median(tt))
    diffs={k:max(float(np.max(abs(a-b))) for a,b in zip(states['direct'],v,strict=True)) for k,v in states.items()}
    choices={k:all(stats['direct'][field]==v[field] for field in ('repair_counts','fallback_counts')) for k,v in stats.items()}
    dense=states['direct'][-1];read_diff=float(np.max(abs(Z@dense-factor.predict(Z))))
    read_times={}
    for mode,f in (('dense',lambda:Z@dense),('factor',lambda:factor.predict(Z))):
        tt=[]
        for _ in range(5):
            a=time.perf_counter()
            for i in range(200):p=f()
            tt.append((time.perf_counter()-a)/200)
        read_times[mode]=float(np.median(tt))
    return dict(rows=len(X),width=X.shape[1],fields=Y.shape[1],coordinates=len(X)*X.shape[1]*Y.shape[1],diffs=diffs,choices=choices,stats=stats,seconds=times,read_seconds=read_times,read_difference=read_diff,speed={k:times['direct']/v for k,v in times.items()},factor_vs_qr_dense=times['qr_dense']/times['factor'],qualified=max(diffs.values())<=1e-10 and all(choices.values()) and read_diff<=1e-10)
def actual(doc):
    c=doc['capture'];m=c['manifest'];out=[]
    for arm in ('address',) if 'address' in c['arms'] else ('static','minimax'):
        ac=c['arms'][arm];rows=[];labels=[];read=[]
        for part in ('old','new'):
            for r in ac['phases'][part]['training']:
                z=r['rows'][r['first']];assert z['current_events']>0
                x=feature(unpack(z['lanes']['basal']),'centered');rows.append(x);labels.append(m['truth'][r['source']]['target'])
        for r in ac['phases']['new']['read']+ac['swap']:
            z=r['rows'][r['first']];read.append(feature(unpack(z['lanes']['basal']),'centered'))
        out.append(dict(seed=m['seed'],arm=arm,**compare(np.asarray(rows),np.asarray(labels),np.asarray(read)),new_physical_ticks=0))
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='*',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[]
    for f in a.paths:
        for v in actual(json.loads(f.read_text())):
            res.append(v);print(v['seed'],v['arm'],v['qualified'],v['speed'],v['diffs'],v['stats']['factor']['bytes'],flush=True)
    if not a.paths:
        for w,d,n,hard in ((64,8,24,True),(256,32,64,False),(256,32,128,False),(512,128,128,False)):
            X,Y=make(w,d,n,36701+n,hard);v=dict(hard=hard,**compare(X,Y));res.append(v);print(w,d,n,hard,v['qualified'],v['diffs'],v['stats']['factor']['bytes'],flush=True)
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
