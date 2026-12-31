"""Actual archived odd next-event pairs, fixed independent basis and source edits."""
import argparse,json,time,statistics
from pathlib import Path
import numpy as np
from .moments import TransitionMemory
from ..y279.identify import collect
from ..y280.dynamics import contraction
from ..y276.bank import canonical,digest
ANCHORS=(.35,.55,.75)
def direct(x,y,l=.1,clip=True):
    r=y-x;mx=x.mean(0);mr=r.mean(0);a=x-mx;b=r-mr
    scale=max(float(np.mean(np.sum(a*a,axis=1))),1e-12) 
    # Dual independent refit for small actual cohorts, primal for scale.
    if len(a)<=64:B=(a.T/scale)@np.linalg.solve(a@a.T/scale+l*np.eye(len(a)),b)
    else:B=np.linalg.solve(a.T@a+l*scale*np.eye(a.shape[1]),a.T@b)
    A=np.eye(x.shape[1])+B
    if clip:A,_,_=contraction(A)
    return A,mx+mr-mx@A

def actual(path):
    d=json.loads(path.read_text());rows,checks=collect(d);assert not checks['refused']
    raw={}
    for v in d['capture']['rows']:
        raw.setdefault((v['source'],v['gains'][1]),[]).append(dict(sign=v['sign'],pins=v['pins'],vector_sha=v['vectors']['sha256'],winners=v['winners']))
    receipts={k:digest(canonical(dict(owner=d['capture']['owner_pin'],encoder=d['capture']['encoder']['sha256'],source=k[0],gain=k[1],paired=sorted(v,key=lambda x:x['sign'])))) for k,v in raw.items()}
    fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit));basis=set(names[:4]);train=set(names[4:])
    D=np.stack([r['z2']-r['z1'] for r in fit if r['source'] in basis]);_,sv,V=np.linalg.svd(D,full_matrices=False)
    U=V[:8].T;assert sv[7]>sv[0]*1e-8
    for j in range(8):
        if U[np.argmax(abs(U[:,j])),j]<0:U[:,j]*=-1
    roles={g:TransitionMemory(d['capture']['owner_pin'],str(g),U,capacity=16) for g in ANCHORS}
    active={g:{} for g in ANCHORS};checks_n=0;worst=0.;edits=0;stale=0;neighbor=0
    tests=[r for r in rows if r['split'] in ('val','gaincal','held')]
    cues=np.stack([r['z1'] for r in tests]);probe=cues@U
    def audit(g):
        nonlocal checks_n,worst
        m=roles[g];v=list(active[g].values())
        if len(v)<2:return
        x=np.stack([r['z1'] for r in v])@U;y=np.stack([r['z2'] for r in v])@U
        A,b=direct(x,y);p=m.compile(.1,expected_root=m.root)
        np.testing.assert_allclose(p.A,A,atol=2e-10,rtol=1e-8);np.testing.assert_allclose(p.b,b,atol=2e-10,rtol=1e-8)
        out=m.predict(cues,p,expected_root=m.root);direct_out=cues+((probe@A+b)-probe)@U.T
        np.testing.assert_allclose(out,direct_out,atol=2e-10,rtol=1e-8)
        worst=max(worst,float(np.max(abs(out-direct_out))));checks_n+=out.size
    for r in fit:
        if r['source'] not in train:continue
        g=r['gain'];m=roles[g];prior={k:v.root for k,v in roles.items() if k!=g}
        m.replace(r['source'],0,receipts[r['source'],g],r['z1'][None],r['z2'][None],expected_root=m.root)
        active[g][r['source']]=r;edits+=1;audit(g)
        assert all(roles[k].root==v for k,v in prior.items());neighbor+=len(prior)
    # Exact same observed source frame under fresh logical generation tests reacquisition.
    for g,m in roles.items():
        name=next(iter(active[g]));r=active[g].pop(name);p=m.compile(.1,expected_root=m.root)
        prior={k:v.root for k,v in roles.items() if k!=g};m.revoke(name,0,receipts[name,g],expected_root=m.root);edits+=1;audit(g)
        try:m.predict(cues,p,expected_root=m.root)
        except ValueError:stale+=1
        else:raise AssertionError('stale plan')
        m.replace(name,1,receipts[name,g],r['z1'][None],r['z2'][None],expected_root=m.root);active[g][name]=r;edits+=1;audit(g)
        assert all(roles[k].root==v for k,v in prior.items());neighbor+=2*len(prior)
    plans={g:m.compile(.1,expected_root=m.root) for g,m in roles.items()}
    for p in plans.values():assert np.linalg.norm(p.A,2)<=1+1e-10
    score={}
    for part in ('gaincal','held'):
        errs=[];persist=[]
        for r in rows:
            if r['split']!=part:continue
            g=r['gain'];i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));a=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i])
            lo,hi=ANCHORS[i:i+2];q=r['z1'];p=(1-a)*roles[lo].predict(q,plans[lo],expected_root=roles[lo].root)+a*roles[hi].predict(q,plans[hi],expected_root=roles[hi].root)
            errs.append(float(np.mean((p-r['z2'])**2)));persist.append(float(np.mean((q-r['z2'])**2)))
        score[part]=dict(mse=float(np.mean(errs)),identity=float(np.mean(persist)))
    return dict(seed=d['capture']['seed'],basis_sources=4,fit_sources=8,rank=8,edits=edits,stale_rejections=stale,protected_role_root_checks=neighbor,
                coordinate_comparisons=checks_n,max_prediction_delta=worst,score=score,theta_pin=next(iter(roles.values())).theta_pin),[(r['z1']@U,r['z2']@U) for r in fit if r['source'] in train]

def scale(n,template):
    m=TransitionMemory('synthetic-scale','g',np.eye(8),capacity=n)
    x=np.stack([template[i%len(template)][0] for i in range(n)]);y=np.stack([template[i%len(template)][1] for i in range(n)])
    t=time.perf_counter()
    for i in range(n):m.replace(f'synthetic:{i}',0,'replicated observed shape',x[i:i+1],y[i:i+1],expected_root=m.root)
    build=time.perf_counter()-t;tim=[];base=[];maxdelta=0
    for j in range(12):
        i=(j*7919)%n;newx,newy=template[(i+1)%len(template)]
        t=time.perf_counter();m.replace(f'synthetic:{i}',1,'replicated observed shape',newx[None],newy[None],expected_root=m.root);p=m.compile(.1,expected_root=m.root);tim.append(time.perf_counter()-t)
        x[i]=newx;y[i]=newy;t=time.perf_counter()
        # Strong direct projected-state moment rebuild (no expensive dual Gram).
        r=y-x;mx=x.mean(0);mr=r.mean(0);a=x-mx;b=r-mr;scale=max(float(np.mean(np.sum(a*a,axis=1))),1e-12)
        A=np.eye(8)+np.linalg.solve(a.T@a+.1*scale*np.eye(8),a.T@b);A,_,_=contraction(A);bias=mx+mr-mx@A
        base.append(time.perf_counter()-t);np.testing.assert_allclose(p.A,A,atol=2e-10,rtol=1e-8);np.testing.assert_allclose(p.b,bias,atol=2e-10,rtol=1e-8)
        maxdelta=max(maxdelta,float(np.max(abs(p.A-A))))
    return dict(sources=n,build_seconds=build,update_compile_median_s=statistics.median(tim),direct_projected_refit_median_s=statistics.median(base),max_matrix_delta=maxdelta,allocated_path_depth=m.capacity.bit_length())
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[];template=[]
    for path in a.paths:r,t=actual(path);res.append(r);template+=t
    out=dict(actual=res,scales=[scale(n,template) for n in (1024,4096,16384,32768)])
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
