"""Actual prior-tick physiology vs strong timing-only forecast.
No new physical ticks and no target tokens. This qualifies or refuses
prospective feedback features, not a page-to-zone map or native ZAP gain.
"""
import argparse,json,lzma
from pathlib import Path
from hashlib import sha256
import numpy as np
from .native_chart_probe import unpack_receipt

def load(p):
    p=Path(p);b=p.read_bytes()
    d=json.loads(lzma.decompress(b)if p.suffix=='.xz'else b)
    return unpack_receipt(d),sha256(b).hexdigest()

def observations(data):
    out=[]
    for row in data['rows']:
      for arm in data['arm_names']:
        rec=data['records'][row['id']][arm]['frames']
        for t in range(3):
          a,b=rec[t],rec[t+1]
          for zone in range(2):
            atp,ado,load=a['zone_atp_ado_load'][zone]
            s=np.asarray(a['mesh_final_source']);mo=np.asarray(a['mesh'])
            sb=np.asarray(b['mesh_final_source']);mb=np.asarray(b['mesh'])
            rt=np.asarray(a['router_input'],float)
            local=[atp,ado,np.log1p(load),a['zone_spike_counts'][zone]/128.,np.mean(s==zone),np.linalg.norm(mo[s==zone]),np.mean(s==-2),np.linalg.norm(mo[s==-2])]
            # Predict *next* actual event load and local Mesh contribution.
            out.append(dict(id=row['id'],split=row['split'],arm=arm,t=t,zone=zone,
                       time=np.r_[np.eye(3)[t],np.eye(2)[zone]],
                       local=np.array(local),router=np.r_[rt/max(np.linalg.norm(rt),1e-12),np.linalg.norm(rt)],
                       y=np.array([b['zone_spike_counts'][zone]/128.,np.linalg.norm(mb[sb==zone])])))
    return out

def fit_predict(x,y,fit,cal,held):
    mu=x[fit].mean(0);sd=np.maximum(x[fit].std(0),1e-6);xx=(x-mu)/sd
    ym=y[fit].mean(0);yy=y-ym;X=xx[fit]
    # Two targets different units: CAL chooses lambda on FIT variance-scaled error.
    ys=np.maximum(y[fit].std(0),1e-9)
    gram=X.T@X;rhs=X.T@yy[fit]
    best=None
    for a in (1e-4,.001,.01,.1,1.,10.,100.):
        w=np.linalg.solve(gram+a*np.eye(gram.shape[0]),rhs)
        err=float(np.mean(((xx[cal]@w-yy[cal])/ys)**2))
        if best is None or err<best[0]:best=(err,a,w)
    _,a,w=best
    p=xx[held]@w+ym
    return p,a

def run(data,sha):
    rows=observations(data);seed=data['seed'];rng=np.random.default_rng(seed+394)
    t=np.stack([r['time']for r in rows]);l=np.stack([r['local']for r in rows]);q=np.stack([r['router']for r in rows]);y=np.stack([r['y']for r in rows])
    ix={s:np.array([i for i,r in enumerate(rows)if r['split']==s])for s in ('fit','cal','held')}
    # Permute prior physical features among distinct source rows with same
    # arm/time/zone and split; no target or future state.
    sham=l.copy();shamq=q.copy()
    for split in ix:
      for arm in data['arm_names']:
        for tick in range(3):
          for zone in range(2):
            ids=[i for i,r in enumerate(rows)if (r['split'],r['arm'],r['t'],r['zone'])==(split,arm,tick,zone)]
            ids=np.array(ids);perm=rng.permutation(ids)
            sham[ids]=l[perm];shamq[ids]=q[perm]
    models={'time_only':t,'local_without_time':l,'time_local':np.c_[t,l],
            'time_router':np.c_[t,q],'time_local_router':np.c_[t,l,q],
            'time_sham_local':np.c_[t,sham],'time_sham_local_router':np.c_[t,sham,shamq]}
    stats={}
    fit,cal,held=ix['fit'],ix['cal'],ix['held']
    target=y[held]
    ref=None
    for name,x in models.items():
        p,a=fit_predict(x,y,fit,cal,held)
        p[:,0]=np.clip(p[:,0],0,1);p[:,1]=np.maximum(p[:,1],0)
        err=np.mean((p-target)**2,axis=0)
        event_pred=p[:,0]>.05;event_truth=target[:,0]>0
        # amplitude within the actually eventful stratum avoids making
        # silence dominate the response-strength error.
        on=event_truth
        eon=float(np.mean((p[on,0]-target[on,0])**2))if np.any(on)else None
        stats[name]={'lambda_cal':a,'held_mse_spike_ratio':float(err[0]),'held_mse_local_mesh_l2':float(err[1]),
            'held_event_correct':int(np.sum(event_pred==event_truth)),'held_n':len(held),
            'held_eventful_ratio_mse':eon}
    return {'seed':seed,'receipt_sha':sha,'prior_chart_ticks_already_counted':data['physical_ticks'],'added_ticks':0,
            'n':{k:len(v)for k,v in ix.items()},'held_eventful':int(np.count_nonzero(target[:,0])),
            'stats':stats}
def main():
    p=argparse.ArgumentParser();p.add_argument('receipts',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    rows=[run(*load(r))for r in a.receipts];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    for r in rows:
        print('seed',r['seed'],'held events',r['held_eventful'],'/',r['n']['held'])
        for k,m in r['stats'].items():print(k,'correct',m['held_event_correct'],'spike MSE',round(m['held_mse_spike_ratio'],7),'on MSE',round(m['held_eventful_ratio_mse'],7),'mesh MSE',round(m['held_mse_local_mesh_l2'],7))
if __name__=='__main__':main()
