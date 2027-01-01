"""Independent frozen metrics for Y437, no held parameter tuning."""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np
def unpack(v):
    b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha'];return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape'])
MODES=('stock','temporal','collapsed','sham')

def features(run):
    mm=[];ss=[];ev=0;zero=0
    for f in run['frames']:
        m=unpack(f['mesh']);src=unpack(f['source']);s=unpack(f['spikes'])
        assert m.shape==src.shape and np.all((s==0)|(s==1))
        mask=src>=0;events=int(mask.sum());ev+=events;zero+=int(events==0)
        mm.append(np.where(mask,m,0).ravel().astype(float));ss.append(s.ravel().astype(float))
    return np.concatenate(mm),np.concatenate(ss),ev,zero

def identify(fit,held):
    """FIT [source, prompt, coordinate]; held same source and unseen prompt."""
    p=fit.mean(1);right=wrong=refused=0;margins=[]
    for i,rs in enumerate(held):
        for r in rs:
            d=np.sum((p-r)**2,axis=1);idx=np.argsort(d,kind='stable');a,b=d[idx[:2]]
            if b-a<=max(float(d.max()),1e-30)*1e-12:refused+=1;continue
            margins.append(float((b-a)/max(float(d.max()),1e-30)))
            if idx[0]==i:right+=1
            else:wrong+=1
    return dict(correct=right,wrong=wrong,refused=refused,attempts=right+wrong+refused,median_margin=float(np.median(margins)) if margins else None)

def ridge(train_x,train_y,test_x,test_y):
    x=train_x-train_x.mean(0);y=train_y-train_y.mean(0);a=x@x.T
    e=float(np.linalg.eigvalsh(a)[-1]);mu=train_y.mean(0)
    if e<=1e-30:pred=np.broadcast_to(mu,test_y.shape).copy();reg=0.
    else:
        reg=.01*e;beta=np.linalg.solve(a+np.eye(len(a))*reg,y);pred=(test_x-train_x.mean(0))@x.T@beta+mu
    err=(pred-test_y)**2;base=(mu-test_y)**2;support=test_y!=0
    return dict(mse=float(err.mean()),baseline_mse=float(base.mean()),support_mse=float(err[support].mean()),support_baseline=float(base[support].mean()),max_error=float(np.sqrt(err.max())),fit_gram_max=e,reg=reg,attempts=len(test_y))

def metrics(data):
    runs=data['runs'];assert data['rollback_exact'] and len(runs)==12*4*4
    lookup={(r['mode'],r['source_index'],r['prompt_index']):r for r in runs};assert len(lookup)==len(runs)
    assert all(r['physical_ticks'] if 'physical_ticks' in r else r['ticks'] for r in runs)
    assert all(r['field_sha']==lookup['stock',r['source_index'],0]['field_sha'] for r in runs)
    assert all(r['cleanup_sha']==lookup['stock',0,r['prompt_index']]['cleanup_sha'] for r in runs)
    ys=np.stack([lookup['stock',i,0]['field'] for i in range(12)]).astype(float)
    assert len({tuple(x) for x in ys})==12
    result={}
    for mode in MODES:
        mesh=[];spike=[];events=zero=0;mass=[];errs=[];plateaus=0;complete=0;tickset=set()
        for i in range(12):
            ms=[];ss=[]
            for j in range(4):
                r=lookup[mode,i,j];m,s,e,z=features(r);ms.append(m);ss.append(s);events+=e;zero+=z;mass.append(sum(sum(q) for q in r['dose']));plateaus+=r['plateaus'];complete+=int(r['complete']);tickset.add(r['ticks'])
                if r['branch_error'] is not None:errs.append(r['branch_error'])
            mesh.append(ms);spike.append(ss)
        assert len(tickset)==1 # refuse unmatched lengths, do not silently align or drop
        mm=np.asarray(mesh);sp=np.asarray(spike);result[mode]=dict(physical_ticks=sum(lookup[mode,i,j]['ticks'] for i in range(12) for j in range(4)),events=events,zero_event_ticks=zero,complete=complete,mass_range=[min(mass),max(mass)],plateaus=plateaus,field_max_error=max(errs) if errs else None,features={})
        if mode=='stock':base_mesh=mm.copy();base_sp=sp.copy()
        for name,f in (('mesh_raw',mm),('spikes_raw',sp),('mesh_delta',mm-base_mesh),('spikes_delta',sp-base_sp)):
            result[mode]['features'][name]=dict(identity=identify(f[:,:2],f[:,2:]),novel=ridge(f[:8,:2].reshape(16,-1),np.repeat(ys[:8],2,axis=0),f[8:,2:].reshape(8,-1),np.repeat(ys[8:],2,axis=0)))
    return dict(seed=data['seed'],physical_ticks=sum(r['ticks'] for r in runs),raw_sha=data['raw_sha'],result=result)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();out=[]
 for path in a.inputs:
    data=json.loads(path.read_text());r=metrics(data);r['compact_raw_sha']=sha256(path.read_bytes()).hexdigest();out.append(r)
    print(data['seed'],{m:{k:(z['identity']['correct'],z['novel']['mse']) for k,z in v['features'].items()} for m,v in r['result'].items()},flush=True)
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
