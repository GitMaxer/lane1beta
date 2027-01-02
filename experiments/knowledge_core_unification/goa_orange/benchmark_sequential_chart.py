"""Explicit sparse source-B reads; no target audit until source decisions."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import numpy as np
from .benchmark_multichart_acquisition import extract as extract_m
from .prepare_pamap2_sync import PAMAP2_SHA
from .prepare_chain_shards import file_hash
from .benchmark_wisdm_interspace import weights
from .sequential_chart import fit_sequential,calibrate_sequential,cap_source_requests

SEEDS={'MHEALTH':(30011,30013,30029,30047,30059,30071),'PAMAP2':(30103,30109,30113,30119,30133,30139)}

def prepare(mhealth,pamap,out):
    out.mkdir(parents=True,exist_ok=True);cases=[]
    mr,_=extract_m(mhealth);pm=json.loads(pamap.read_bytes());assert pm['archive_sha']==PAMAP2_SHA
    for ds,rows in [('MHEALTH',mr),('PAMAP2',pm['rows'])]:
        actors=sorted(set(r[0]for r in rows));acts=sorted(set(r[1]for r in rows))
        for seed in SEEDS[ds]:
            rng=np.random.default_rng(seed);a=rng.permutation(actors);f,c,h=(a[:5],a[5:8],a[8:])if ds=='MHEALTH'else(a[:4],a[4:6],a[6:]);known=rng.permutation(acts)[:len(acts)*2//3]
            for first in range(3):
                for second in range(3):
                    if first==second:continue
                    target=3-first-second;stem=f'{ds}-{seed}-{first}-{second}';m=dict(dataset=ds,seed=seed,roles=(first,second,target),known=list(map(int,known)),fit=list(map(int,f)),cal=list(map(int,c)),held=list(map(int,h)))
                    for part,groups in [('fit',f),('cal',c),('held',h)]:
                        rr=[r for r in rows if r[0]in groups and (part=='held'or r[1]in known)];v=np.asarray([r[3]for r in rr]);g=np.asarray([r[0]for r in rr]);act=np.asarray([r[1]for r in rr]);ids=np.asarray([f'{r[0]}:{r[1]}:{r[2]}'for r in rr]);p=out/f'{stem}-{part}.npz'
                        if part=='held':
                            np.savez(p,A=v[:,first],g=g,act=act,ids=ids)
                            for k,i in [('B',second),('Y',target)]:
                                b=out/f'{stem}-{k}.bin';b.write_bytes(v[:,i].astype('<f8').tobytes());m[k+'_path']=b.name;m[k+'_sha']=file_hash(b)
                        else:np.savez(p,A=v[:,first],B=v[:,second],Y=v[:,target],g=g,act=act,ids=ids)
                        m[part+'_path']=p.name;m[part+'_sha']=file_hash(p)
                    cases.append(m)
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.sequential-chart.v1',mhealth_sha=file_hash(mhealth),pamap_descriptor_sha=file_hash(pamap),cases=cases),sort_keys=True,indent=2))

def load(root,m,p):
    path=root/m[p+'_path'];assert file_hash(path)==m[p+'_sha']
    with np.load(path,allow_pickle=False)as f:return {k:f[k]for k in f.files}

def read_selected(path,indices,d):
    t=perf_counter();r=[]
    with path.open('rb')as f:
        for i in indices:
            f.seek(int(i)*d*8);b=f.read(d*8)
            if len(b)!=d*8:raise ValueError('missing selected source row')
            r.append(np.frombuffer(b,dtype='<f8'))
    return np.asarray(r).reshape(-1,d),len(r)*d*8,1000*(perf_counter()-t)

def evaluate(root,m):
    F,C,H=(load(root,m,p)for p in ('fit','cal','held'));assert all(set(a['g']).isdisjoint(b['g'])for a,b in ((F,C),(F,H),(C,H)));t=perf_counter();model=fit_sequential(*(F[k]for k in ('A','B','Y','g')));fit_ms=(perf_counter()-t)*1000;A=H['A'];d=A.shape[1];p=model.first.predict(A);n=len(A);plans=[];st=perf_counter()
    for method in ('gain','norm'):
        gate=calibrate_sequential(model,*(C[k]for k in ('A','B','Y','g')),method=method)
        uncapped=gate.select(model,A);plans.append((method+'_uncapped',uncapped,gate,'joint'))
        k=cap_source_requests(model,gate,A,tuple(H['ids']),n//2);plans.append((method,k,gate,'joint'))
        # Hash random exact same read count, no target/second source.
        random=np.zeros(n,bool);known=np.isin(H['act'],m['known'])
        # Diagnostic equal-budget random matched on actor and held-context scope.
        for actor in sorted(set(H['g'])):
            for flag in (False,True):
                pool=np.flatnonzero((H['g']==actor)&(known==flag));v=sorted(pool,key=lambda i:sha256(f"{m['seed']}:{H['ids'][i]}".encode()).digest());random[v[:int(k[pool].sum())]]=True
        plans.append((method+'_matched_random',random,gate,'joint'))
    plans.extend((('always_joint',np.ones(n,bool),None,'joint'),('always_fusion',np.ones(n,bool),None,'fusion'),('first_only',np.zeros(n,bool),None,'joint'),('second_only',np.ones(n,bool),None,'second')))
    plan_ms=(perf_counter()-st)*1000;prediction=[];digest=sha256(model.digest.encode())
    for name,k,gate,kind in plans:
        st=perf_counter();idx=np.flatnonzero(k);q=p.copy();
        if len(idx)==n:
            tt=perf_counter();B=np.fromfile(root/m['B_path'],dtype='<f8').reshape(-1,d);nb=B.nbytes;read_ms=1000*(perf_counter()-tt)
        elif len(idx):B,nb,read_ms=read_selected(root/m['B_path'],idx,d)
        else:B,nb,read_ms=np.empty((0,d)),0,0.
        if len(idx):q[idx]=model.second.predict(B)if kind=='second'else model.both(A[idx],B,kind)
        assert np.array_equal(q[~k],p[~k]);digest.update(k.tobytes());digest.update(q.tobytes());prediction.append((name,k,gate,q,nb,read_ms,1000*(perf_counter()-st)))
    commitment=digest.hexdigest()
    # Full SHA audit only after frozen read/forecast decisions, not a free pre-read.
    assert file_hash(root/m['B_path'])==m['B_sha'];assert file_hash(root/m['Y_path'])==m['Y_sha']
    truth=np.fromfile(root/m['Y_path'],dtype='<f8').reshape(-1,d);rows=[]
    for name,k,gate,q,nb,read_ms,elapsed in prediction:
        e=np.mean(((q-truth)/model.target_scale)**2,axis=1)
        for scope in ('known','held_activity'):
            known=np.isin(H['act'],m['known']);mask=known if scope=='known'else~known;w=weights(H['g'][mask]);rows.append(dict(dataset=m['dataset'],seed=m['seed'],roles=m['roles'],model=name,scope=scope,held_rows=int(mask.sum()),held_rms=float(np.sqrt(w@e[mask])),second_fraction=float(w@k[mask]),selected_rows=int(k.sum()),second_bytes=nb,second_calls=1 if k.all()else int(k.sum()),first_bytes=0 if name=='second_only'else A.nbytes,first_calls=0 if name=='second_only'else 1,second_read_ms=read_ms,plan_ms=plan_ms,serve_ms=elapsed,fit_ms=fit_ms,fit_observed_rows=len(F['g'])*3,cal_observed_rows=len(C['g'])*3,model_bytes=model.bytes if 'matched_random'in name or name in ('gain','norm','gain_uncapped','norm_uncapped')else model.first.bytes if name=='first_only'else model.second.bytes if name=='second_only'else model.joint.bytes if name=='always_joint'else model.first.bytes+model.second.bytes+8,hard_cap=n//2 if name in ('gain','norm','gain_matched_random','norm_matched_random')else None,gate_active=None if gate is None else gate.active,cal_gain=None if gate is None else gate.cal_gain,cal_fraction=None if gate is None else gate.cal_fraction,execution_permitted=False))
    return dict(prediction_commitment=commitment,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mhealth',type=Path);p.add_argument('--pamap-descriptors',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.mhealth and a.pamap_descriptors:prepare(a.mhealth,a.pamap_descriptors,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());print(json.dumps(dict(manifest=m,cases=[evaluate(a.shards,v)for v in m['cases']]),sort_keys=True,allow_nan=False))
