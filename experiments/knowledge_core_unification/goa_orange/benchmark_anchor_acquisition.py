"""Pinned WISDM source-only anchor acquisition, physically separate targets.

Preparation splits prior pinned shards into exact source-only NPZ and fixed
row-width target files. At evaluation the selection commitment is produced
before target file open; read exactly one target row at a time (no loading
whole matrix), shared selected rows across arms are not cached for accounting.
"""
from __future__ import annotations
import argparse,json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from .anchor_acquisition import acquire_indices,METHODS
from .benchmark_wisdm_interspace import weights,moments,fit_ridge
from .ridge_selection import CHOICES
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA


def prepare(old,out):
    out.mkdir(parents=True,exist_ok=True);manifest=json.loads((old/'manifest.json').read_bytes())
    if manifest['descriptor_sha']!=DESCRIPTOR_SHA:raise ValueError('pinned source')
    cases=[]
    for meta in manifest['cases']:
        public=old/meta['public'];audit=old/meta['audit']
        if file_hash(public)!=meta['public_sha']or file_hash(audit)!=meta['audit_sha']:raise ValueError('pinned prior shards')
        stem=f"{meta['seed']}-{meta['source']}";src=out/(stem+'-source.npz');fit=out/(stem+'-fit-target.bin');cal=out/(stem+'-cal-target.bin');held=out/(stem+'-held-target.bin')
        with np.load(public,allow_pickle=False)as z, np.load(audit,allow_pickle=False)as a:
            assert np.array_equal(z['held_id'],a['held_id'])
            np.savez(src,**{k:z[k]for k in z.files if not k.endswith('_y')})
            for path,array in ((fit,z['fit2_y']),(cal,z['cal2_y']),(held,a['held_y'])):
                path.write_bytes(np.asarray(array,dtype='<f8').tobytes())
        cases.append(dict(**meta,source_path=src.name,source_sha=file_hash(src),fit_target=fit.name,fit_sha=file_hash(fit),cal_target=cal.name,cal_sha=file_hash(cal),held_target=held.name,held_sha=file_hash(held)))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.anchor-shards.v1',descriptor_sha=DESCRIPTOR_SHA,cases=cases),sort_keys=True,indent=2))


def read_rows(path,indices,width):
    start=perf_counter();rows=[];bytes_read=0
    # No entire-file hashing in sparse serving path. Pin verified during
    # split preparation; selected row SHA recorded. Whole archive audit
    # verification separate, after predictions committed.
    with open(path,'rb',buffering=0)as f:
        for i in indices:
            f.seek(int(i)*width*8);raw=f.read(width*8)
            if len(raw)!=width*8:raise ValueError('truncated target row')
            bytes_read+=len(raw);rows.append(np.frombuffer(raw,dtype='<f8'))
    return np.asarray(rows),bytes_read,1000*(perf_counter()-start)


def read_all(path,width):
    start=perf_counter();raw=path.read_bytes()
    if len(raw)%(width*8):raise ValueError("truncated full target")
    return np.frombuffer(raw,dtype="<f8").reshape(-1,width),len(raw),1000*(perf_counter()-start)

def fit_model(X,Y,g):
    start=perf_counter();losses={f:[]for f in CHOICES}
    for group in sorted(set(g)):
        keep=g!=group; w=weights(g[keep]);xm,xs=moments(X[keep],w);ym,ys=moments(Y[keep],w)
        x=(X[keep]-xm)/xs;y=(Y[keep]-ym)/ys;vx=(X[~keep]-xm)/xs;vy=(Y[~keep]-ym)/ys
        for f in CHOICES:
            M,t=fit_ridge(x,y,g[keep],f);losses[f].append(float(np.mean((vx@M+t-vy)**2)))
    f=min(CHOICES,key=lambda v:float(np.mean(losses[v])));w=weights(g);xm,xs=moments(X,w);ym,ys=moments(Y,w)
    M,t=fit_ridge((X-xm)/xs,(Y-ym)/ys,g,f)
    return xm,xs,ym,ys,M,t,float(f),1000*(perf_counter()-start)


def predict(model,x):
    xm,xs,ym,ys,M,t,*_=model
    return (((x-xm)/xs)@M+t)*ys+ym


def evaluate_case(root,meta):
    source_start=perf_counter();path=root/meta['source_path']; assert file_hash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    source_setup_ms=1000*(perf_counter()-source_start);source_file_bytes=path.stat().st_size
    X=s['fit2_x'];g=s['fit2_g'];width=X.shape[1]
    budgets=(10,20,40,len(X));plans=[]
    for budget in budgets:
        for method in (METHODS if budget<len(X)else ('prefix',)):
            for repeat in range(5 if method=='random'else 1):
                plan=acquire_indices(X,g,budget,method=method,seed=meta['seed']+repeat*100003)
                plans.append((budget,method,repeat,plan))
    # Commit selected source-row identities before opening any target file.
    selection_commit=sha256(json.dumps([(b,m,r,[str(s['fit2_id'][i])for i in p.selected])for b,m,r,p in plans],separators=(',',':')).encode()).hexdigest()
    modes=[];prediction=sha256(selection_commit.encode());fit_path=root/meta['fit_target']
    for budget,method,repeat,p in plans:
        idx=list(p.selected)
        if budget==len(X):
            all_y,b,ms=read_all(fit_path,width);assert len(all_y)==len(X);Y=all_y[idx]
        else:Y,b,ms=read_rows(fit_path,idx,width)
        model=fit_model(X[idx],Y,g[idx]);cp=predict(model,s['cal2_x']);hp=predict(model,s['held_x'])
        prediction.update(cp.tobytes());prediction.update(hp.tobytes());prediction.update(Y.tobytes())
        modes.append((budget,method,repeat,p,model,cp,hp,b,ms,sha256(Y.tobytes()).hexdigest()))
    pred_commit=prediction.hexdigest()
    # CAL one pass, no refit/selection retry; HELD read follows commitment.
    CY,cb,cm=read_all(root/meta['cal_target'],width);assert len(CY)==len(s['cal2_g'])
    HY,hb,hm=read_all(root/meta['held_target'],width);assert len(HY)==len(s['held_g'])
    # Reproduction/audit verification (full reads NOT part of serving savings).
    audit_start=perf_counter();audit_hash_bytes=0
    for k in ('fit','cal','held'):
        pth=root/meta[k+'_target'];assert file_hash(pth)==meta[k+'_sha'];audit_hash_bytes+=pth.stat().st_size
    audit_hash_ms=1000*(perf_counter()-audit_start)
    rows=[]
    for budget,method,repeat,p,model,cp,hp,b,ms,target_sha in modes:
        _,_,ym,ys,_,_,fraction,fit_ms=model
        # All arms evaluate in identical scale from independent CAL target, not
        # model-specific selected-target scaling. CAL is evaluation only.
        _,metric_scale=moments(CY,weights(s['cal2_g']))
        err=lambda A,B:np.mean(((A-B)/metric_scale)**2,axis=1)
        ce=err(cp,CY);cmn=err(ym,CY);he=err(hp,HY);hmn=err(ym,HY)
        cw=weights(s['cal2_g']);gain=1-float(cw@ce)/max(float(cw@cmn),1e-12)
        worst=max(float(np.mean(ce[s['cal2_g']==v]))for v in set(s['cal2_g']))
        calibrated=gain>=.05
        for scope in ('known','held_activity'):
            known=np.isin(s['held_act'],meta['known_activities']);mask=known if scope=='known'else ~known;w=weights(s['held_g'][mask])
            rows.append(dict(seed=meta['seed'],device=meta['source'],budget=budget,method='full'if budget==len(X)else method,repeat=repeat,scope=scope,
                source_candidates=len(X),source_bytes=X.nbytes,source_total_logical_bytes=sum(v.nbytes for v in s.values()),
                source_file_bytes=source_file_bytes,source_setup_ms=source_setup_ms,target_reads=budget,target_read_calls=1 if budget==len(X) else budget,target_bytes=b,target_read_ms=ms,cal_reads=len(CY),cal_read_calls=1,cal_bytes=cb,cal_read_ms=cm,
                full_audit_reads=len(HY),full_audit_bytes=hb,full_audit_ms=hm,audit_hash_bytes=audit_hash_bytes,audit_hash_ms=audit_hash_ms,planner_ms=0. if budget==len(X) else p.planner_ms,diagnostic_planner_ms=p.planner_ms,fit_ms=fit_ms,examined=p.examined_candidates,
                selected_idx=p.selected,selected_target_sha=target_sha,group_counts=p.group_counts,rank=p.rank,condition=p.condition,logdet=p.logdet,
                fraction=fraction,cal_gain=gain,cal_worst_group_mse=worst,calibrated=bool(calibrated),held_rows=int(mask.sum()),
                held_rms=float(np.sqrt(w@he[mask])),mean_rms=float(np.sqrt(w@hmn[mask])),held_covered=int(np.sum(he[mask]<=worst))if calibrated else 0,
                execution_permitted=False))
    return dict(seed=meta['seed'],device=meta['source'],selection_commit=selection_commit,prediction_commit=pred_commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.prior:prepare(a.prior,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());assert m['descriptor_sha']==DESCRIPTOR_SHA
    cases=[]
    for meta in m['cases']:
        cases.append(evaluate_case(a.shards,meta));print(f"{meta['seed']} {meta['source']} complete",file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.anchor-acquisition.v1',descriptor_sha=DESCRIPTOR_SHA,cases=cases),sort_keys=True,indent=2,allow_nan=False))
