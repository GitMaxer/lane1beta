"""Fresh WISDM splits and independent HAPT before→after paired roles.

Observed HELD-source query coordinates may condition acquisition; HELD target
and activity/transition labels never enter priority. Physical target files
separate. Target read exact selected rows, full contiguous comparator.
"""
from __future__ import annotations
import argparse,json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from .predictive_anchor_acquisition import acquire_predictive_indices
from .anchor_acquisition import METHODS
from .benchmark_anchor_acquisition import read_rows,read_all,fit_model,predict
from .benchmark_wisdm_interspace import weights,moments
from .benchmark_hapt_cross_space import records as hapt_records,angles,EDGES
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA

WISDM_SEEDS=(11003,11027,11047,11057,11071,11087)
HAPT_SEEDS=(11113,11117,11119,11131,11149,11159)


def prepare(wisdm,hapt,out):
    out.mkdir(parents=True,exist_ok=True);doc=json.loads(Path(wisdm).read_bytes());digest=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if digest!=DESCRIPTOR_SHA:raise ValueError('pinned WISDM descriptor')
    users=sorted({r['person']for r in doc['rows']});acts=sorted({r['activity']for r in doc['rows']});cases=[]
    def save(meta,parts):
        stem=f"{meta['dataset']}-{meta['seed']}-{meta['direction']}";src=out/(stem+'-src.npz');arrays={};target={}
        for name,(X,Y,g,a,ids)in parts.items():
            arrays.update({name+'_x':X,name+'_g':g,name+'_act':a,name+'_id':ids});p=out/(stem+'-'+name+'-target.bin');p.write_bytes(np.asarray(Y,dtype='<f8').tobytes());target.update({name+'_path':p.name,name+'_sha':file_hash(p)})
        np.savez(src,**arrays);cases.append(dict(**meta,source_path=src.name,source_sha=file_hash(src),**target))
    for seed in WISDM_SEEDS:
        rng=np.random.default_rng(seed);u=rng.permutation(users);aa=rng.permutation(acts);F,C,H=tuple(map(int,u[:10])),tuple(map(int,u[10:15])),tuple(map(int,u[15:31]));known=tuple(map(str,aa[:12]))
        for src,tgt in (('phone','watch'),('watch','phone')):
            parts={}
            for name,group in (('fit',F),('cal',C),('held',H)):
                rows=[r for r in doc['rows']if r['person']in group and (name!='fit'or r['activity']in known)]
                X=np.asarray([r[src+'_invariant']for r in rows]).mean(axis=1);Y=np.asarray([r[tgt+'_invariant']for r in rows]).mean(axis=1)
                g=np.asarray([r['person']for r in rows]);a=np.asarray([r['activity']for r in rows]);ids=np.asarray([f"{v}:{k}"for v,k in zip(g,a,strict=True)])
                parts[name]=(X,Y,g,a,ids)
            save(dict(dataset='WISDM',seed=seed,direction=src,fit=F,cal=C,held=H,known=known,budgets=(10,20,40)),parts)
    hd,hu=hapt_records(Path(hapt));hapt_sha=file_hash(hapt)
    for seed in HAPT_SEEDS:
        rng=np.random.default_rng(seed);u=rng.permutation(hu);ae=rng.permutation(sorted(EDGES));F,C,H=tuple(map(int,u[:12])),tuple(map(int,u[12:19])),tuple(map(int,u[19:]));known=tuple(map(int,ae[:4]));parts={}
        for name,group in (('fit',F),('cal',C),('held',H)):
            pairs=[(p,k)for p in group for k in sorted(EDGES)if name!='fit'or k in known]
            X=np.asarray([hd[p,k][1]for p,k in pairs]);Y=np.asarray([hd[p,k][2]for p,k in pairs]);g=np.asarray([p for p,k in pairs]);a=np.asarray([k for p,k in pairs]);ids=np.asarray([f'{p}:{k}:{hd[p,k][0]}'for p,k in pairs])
            parts[name]=(X,Y,g,a,ids)
        save(dict(dataset='HAPT',seed=seed,direction='before_after',fit=F,cal=C,held=H,known=known,budgets=(12,24)),parts)
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.predictive-anchor-shards.v1',descriptor_sha=DESCRIPTOR_SHA,hapt_sha=hapt_sha,cases=cases),sort_keys=True,indent=2))


def evaluate(root,meta):
    t0=perf_counter();src=root/meta['source_path'];assert file_hash(src)==meta['source_sha']
    with np.load(src,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    source_ms=1000*(perf_counter()-t0);X=s['fit_x'];g=s['fit_g'];Q=s['held_x'];width=X.shape[1]
    parts=tuple(map(set,(g,s['cal_g'],s['held_g'])));assert all(not a&b for i,a in enumerate(parts)for b in parts[i+1:])
    # Planner receives target-free source coordinates, FIT groups only, and
    # observed query vectors (no HELD actor/activity/transition labels).
    plans=[]
    for budget in (*meta['budgets'],len(X)):
        for m in (('a_opt',*METHODS)if budget<len(X)else ('prefix',)):
            for repeat in range(5 if m=='random'else 1):
                p=acquire_predictive_indices(X,g,Q,budget,method=m,seed=meta['seed']+repeat*100003)
                plans.append((budget,m,repeat,p))
    commitment=sha256(json.dumps([(b,m,r,p.selected)for b,m,r,p in plans],separators=(',',':')).encode()).hexdigest()
    states=[];digest=sha256(commitment.encode())
    for budget,m,r,p in plans:
        idx=list(p.selected)
        if budget==len(X):
            yy,bb,ms=read_all(root/meta['fit_path'],width);Y=yy[idx]
        else:Y,bb,ms=read_rows(root/meta['fit_path'],idx,width)
        model=fit_model(X[idx],Y,g[idx]);cp=predict(model,s['cal_x']);hp=predict(model,Q);digest.update(cp.tobytes());digest.update(hp.tobytes());digest.update(Y.tobytes())
        states.append((budget,m,r,p,model,cp,hp,bb,ms))
    pred_commit=digest.hexdigest()
    CY,cb,cm=read_all(root/meta['cal_path'],width);HY,hb,hm=read_all(root/meta['held_path'],width)
    for k in ('fit','cal','held'):assert file_hash(root/meta[k+'_path'])==meta[k+'_sha']
    _,scale=moments(CY,weights(s['cal_g']));cw=weights(s['cal_g']);rows=[]
    for budget,m,r,p,model,cp,hp,bb,ms in states:
        ym=model[2];err=lambda a,b:np.mean(((a-b)/scale)**2,axis=1);ce=err(cp,CY);base=err(ym,CY);he=err(hp,HY)
        gain=1-float(cw@ce)/max(float(cw@base),1e-12);worst=max(float(np.mean(ce[s['cal_g']==v]))for v in set(s['cal_g']));qual=gain>=.05
        if meta['dataset']=='HAPT':
            ca=angles(cp,CY);ha=angles(hp,HY);ma=angles(np.broadcast_to(ym,HY.shape),HY);cal_angle=float(np.max(ca));angle_qual=cal_angle<=30.
        else:ha=ma=None;cal_angle=None;angle_qual=None
        for scope in ('known','held_context'):
            known=np.isin(s['held_act'],meta['known']);mask=known if scope=='known'else ~known;w=weights(s['held_g'][mask])
            rows.append(dict(dataset=meta['dataset'],seed=meta['seed'],direction=meta['direction'],method='full'if budget==len(X)else m,budget=budget,repeat=r,scope=scope,
                source_candidates=len(X),source_bytes=X.nbytes,source_total_logical_bytes=sum(v.nbytes for v in s.values()),source_file_bytes=src.stat().st_size,source_setup_ms=source_ms,
                query_rows=p.query_rows,query_bytes=p.query_bytes,query_trace_before=p.query_trace_before,query_trace_after=p.query_trace_after,query_max_leverage=p.query_max_leverage,
                condition=p.condition,logdet=p.logdet,rank=p.rank,planner_ms=0. if budget==len(X)else p.planner_ms,diagnostic_planner_ms=p.planner_ms,examined=p.examined_candidates,
                selected_idx=p.selected,group_counts=p.group_counts,fit_target_reads=budget,fit_target_bytes=bb,fit_target_read_calls=1 if budget==len(X)else budget,fit_target_read_ms=ms,
                fit_ms=model[-1],cal_reads=len(CY),cal_bytes=cb,cal_read_ms=cm,held_audit_reads=len(HY),held_audit_bytes=hb,held_audit_ms=hm,
                cal_gain=gain,cal_qualified=bool(qual),held_rms=float(np.sqrt(w@he[mask])),mean_rms=float(np.sqrt(w@err(ym,HY)[mask])),held_rows=int(mask.sum()),
                held_covered=int(np.sum(he[mask]<=worst))if qual else 0,cal_angle_max=cal_angle,angle_qualified=angle_qual,
                held_angle_mean=None if ha is None else float(w@ha[mask]),mean_angle=None if ma is None else float(w@ma[mask]),
                held_angle_correct=None if ha is None else int(np.sum(ha[mask]<=30))if angle_qual else 0,execution_permitted=False))
    return dict(dataset=meta['dataset'],seed=meta['seed'],direction=meta['direction'],selection_commitment=commitment,prediction_commitment=pred_commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wisdm',type=Path);p.add_argument('--hapt',type=Path);p.add_argument('--shards',type=Path,required=True);a=p.parse_args()
    if a.wisdm and a.hapt:prepare(a.wisdm,a.hapt,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());assert m['descriptor_sha']==DESCRIPTOR_SHA;rows=[]
    for meta in m['cases']:
        rows.append(evaluate(a.shards,meta));print(f"{meta['dataset']} {meta['seed']} {meta['direction']} complete",file=__import__('sys').stderr,flush=True)
    print(json.dumps(dict(version='goa.predictive-anchor-acquisition.v1',descriptor_sha=DESCRIPTOR_SHA,hapt_sha=m['hapt_sha'],cases=rows),sort_keys=True,indent=2,allow_nan=False))
