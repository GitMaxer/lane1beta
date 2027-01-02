"""Progressive WISDM target acquisition with additional disjoint DEV actors.

Original CSA24 FIT/CAL/HELD retained exactly; additional DEV actors from
unused C1 partition, known activities only. Ten DEV observations (two per
actor) chosen from source-only D-opt; final CAL untouched until all adaptive
stops and final predictions committed. Target fit reads incremental.
"""
from __future__ import annotations
import argparse,json,math,lzma
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from .anchor_acquisition import acquire_indices,METHODS
from .benchmark_anchor_acquisition import read_rows,read_all,fit_model,predict
from .benchmark_wisdm_interspace import weights,moments
from .prepare_chain_shards import file_hash,DESCRIPTOR_SHA

STAGES=(10,20,40)
DEV_BUDGET=10
DEV_GAIN=.10
DEV_GROUPS=3
MIN_RANK_FRACTION=.70


def prepare(old,descriptor,out):
    out.mkdir(parents=True,exist_ok=True);doc=json.loads(Path(descriptor).read_bytes());digest=sha256(json.dumps(doc,sort_keys=True,allow_nan=False).encode()).hexdigest()
    if digest!=DESCRIPTOR_SHA:raise ValueError('pinned descriptors')
    manifest=json.loads((old/'manifest.json').read_bytes());cases=[];users=sorted({r['person']for r in doc['rows']})
    for meta in manifest['cases']:
        rng=np.random.default_rng(meta['seed']);u=rng.permutation(users);dev=tuple(map(int,u[20:25]));assert not set(dev)&set((*meta['fit'],*meta['cal'],*meta['held']))
        rows=[r for r in doc['rows']if r['person']in dev and r['activity']in meta['known_activities']]
        X=np.asarray([r[meta['source']+'_invariant']for r in rows]).mean(axis=1);Y=np.asarray([r[meta['target']+'_invariant']for r in rows]).mean(axis=1)
        g=np.asarray([r['person']for r in rows]);act=np.asarray([r['activity']for r in rows]);ids=np.asarray([f"{r['person']}:{r['activity']}"for r in rows])
        name=f"{meta['seed']}-{meta['source']}";src=out/(name+'-dev-source.npz');tgt=out/(name+'-dev-target.bin')
        np.savez(src,dev_x=X,dev_g=g,dev_act=act,dev_id=ids);tgt.write_bytes(np.asarray(Y,dtype='<f8').tobytes())
        cases.append(dict(**meta,dev=dev,dev_source_path=src.name,dev_source_sha=file_hash(src),dev_target=tgt.name,dev_sha=file_hash(tgt)))
    (out/'manifest.json').write_text(json.dumps(dict(version='goa.progressive-anchor-shards.v1',descriptor_sha=DESCRIPTOR_SHA,cases=cases),sort_keys=True,indent=2))


def dev_gate(model,X,Y,g,rank,full_rank):
    # DEV scale exclusively for evaluation; no fit or parameter change.
    _,ys=moments(Y,weights(g));ym=model[2];p=predict(model,X)
    e=np.mean(((p-Y)/ys)**2,axis=1);b=np.mean(((ym-Y)/ys)**2,axis=1);w=weights(g)
    gain=1-float(w@e)/max(float(w@b),1e-12)
    improved=sum(float(np.mean(e[g==q]))<=float(np.mean(b[g==q]))for q in sorted(set(g)))
    rank_ok=rank>=math.ceil(MIN_RANK_FRACTION*full_rank)
    return dict(gain=gain,improved_groups=improved,rank=rank,required_rank=math.ceil(MIN_RANK_FRACTION*full_rank),
                pass_gate=bool(gain>=DEV_GAIN and improved>=DEV_GROUPS and rank_ok),rms=float(np.sqrt(w@e)))


def case(old,devroot,meta):
    start=perf_counter();src=old/meta['source_path'];ds=devroot/meta['dev_source_path'];assert file_hash(src)==meta['source_sha']
    with np.load(src,allow_pickle=False)as z:s={k:z[k]for k in z.files}
    source_ms=1000*(perf_counter()-start);start=perf_counter();assert file_hash(ds)==meta['dev_source_sha']
    with np.load(ds,allow_pickle=False)as z:d={k:z[k]for k in z.files}
    dev_source_ms=1000*(perf_counter()-start);X=s['fit2_x'];g=s['fit2_g'];width=X.shape[1]
    partitions=tuple(map(set,(g,d['dev_g'],s['cal2_g'],s['held_g'])))
    assert all(not a&b for i,a in enumerate(partitions)for b in partitions[i+1:])
    allplans=[]
    for budget in (*STAGES,len(X)):
        for method in (METHODS if budget<len(X)else ('prefix',)):
            for repeat in range(5 if method=='random'else 1):
                plan=acquire_indices(X,g,budget,method=method,seed=meta['seed']+repeat*100003)
                allplans.append((budget,method,repeat,plan))
    schedule=acquire_indices(X,g,STAGES[-1],method='d_opt',seed=meta['seed'])
    dplan=acquire_indices(d['dev_x'],d['dev_g'],DEV_BUDGET,method='d_opt',seed=meta['seed'])
    assert set(c for _,c in dplan.group_counts)=={2}
    selection=sha256(json.dumps(([(b,m,r,p.selected)for b,m,r,p in allplans],schedule.selected,dplan.selected),separators=(',',':')).encode()).hexdigest()
    fit_path=old/meta['fit_target'];idx_dev=list(dplan.selected);dy,db,dm=read_rows(devroot/meta['dev_target'],idx_dev,width)
    stage_rows=[];acquired=[];previous=0;fit_time=read_time=0.;fit_bytes=0;chosen=None
    # Full rank computed only from entire observed FIT source matrix.
    xm,xs=moments(X,weights(g));affine=np.column_stack((np.ones(len(X)),(X-xm)/xs));full_rank=int(np.linalg.matrix_rank(affine))
    for budget in STAGES:
        idx=list(schedule.selected[previous:budget]);y,b,t=read_rows(fit_path,idx,width);acquired.extend(y);fit_bytes+=b;read_time+=t
        ix=list(schedule.selected[:budget]);model=fit_model(X[ix],np.asarray(acquired),g[ix]);fit_time+=model[-1]
        rank=int(np.linalg.matrix_rank(affine[ix]));assert rank==next(p.rank for k,m,_,p in allplans if k==budget and m=='d_opt')
        gate=dev_gate(model,d['dev_x'][idx_dev],dy,d['dev_g'][idx_dev],rank,full_rank)
        stage_rows.append(dict(budget=budget,additional_target_reads=len(idx),cumulative_target_reads=len(acquired),fit_ms=model[-1],target_ms=t,**gate))
        previous=budget
        if gate['pass_gate']:
            chosen=model;break
    # Final refit is a separate measured exact fit, never on DEV/CAL.
    if chosen is not None:
        final_model=fit_model(X[list(schedule.selected[:previous])],np.asarray(acquired),g[list(schedule.selected[:previous])]);fit_time+=final_model[-1]
        assert all(np.array_equal(a,b)for a,b in zip(chosen[:-1],final_model[:-1],strict=True))
    else:final_model=model # cap failure: diagnostic only; no refit or CAL serving
    modes=[dict(method='adaptive_d_opt',budget=previous,repeat=0,model=final_model,fit_bytes=fit_bytes,fit_ms=fit_time,read_ms=read_time,
                read_calls=previous,planner_ms=schedule.planner_ms+dplan.planner_ms,dev_reads=DEV_BUDGET,dev_bytes=db,dev_read_ms=dm,
                dev_pass=chosen is not None,stage_rows=stage_rows,selected_indices=schedule.selected[:previous])]
    # Fixed competitors do not get DEV data or pay DEV cost. Strong full
    # contiguous read comparator; same measured fitting, exact source rows.
    for budget,method,repeat,p in allplans:
        idx=list(p.selected)
        if budget==len(X):
            yy,b,t=read_all(fit_path,width);y=yy[idx]
        else:y,b,t=read_rows(fit_path,idx,width)
        model=fit_model(X[idx],y,g[idx]);modes.append(dict(method='full'if budget==len(X)else method,budget=budget,repeat=repeat,model=model,
            fit_bytes=b,fit_ms=model[-1],read_ms=t,read_calls=1 if budget==len(X)else budget,planner_ms=0. if budget==len(X)else p.planner_ms,
            dev_reads=0,dev_bytes=0,dev_read_ms=0.,dev_pass=True,stage_rows=[],selected_indices=p.selected))
    digest=sha256(selection.encode())
    for m in modes:
        m['cp']=predict(m['model'],s['cal2_x']);m['hp']=predict(m['model'],s['held_x']);digest.update(m['cp'].tobytes());digest.update(m['hp'].tobytes())
    pred_commit=digest.hexdigest()
    CY,cb,ct=read_all(old/meta['cal_target'],width);HY,hb,ht=read_all(old/meta['held_target'],width)
    # Final CAL physically opened only after all choices. Adaptive cap-fail
    # gets no CAL service credit; its CAL metric is audit diagnostic only.
    for k in ('fit','cal','held'):assert file_hash(old/meta[k+'_target'])==meta[k+'_sha']
    assert file_hash(devroot/meta['dev_target'])==meta['dev_sha']
    _,scale=moments(CY,weights(s['cal2_g']));err=lambda a,b:np.mean(((a-b)/scale)**2,axis=1);cw=weights(s['cal2_g']);rows=[]
    for m in modes:
        ym=m['model'][2];ce=err(m['cp'],CY);base=err(ym,CY);gain=1-float(cw@ce)/max(float(cw@base),1e-12)
        worst=max(float(np.mean(ce[s['cal2_g']==v]))for v in set(s['cal2_g']));cal_pass=gain>=.05 and m['dev_pass'];he=err(m['hp'],HY)
        for scope in ('known','held_activity'):
            known=np.isin(s['held_act'],meta['known_activities']);mask=known if scope=='known'else ~known;w=weights(s['held_g'][mask])
            row={k:v for k,v in m.items()if k not in ('model','cp','hp')};row.update(seed=meta['seed'],device=meta['source'],scope=scope,
                source_candidates=len(X),source_bytes=X.nbytes,source_total_logical_bytes=sum(v.nbytes for v in s.values()),source_file_bytes=src.stat().st_size,
                source_setup_ms=source_ms,dev_source_candidates=len(d['dev_x'])if m['dev_reads']else 0,dev_source_bytes=d['dev_x'].nbytes if m['dev_reads']else 0,
                dev_source_file_bytes=ds.stat().st_size if m['dev_reads']else 0,dev_source_setup_ms=dev_source_ms if m['dev_reads']else 0,cal_reads=len(CY)if m['dev_pass']else 0,cal_bytes=cb if m['dev_pass']else 0,
                cal_read_ms=ct if m['dev_pass']else 0,cal_audit_reads=len(CY),held_audit_reads=len(HY),held_audit_bytes=hb,held_audit_ms=ht,
                total_target_read_cap=(STAGES[-1]+DEV_BUDGET+len(CY))if m['method']=='adaptive_d_opt'else m['budget']+len(CY),
                cal_pass=bool(cal_pass),cal_gain_diagnostic=gain,held_rms_diagnostic=float(np.sqrt(w@he[mask])),held_rows=int(mask.sum()),
                held_covered=int(np.sum(he[mask]<=worst))if cal_pass else 0,execution_permitted=False)
            rows.append(row)
    return dict(seed=meta['seed'],device=meta['source'],dev_actors=meta['dev'],dev_target_ids=[str(d['dev_id'][i])for i in idx_dev],selection_commitment=selection,prediction_commitment=pred_commit,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--descriptor',type=Path);p.add_argument('--shards',type=Path,required=True);p.add_argument('--reference',type=Path);a=p.parse_args()
    if a.descriptor:prepare(a.prior,a.descriptor,a.shards)
    m=json.loads((a.shards/'manifest.json').read_bytes());assert m['descriptor_sha']==DESCRIPTOR_SHA;out=[]
    for meta in m['cases']:
        out.append(case(a.prior,a.shards,meta));print(f"{meta['seed']} {meta['source']} complete",file=__import__('sys').stderr,flush=True)
    exact=None
    if a.reference:
        ref=json.loads(lzma.decompress(a.reference.read_bytes()));key=lambda x:(x['seed'],x['device'],x['scope'],x['method'],x['budget'],x['repeat'])
        old={key(x):x for c in ref['cases']for x in c['rows']};exact=0
        for c in out:
            for x in c['rows']:
                if x['method']=='adaptive_d_opt':continue
                y=old[key(x)];assert x['held_rms_diagnostic']==y['held_rms'] and x['cal_gain_diagnostic']==y['cal_gain']
                assert x['cal_pass']==y['calibrated'] and x['held_covered']==y['held_covered'] and list(x['selected_indices'])==y['selected_idx'];exact+=1
        assert exact==len(old)
    print(json.dumps(dict(version='goa.progressive-anchor-acquisition.v1',descriptor_sha=DESCRIPTOR_SHA,prior_exact_rows=exact,cases=out),sort_keys=True,indent=2,allow_nan=False))
